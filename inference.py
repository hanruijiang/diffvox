"""Predict vocal FX parameters from reference audio and render a dry vocal."""
import argparse
import json
import math
import re
from pathlib import Path

import pyloudnorm as pyln
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
import yaml
from hydra.utils import instantiate

from modules.utils import get_chunks, vec2statedict
from utils import jsonparse2hydra, remove_window_fn

ROOT = Path(__file__).resolve().parent
SAMPLE_RATE = 44100
PARAM_COUNT = 130
VAL_LOSS_PATTERN = re.compile(
    r"(?:^|[-_])val_loss=([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?=$|[-_])"
)


def read_audio(path, stereo):
    samples, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = torch.from_numpy(samples.T).contiguous()
    if sr != SAMPLE_RATE:
        audio = torchaudio.functional.resample(audio, sr, SAMPLE_RATE)
    if stereo:
        if audio.shape[0] == 1:
            audio = audio.expand(2, -1).contiguous()
        elif audio.shape[0] != 2:
            raise ValueError("Reference must be mono or stereo")
    else:
        audio = audio.mean(0, keepdim=True)
    if audio.shape[-1] < int(SAMPLE_RATE * 0.4):
        raise ValueError(f"Audio is too short for loudness normalization: {path}")
    samples = audio.numpy().T
    loudness = pyln.Meter(SAMPLE_RATE).integrated_loudness(samples)
    if not float("-inf") < loudness < float("inf"):
        raise ValueError(f"No measurable loudness: {path}")
    return torch.from_numpy(pyln.normalize.loudness(samples, loudness, -18.0).T).float()


def reference_chunks(wet, duration=11.0):
    """Select alternate active, non-overlapping windows."""
    if not math.isfinite(duration) or duration < 2:
        raise ValueError("Chunk duration must be finite and >= 2 seconds")
    available = wet.shape[-1] / SAMPLE_RATE
    if duration > available:
        raise ValueError(
            f"Reference audio is too short: {available:.2f}s available, "
            f"{duration:.2f}s required"
        )
    size = int(SAMPLE_RATE * duration)
    chunks = wet.unfold(1, size, size).transpose(0, 1)
    peaks = F.max_pool1d(chunks.mean(1).abs(), int(SAMPLE_RATE * 0.05), stride=1)
    active = chunks[torch.quantile(peaks, 0.5, dim=1) > 0.001]
    if not len(active):
        raise ValueError("No active reference chunks")
    return active[::2].contiguous()


def check_weight_file(path: Path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing weight file: {path}. Run `git lfs pull`."
        )

    lfs_header = b"version https://git-lfs.github.com/spec/v1"
    with path.open("rb") as f:
        if f.read(len(lfs_header)) == lfs_header:
            raise RuntimeError(
                f"{path} is a Git LFS pointer. "
                "Run `git lfs pull` to download the actual file."
            )


def checkpoint_loss(path):
    match = VAL_LOSS_PATTERN.search(path.stem)
    if match is None:
        raise ValueError(f"Invalid checkpoint filename: {path.name}")
    loss = float(match.group(1))
    if not math.isfinite(loss):
        raise ValueError(f"Invalid checkpoint loss: {path.name}")
    return loss


def load_regressor(ckpt_dir, device):
    with (ckpt_dir / "config.yaml").open() as f:
        config = yaml.safe_load(f)
    checkpoints = list((ckpt_dir / "checkpoints").glob("*val_loss*.ckpt"))
    if not checkpoints:
        raise FileNotFoundError("No regression checkpoint found; run git lfs pull")
    checkpoint = min(checkpoints, key=checkpoint_loss)
    stats_path = ckpt_dir / "param_stats.pt"
    check_weight_file(checkpoint)
    check_weight_file(stats_path)
    model = instantiate(jsonparse2hydra(remove_window_fn(config["model"])))
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"], strict=True)
    stats = torch.load(stats_path, map_location="cpu", weights_only=True)
    mu, std = (stats[k].float().to(device).reshape(-1) for k in ("mu", "std"))
    if mu.numel() != PARAM_COUNT or std.numel() != PARAM_COUNT:
        raise ValueError("Unexpected regression statistics shape")
    return model.to(device).eval(), mu, std


def parameter_state(vector, layout):
    keys = layout["params_keys"]
    shapes = [s or [1] for s in layout["params_original_shapes"]]
    chunks, pos, matrix_shape, _ = get_chunks(keys, shapes)
    if vector.ndim != 1 or vector.numel() != sum(chunks) or vector.numel() != PARAM_COUNT:
        raise ValueError("Expected a 130-dimensional parameter vector")
    state = vec2statedict(vector, keys, shapes, chunks, pos, matrix_shape)
    return {k: v.reshape(s) for k, v, s in zip(keys, state.values(), layout["params_original_shapes"])}


@torch.no_grad()
def infer(dry_path, wet_path, output_dir, ckpt_dir, device, chunk_duration=11.0):
    model, mu, std = load_regressor(ckpt_dir, device)
    dry = read_audio(dry_path, stereo=False).to(device)
    wet = read_audio(wet_path, stereo=True)
    chunks = reference_chunks(wet, chunk_duration)
    predictions = [model(chunk.unsqueeze(0).to(device)) * std + mu for chunk in chunks]
    vector = torch.cat(predictions, dim=0).mean(0)
    if not torch.isfinite(vector).all():
        raise ValueError("Regression produced non-finite parameters")

    with (ROOT / "presets" / "fx_config.yaml").open() as f:
        fx = instantiate(yaml.safe_load(f)["model"]).to(device).eval()
    with (ROOT / "presets" / "parameter_layout.json").open() as f:
        layout = json.load(f)
    state = parameter_state(vector, layout)
    missing, unexpected = fx.load_state_dict(state, strict=False)
    expected_missing = {"7.effects.0._arange", "7.effects.1.delays"}
    if set(missing) != expected_missing or unexpected:
        raise RuntimeError(
            f"Unexpected FX state: missing={missing}, unexpected={unexpected}"
        )
    rendered = fx(dry.unsqueeze(0)).squeeze(0).cpu()
    if not torch.isfinite(rendered).all():
        raise ValueError("FX rendering produced non-finite audio")
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(vector.cpu(), output_dir / "pred_param.pth")
    sf.write(str(output_dir / "pred.wav"), rendered.numpy().T, SAMPLE_RATE, subtype="FLOAT")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dry", type=Path, help="Dry vocal audio")
    parser.add_argument("reference", type=Path, help="Processed reference vocal")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--ckpt-dir", type=Path, default=ROOT / "reg-ckpts")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--chunk-duration", type=float, default=11.0)
    args = parser.parse_args()
    infer(args.dry, args.reference, args.output_dir, args.ckpt_dir,
          torch.device(args.device), args.chunk_duration)


if __name__ == "__main__":
    main()
