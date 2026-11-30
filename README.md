# DiffVox — Regression inference

Inference-only version of DiffVox for vocal effects style transfer. The pretrained CNN predicts 130 FX parameter logits from a processed reference vocal, then applies the corresponding EQ, compressor/expander, delay and FDN reverb to a dry vocal. No paired dataset, training or inference-time optimization is required.

## Installation

Use Python 3.10+ and install [Git LFS](https://git-lfs.com/) before cloning. Install matching PyTorch and torchaudio versions and CPU/CUDA builds for your device (see [PyTorch](https://pytorch.org/get-started/previous-versions/)). Depending on your platform and installation method, DSP dependencies such as `torchlpc` may require a compiler toolchain and, for CUDA builds, a compatible CUDA toolkit.

```bash
git clone --branch cleanup/regression-inference https://github.com/hanruijiang/diffvox.git
cd diffvox
git lfs pull
pip install -r requirements.txt
```

The bundled checkpoint and parameter statistics in `reg-ckpts/` are Git LFS objects. Only load checkpoints from trusted sources.

## Inference

```bash
python inference.py dry.wav reference.wav output/
```

- Dry and reference vocals need not be aligned or have the same duration.
- Audio is resampled to 44.1 kHz; the dry vocal is downmixed to mono, mono references are duplicated to stereo, and both are normalized to -18 LUFS.
- Reference windows are 11 seconds by default. The model averages predictions from alternate active windows. At least one full active window is required.
- CUDA is selected if available; override with `--device cpu` or `--device cuda:0`. Rendering long audio on CPU may be slow.
- Use `--ckpt-dir reg-ckpts/` to specify the checkpoint directory and `--chunk-duration 11` to set reference window length in seconds (minimum 2).

Outputs: `output/pred.wav` (stereo, 44.1 kHz float WAV) and `output/pred_param.pth` (130-dimensional parameter vector).

## Tests

Run the existing unit tests from the repository root:

```bash
python -m unittest discover -s tests -v
```

## Citation

If you use this code, please cite the following paper:
 ```bibtex
@inproceedings{ycy2025diffvox,
      title={DiffVox: A Differentiable Model for Capturing and Analysing Vocal Effects Distributions}, 
      author={Chin-Yun Yu and Marco A. Martínez-Ramírez and Junghyun Koo and Ben Hayes and Wei-Hsiang Liao and György Fazekas and Yuki Mitsufuji},
      year={2025},
      booktitle={Proc. DAFx},
}
```

If you use our vocal effects style transfer methods, please cite the following as well:
 ```bibtex
@inproceedings{ycy2025ito,
      title={Improving Inference-Time Optimisation for Vocal Effects Style Transfer with a Gaussian Prior}, 
      author={Chin-Yun Yu and Marco A. Martínez-Ramírez and Junghyun Koo and Wei-Hsiang Liao and Yuki Mitsufuji and György Fazekas},
      year={2025},
      booktitle={Proc. WASPAA},
}
```
