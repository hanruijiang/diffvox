jsonparse2hydra = lambda d: (
    (
        {"_target_": d["class_path"]}
        | (
            {k: jsonparse2hydra(v) for k, v in d["init_args"].items()}
            if "init_args" in d
            else {}
        )
        if "class_path" in d
        else {k: jsonparse2hydra(v) for k, v in d.items()}
    )
    if isinstance(d, dict)
    else (list(map(jsonparse2hydra, d)) if isinstance(d, list) else d)
)

# Legacy LightningCLI configs may serialize torch.hann_window as a string.
# Removing that field restores MelSpectrogram's default Hann window.
remove_window_fn = lambda d: (
    {k: remove_window_fn(v) for k, v in d.items() if k != "window_fn"}
    if isinstance(d, dict)
    else (list(map(remove_window_fn, d)) if isinstance(d, list) else d)
)
