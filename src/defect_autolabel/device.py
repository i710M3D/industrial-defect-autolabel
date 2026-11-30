"""Pick the compute device: GPU if available, else CPU."""

import torch


def get_device(name: str | None = None) -> torch.device:
    """Return torch.device. `name` can force "cpu" or "cuda"; None = auto-detect."""
    if name:
        if name.startswith("cuda") and not torch.cuda.is_available():
            print("[device] CUDA requested but not available -> using CPU")
            return torch.device("cpu")
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe(device: torch.device) -> str:
    """Human-readable device description for logs."""
    if device.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(device)})"
    return "cpu"
