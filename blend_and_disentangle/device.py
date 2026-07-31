"""PyTorch device selection: CUDA (NVIDIA), MPS (Apple Silicon), or CPU."""

from __future__ import annotations


def resolve_device(device: str | None = None) -> str:
    """
    Resolve a PyTorch device string.

    If ``device`` is None, prefer CUDA, then Apple MPS, then CPU.
    Explicit values (``"cuda"``, ``"mps"``, ``"cpu"``, ``"cuda:0"``, …) are
    returned unchanged after a light availability check for cuda/mps.
    """
    import torch

    if device is not None:
        kind = str(device).split(":", 1)[0].lower()
        if kind == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"Requested device {device!r} but CUDA is not available.")
        if kind == "mps" and not (
            getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        ):
            raise RuntimeError(f"Requested device {device!r} but Apple MPS is not available.")
        return device

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
