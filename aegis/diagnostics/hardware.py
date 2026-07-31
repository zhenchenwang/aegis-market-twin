from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True, slots=True)
class HardwareReport:
    device: str
    cuda_available: bool
    cuda_device_name: str | None
    cuda_version: str | None
    device_count: int
    total_vram_gb: float | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def inspect_hardware() -> HardwareReport:
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        index = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        total_vram_gb = properties.total_memory / (1024**3)
        return HardwareReport(
            device=f"cuda:{index}",
            cuda_available=True,
            cuda_device_name=torch.cuda.get_device_name(index),
            cuda_version=torch.version.cuda,
            device_count=torch.cuda.device_count(),
            total_vram_gb=round(total_vram_gb, 2),
        )

    return HardwareReport(
        device="cpu",
        cuda_available=False,
        cuda_device_name=None,
        cuda_version=torch.version.cuda,
        device_count=0,
        total_vram_gb=None,
    )


def resolve_device(preference: str = "auto") -> torch.device:
    preference = preference.lower()
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no CUDA device is available")
    if preference not in {"cpu", "cuda"}:
        raise ValueError("device preference must be one of: auto, cpu, cuda")
    return torch.device(preference)
