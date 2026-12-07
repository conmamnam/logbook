"""Choose the compute device for the PyTorch models (NLI, E5), shared by every caller.

By default the device is chosen per machine: NVIDIA GPU (cuda) if present, then Apple GPU (mps), finally cpu. It can be
forced with the environment variable ENGINE_DEVICE (e.g. cpu, mps, cuda, cuda:1); a forced device that the machine
does not have stops with an error instead of silently using another device. The device is infrastructure, not a
research parameter, so it is not in the config files; the device used is recorded in each run's manifest (device_info).
"""

import os

import torch

ENV = "ENGINE_DEVICE"


def auto_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def check_available(device: str) -> None:
    if device == "cpu":
        return
    if device == "mps":
        if not torch.backends.mps.is_available():
            raise SystemExit(f"{ENV}=mps but the machine has no Apple GPU (MPS)")
        return
    if device == "cuda" or device.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise SystemExit(f"{ENV}={device} but the machine has no usable NVIDIA GPU (CUDA)")
        if device.startswith("cuda:"):
            index = int(device.split(":", 1)[1])
            if index >= torch.cuda.device_count():
                raise SystemExit(f"{ENV}={device} but the machine only has {torch.cuda.device_count()} GPU(s)")
        return
    raise SystemExit(f"invalid {ENV}: {device} (choose auto, cpu, mps, cuda or cuda:<index>)")


def pick_device() -> str:
    wanted = os.environ.get(ENV, "auto").strip()
    if wanted == "" or wanted == "auto":
        return auto_device()
    check_available(wanted)
    return wanted


def device_info() -> dict:
    """Device that will be used and hardware information, to be recorded in the manifest."""
    device = pick_device()
    info = {"device": device, "requested": os.environ.get(ENV, "auto"), "torch": torch.__version__,
            "cuda_version": torch.version.cuda, "gpu": None}
    if device.startswith("cuda"):
        index = 0
        if ":" in device:
            index = int(device.split(":", 1)[1])
        info["gpu"] = torch.cuda.get_device_name(index)
    if device == "mps":
        info["gpu"] = "Apple MPS"
    info["torch_threads"] = torch.get_num_threads()
    info["llm_threads"] = os.environ.get("ENGINE_LLM_THREADS")
    return info
