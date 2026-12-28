"""Report available PyTorch backends without starting a training run."""
import importlib.util
import json
import platform


def report():
    result = {"platform": platform.system(), "machine": platform.machine(),
              "cpu": platform.processor(), "backends": {"cpu": {"available": True}}}
    try:
        import torch
    except ImportError:
        result["torch"] = None
        return result
    result["torch"] = torch.__version__
    cuda = torch.cuda.is_available()
    hip = bool(torch.version.hip)
    result["backends"]["rocm" if hip else "cuda"] = {
        "available": cuda,
        "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda else [],
    }
    mps = getattr(torch.backends, "mps", None)
    result["backends"]["mps"] = {"available": bool(mps and mps.is_available())}
    xpu = getattr(torch, "xpu", None)
    result["backends"]["xpu"] = {"available": bool(xpu and xpu.is_available())}
    result["backends"]["xla"] = {"package_present": importlib.util.find_spec("torch_xla") is not None,
                                 "available": "not probed"}
    return result


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
