#!/usr/bin/env python3
"""Read-only environment audit; never imports or runs the inference script."""
import argparse
import datetime
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

def command(argv, timeout=30):
    try:
        p = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        return {"returncode": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"returncode": None, "error": str(exc)}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--lora", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/preflight.json")
    args = parser.parse_args()
    started = time.perf_counter()
    packages = {}
    for name in ("torch", "torchvision", "torchdiffeq", "numpy", "rp", "diffusers",
                 "transformers", "accelerate", "peft", "einops", "easydict",
                 "sentencepiece", "opencv-contrib-python", "imageio-ffmpeg",
                 "fire", "moviepy", "icecream", "matplotlib"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    gpu = command([sys.executable, "-c",
        "import json,torch; print(json.dumps({'torch':torch.__version__,"
        "'cuda_build':torch.version.cuda,'cuda_available':torch.cuda.is_available(),"
        "'gpus':[{'name':torch.cuda.get_device_properties(i).name,"
        "'total_vram_bytes':torch.cuda.get_device_properties(i).total_memory}"
        " for i in range(torch.cuda.device_count())]}))"])
    rp_check = command([sys.executable, "-c",
        "import importlib.util,rp; "
        "assert importlib.util.find_spec('rp.git.CommonSource.noise_warp_new'); "
        "assert importlib.util.find_spec('rp.git.CommonSource.noise_warp'); print('found')"])
    paths = {
        "nnd_weights": (ROOT / "learned_dynamics/learnedODE_parabolic_motion.pth").is_file(),
        "model_index": bool(args.model_dir and (args.model_dir / "model_index.json").is_file()),
        "lora": bool(args.lora and args.lora.is_file()),
        "pis_code": (ROOT / "evaluation_PIS/masked_physical_features_pis.py").is_file(),
    }
    blockers = []
    missing = [name for name, version in packages.items() if version is None]
    if missing:
        blockers.append("Missing package metadata: " + ", ".join(missing))
    try:
        gpu_data = json.loads(gpu.get("stdout", ""))
        if not gpu_data["cuda_available"]:
            blockers.append("CUDA unavailable")
    except (ValueError, KeyError):
        blockers.append("PyTorch/CUDA probe failed; see gpu_probe")
    if rp_check["returncode"] != 0:
        blockers.append("rp.git.CommonSource module lookup failed")
    blockers.extend("Missing or unspecified: " + name for name, ok in paths.items() if not ok)
    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(),
        "git": command(["git", "rev-parse", "HEAD"]),
        "git_status": command(["git", "status", "--porcelain"]),
        "packages": packages, "gpu_probe": gpu, "rp_probe": rp_check,
        "nvidia_smi": command(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                               "--format=csv,noheader"]),
        "paths": paths,
        "model_dir": str(args.model_dir) if args.model_dir else None,
        "lora": str(args.lora) if args.lora else None,
        "A": {"status": "ready_for_paper_review", "note": "No GPU needed; see experiments/START.md"},
        "B": {"status": "blocked_pending_single_scene_adapter",
              "environment_blockers": blockers,
              "code_blockers": [
                  "Original script has placeholder NND/CogVideoX/LoRA paths.",
                  "Original script generates 3 configurations x 10 prompts.",
                  "Seed is set after NoiseWarp; seed before all stochastic stages.",
                  "Single-scene adapter and generation time/peak VRAM logging are not implemented."
              ]},
        "scope": "Presence/metadata checks only; no model loading, download or generation. Model index presence does not validate complete weights or API compatibility.",
        "generation_seconds": None, "generation_peak_vram_bytes": None,
        "preflight_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print("Report:", args.output)
    print("A: ready for paper review; B: blocked pending single-scene adapter")
    for blocker in blockers:
        print("-", blocker)
    return 1  # B is deliberately not advertised as runnable yet.

if __name__ == "__main__":
    sys.exit(main())
