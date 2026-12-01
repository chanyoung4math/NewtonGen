#!/usr/bin/env python3
"""Run one upstream parabolic scene, or check local asset paths without inference."""
import argparse
import contextlib
import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, text):
        self.console.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self):
        self.console.flush()
        self.log.flush()


def git(*args):
    try:
        return subprocess.check_output(
            ['git', *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def asset_checks(args):
    checks = {'nnd_weights': args.nnd_weights.is_file(),
              'model_index': bool(args.model_dir and (args.model_dir / 'model_index.json').is_file()),
              'lora': bool(args.lora and args.lora.is_file())}
    for name in ('transformer', 'text_encoder', 'vae', 'tokenizer', 'scheduler'):
        checks['model_' + name] = bool(args.model_dir and (args.model_dir / name).is_dir())
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--lora', type=Path)
    parser.add_argument('--nnd-weights', type=Path, default=ROOT / 'learned_dynamics/learnedODE_parabolic_motion.pth')
    parser.add_argument('--output-dir', type=Path, required=True, help='New directory; existing directories are never overwritten.')
    parser.add_argument('--config-index', type=int, choices=range(3), default=0)
    parser.add_argument('--prompt-index', type=int, choices=range(10), default=0)
    parser.add_argument('--seed', type=int, default=100)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    for name in ('model_dir', 'lora', 'nnd_weights', 'output_dir'):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
    args.output_dir.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    report = {
        'status': 'starting', 'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'commit': git('rev-parse', 'HEAD'), 'git_status': git('status', '--porcelain'),
        'python': sys.version, 'platform': platform.platform(), 'config': config,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'assets': asset_checks(args), 'packages': {},
        'generation_seconds': None, 'peak_allocated_bytes': None, 'peak_reserved_bytes': None,
        'timing_scope': 'NND, flow, NoiseWarp, pipeline imports/loading, denoising and video export; excludes wrapper preflight and initial CUDA setup.',
        'memory_scope': 'PyTorch allocator peaks on the single visible GPU; excludes non-PyTorch allocations and is not nvidia-smi total usage.',
        'settings': {'steps': 30, 'guidance_scale': 6, 'degradation': 0.5,
                     'noise_downtemp_interp': 'nearest', 'sequential_cpu_offload': True,
                     'nnd_time_steps': 48, 'nnd_dt': 0.02, 'output_frames_expected': 49, 'output_fps': 8},
        'notes': ['Preserves upstream initial state and prompt. Negative initial vy conflicts with the upward-launch prompt.',
                  'Physical DT and video FPS describe different time scales; no trajectory metric is computed here.',
                  'Seed is set before NoiseWarp and reset before video generation. This does not guarantee bitwise reproducibility.',
                  'Asset checks inspect paths only, not weight integrity.'],
    }
    for name in ('torch', 'torchvision', 'torchdiffeq', 'numpy', 'rp', 'diffusers', 'transformers', 'peft', 'accelerate', 'huggingface-hub', 'tokenizers'):
        try:
            report['packages'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report['packages'][name] = None
    report_path = args.output_dir / 'run.json'

    def save():
        report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    save()
    started = None
    torch = None
    measuring = False
    exit_code = 1
    with (args.output_dir / 'console.log').open('w', encoding='utf-8') as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            try:
                missing = [k for k, ok in report['assets'].items() if not ok]
                if missing:
                    report['status'] = 'blocked'
                    report['missing_assets'] = missing
                    print('Missing assets:', ', '.join(missing))
                elif args.check_only:
                    report['status'] = 'asset_paths_present'
                    print('Asset paths present. Model loading and generation were not tested.')
                    exit_code = 0
                else:
                    import torch
                    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                        raise RuntimeError('Expose exactly one available GPU with CUDA_VISIBLE_DEVICES.')
                    torch.cuda.set_device(0)
                    report['gpu'] = {'name': torch.cuda.get_device_name(0),
                                     'total_memory_bytes': torch.cuda.get_device_properties(0).total_memory,
                                     'cuda_build': torch.version.cuda}
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats(0)
                    measuring = True
                    os.environ['HF_HUB_OFFLINE'] = '1'
                    os.environ['TRANSFORMERS_OFFLINE'] = '1'
                    sys.path.insert(0, str(ROOT))
                    os.chdir(ROOT)
                    report['status'] = 'running'
                    save()
                    started = time.perf_counter()
                    runpy.run_path(str(ROOT / 'inference_linear_withprompts.py'),
                                   init_globals={'EXPERIMENT': config}, run_name='__main__')
                    torch.cuda.synchronize()
                    report['generation_seconds'] = time.perf_counter() - started
                    video = args.output_dir / 'video.mp4'
                    if not video.is_file() or video.stat().st_size == 0:
                        raise RuntimeError('Inference returned without a nonempty video.mp4.')
                    report['video'] = str(video)
                    report['video_bytes'] = video.stat().st_size
                    report['status'] = 'completed'
                    exit_code = 0
            except BaseException as exc:
                report['status'] = 'failed'
                report['error'] = {'type': type(exc).__name__, 'message': str(exc)}
                traceback.print_exc()
            finally:
                if started is not None and report['generation_seconds'] is None:
                    report['failed_elapsed_seconds'] = time.perf_counter() - started
                if measuring:
                    try:
                        report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(0)
                        report['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(0)
                    except Exception as exc:
                        report['memory_probe_error'] = str(exc)
                save()
    print('Report:', report_path)
    return exit_code


if __name__ == '__main__':
    sys.exit(main())
