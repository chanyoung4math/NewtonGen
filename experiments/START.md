# Experiment startup

All repository documentation and experiment reports are written in English.

## Current status

- A: [initial evaluation review](EVALUATION.md) available; exact NAE normalization and VBench implementation details remain open.
- User-reported import checks passed for NND, NoiseWarp, and the video pipeline with the pinned requirements.
- B: single-scene runner implemented; local model assets and GPU generation have not yet been verified.
- Local validation covers syntax, asset-check mode, simulated success/failure logging, and output overwrite protection. It does not cover actual GPU inference.

## Environment

Use an isolated Python 3.10 environment. Disable user-site packages for this environment:

```bash
conda env config vars set PYTHONNOUSERSITE=1 -n newtongen
conda deactivate
conda activate newtongen
```

Install PyTorch using its CUDA wheel index, then the other dependencies:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip check
```

The Hugging Face stack is pinned to diffusers 0.32.2, transformers 4.49.0, accelerate 1.2.1, peft 0.14.0, huggingface-hub 0.28.1, tokenizers 0.21.0.
Diffusers 0.41.0 called torch.accelerator, absent in PyTorch 2.5.1.
These pins are a project configuration, not an author-published lockfile.

The supplied git/CommonSource must be accessible as rp.git.CommonSource.
A symlink from the active environment's rp/git/CommonSource to this repository's git/CommonSource was used for the reported successful imports. Keep the repository at that location.

## Assets

No weights are needed for the literature review or --check-only mode.
Actual video generation requires:
- Included learned_dynamics/learnedODE_parabolic_motion.pth.
- Local [CogVideoX-5B](https://huggingface.co/zai-org/CogVideoX-5b) in Diffusers format.
- Local [Go-with-the-Flow LoRA](https://huggingface.co/Eyeline-Labs/Go-with-the-Flow), filename T2V5B_blendnorm_i18000_DATASET_lora_weights.safetensors.

SAM2 is needed for later tracking/PIS evaluation, not this generation run.
The runner does not download assets automatically.

## Check environment and assets

```bash
CUDA_VISIBLE_DEVICES=3 python scripts/preflight.py --output runs/preflight.json
```

This checks package metadata, PyTorch/CUDA, rp module locations, and selected file paths. It does not guarantee full runtime compatibility. Without model arguments, missing model/LoRA entries are expected.
Unlike the previous placeholder implementation, preflight now exits 0 when its checks pass and 1 when blockers remain.

For a lightweight asset-only check, run:

```bash
python scripts/run_parabolic.py --check-only \
  --model-dir /actual/path/CogVideoX-5b \
  --lora /actual/path/T2V5B_blendnorm_i18000_DATASET_lora_weights.safetensors \
  --output-dir runs/parabolic-check-001
```

Omitting model paths is allowed in check mode and records missing assets.
A new output directory is required each time.
asset_paths_present means paths exist, not that weights are complete or loadable.

## Generate exactly one video

Use an available GPU; the index below is an example. Exactly one GPU must be visible.

```bash
CUDA_VISIBLE_DEVICES=3 python scripts/run_parabolic.py \
  --model-dir /actual/path/CogVideoX-5b \
  --lora /actual/path/T2V5B_blendnorm_i18000_DATASET_lora_weights.safetensors \
  --output-dir runs/parabolic-001
```

Defaults: config index 0, prompt index 0, seed 100.
The wrapper runs the upstream script with one configuration and one prompt.
NND equations, optical-flow construction, NoiseWarp, 30 denoising steps, guidance scale 6, degradation 0.5, nearest temporal noise interpolation, and sequential CPU offload remain unchanged.
The seed is now set before NoiseWarp; the original pre-generation seed reset is retained.
Do not invoke the original inference script directly for this experiment: its default batch path remains unchanged.

## Outputs and measurement definitions

- video.mp4: one generated scene (other diagnostic videos may be produced by NoiseWarp).
- run.json: status, revision, working-tree status, versions, selected settings, resolved initial state/prompt, total inference time, and GPU memory peaks.
- console.log: Python stdout/stderr and traceback on failure.
- set_a/ and NoiseWarp_set_a/: original NND trajectory, flow, and noise artifacts for the default configuration.

generation_seconds includes NND/flow/NoiseWarp, pipeline imports/loading, denoising, and export.
It excludes wrapper preflight and initial CUDA setup. CUDA is synchronized at successful timing boundaries.
peak_allocated_bytes and peak_reserved_bytes are whole-run PyTorch allocator peaks on the selected GPU, not nvidia-smi total usage.
Failures record elapsed time and an error; a hard process kill cannot finalize the report.
completed requires a nonempty video.mp4; inspect the video visually as a separate check.

The default initial vy is negative while the original prompt describes upward launch. Preserve this discrepancy for the first upstream smoke run and record it rather than silently changing the scene.
NND uses 48 timestamps with DT=0.02, while the output is expected to contain 49 frames exported at 8 FPS. Do not use playback time as physical time without an explicit mapping.

## Next step after a successful run

Inspect video.mp4 and run.json before adding reference-dynamics controls, tracking, or conditioning sweeps.
No reference replacement, physics guidance sweep, or new training is included yet.
