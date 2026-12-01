# Experiment startup and evaluation notes

Repository documentation, experiment notes, and evaluation reports are written in English.

Baseline commit: 2915a7ea3d5b56c286034a5060d9fc90627c8015.
Paper: https://arxiv.org/html/2509.21309v2 (Section 5 and Appendix D).
Status: A can start with a literature review. B has not been run on the target server.

## Required assets by stage

| Stage | Required model weights |
|---|---|
| A: paper review | None |
| Environment preflight | None; absent or unspecified assets are recorded |
| NND trajectory prediction only | Parabolic NND checkpoint already included in learned_dynamics; Python dependencies still required |
| B: conditioned video generation | Included NND checkpoint, external CogVideoX-5B model directory, and Go-with-the-Flow LoRA weights |
| Later: video trajectory extraction and PIS | SAM2 setup and weights; not checked by the current preflight |

CogVideoX-5B and the Go-with-the-Flow LoRA are components of the generation pipeline, not additional comparison baselines. Sora, Veo3, Wan2.2, and PhyT2V are not required for our first experiment. No retraining is required to start inference with the provided checkpoints.

External assets referenced by the upstream README:
- CogVideoX-5B: https://huggingface.co/zai-org/CogVideoX-5b
- Go-with-the-Flow: https://huggingface.co/Eyeline-Labs/Go-with-the-Flow
- LoRA filename: T2V5B_blendnorm_i18000_DATASET_lora_weights.safetensors

## A: initial evaluation review

| Metric | Definition / input | Limitations |
|---|---|---|
| PIS | 1/(1+std(C)/(abs(mean(C))+epsilon)); motion quantities extracted from SAM2 masks. For parabolic motion: vx and ay | Tests invariance, not agreement with target velocity, gravity, or trajectory. Sensitive to tracking and differentiation noise |
| BC | VBench background consistency; generated video | Measures background consistency, not physical accuracy or overall visual quality |
| MS | VBench motion smoothness; generated video | Smooth motion can still be physically incorrect |
| Normalized absolute error | NND predicted physical states versus reference states in Table 2 | Separate from video generation error. Confirm the exact normalization before reproduction |

Main experiments: 12 motion types with 24 prompts per type; comparisons with Sora, Veo3, CogVideoX-5B, Wan2.2, and PhyT2V; initial-state control; ablations removing the MLP and using 10/100/500 training examples; training on real falling videos.
Scoring reference simulation videos differs from feeding reference trajectories into the same video generator as an oracle control.

Code: evaluation_PIS/sam2_pipeline.py followed by masked_physical_features_pis.py.
Parabolic motion uses motion_type=4. The implementation smooths features, trims three frames at each end, then selects six frames from the valid region.
Missing contours insert zeros; assess tracking quality separately.
The actual PIS calculation uses abs(mean).
BC/MS implementation and installation, SAM2 weights, and evaluation paths require follow-up verification.

## B: current execution blockers

- The actual filename is inference_linear_withprompts.py (lowercase linear).
- NND, CogVideoX, and LoRA paths contain placeholders.
- The original script runs 3 configurations x 10 prompts = 30 videos.
- Importing the script executes NND/NoiseWarp, so preflight never imports it.
- The seed is set after NoiseWarp.
- Dependency setup has been revised: the global PyTorch-only index was removed, torchdiffeq was added, and oldest-supported-numpy was replaced with the runtime dependency numpy.
- torch==2.5.1 and torchvision==0.20.1 are pinned to retain the upstream PyTorch baseline. The Hugging Face stack is pinned as described below; full video inference compatibility has not been validated.
- git/CommonSource is runtime dependency code located through rp; retain it.
- Distinguish NND prediction interval DT from output video FPS.

## Running preflight on the server

Activate the intended Python environment and run from the repository root:

```bash
python scripts/preflight.py --output runs/preflight.json
```

If model assets are already available, pass their actual local paths:

```bash
python scripts/preflight.py --model-dir /actual/path/CogVideoX-5b --lora /actual/path/weights.safetensors --output runs/preflight.json
```

The script does not install packages, download weights, or generate video.
Running without weights is supported: it records missing or unspecified assets.
It does not search the disk or Hugging Face cache automatically.

### What the JSON records

| Field | Check or recorded value | Scope |
|---|---|---|
| timestamp_utc, python, platform | Check time, active interpreter version, platform | Describes the environment running the script |
| git, git_status | Commit SHA and working-tree status | Records local modifications as well as the revision |
| packages | Installed distribution versions | Metadata lookup, not an import/compatibility test; null means no metadata found under that distribution name |
| gpu_probe | Imports PyTorch; checks CUDA availability, visible GPU names and total VRAM | Does not load the video model or measure its memory needs |
| nvidia_smi | GPU names, total memory, driver version | Records command errors if unavailable |
| rp_probe | Imports rp and locates both noise_warp modules | Does not execute NoiseWarp or validate all its transitive dependencies |
| paths.nnd_weights | Checks for the included parabolic checkpoint file | Does not load or validate checkpoint contents |
| paths.model_index | Checks model_index.json under --model-dir | False if no path was supplied, even if the model exists elsewhere; does not validate all model files |
| paths.lora | Checks that --lora points to a file | Does not validate the weights |
| paths.pis_code | Checks for the PIS feature script | Does not check SAM2 or prove evaluation is runnable |
| model_dir, lora | User-supplied paths | Metadata only |
| A.status | Fixed ready_for_paper_review label | Not an automated scientific evaluation |
| B.status, B.code_blockers | Fixed current implementation status and known code blockers | Not dynamically inferred from the source code |
| B.environment_blockers | Missing metadata, paths, or failed probes | Diagnostic leads, not a complete compatibility assessment |
| preflight_seconds | Time spent on checks before writing the report | Not generation time |
| generation_seconds, generation_peak_vram_bytes | Currently null | Not measured yet |

Probe results include returncode, stdout, stderr, or an error message.
Total GPU memory is capacity, not free VRAM or peak usage.
The script currently always exits with code 1 because the single-scene adapter remains unimplemented, even if environment probes pass.
The report is intentionally a preparation checklist, not a runnable/not-runnable certification.

## Next changes (not implemented)

Add small options to run one configuration and one prompt.
Accept model/output paths and set the seed before NoiseWarp.
Record total and per-stage runtime; synchronize CUDA before timing boundaries and capture PyTorch max_memory_allocated/reserved.
Save status and error logs even on failure, and specify whether model loading is included in timing.
Before generation, check physical time versus video playback time and the mismatch between downward initial velocity and prompts describing an initial rise.

## Initial installation

Install the official PyTorch 2.5.1 CUDA 12.4 wheels in an isolated Python 3.10 environment.
The CUDA 13.0 label in nvidia-smi does not require installing a CUDA 13.0 PyTorch build.

```bash
# Skip creation if this environment already exists.
conda create -n newtongen python=3.10 -y
conda activate newtongen
git pull --ff-only
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip check
CUDA_VISIBLE_DEVICES=3 python scripts/preflight.py --output runs/preflight.json
```

Stop at any installation error and retain its output. pip check validates declared package dependencies, not end-to-end runtime behavior.
No installation or GPU inference has been tested on the target server yet.
The rp/CommonSource setup and model asset paths are separate steps and may still fail preflight after package installation.
References: https://pytorch.org/get-started/previous-versions/ and https://docs.nvidia.com/deploy/cuda-compatibility/

## Video dependency compatibility

Diffusers 0.41.0 calls torch.accelerator, which is absent from PyTorch 2.5.1.
Keep the existing PyTorch baseline and install the revised requirements:
diffusers 0.32.2, transformers 4.49.0, accelerate 1.2.1, peft 0.14.0,
huggingface-hub 0.28.1, and tokenizers 0.21.0.

Tagged dependency declarations were checked for consistency. Diffusers v0.32.2 provides CogVideoXPipeline and its torch_utils.py does not call torch.accelerator.
These are proposed reproduction pins, not an author-published lockfile. Runtime imports and video generation still require validation.

Sources:
- https://github.com/huggingface/diffusers/blob/v0.32.2/setup.py
- https://github.com/huggingface/diffusers/blob/v0.32.2/src/diffusers/utils/torch_utils.py
- https://github.com/huggingface/transformers/blob/v4.49.0/setup.py
- https://github.com/huggingface/peft/blob/v0.14.0/setup.py

```bash
git pull --ff-only
python -m pip install -r requirements.txt
python -m pip check
HF_HUB_OFFLINE=1 python - <<'PY'
import torch
import diffusers
import transformers
import peft
import accelerate
from diffusers import (
    CogVideoXPipeline, AutoencoderKLCogVideoX,
    CogVideoXImageToVideoPipeline, CogVideoXTransformer3DModel,
)
from transformers import T5EncoderModel
print("torch:", torch.__version__)
print("diffusers:", diffusers.__version__)
print("transformers:", transformers.__version__)
print("peft:", peft.__version__)
print("accelerate:", accelerate.__version__)
print("Video pipeline imports: PASS")
PY
```
