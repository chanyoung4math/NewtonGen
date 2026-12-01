# Evaluation review (stage A)

Source: [NewtonGen v2, Section 5 and Appendix D](https://arxiv.org/html/2509.21309v2).
Status: initial review; metrics have not been executed.

| Metric | Definition / input | Limitation |
|---|---|---|
| PIS | (1 + std(C)/(abs(mean(C)) + epsilon))^-1; SAM2-derived motion quantities. Parabolic motion uses horizontal velocity and vertical acceleration | Invariance does not imply the correct target value or trajectory |
| BC | VBench background consistency from video | Does not measure physical correctness |
| MS | VBench motion smoothness from video | Smooth motion can violate physics |
| Normalized absolute error | Predicted versus reference physical states over test times (Table 2) | Measures dynamics prediction, not generated video fidelity; exact normalization needs confirmation |

| Experiment | Comparison |
|---|---|
| General generation | 12 motion categories, 24 prompts each; NewtonGen versus Sora, Veo3, CogVideoX-5B, Wan2.2, PhyT2V |
| Parameter control | Changes in initial position, velocity, angle and geometry |
| Dynamics ablation | MLP removal and training sets of 10/100/500 examples |
| Real-video training | Falling dynamics learned from real videos |

Reference simulation scores are not an oracle-conditioned video baseline.

## Repository implementation notes

PIS: evaluation_PIS/sam2_pipeline.py followed by masked_physical_features_pis.py.
Parabolic motion is motion_type=4. The code smooths features, trims three frames at either end, and samples six frames. Missing contours insert zeros.
The actual calculation uses abs(mean); the introductory code comment omits the absolute value.
Tracking errors and finite differences can dominate the score.
SAM2 assets and VBench BC/MS implementation details remain to be prepared before numerical evaluation.

## Project interpretation

Stage B only checks whether the original generation path executes and records resource usage.
A successful MP4 is not evidence of accurate physics.
After B, compare reference, NND, and tracked video trajectories in aligned coordinates and physical time; measure tracker error on synthetic reference videos first.
Do not equate the physical timestep with MP4 playback FPS.
