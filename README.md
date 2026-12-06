# General Audio Restoration

Ultra-compact streaming models for audio enhancement: **Denoise + Dereverberation + Super-Resolution to 48 kHz** with low latency.

## Scope

- Speech first (RU/EN), music and other sounds later
- Degradations: noise, reverb, bandwidth limitation (BWE) and combinations
- Target: **48 kHz, mono**, streaming, low-latency inference

## Repository Structure

```text
.
├── configs/          # training, inference and corruption configs
├── docs/             # paper notes, datasets, related work
├── notebooks/        # exploration only, no prod code
├── src/
│   ├── data/         # datasets, noise/RIR loading, generate_degraded_audio()
│   ├── models/       # wrappers and new compact models
│   ├── training/     # train loops, losses
│   ├── evaluation/   # eval(): SI-SDR, STOI, PESQ, LSD, SI-Spec, SSIM, MOS
│   └── inference/    # streaming inference, export, benchmarks
├── scripts/          # CLI: generate_data.py, train.py, eval.py, benchmark.py
├── tests/            # tests for corruptions and metrics
├── demo/             # demo site with samples and RTF / RTFx measurements
├── data/             # local only, gitignored
└── checkpoints/      # local only, gitignored
