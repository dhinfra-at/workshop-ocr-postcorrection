# OCR Post-Correction with LLMs: Workshop Materials

Workshop held at **DHd2026** (Vienna, 23 February 2026).

**"Beyond the Cloud: Democratizing GPU Access for the Digital Humanities"**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18787025.svg)](https://doi.org/10.5281/zenodo.18787025)

## Overview

Three Jupyter notebooks that progressively tackle OCR post-correction of the Habsburg Schematismus. Participants explored the limits of prompting, the risks of fine-tuning on small data, and the benefits of synthetic data augmentation.

| Notebook | Task | Approach |
|----------|------|----------|
| `Task_1_Prompting.ipynb` | Prompt engineering | Write a system prompt to correct OCR errors; evaluate via CER |
| `Task_2_Baseline_LoRA.ipynb` | LoRA fine-tuning | Train a LoRA adapter on 150 verified noisy→clean pairs |
| `Task_3_Synthetic_Data.ipynb` | Data augmentation | Use a Teacher LLM to generate synthetic training data, then retrain |

Evaluation metric: **Character Error Rate (CER)** on a hidden test set.

## Data

- `train_data/train_dataset.json` (150 verified noisy-clean pairs)
- `test_data/test_dataset.json` (held-out test set used for leaderboard scoring)

The text contains systematic OCR degradations of historical symbols (e.g. `©` → `Ⓒ`, `«BC` → `⊕C`, `@` → `Ⓜ`) as well as standard character-level noise (garbled diacritics, digit confusion etc.).

## Infrastructure Setup

These notebooks were designed to run on the [DHInfra.at](https://dhinfra.at) GPU cluster. Reproducing the full workflow requires a comparable environment.

### Hardware

- NVIDIA H200 GPUs (one per team, shared node)
- Sufficient VRAM for 8B-parameter models in bfloat16 (or 70B in 4-bit quantization)

### Software Stack

| Component | Role |
|-----------|------|
| **[JupyterHub](https://jupyter.org/hub)** | Notebook environment, one session per participant team |
| **[SLURM](https://slurm.schedmd.com/)** | Batch scheduler managing GPU allocation in the background |
| **[llama-swap](https://github.com/mostlygeek/llama-swap)** | Model routing proxy — hot-swaps between student and teacher models on the same GPU |
| **[llama.cpp](https://github.com/ggerganov/llama.cpp)** / **[vLLM](https://github.com/vllm-project/vllm)** | Inference backends behind llama-swap |

### Teacher Model

Notebook 3 calls a shared **Teacher LLM** (120B parameter model, served via llama-swap) through an OpenAI-compatible API at `http://{NODE_IP}:8080/v1/chat/completions`. The teacher generates synthetic training data on demand. The model was automatically loaded/unloaded by llama-swap based on GPU memory pressure from concurrent student fine-tuning jobs.

### Model Paths

The notebooks reference models at `/mnt/nfs/models/` (NFS-mounted shared storage):

- `Llama-3.1-8B-Instruct` — recommended default
- `Qwen3-4B-Instruct-2507` — lighter alternative
- `gemma-3-270m-it` — minimal/fast
- `Llama-3.3-70B-Instruct` — best quality, 4-bit quantized

Adapt these paths to your own model locations.

### Utilities

- `utils/metrics.py` — CER computation
- `utils/llm.py` — Teacher LLM client, VRAM management, tokenizer terminator handling
- `utils/submit.py` — Leaderboard submission and experiment history tracking (infrastructure-specific; leaderboard application not public)

## Citation

If you use these materials, please cite:

> Atzenhofer-Baumgartner, F., Fleischhacker, D., & Resch, M. (2026). *Beyond the Cloud: Democratizing GPU Access for the Digital Humanities with DHInfra.at.* Workshop at DHd2026, Vienna. DOI: [10.5281/zenodo.18787025](https://doi.org/10.5281/zenodo.18787025)

## License

Apache 2.0 — see [LICENSE](LICENSE).
