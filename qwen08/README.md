# DQ9 Qwen3.5-0.8B vision experiment

This directory is a **source-only backup** of an experimental DQ9 field-screen detector. It is not the AT engine and is not a production detector. No game assets, images, recordings, ROMs, save states, weights (including fitted coefficients), annotations or result logs are included. Keep these inputs and generated files local.

There are two independent paths:

- `repro/chat.py` sends an entire normalized field screen to a locally running llama.cpp server and parses points or boxes. `start.sh` starts the server offline on 127.0.0.1. `compact.sh` is a constrained-output comparison.
- `repro/vit.py` reads the image tensors from `mmproj-F16.gguf`. It exposes spatial features before the merger. The historical spatial-head experiment in `head.py` fits a small detector on separate development annotations; `detect.py` can also run that detector on a single 256×192 BGR image without a map, species, or position hint. The head experiment is not fine-tuning Qwen.

## Running the existing comparisons locally

Work from this directory. Use Python 3.12, NumPy, SciPy, opencv-python-headless, and PyTorch CPU for the feature path. The tested direct path uses [llama.cpp b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368), with the executable and its libraries under `llama/`, and the [Unsloth comparison weights](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/tree/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0) in the working directory: `Qwen3.5-0.8B-Q4_K_M.gguf` and `mmproj-F16.gguf` (the latter alone suffices for the feature path). No public inference API is used.

Point `DQRECIPE` to the separately held recipe directory and `DQDATA` to your private frame cache. `prepare.py` can build the cache from local MKVs plus those recipes. The input schema is one JSON per split, with an ordered `windows` list of records `index, clip, tick, source_pts, targets, sha256`. The diagnostic also uses `evt-names.json` and the previous-detector comparison uses `prior_*.json`, both optional unless running those specific comparisons. Do not add your recipes to Git.

```sh
export DQRECIPE=/path/to/private-recipes DQDATA=/path/to/private-cache
python3 repro/prepare.py /path/to/local-mkvs
bash repro/start.sh box:1:dev:10 box:5:dev:10
python3 repro/vit.py 1 4,8,12 dev real events fresh
python3 repro/head.py 1 0,4,8,12 11 real events fresh
python3 repro/detect.py --head local-head.npz --fit out/head_1_11.json --image /path/to/local-field.png
```

## Scope of future debugging

The source of truth for directly tracing inference through model tensors is the [official Qwen/Qwen3.5-0.8B checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B); keep the existing Unsloth Q4 GGUF as a comparison. Diagnose where a missed enemy loses its signal along the inference path and fix the cause. This is not a request for additional training, including LoRA or QLoRA. There is no such debug run in this initial backup. Ternary quantization has not been tested in this snapshot. The intended output is usable enemy location and species; the spatial head in this snapshot outputs location candidates only.
