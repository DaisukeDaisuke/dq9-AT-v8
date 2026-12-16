# DQ9 Qwen3.5-0.8B vision experiment

This directory is a **source-only backup** of an experimental DQ9 field-screen detector. It is not the AT engine and is not a production detector. No game assets, images, recordings, ROMs, save states, weights (including fitted coefficients), annotations or result logs are included. Keep these inputs and generated files local.

There are two independent paths:

- `repro/chat.py` sends an entire normalized field screen to a locally running llama.cpp server and parses points or boxes. `start.sh` starts the server offline on 127.0.0.1. `compact.sh` is a constrained-output comparison.
- `repro/vit.py` reads the image tensors from `mmproj-F16.gguf`. It exposes spatial features before the merger. The historical spatial-head experiment in `head.py` fits a small detector on separate development annotations; `detect.py` can also run that detector on a single 256×192 BGR image without a map, species, or position hint. The head experiment is not fine-tuning Qwen.

## Restore to a clean directory

Start from this branch in a separate ordinary work directory. Use Linux x86_64 with Python 3.12 (including venv), Bash and curl:

~~~sh
git clone --branch backup/qwen08-vision --single-branch https://github.com/DaisukeDaisuke/dq9-AT-v8.git dq9-qwen-restore
cd dq9-qwen-restore/qwen08
bash restore.sh --assets all
source .venv/bin/activate
~~~

The script creates an isolated environment. Choose **--assets vision** for the image encoder only (~205 MB of model weights); choose **--assets none** (the default) for dependencies and a source smoke test with no models. The **all** profile adds the Q4 model and exact llama.cpp build, ~762 MB of public assets in total. Allow a few GB of free disk space for those assets and dependencies together. All three artifacts are version-pinned with SHA-256 values in the checked-in asset manifest. Do not copy weights into the Git history.

To reuse files without downloading them again, pass **--asset-cache /path/to/local-cache** with the corresponding filenames from the manifest. **--skip-venv** uses previously installed dependencies through **PYTHON** (or **python3**) without installing packages. To recheck the installed public asset digests and runtime version without writing or downloading, run **python3 repro/restore_assets.py all --verify-only**. After installation, **python3 repro/restore_smoke.py --assets all** tests a synthetic frame through both paths. Smoke tests do not score accuracy, require a ROM/MKV or use private labels. Temporary installation state stays in **.restore-tmp/** inside this directory; nothing needed for recovery should live in a system temporary directory.

The experimental source and public dependencies are sufficient to restore the software, not the original benchmark's private inputs. Supply those separately via **DQRECIPE**, **DQDATA** and the MKV directory. The historical spatial-head coefficients are generated locally from the development inputs; nothing in restore starts recognition experiments, generates weights, or trains Qwen.

## Running the existing comparisons locally

Work from this directory. Use Python 3.12, NumPy, SciPy, opencv-python-headless, and PyTorch CPU for the feature path. The tested direct path uses [llama.cpp b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368), with the executable and its libraries under `llama/`, and the [Unsloth comparison weights](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/tree/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0) in the working directory: `Qwen3.5-0.8B-Q4_K_M.gguf` and `mmproj-F16.gguf` (the latter alone suffices for the feature path). No public inference API is used.

Point `DQRECIPE` to the separately held recipe directory and `DQDATA` to your private frame cache. `prepare.py` can build the cache from local MKVs plus those recipes. The input schema is one JSON per split, with an ordered `windows` list of records `index, clip, tick, source_pts, targets, sha256`. The diagnostic also uses `evt-names.json` and the previous-detector comparison uses `prior_*.json`, both used only by the corresponding benchmark routines; keep them alongside the private recipes when restoring the original benchmark. Do not add your recipes to Git.

If you retained the previous **labelled frame cache** but lost the recipes, rebuild them locally with **python3 repro/export_recipe.py /path/to/labelled-cache /path/to/new-private-recipes**. It hashes the cached field pixels and preserves the existing hand labels. Optionally supply the separately retained comparison results with **--prior-results /path/to/private-results.json** to regenerate **prior_real.json** and **prior_fresh.json**. Missing hand labels cannot be recovered from a bare MKV by these scripts.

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

For the later official-checkpoint comparison and inference interventions, start with [inference_debug/README.md](inference_debug/README.md). The directory is also source only.
