# DQ9: Frozen DeepSeek 1214 vision through block 15, Python / TensorRT for RTX

This is a build and replay probe, not a production or networking implementation.
It uses [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
revision `1589ebaad349c28fa53ee02584ff0b48c1728522`. Official BF16 vision input and
blocks 1–15 only. No text prompts, training, model edits, language backbone, aligner
or final norm. Native 45×34 patches; results are mapped back to the original 256×192
screen. The official model and the engine containing its weights stay private.

## Prepare in a venv

Use a fresh venv, never a global install. Review [NVIDIA's current installation
requirements](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/installing-tensorrt-rtx/installing.html)
and the [supported GPUs](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/getting-started/support-matrix.html).
For GPU replay, install a CUDA-enabled PyTorch wheel in that venv from
[PyTorch's official selector](https://pytorch.org/get-started/locally/), then the
Python dependencies and NVIDIA TensorRT **for RTX** (not standard TensorRT):

```sh
python -m venv .venv
# Linux: use .venv/bin/python for every subsequent invocation;
# Windows: use .venv\\Scripts\\python.exe.
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python -m pip install --only-binary=:all: tensorrt-rtx-cu13-bindings==1.7.1.116 tensorrt-rtx-cu13-libs==1.7.1.116
.venv/bin/python rtx_1214.py probe
```

Only the platform-matching vendor runtime and bindings are needed.
No SDK CLI, PyCUDA, ONNX Runtime, training stack or container daemon is used.
The checked runtime and bindings are NVIDIA TensorRT for RTX 1.7.1.116 / CUDA 13; check the driver. The official `tensorrt-rtx` convenience package is optional.
CUDA access from Python requires both an appropriate PyTorch build and a device.
CPU-only AOT is not GPU inference.

## Generate and replay locally

Activate the venv in this shell (Linux: `source .venv/bin/activate`; Windows PowerShell: `.venv\Scripts\Activate.ps1`),
or invoke its Python explicitly for each command.

```sh
python fetch_official_runtime.py --out official
python fetch_1214_vision.py --layers 15 --out .private/weights
# Use the existing local ROM reference root, not the evaluated video frames.
python rtx_1214.py export --weights .private/weights --onnx .private/frozen15.onnx
python rtx_1214.py build --onnx .private/frozen15.onnx --engine .private/frozen15.rtxplan
python rtx_1214.py infer --engine .private/frozen15.rtxplan --refs "$PRIVATE_REFERENCE_ROOT" \
  --mkv "$PRIVATE_DQ9_MKV" --ticks 60 68 75 82 90 --cache .private/rtx-atlas \
  --out .private/replay.json
```

Set `ROM` to your legally held JPN ROM locally; it supplies the two alert sprites.
The reference root contains the established `ref.json` + `refs/*.png` image gallery.
The video adapter only accepts the known 1920×1080 recording convention, uses the
same screen/crop and 15 Hz tick coordinates, and checks the source video timestamp.
Keep these mounted inputs, outputs, geometry review, and all engine files private.
`--verify-frame private.png` on export verifies the patch sequence and the frozen
prefix forward output (same operators) against original PyTorch on your sample.
Export defaults to FP32; `--precision fp16` is a separate reduced-precision
deployment configuration, not a training/weight patch. Do not compare accuracy until
the gallery and queries use the same precision/engine and detections are rescored.

The RTX engine runs the visual prefix; gallery decoding still uses the Python
CPU matcher. Device CUDA-event time, preprocess/transfer/inference, CPU matching,
video decode and elapsed time are separately recorded. The old CPU atlas is not
reused under RTX. Recreate it on RTX; cache identity includes the engine SHA.
If CUDA is unavailable, replay stops: it does not silently produce CPU predictions.
Work with a private copy of any engine/cache. No WebSocket or v7 change in this probe.

## Verification status

ONNX export and checker completed on a CPU cloud host for the official 15-layer
FP32 static prefix. The export wrapper and original model gave exact equal
PyTorch outputs on the private verification frame. The graph also built successfully as an RTX engine via NVIDIA's CPU-only AOT (779,294,284 bytes), independently of GPU replay. This is not proof of equal TensorRT device output. The cloud had no NVIDIA device nodes, no CUDA-visible device, and
a CPU-only PyTorch build: no RTX frame inference or speed is reported here.
Outdoor numbers in the separate aggregate are from previously saved CPU outputs,
not from TensorRT for RTX. Wollo field species are from the
[user-specified encounter table](https://github.com/DaisukeDaisukeForks/dq9-AT-V3/blob/main/enc.json);
the old gallery did not have its six normal-field species.

