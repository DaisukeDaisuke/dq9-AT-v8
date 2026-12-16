# Frozen Qwen3.5-0.8B inference diagnostics

Start from the [official checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B), not the Unsloth Q4 conversion. The public weights stay in a private local directory. The Q4 comparison uses the existing separate GGUF scripts above this directory. There is no extra training, LoRA, or checkpoint modification. The independent vision path runs mathematical operations directly from the official vision tensors with FP32 accumulation. The native language path uses the local official BF16 checkpoint through Transformers.

Use Python 3.12, Bash, and the numerical dependencies set up by **../restore.sh**. Get the model or verify already-retained public files:

~~~sh
python fetch_official.py /path/to/local/official-qwen
python fetch_official.py /path/to/local/official-qwen --verify-only
~~~

For **official_direct.py**, **trace_language.py**, or **intervene_mlp.py**, also install **requirements-native.txt** from PyPI into the environment. Set **HF_HUB_OFFLINE=1**, **TRANSFORMERS_OFFLINE=1**, and, for temporary runtime files, set **TMPDIR** to a private working directory rather than a system temp directory. No network is needed to run inference. For CPU tests set **VTHREADS** and **OPENBLAS_NUM_THREADS** explicitly if needed.

## Local inputs

Supply a private cache containing **dev**, **real**, **events** and **fresh** subsets (**../repro/prepare.py** or the equivalent Max video adapter). The cache contains **metadata.json** and **stacked.npy**; split metadata and type labels are for scoring only, not forwarded to the detector. For sprite retrieval supply an existing game-render reference NPZ containing **views**, **bgra**, and **root**, exported on a separate render rather than from test footage. For a paired trace supply a locally recreated synchronous **footage.avi** and **hidden.avi** in each scene directory; the latter contains the same rendering with enemy drawing suppressed. A native direct request accepts the entire field screen, not a truth-position crop.

## Compare

**SHARD** is the official **model.safetensors-00001-of-00001.safetensors** file under the directory **MODEL**. Replace the paths below to refer to your own privately held inputs and output area.

~~~sh
python frozen_retrieve.py "$SHARD" "$SPRITES" "$CACHE" "$OUT/retrieved" --views 10
python score_retrieval.py "$CACHE" "$OUT/retrieved" "$OUT/scored.json" --baseline "$MAX_FINAL"
python frozen_retrieve.py "$SHARD" "$SPRITES" "$CACHE" "$OUT/last-ablation" --views 10 --ablate-last --splits dev real events
python score_retrieval.py "$CACHE" "$OUT/last-ablation" "$OUT/ablation-scored.json" --baseline "$MAX_FINAL"
python official_direct.py "$MODEL" "$CACHE" "$OUT/native.jsonl" dev:0:1:0 dev:0:5:0
python trace_pairs.py "$SHARD" "$OUT/trace.json" "$TWIN_A" "$TWIN_B" --per-scene 5 --scales 1 2 5
python audit_pairs.py "$OUT/trace.json" /path/to/pair-parent "$OUT/trace-audited.json"
python trace_channels.py "$SHARD" "$CACHE" "$OUT/channels.json"
python trace_language.py "$MODEL" "$SHARD" "$TWIN_A" "$OUT/language-trace.json"
python intervene_mlp.py "$MODEL" "$CACHE" "$OUT/ablation-language.jsonl" dev:0
~~~

The native query notation is **split:index:enlargement:typed (0 or 1)**. The raw retrieval compares frozen visual descriptors to a reference-only foreground-versus-background change. It does not train Qwen. The ablation switches add optional diagnostic readouts that remove or cap large final-layer activations; the underlying checkpoint is unchanged. **intervene_mlp.py** temporarily scales the implicated channels in memory, runs equivalent inputs, and removes the hook. **trace_language.py** checks whether swapping visual tokens affects a restricted two-choice output; this is not full detection accuracy.

Optional **collect_max_raw.py** needs the previous comparison's source modules on **PYTHONPATH** and its local ROM/bank/models/rule; it exports existing, pre-admission evidence without training. **rescue.py** pairs that typed evidence with Qwen's positions without using the truth. **corroborate.py** instead checks frozen Qwen retrieval and weaker outputs against the previous primary evaluation; it chooses its rule on development data only. **bbox_refine.py** is an independent attempted color/shape identification within Qwen's proposed boxes. See the respective **--help** outputs. Neither existing comparison weights nor these outputs belong in Git.

Evaluate one-to-one on visually labelled position (not world state or occupied node). The scoring reports 18px (compatibility with the previous benchmark) and an additional 26px coarse-radius comparison, not a fixed 10px pass/fail. No runtime result is portable from a cloud CPU to a specific desktop CPU.


For a faster fixed-set rerun after selecting a development-only rule, keep the development JSONL and use **--methods** with the selected layer/mode names for the fixed subsets. There is no need to evaluate unselected branches on the held-out samples. The optional **audit_pairs.py** uses the private ROM replay oracle to exclude restoration warmup and synchronisation mismatches; it is not part of the detector.

The optional atlas probe takes already-produced native JSONL boxes: **python classify_atlas.py "$MODEL" "$CACHE" "$SPRITES" "$OUT/native.jsonl" "$OUT/atlas.jsonl"**. It requests a 5× native box beforehand, compares two fixed reference orders, and confines any crop to model-proposed boxes. It does not read truth boxes. The private reproduction archive can be re-scored with **python result_summary.py /path/to/evidence**.

On the fixed split the optional atlas supplement uses prior unadmitted candidates as crops, not independent proposals. Run **python atlas_max_check.py "$MODEL" "$CACHE" "$SPRITES" "$MAX_RAW" "$MAX_FINAL" "$OUT/atlas-max-fixed.json"** with the existing private comparison traces. Report this as a hybrid and keep candidate selection distinct from the benchmark labels.

The atlas blank control keeps the same labeled reference panel and replaces the candidate region with a neutral field. Run **python blank_atlas_control.py "$MODEL" "$SPRITES" "$OUT/atlas-blank-control.json"**. To test post-hoc neutral-baseline subtraction on existing raw-max crops, run **python calibrate_atlas_null.py "$CACHE" "$MAX_FINAL" "$OUT/atlas-max-fixed.json" "$OUT/atlas-blank-control.json" "$OUT/atlas-null-calibrated.json"**. Report this separately from prospectively selected rules.
