# Tencent Hy3 295B-A21B (NVFP4) on 2× DGX Spark — vLLM: 23 tok/s graphs build + A4Q/MTP lane + 4-bit KV + 256K ctx

Serving recipe, the **MTP loader fix**, and measured benchmarks for
**[LibertAIDAI/Hy3-NVFP4](https://huggingface.co/LibertAIDAI/Hy3-NVFP4)** — a
weight-only NVFP4 quant of Tencent's Hy3 (295B MoE, 21B active, 192 routed experts) —
on a **2× NVIDIA DGX Spark (GB10, sm_121a)** cluster at tensor-parallel 2, with:

- **MTP speculative decoding k=2** — **blocked upstream by a loader bug, fixed here** → **+56% single-stream**
- **A4Q** — [Jetha Chan's](https://github.com/jethac/flashinfer) native NVFP4 QKᵀ MMA attention
- **NVFP4 (4-bit) KV cache** → full **256K context fits** at `--gpu-memory-utilization 0.85` (KV pool 347,888 tokens)
- Working **`hy_v3` tool + reasoning parsers** (patched for Tencent's `:opensource` token names)

Image: **`ghcr.io/drowzeys/vllm-024-puzzle-a4q:fi614`** (vLLM 0.24 aeon lineage +
jethac FlashInfer 0.6.13, CUDA 13, aarch64 — same image as the
[Puzzle-75B single-Spark build](https://github.com/drowzeys/vLLm-0.24-optimized-NVIDIA-Nemotron-Lab-Puzzle-75B-A9B-A4Q-MTP3-NVFP4-KV-2.7M-Pool-Single-DGX-Spark)).

## ⚡ UPDATE (2026-07-08): 23 tok/s build — CUDA graphs + TurboQuant on the nvcr image

The current standing config replaces the marlin/eager lane below with a
**graphs-enabled** stack and nearly doubles single-stream decode:

![Build evolution](charts/build-evolution.png)

![Concurrency scaling](charts/concurrency.png)

**Config** (`scripts/hy3-0xsero-serve.sh`): [0xSero/Hy3-299B-NVFP4](https://huggingface.co/0xSero/Hy3-299B-NVFP4)
(compressed-tensors `nvfp4-pack-quantized`, 158 GB) on public
**`nvcr.io/nvidia/vllm:26.06-py3`** — **CUDA graphs ON** (no `--enforce-eager`),
`--kv-cache-dtype turboquant_k8v4` (mainline sub-8-bit KV that actually runs on
sm_121), `--block-size 64`, 256K ctx, **GMU 0.85**, fp32 router-bias mod
([vllm#47777](https://github.com/vllm-project/vllm/issues/47777)) applied at launch.
Replicates [joeynyc/Hy3-295B-NVFP4-2x-DGX-Spark](https://github.com/joeynyc/Hy3-295B-NVFP4-2x-DGX-Spark)
(his ~26 tok/s runs GMU 0.88 on a self-built playbook image).

**Measured (2× GB10, TP=2, temp 0, warm engine, 256-tok completions):**

| Metric | Value |
|---|---|
| C1 decode (3 runs) | **22.2 / 22.3 / 22.4 tok/s** (peak probe 23.0) |
| C2 / C4 aggregate | 32.3 (16.1/req) / **45.7 (11.4/req)** |
| KV pool | 300,544 tokens @ 256K max ctx, GMU 0.85 |
| TTFT | 5.6 s @ 6K tok · 15.7 s @ 18K tok prefill |
| Prefix cache | **52% TTFT cut** on a repeated system prompt |
| Coherence / tools | 847×293 = 248,171 ✓ · structured `tool_calls` ✓ |

**The two fixes that made it load** (it hard-crashed twice without them):

1. **The layering trick** (`overlays-nvcr/compressed_tensors_moe_w4a4_nvfp4.py`,
   bind-mounted): `gc.collect()` + `torch.cuda.empty_cache()` appended to
   `process_weights_after_loading` — releases each MoE layer's marlin-repack
   scratch immediately so the caching allocator never balloons the 121 GB unified
   pool across 80+ layers. Without it, the worker rank died (exit 255) ~2 min
   into repack, twice. With it: clean load. No reboots, no GMU raise.
2. **Page-cache drop pre-launch** (in the launcher): `sync; echo 3 > /proc/sys/vm/drop_caches`
   after the 158 GB weight read.

**Tokenizer gotcha:** 0xSero's tokenizer uses the *old* hy_v3 token names
(`<think>`), so the image's stock parsers just work; the LibertAI checkpoint
(below) uses Tencent's `:opensource` names and needs the `overlays/` parsers.
The launcher switches automatically via `MODEL=0xsero|libertai`.

### MTP on this lane — root cause isolated, final status (campaign closed 2026-07-08)

The corruption is **not** the image or the eh_proj fix — it is a
**`turboquant_k8v4` KV × MTP draft-layer interaction**. Discriminating A/Bs
(eugr/spark-vllm nightly, identical config except the KV dtype):

| Config | C1 tok/s | Output |
|---|---:|---|
| turboquant, no MTP (**standing**) | **22–23** | ✅ coherent |
| fp8 KV + MTP k=2 (160K max) | 13–15 | ✅ coherent |
| turboquant + MTP k=2 | **30.4–33.6** | ❌ repetition garbage |
| turboquant + MTP, **v0.25 nightly + `VLLM_USE_V2_MODEL_RUNNER=1`** | 30+ burst | ⚰️ engine dies at first decodes |

The Model-Runner-V2 run is the tantalizing one: upstream
[#47609](https://github.com/vllm-project/vllm/pull/47609) (a TQ cache-shape fix
for mixed layouts) appears to fix the corruption itself — acceptance jumped to
**mean length 2.25, 62.5% draft acceptance** (the best measured on this model) with
no repetition in the accepted stream — but MRV2's GB10 execution path then kills
the engine within the first requests (`RPC call to sample_tokens timed out` +
CUDA errors, reproduced twice). **Re-test at v0.25 stable**; if MRV2 stabilizes
on GB10, turboquant + MTP ≈ 30 tok/s coherent is the projected result.

Also tested: draft-free `ngram` speculation on turboquant (would dodge the bug
entirely) — the eugr V1 runner 500s on ngram requests for this model; not pursued.

---

## Results

![MTP k=2 single-stream speedup](charts/mtp-speedup.png)

![MTP acceptance by position](charts/mtp-acceptance.png)

| Metric | Value |
|---|---|
| C1 decode, no spec | 11.35 tok/s |
| **C1 decode, MTP k=2** | **17.2 – 18.4 tok/s (+52–62%)** |
| MTP acceptance | mean length 1.93–2.24, per-position 0.59–0.77 / 0.29–0.47, draft 47–62% |
| KV pool | 347,888 tokens (nvfp4 KV; the MTP draft layer costs ~37K vs no-MTP's 385K) |
| Max context | **262,144** at GMU 0.85 (fp8 KV caps at ~160K on the same budget) |
| Tool calls | `hy_v3` parser returns clean structured `tool_calls` |
| A4Q | engaged (log marker `A4Q: nvf4 block-scaled QK MMA enabled for FA2 NVFP4 prefill.`) |

The vLLM recipe ([recipes.vllm.ai/tencent/Hy3](https://recipes.vllm.ai/tencent/Hy3))
recommends exactly MTP k=2 + the hy_v3 parsers — this repo is that recipe made to
actually run on GB10, MTP included.

## The MTP loader bug & fix (`overlays/hy_v3_mtp.py`)

Enabling `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'` crashes
vLLM 0.24 at load:

```
RuntimeError: The size of tensor a (2048) must match the size of tensor b (4096)
              at non-singleton dimension 1   (vocab_parallel_embedding.weight_loader)
```

**Root cause:** the checkpoint keeps `lm_head` in BF16 — modelopt's ignore list
contains the bare name `"lm_head"`. But the MTP draft's output head is instantiated
at prefix `model.layers.80.shared_head.head`, and vLLM's `HYV3SharedHead` passes the
model-wide `quant_config` with no prefix. The ignore pattern never matches, so the
draft head is built as a **packed-FP4 param `[vocab_shard, hidden/2] = [60416, 2048]`**;
loading the BF16 `lm_head.weight` `[120832, 4096]` into it explodes on dim 1. (It is
*not* a TP-sharding bug — vocab shards on dim 0; the dim-1 mismatch is FP4 packing.)

**Fix — one line** in `HYV3SharedHead.__init__`:

```diff
-        self.head = ParallelLMHead(
-            config.vocab_size, config.hidden_size, quant_config=quant_config
-        )
+        self.head = ParallelLMHead(
+            config.vocab_size, config.hidden_size, quant_config=None
+        )
```

The draft head then builds BF16, and vLLM's proposer shares the target model's
embedding + lm_head weights with the draft (`llm_base_proposer` logs both). The full
patched file is bind-mounted by the launcher — no image rebuild needed.

## Usage

```bash
docker pull ghcr.io/drowzeys/vllm-024-puzzle-a4q:fi614
hf download LibertAIDAI/Hy3-NVFP4          # 169 GB — stage on BOTH nodes
# put overlays/ at ~/hy3-overlays on both nodes (launcher bind-mounts them)
./scripts/hy3-a4q-serve.sh 1               # worker node first (rank 1, --headless)
./scripts/hy3-a4q-serve.sh 0               # head node (owns :8000)
# knobs: SPEC=mtp|none SPEC_TOKENS=2 A4Q=1 KVD=nvfp4 MAXLEN=262144 UTIL=0.85 MAXSEQ=16 BTOK=2048
```

Edit `MASTER` / `IF` / `HCA` for your fabric. Loads take ~10–12 min (marlin repack).

### Load-bearing settings

- **`--moe-backend marlin` + `--enforce-eager`** — the only working NVFP4-MoE path on
  sm_121a for this weight-only checkpoint; CUDA graphs livelock with marlin on GB10.
- **`--kv-cache-dtype nvfp4` requires the jethac/aeon image** — on stock vLLM
  (incl. the 2026-07 nightly) every GQA attention backend rejects `nvfp4` KV, and
  `VLLM_NVFP4_A4Q` is silently ignored (the kernels are in the FA2 `.so`, the Python
  wiring isn't). A4Q also *requires* nvfp4 KV — `A4Q=1` with fp8 KV crashes engine init.
- **GMU 0.85 + docker `--memory 112g --memory-swap 112g`** — GB10 unified-memory
  discipline; overshoot swap-wedges the whole box.
- **`overlays/hy_v3_reasoning_parser.py` / `hy_v3_tool_parser.py`** — upstream's
  parsers predate Tencent's token renaming (`<think>` → `<think:opensource>`,
  `<tool_calls:opensource>`, …); without these every parsed request is wrong or 500s.
- `BTOK=2048` — larger `--max-num-batched-tokens` spikes the profiling pass on
  unified memory (an 8192 profile pass has OOM-thrashed a node to watchdog reboot).

### Known quirk

Hy3 never emits visible reasoning traces on this checkpoint (`reasoning_content`
stays empty even with `chat_template_kwargs: {"reasoning_effort": "high"}`; the
template defaults to `no_think` and ignores effort when tools are present). Content
is clean and correct — nothing leaks — but visible thinking traces need
template/generation-config investigation.

`bench/hy3-bench.py` is the harness behind the numbers (coherence, tool-call,
C1, concurrency sweep).

## Credits

- **Model:** Tencent (Hy3) · **NVFP4 quant:** [LibertAI](https://libertai.io) (LibertAIDAI/Hy3-NVFP4)
- **A4Q kernel & FlashInfer fork:** [Jetha Chan (@jetha)](https://github.com/jethac) — MIT
- **vLLM** + the **aeon-vllm-ultimate** 0.24 GB10 lineage
- MTP root-cause + fix, launchers, measurements, docs: MIT (see [LICENSE](LICENSE)) —
  subject to the [Tencent Hy Community License](https://huggingface.co/LibertAIDAI/Hy3-NVFP4/blob/main/LICENSE) for model use.
