# spark-ds41-1214

### Run **DeepSeek-V4.1-Flash-1214** at full native precision on 4× NVIDIA DGX Sparks — with **0.14–0.38 s TTFT at 120K+ context**, **100+ tok/s decode**, **no 200G switch required**, and the prefix-cache & tool-calling fixes that make real agent loops fly.

> **TL;DR:** Most local serving recipes optimize for Turn 1 of a 500-token benchmark. Real coding agents (`Claude Code`, `Codex`, `pi`, `Cline`) live at **80K–126K context** across 40+ turns — where a single prefix-cache miss or dropped `</think>` token turns a 100 tok/s cluster into a 12-second stall.
>
> **`spark-ds41-1214`** runs **DeepSeek-V4.1-Flash-1214** at **100% native precision** (FP8 attention/dense + MXFP4 MoE + external FP8 Engram + BF16 vision/MTP, up to **1M context**) on **4× DGX Spark / ASUS Ascent GX10** (`512 GB` unified memory) over **4 passive 200G DAC cables (switchless ring)** — or a **200G RoCE switch** — with production-hardened KV caching, multimodal vision, OpenAI + Anthropic APIs, and an optional zero-retention `--secure` port.

---

## Headline Numbers (4× DGX Spark, Switchless 200G RoCE Ring, Live Traffic)

| Metric | Measured on Live 4× DGX Spark Cluster |
|---|---|
| **Single-stream decode (`C1`, `effort=max`, non-greedy, `CERT=2` + coupled/copy)** | **101.5 tok/s median / 131.1 tok/s p90** across 2,000+ live requests (up to **`447.8 tok/s`** on exact-solo copy-draft file rewrites) |
| **Idle 4-Spark CPU (`DSGB10_HOST_WFE=7`, GB10 `WFET`)** | **1.0 – 1.5% CPU / Spark** (down from `120%` busy-spin, with `0.4 s` peer-death detection active) |
| **Cached multi-turn TTFT (`85K–126K` context)** | **0.14 – 0.38 s** (`96 – 100%` prefix KV cache hit across 31 consecutive agent turns) |
| **Two concurrent 105K–126K agent sessions (`C2`)** | **~120 – 130 tok/s** combined (`60–65 tok/s` each, `99.5–100%` cache hit) |
| **Four concurrent tool-calling & search sessions (`C4`)** | **~210 – 225 tok/s** aggregate |
| **Effort switch mid-chat (`max` → `high`)** | **98.4% KV cache preserved** (`2,380 / 2,418` tokens reused, `0.44 s` TTFT) |
| **Cold prefill (`52K–120K` context, switchless ring)** | **~9,200 – 9,640 tok/s** with `DSGB10_INDEX_CERT_PRUNE=1` + `PF_TUNE` + `AR_BULK_OPT` *(Higham-certified prefill indexer prunes `93–99%` of pages at `32K–256K`, `1.22×–5.94×` faster indexer with `0` diffs; switch mode adds ~10.5–11.6K tok/s)* |
| **Real-world 122-photo Vision OCR (`C2`, strict JSON)** | **>2.2× faster** (`p50 4.3 s / p95 7.0 s` vs `9.6 s / 16.1 s` on `1017`) **& higher accuracy** |
| **Headroom per Spark (all 4 ranks + vision resident)** | **19 – 21 GiB `MemAvailable` / Spark** (`0.95 GiB` VRAM for vision encoder) |

Full methodology and anonymized `1017` vs `1214` multimodal/structured-output evaluation tables: [`docs/benchmarks.md`](docs/benchmarks.md).

---

## Why This Recipe Exists (What You Actually Feel in Daily Use)

Every fix below came from running real 100K+ context multi-agent workflows and multimodal batch jobs round-the-clock on 4× DGX Sparks:

| Real-World Pain Point | Vanilla / Stock Serving | **`spark-ds41-1214`** |
|---|---|---|
| **Changing `reasoning_effort` (`max`↔`high`↔`low`) mid-chat** | Re-renders `Reasoning Effort:` at token 0 → **0% cache hit**, full 10s cold re-prefill | **`CacheRender::Tail`** keeps the static prefix bit-identical → **98.4% cache hit (`0.44 s` TTFT)** |
| **Dropping a screenshot into a 100K text chat (or continuing text after images)** | Text↔image transitions invalidate KV history → cold re-prefill | **`ImageTailTable` + durable ordinary image checkpoints** preserve text↔image prefix reuse across turns & restarts |
| **Burst of background classifier / subagent calls while coding** | Flood of short requests evicts your live 120K chat from KV RAM | **Bounded one-shot sibling caps + tiered overflow** protect active long chats while still caching batch calls |
| **8K–96K system prompts & multi-turn forks** | Coarse snapshots force 4K–32K redundant prefill on forks | **8-point early snapshot ladder (`2K..96K`)** + zero-overlap unspill skipping (**`95.04%`** global hit rate across 316M live tokens over 24h) |
| **100K+ concurrent prefills & cached-image chats freezing active turns** | Long prefills and any chat containing an earlier image run whole, stalling concurrent turns | **Model-checked prefill interleave (`--weave-ms 250`, oldest-first chunking, 285,744 states + 21/21 mutants verified)** yields 250 ms decode slices and interleaves cached-image continuations (`owns_images`), keeping `--secure` strictly atomic |
| **O(N²) prefill indexer slowdown at 64K–256K+ context & silent cross-rank env drift** | Dense MXFP4 indexer scans every compressed key; a mismatched `DSGB10_*` knob across ranks hangs or diverges silently | **Higham-certified exact prefill indexer pruning (`DSGB10_INDEX_CERT_PRUNE=1`, credited to MIT `knapcio/ds41-fast`)** cuts indexer time **2.1×–5.9× at 64K–256K** with **0 diffs** + **cross-rank 64-bit FNV-1a policy-hash startup check** + **offline full-vocab KL-divergence verifier (`--kl-out` + `kld_compare.py`)** + **8 identical-output upstream Pico speed knobs (`WIDE_SH/AR`, `HEADG`, `GATE_SEP`, `DRAFT_MAX=7/DYN=5`, `PF_TUNE`, GB10 `L2PF`)** + opt-in `AR_BULK_OPT` & `L2_PERSIST` |
| **120% idle CPU burn & 120 s cluster hangs on rank failure** | Host wait loops spin 3 cores at 100% when idle; dead peers stall until watchdog | **ARMv9 `WFET` host waits (`DSGB10_HOST_WFE=7`, 1.0–1.5% idle CPU)** + **model-checked `0.4 s` peer-death detection** (`75,958` states + `22/22` mutants) + **`io_uring` `EAGAIN` SQE resubmit** |
| **Silent bit-exactness drift & crash edges under 24/7 load** | Forking a live base overwrites `kEnd`; RDMA flag races; non-finite `T`/NaN logits crash or emit BOS | **Live-fork `kEnd` preservation**, **RDMA relay-flag check-word** (`flag_order_test` `9/9`, unchanged `Flag` ABI), **bit-exact `CERT=2` Gumbel-max head** (`cert_head` RMSNorm-aligned), **admission `1e-5` temperature floor + fail-closed `kError`**, MoE router NaN guard, and **FIFO cancel eviction** |
| **Multi-turn vision chats re-encoding identical images** | Re-encodes every image every turn (~1.7 s each) and crashes on truncated JPEGs | **SHA-256 CPU LRU vision cache (`--cache-mb 1024`)**, pre-listen warmup, CUDA activation cleanup, and isolated truncated-JPEG recovery subprocess |
| **Model skips `</think>`, quotes `</｜DSML｜ parameter>`, or mimics control tags** | Tool calls leak into reasoning/content or break mid-parameter | **Output token-ID provenance (`ControlMarker`)**, structural parameter-end lookahead, and missing-`</think>` auto-recovery on both OpenAI & Anthropic routes |
| **Agent writes repetitive HTML/JSON/CSV inside a tool call** | Repetition guard kills the stream mid-JSON (Issue `#35`) | **`LoopGuard` suppresses truncation inside structured DSML calls** while keeping runaway-loop protection in reasoning & prose |
| **User/tool output contains `<｜User｜>` or `</think>`** | Prompt injection corrupts turn boundaries | **`--encoding 1214` control-token span guard** (`10,314/10,314` byte-exact parity with DeepSeek's `1214` `tokenize_prompt`) |
| **Vision on `1214` (scattered `vision.blocks.*` across 34 shards)** | Manual shard wrangling or text-only serving | **`pack_vision.py`** automatically extracts & SHA-256-verifies all 266 tensors into one ~850 MB sidecar (`0.95 GiB` VRAM, `0.4 s` load) |
| **Strict structured outputs (`response_format`)** | Ignored or ad-hoc prompt hacks | **Native OpenAI `json_schema` & `json_object`** wired straight into DeepSeek's `## Response Format` schema block |
| **Hardware interconnect** | Switch-only *or* ring-only | **Both in one repo:** switchless 200G DAC ring (`./start-switchless.sh`) **and** 200G RoCE switch (`TOPOLOGY=switch`) |
| **Private / zero-retention chats on the same cluster** | Needs a separate cluster or leaks into KV/logs/spill | **Optional `--secure` port (`:8889`)** shares the exact same loaded weights with raw-TCP `401` before body read, zero logs, zero retention, zero NVMe spill writes, and `MemorySwapMax=0` |

Plus cherry-picked engine & frontend hardening from [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks):
- **Anthropic `/v1/messages` & `/v1/messages/count_tokens`** (use Claude Code & Anthropic SDKs directly alongside OpenAI `/v1/chat/completions`)
- **Prometheus `GET /metrics`** (live cache hit ratio, prompt/gen tokens, session counts, latency) & rich `/v1/models` metadata
- **RoCE v2 auto-GID matching (`#10`)**, **`DSGB10_NORM_EXACT` (`#19`)**, **`io-wq` CPU affinity (`#37`)**, opt-in **`--engram-prefault` (`#55`)**, fail-loud spill `fdatasync`, deterministic `SessionTable::evict()`, bind-before-load startup safety, **Engram 2-bit CLOCK prefill-pollution shield**, **3-tier RoCE deep-idle**, **early prefill disconnect cancellation + `SessionTable::unplan`**, slot-wait spin fix, and nested `WatchdogGuard`.

---

## 4-Step Quick Start

### Prerequisites
- **Hardware:** 4× NVIDIA DGX Spark or ASUS Ascent GX10 (`sm_121a` GB10, 128 GB unified memory each), linked with either:
  - **Switchless ring:** 4× 200GbE QSFP56 DAC/AOC cables (each box's `f0` → next box's `f1`, no switch!)
  - **Switched fabric:** 200GbE RoCEv2 switch (`TOPOLOGY=switch` enables `DSGB10_RING_DIRECT=2` + `DSGB10_RING_RSBAL=1`)
- **Disk:** ~300 GB free NVMe on rank 0 for raw download + ~75 GB per rank for converted `.dsw` & Engram shards + 16–20 GB spill headroom.
- **Software on rank 0:** Passwordless SSH (`BatchMode=yes`) to ranks 1–3, CUDA 13.0 (`nvcc`), CMake ≥ 3.28, `g++` (C++20), Rust/Cargo (1.85+), Python 3.10+, `rsync` (plus PyTorch + `safetensors` + `Pillow` or NGC PyTorch container for optional vision).

### 1. Configure your 4-Spark fleet

```bash
cp scripts/local.sh.example scripts/local.sh
cp ds41f-4xgx10-switchless/fleet/ring-4x.conf.example ds41f-4xgx10-switchless/fleet/ring-4x.local.conf
# Using a 200G RoCE switch? Copy switch-4x.conf.example -> switch-4x.local.conf and set TOPOLOGY=switch in scripts/local.sh
```

Set your hostnames, SSH targets, and RoCEv2 IPs in `ring-4x.local.conf` (check devices with `ibdev2netdev` and `show_gids`), then review `scripts/local.sh`.

**Pick your weights in `scripts/local.sh` (`MODEL_SOURCE`):**
- `MODEL_SOURCE=official` *(default)* — [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
- `MODEL_SOURCE=derisked` — [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) (`α = 4.0` pure DWM on `L14–L39`, zero SFT; vision/Engram/experts/MTP untouched)

### 2. Build engine, converters, and Rust frontend

```bash
./scripts/build.sh --test
```

### 3. Download, pack vision, convert, verify, and sync all 4 Sparks

```bash
./scripts/setup.sh
```

`setup.sh` automates the entire pipeline end-to-end: resumable Hugging Face download, `pack_vision.py`, `make_hashmap_stdlib.py`, GB10 page-cache eviction before each `dsw_convert` (preventing unified-memory CUDA OOM), CRC verification (`dsw_verify`), Engram packing + row-checking, `rsync` to ranks 1–3, SHA-256 verification on every box, and auto-generation of a `chmod 600` API key.

### 4. Start, check live cache hit rate, and serve

```bash
./start.sh              # launches ring or switch mode per scripts/local.sh
# or force switchless ring explicitly:
./start-switchless.sh

./status.sh             # /health, live cache hit %, active sessions, vision, 4-Spark MemAvailable
./stop.sh               # clean shutdown (persists kept KV sessions to disk)
```

---

## Use It with Any Client

**OpenAI SDK / `curl` (thinking + tool calling + `response_format`):**
```bash
API_KEY=$(cat ~/spark-ds41-data/api-key)
curl http://127.0.0.1:8888/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-v4.1-flash-1214",
    "messages": [{"role": "user", "content": "Explain RoCEv2 in two sentences."}],
    "reasoning_effort": "high"
  }'
```

**Anthropic SDK / Claude Code (`/v1/messages`):**
```bash
curl http://127.0.0.1:8888/v1/messages \
  -H "x-api-key: $API_KEY" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-v4.1-flash-1214",
    "max_tokens": 512,
    "messages": [{"role": "user", "content": "Hello from Anthropic SDK!"}]
  }'
```

**Watch live prefix-cache hit rate via Prometheus:**
```bash
curl -s http://127.0.0.1:8888/metrics | grep tensorfold:
```

---

## Documentation

- [`docs/benchmarks.md`](docs/benchmarks.md) — Verified 4× DGX Spark throughput, latency, memory headroom, and `1017` vs `1214` real-world eval deltas
- [`docs/secure-mode.md`](docs/secure-mode.md) — Isolated zero-retention `--secure` listener setup, hardening, and verification checklist
- [`ds41f-4xgx10-switchless/README.md`](ds41f-4xgx10-switchless/README.md) — Deep dive on GB10 `sm_121a` kernels, collectives, conversion, and ring design
- [`ds41f-4xgx10-switchless/docs/vision.md`](ds41f-4xgx10-switchless/docs/vision.md) — Vision and video-frame encoder protocol and limits
- [`CHANGES.md`](CHANGES.md) — Upstream engine changelog

---

## Upstream Attribution & License

Licensed under the **MIT License** ([`LICENSE`](LICENSE)). Third-party notices are preserved in [`NOTICE`](NOTICE).

`spark-ds41-1214` stands on the shoulders of:
- [**Picom-code/pico-dgx-ds4**](https://github.com/Picom-code/pico-dgx-ds4) (Patrick Moorhead, MIT) — v2 engine optimizations, DSpark speculation, copy drafts, and 4× GB10 serving stack.
- [**blaesus/dsgx10**](https://github.com/blaesus/dsgx10) (Andy Shu, MIT) — original `sm_121a` GB10 kernels, switchless RoCEv2 ring collectives, Rust `dsfront`, and DeepSeek-V4.1 encoding port.
- [**MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks**](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) (MIT) — cherry-picked RoCE v2 GID discovery, `io-wq` affinity, `DSGB10_NORM_EXACT`, spill `fdatasync`, Prometheus `/metrics`, Anthropic `/v1/messages`, session-table hardening, `0.4 s` peer-death detection (`#17`), oldest-first weaving (`#16`), and cached-image continuation weaving (`#21`).
- [**bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark**](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark) (MIT) — ARMv9 `WFET` host waits (`#13`, adapted with GB10 `CLREX` fix) and bit-exact `DSGB10_CERT=2` Gumbel-max head design.
- [**rbb-dev/deepseek-v4.1-flash-4x-dgx-spark**](https://github.com/rbb-dev/deepseek-v4.1-flash-4x-dgx-spark) / [**ajclark/pico-dgx-ds4**](https://github.com/ajclark/pico-dgx-ds4) / [**Rikka-Sei/pico-dgx-ds4**](https://github.com/Rikka-Sei/pico-dgx-ds4) (MIT) — `io_uring` `EAGAIN` SQE resubmission, `kEnd` fork bookmark preservation, RDMA relay-flag check-word, admission temperature floor & fail-closed OOB/NaN handling, `cert_head()` RMSNorm alignment, FIFO cancel eviction, and MoE router NaN guard.
- [**deepseek-ai/DeepSeek-V4.1-Flash-1214**](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (DeepSeek, MIT) — base model weights and reference chat encoding.
- [**Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8**](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) — optional zero-SFT DWM weight variant.
