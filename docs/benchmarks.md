# Benchmarks & Live Production Measurements

All measurements below were collected on **4× NVIDIA DGX Spark / ASUS Ascent GX10** (`sm_121a` GB10, 128 GB unified memory per node, 512 GB total) connected in a **switchless 200GbE QSFP56 RoCEv2 ring** (no switch), running **DeepSeek-V4.1-Flash-1214** at full native precision (FP8 attention/dense + MXFP4 MoE + external FP8 Engram + BF16 vision/MTP), `MAX_CTX=1048576`, DSpark speculative drafting (`--draft-head4 --draft-markov8`), and `cache-fix v4`.

> **Transparency note:** Live numbers below were measured directly on our 4-Spark switchless ring serving `Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8` (`α = 4.0` DWM, identical tensor layout and kernel performance to official `deepseek-ai/DeepSeek-V4.1-Flash-1214`). A formal synthetic `C1/C2/C4/C16` sweep across `4K–256K` on the switchless ring has not yet been published; switched 200G RoCE clusters (`TOPOLOGY=switch`, `DSGB10_RING_DIRECT=2`, `DSGB10_RING_RSBAL=1`) achieve higher cold prefill (~10.5–11.6K tok/s) by eliminating the two-hop opposite-rank relay.

## 1. Live Serving Throughput, Latency & Memory (Switchless 200G Ring)

| Workload | Context | Cache Hit | TTFT | Decode Throughput |
|---|---|---|---|---|
| Single-stream Rust codegen (`effort=max`, `T=1.0`, `top_p=1.0`) | Short | Cold | — | **89.1 tok/s** E2E (`90.3 tok/s` engine) |
| Live agentic turn (`effort=max`, cold 85K–120K prefill) | `85K–120K` | Cold | `9.2–13.0 s` (`~9,200 tok/s` prefill) | **106.1 – 121.6 tok/s** |
| Live agentic multi-turn follow-ups (`31` consecutive turns) | `85K–126K` | **95.8 – 100.0%** | **0.14 – 0.38 s** | **102.2 – 117.1 tok/s** (`C1`) |
| Two concurrent long-context agent sessions (`C2`) | `105K` & `126K` | **99.5 – 100.0%** | **0.23 – 0.39 s** | **~120 – 130 tok/s** combined (`60–65 tok/s` each) |
| Four concurrent tool-calling & search sessions (`C4`) | Mixed | High | — | **~210 – 225 tok/s** aggregate |
| Prefix cache across effort switch (`max` → `high`) | `2,418` tok | **98.4%** (`2,380 / 2,418`) | `0.44 s` | — |
| Vision sidecar (`pack_vision.py`, `266` tensors, `0.95 GiB` VRAM) | Image + text | Warm | `0.76 s` E2E | — |
| Memory headroom (all 4 ranks + vision sidecar resident) | Active | — | — | **19 – 21 GiB `MemAvailable` per Spark** |

## 2. Real-World Multimodal & Structured-Output Eval Comparison (`1017` vs `1214-DERISKED`)

Evaluated on the same 4× DGX Spark switchless ring using `thinking: off`, `temperature: 0`, and strict OpenAI `response_format` (`json_schema`), comparing our prior `DeepSeek-V4.1-Flash-1017` deployment against `DeepSeek-V4.1-Flash-1214-DERISKED` on four anonymized production evaluation suites:

| Evaluation Suite | `1017` Baseline | `1214-DERISKED` (spark-ds41-1214) | Delta |
|---|---|---|---|
| **Product Label Vision OCR** (`122` real photos, `C2`, strict `json_schema`) | `100%` JSON, readability `97.4% / 94.6%`, recall `83.5%`, precision `88.2%`, WER `29.3%`, barcode `14/19`; **p50 `9.6 s` / p95 `16.1 s`** | **`122/122` (`0` fails), `100.0%` JSON, readability `97.8% / 97.3%`, recall `84.0%`, precision `88.8%`, WER `28.3%`, barcode `15/22`; p50 `4.3 s` / p95 `7.0 s`** | Higher accuracy across every metric and **>2.2× faster** |
| **Structured Classification** (`72` items, `< 9 s` p95 SLA, strict `json_schema`) | `44%` exact, `100%` JSON, `93%` ≤9 s, `40%` exact & ≤9 s; **p50 `6.1 s` / p95 `9.3 s`** | **`47%` exact, `99%` JSON, `99%` ≤9 s, `47%` exact & ≤9 s; p50 `3.1 s` / p95 `4.7 s`** (`100%` on safety/refusal checks) | `+3 pts` exact (`+7 pts` within SLA) and **~2× faster** |
| **Nutrition Table Vision Extraction** (`32` real photos, `C2`, strict `json_schema`) | `32/32` (`0` fails), `100%` field & kcal/100g exactness (`28/28`, `0` wrong; `27/27` score-ready); **p50 `4.20 s` / p90 `5.12 s`** | **`32/32` (`0` fails), `100%` field & kcal/100g exactness (`28/28`, `0` wrong; `27/27` score-ready); p50 `3.43 s` / p90 `4.84 s`** | `100%` exactness preserved, **18% faster p50** |
| **Agentic Web-Research Tool Calling** (`213` ground-truth items, `C4`, local search) | `19`-item spot check: `18/19` (`95%`) exact, `8/8` (`100%`) zero false-safe errors | **Full `213` items in `396 s` (`78/78` health OK ≤`8 ms`): `194/212` (`92%`) exact, `15` (`7%`) more conservative, `3` (`1%`) lower-confidence conservative flag; `115/115` (`100.0%`) zero false-safe errors** | Full-suite `~210–225 tok/s` aggregate `C4`, zero false-safe regressions |

## 3. Offline Verification & Parity

- **Rust `dsfront` unit & integration tests:** `108/108` passing (`0` warnings)
- **DeepSeek `1214` encoding & streaming parser parity (`dsfront enccheck --encoding 1214`):** `10,314 / 10,314` (`6,305` encode + `4,009` parse / `2,729` streamed; `0` mismatches)
- **C++ engine cache & durability unit suites:** `cache_fix_test_v4`, `durable_cmd_test`, `durable_image_index_test` all passing
- **Vision packer suite:** `test_pack_vision.py` passing
- **Isolated `--secure` qualification:** `12/12` checks passing (including `21/21` raw-TCP `401` before body, `0` spill bytes written across all 4 Sparks, `VmSwap = 0 kB`, and `0` marker hits across `68.72 GB` scanned)
