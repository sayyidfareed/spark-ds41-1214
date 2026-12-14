# Isolated Zero-Retention `--secure` Mode

spark-ds41-1214 supports running a second, isolated `dsfront --secure` listener alongside the ordinary endpoint while sharing the same 4-Spark TP=4 engine weights in GPU memory. The engine exposes a dedicated Unix socket (`engine-secure.sock`) that tags every request arriving over it as `secure_req = true`.

## Isolation Guarantees

1. **Auth before body read (raw TCP `401`):**
   - `dsfront --secure` parses only the HTTP request line and headers, verifying the bearer token in constant time against a `chmod 600` SHA-256 hex digest file (`--api-key-sha256-file`) before reading a single byte of the request body. Unauthenticated requests return `401` immediately even for multi-megabyte `Content-Length` headers.
2. **Forbidden flags & hidden routes:**
   - Startup fails closed if `--vision-addr`, `--dump-dir`, `--table-file`, `--admin-socket`, `--ordinary-prefix-diagnostics`, or `--prediction` are passed with `--secure`.
   - `GET /metrics`, `GET /health`, `POST /v1/messages`, and `POST /v1/messages/count_tokens` return `404` even with a valid key.
   - `image_url` and `video_url` content parts are rejected with `400` (text-only enforcement).
3. **Zero retention & zero spill writes:**
   - Every KV cache reuse, session table, durable checkpoint, and NVMe spill path in `dsgb10_rank` is gated on `!secure_req`.
   - Repeated identical prompts on the secure listener report `cached_tokens = 0`.
   - Mid-stream client disconnects cancel and erase ephemeral generation state.
   - `POST /api/v1/secure/forget` clears any scoped ephemeral session state on demand.
4. **Zero logging & zero telemetry counters:**
   - `dsfront --secure` suppresses request logs, runs `EngineClient` in `quiet = true` mode (keeping all metric counters at zero), and uses a 0-capacity `ToolMemory`.
   - Run the unit with `StandardOutput=null` and `StandardError=null`.
5. **OS memory & core-dump hardening:**
   - Launch both `dsgb10_rank` (ranks 0–3, already enforced by `service.sh`) and `dsfront --secure` with `MemorySwapMax=0`, `LimitCORE=0:0`, and `PR_SET_DUMPABLE=0` (set internally by the binaries so `/proc/<pid>/mem` is `root:root` and non-ptraceable).

## Setup

Create the SHA-256 key digest (mode `600`, never storing the raw token on disk):

```bash
read -r -s -p "Secure bearer token: " SEC_TOKEN; echo
printf '%s' "$SEC_TOKEN" | sha256sum | awk '{print $1}' > ~/spark-ds41-data/secure-key.sha256
chmod 600 ~/spark-ds41-data/secure-key.sha256
unset SEC_TOKEN
```

Enable in `scripts/local.sh`:

```bash
ENABLE_SECURE=1
SECURE_LISTEN_ADDR="127.0.0.1"
SECURE_PORT=8889
SECURE_KEY_SHA256_FILE="$DATA_DIR/secure-key.sha256"
```

Then run `./start.sh`.

## Verification Checklist

- Unauthenticated request with `Content-Length: 10485760` (0 body bytes sent) returns `401` in `< 5 ms`.
- Valid bearer key receives `404` on `/metrics`, `/health`, `/v1/messages`, and `/v1/messages/count_tokens`.
- Valid bearer key receives `400` on `image_url` and `video_url` payloads.
- Sending the same 4K-token prompt twice returns `cached_tokens: 0` on both responses.
- Recursive `stat` (size and nanosecond mtime) on all four Sparks' spill directories shows zero bytes written before and after secure requests.
- `VmSwap: 0 kB`, `memory.swap.max = 0`, `LimitCORE = 0`, and `/proc/<pid>/mem` owned by `root:root` on all four `dsgb10_rank` ranks and `dsfront --secure`.
