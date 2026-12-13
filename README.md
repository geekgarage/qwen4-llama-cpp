# Qwen4-35B-A3B on llama.cpp with an 8 GB GPU

Qwen4-35B-A3B runs at about **50 tokens/s on code and 35 tokens/s on prose with a 64k context**, on one 8 GB
consumer GPU plus system RAM. It is a mixture-of-experts (MoE) model: only about 3B of its 35B parameters are
active per token, so most expert weights can live in system RAM. The GPU holds the attention layers and the
KV cache.

This repo has everything except the model files:

| Path | What it is |
| --- | --- |
| [`compose.yaml`](compose.yaml) | llama-server (router mode) + the compaction proxy, ready for `docker compose up` |
| [`llama-cpp/models.ini`](llama-cpp/models.ini) | Model presets with the tuned settings |
| [`scripts/download-models.sh`](scripts/download-models.sh) | Resumable model download with SHA256 checks |
| [`llm-compact/`](llm-compact/) | The compaction proxy (`server.py`, about 200 lines, and its Dockerfile) |
| [`clients/opencode/opencode.json`](clients/opencode/opencode.json) | Example provider config for OpenCode |

```mermaid
flowchart LR
  subgraph Clients
    UI[llama.cpp web UI]
    OC[OpenCode]
    API[Other API clients]
  end
  UI & OC & API --> P["Compaction proxy<br/>summarizes old messages above 75%"]
  P --> S["llama-server<br/>router, models.ini, API key"]
  S --> G["GPU, 8 GB<br/>attention layers, KV cache q8_0, MTP draft"]
  S --> C["CPU + RAM<br/>expert weights of 38 layers, 22 threads"]
```

The proxy changes only chat requests that are too long. Everything else passes straight to llama-server, which
splits the model between GPU and system RAM.

## Quick start

```bash
git clone https://github.com/geekgarage/qwen4-llama-cpp && cd qwen4-llama-cpp
./scripts/download-models.sh ./models                # about 35 GB
cp llama-cpp/models.ini models/                      # then adjust n-cpu-moe and threads (see Tuning)
mkdir -p secrets && openssl rand -hex 32 > secrets/api_key && chmod 600 secrets/api_key
docker compose up -d
```

Then open `http://<host>:8081` for the chat web UI and enter the key from `secrets/api_key` in its settings.
The first request loads the model, which takes about a minute.

Requirements: Linux with Docker and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/),
an NVIDIA GPU with 8 GB or more, and about 40 GB of free RAM for the CPU-side experts.

## Reference hardware

Every number in this guide was measured on this machine:

| Part | Used here | Notes |
| --- | --- | --- |
| GPU | NVIDIA RTX 4060 Ti, 8 GB | 6.9 GB used at 64k context |
| CPU | Intel Xeon E5-2699A v4, 22 cores given to llama.cpp | Old server CPU; the expert layers run here |
| RAM | 128 GB system, container capped at 48 GB | The Q4_K_M model is about 33 GB on disk |

With less RAM, use a smaller quant. With more VRAM, move more expert layers to the GPU (see Tuning).

## Software and model files

Use the official llama.cpp server image, `ghcr.io/ggml-org/llama.cpp:server-cuda`. This guide was tested with
build 13209 (commit a48159cd9). Router mode (`--models-preset`) and MTP drafting need a recent build, so do not
use an old image.

| File | Size | What it is |
| --- | --- | --- |
| `Qwen4-35B-A3B-Q4_K_M-0000N-of-00003.gguf` | 32.9 GB in 3 parts | The model, 4-bit Q4_K_M quant. Point llama.cpp at part 1; it loads the others. |
| `mmproj-Qwen4-35B-A3B-Q8_0.gguf` | 0.6 GB | Vision projector: lets the model read images. Optional. |
| `mtp-Qwen4-35B-A3B-Q4_0.gguf` | 1.1 GB | Multi-token-prediction head, used as a speculative draft. Optional, but it adds about 50% speed on code. |

All three are in [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), and
`scripts/download-models.sh` fetches them. An uncensored (abliterated) variant is in
[huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF)
(folder `unsloth`, UD-Q4_K_M, with its own `mmproj-BF16.gguf`). Put it in `models/qwen4-abliterated/`; it uses
the same MTP file. If you skip it, delete its section from `models.ini`.

Put the files on fast local storage (NVMe). Loading reads the whole model, and a switch between models
reads it again.

## Server and router setup

llama-server runs in router mode: one process serves several presets from `models.ini` and loads the one a
request names. `--models-max 1` keeps only one model in memory, which matters when each needs most of the GPU.
Without Compose, the same container is:

```bash
docker run -d --name llama-cpp --gpus all --restart unless-stopped \
  --cpuset-cpus 0-21 --memory 48g -p 8080:8080 \
  -v "$PWD/models:/models:ro" -v "$PWD/secrets/api_key:/run/secrets/api_key:ro" \
  --entrypoint /app/llama-server ghcr.io/ggml-org/llama.cpp:server-cuda \
  --models-preset /models/models.ini --models-max 1 \
  --api-key-file /run/secrets/api_key --host 0.0.0.0 --port 8080
```

- `--cpuset-cpus` pins the container to physical cores, so llama.cpp threads do not fight other workloads.
  Match `threads` in `models.ini` to that count.
- `--memory` caps RAM. The Q4_K_M model plus the CPU-side experts fits in 48 GB.
- `--api-key-file` makes every request need `Authorization: Bearer <key>`.

In `models.ini`, `[*]` holds defaults for every preset, and each section name becomes a model id in the API
(`"model": "qwen4"`). An `alias = name1,name2` line adds more ids for the same preset, which helps when old
clients still ask for a model you removed.

## Tuning

The setting that matters most is `n-cpu-moe`. After that come `parallel = 1` and the MTP draft. The rest are
safe defaults.

| Setting | Value used | What it does and how to choose |
| --- | --- | --- |
| `n-gpu-layers` | 999 | Puts every layer on the GPU first; `n-cpu-moe` then moves experts back out. Always set it high. |
| `n-cpu-moe` | 38 (abliterated: 40) | Keeps the expert weights of the first N layers in system RAM. Lower N = more on the GPU = faster, until VRAM runs out. Lower it step by step while watching `nvidia-smi`, and stop with about 1 GB free: the KV cache and vision projector need room when a long chat or an image arrives. |
| `ctx-size` | 65536 | Context window in tokens. 32k made agent sessions overflow quickly; 64k fits in 8 GB with a q8_0 cache. |
| `cache-type-k` / `cache-type-v` | q8_0 | Stores the KV cache in 8 bits, half the VRAM of f16, with no quality loss we could notice. |
| `flash-attn` | on | Needed for the quantized V cache, and faster. |
| `parallel` | 1 | Number of request slots. They share one KV cache: with 4 slots, an old cached chat in another slot made long requests fail with "context size has been exceeded". Use 1 for a single user. |
| `threads` | 22 | CPU threads for the expert layers. Use physical cores (the container's CPU set), not hyper-threads. |
| `spec-type = draft-mtp` | `spec-draft-n-max = 2` | Speculative decoding with the model's own multi-token-prediction head: it drafts 2 tokens and the main model checks them in one pass. `spec-draft-ngl = all` puts the small draft fully on the GPU. |

How `n-cpu-moe` was found on 8 GB: 26 ran out of VRAM at load, 32 loaded but failed once the cache filled, and
34 and 36 were still tight under long chats. 38 runs at 6.9 of 8 GB. The abliterated UD quant is a little larger,
so it needs 40.

Measured speed at 64k context:

| Configuration | Code | Prose |
| --- | --- | --- |
| qwen4, no MTP draft | 33 tok/s | 33 tok/s |
| qwen4, MTP draft (n-max 2) | 49–50 tok/s | 35 tok/s |
| qwen4-abliterated, MTP draft | 46 tok/s | not measured |

MTP helps most on code, where the next tokens are predictable. Prose gains little, but it never got slower in
our tests. With more VRAM, lower `n-cpu-moe` first: every expert layer moved to the GPU speeds up all output.

### Optional: 128k context on 8 GB

The context cache is small for this model: only 10 of its 40 layers use full attention (the rest are linear
attention with a fixed-size state), so a q8_0 cache costs about 11 KB per token. Going from 64k to 128k adds about
0.7 GB of VRAM. Moving one more expert layer to the CPU makes room for it:

```ini
ctx-size = 131072
n-cpu-moe = 39
```

Measured on the same RTX 4060 Ti: 7.67 of 8 GB used, 51–54 tok/s on code and 34 on prose (the same as 64k within
noise). A 114k-token prompt was read in 578 s (198 tok/s) and the model found a fact hidden near its start. The
trade-offs: only about 0.5 GB stays free, so test with images if you use the vision projector, and after a
compaction a full re-read of a long prompt takes 10+ minutes (set the client timeouts below accordingly). Raise
`CTX_TOKENS` in the proxy and `limit.context` in the clients to 131072 as well.

## Compaction proxy

The proxy in [`llm-compact/`](llm-compact/) keeps long chats working. When a request nears the context limit,
it has the model summarize the oldest messages and sends that summary instead. It works like "compact
conversation" in Claude, but automatically and for every client. Tested: a 51k-token chat went down to about
17k tokens, and the model still answered questions about details from the summarized part.

Without it, llama.cpp rejects a request once it no longer fits ("request (N tokens) exceeds the available
context size"), and the chat is stuck.

How it works:

1. It forwards everything to llama-server unchanged (web UI, `/v1/*`, streaming), except
   `POST /v1/chat/completions`.
2. For chat requests it estimates the size: characters / 3.3, plus 1,500 tokens per image. The estimate is
   deliberately pessimistic, so it compacts a little early rather than too late.
3. Above 75% of the context it keeps the system prompt, plus the newest messages up to 30% of the context,
   starting at a user message. Everything in between goes to the model with a summary prompt (thinking off,
   at most 2,000 tokens).
4. The summary is appended to the system prompt, marked as the compacted earlier part, and the request
   continues with it.
5. Summaries are cached on disk under a hash of the messages they cover. Later turns reuse the cached summary
   and only summarize again once the chat has grown by another ~30% of the context. An older summary is folded
   into the new one, so its content carries forward.
6. If anything fails, the original request goes through unchanged: compaction never blocks a chat. Compacted
   requests carry the header `x-llm-compacted: 1`.

The client's `Authorization` header is passed on, so the proxy needs no key of its own. Point chat clients at
the proxy (`:8081` in `compose.yaml`) instead of llama-server.

| Variable | Default | Meaning |
| --- | --- | --- |
| `UPSTREAM` | `http://llama-cpp:8080` | llama-server address |
| `CTX_TOKENS` | 65536 | Must match `ctx-size` in `models.ini` |
| `TRIGGER_FRAC` | 0.75 | Compact above this share of the context |
| `KEEP_FRAC` | 0.30 | Share of the context kept verbatim (newest messages) |
| `CHARS_PER_TOKEN` | 3.3 | Size estimate; lower = compact earlier |
| `IMAGE_TOKENS` | 1500 | Estimated tokens per image |
| `SUMMARY_MAX_TOKENS` | 2000 | Length cap for one summary |
| `CACHE_FILE` | `/data/summaries.json` | Summary cache (keeps the last 300) |

`GET /compact-health` returns the active settings and the number of cached summaries.

## Clients

Every client talks to the OpenAI-compatible API at `http://<host>:<port>/v1` with the API key as a bearer token.
Use the proxy's address for chat clients, so long conversations are compacted.

**llama.cpp web UI.** Open the proxy's address in a browser; the proxy passes the UI through. Enter the API key
in the UI's settings and pick `qwen4`.

**OpenCode** (terminal and desktop coding agent). Copy the provider block from
[`clients/opencode/opencode.json`](clients/opencode/opencode.json) into `~/.config/opencode/opencode.json` and
put the key in `~/.secrets/llama_api_key`.

- `{file:...}` reads the key from a file, so it never sits in the config itself.
- `"timeout": false` matters: the first request after a model switch waits for the load.
- Also set `headerTimeout` and `chunkTimeout` (OpenCode defaults: 5 minutes each). llama.cpp sends no response
  headers until it has read the whole prompt, and after a compaction the cached prompt no longer matches, so it
  re-reads everything: 30k+ tokens at 90–170 tokens/s took over 5 minutes, and OpenCode gave up with "Timed out
  waiting for response headers". The example uses 30 minutes, which still catches a dead server.
- Set `limit.context` to the same value as `ctx-size`, so OpenCode can trim its own context in time.
- Keep the `qwen4-compact` model and the `agent` block. OpenCode compacts long sessions itself by having the
  model summarize them, and qwen4 thinks at length in agent sessions (reasoning blocks of 20,000+ characters).
  With thinking on, the summary of a ~50k-token session used up the 8,192-token output budget before it was
  finished ("Compaction summary reached the output token limit"). `qwen4-compact` is the same llama.cpp model
  (`"id": "qwen4"`, so nothing reloads) with `chat_template_kwargs.enable_thinking = false`; the compaction,
  summary and title agents use it, and normal work keeps thinking on.

**MCP tools in the web UI.** The llama.cpp web UI runs its MCP client in the browser. An MCP server you add there
must therefore send CORS headers that allow the web UI's origin, and allow the `Authorization` header in
preflight requests. Without them the browser blocks the call, and the server's log shows only an `OPTIONS` request.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| Model fails to load, CUDA out of memory | Too many expert layers on the GPU | Raise `n-cpu-moe` by 2 and retry. Leave about 1 GB of VRAM free after loading. |
| Loads fine, then fails once a chat gets long | The KV cache grows into the last free VRAM | Raise `n-cpu-moe` further, and keep `cache-type-k/v = q8_0`. |
| "Context size has been exceeded" far below the limit | Several slots (`parallel` > 1) share one KV cache, and another slot holds an old chat | Set `parallel = 1`. |
| "request (N tokens) exceeds the available context size" | The chat really is longer than `ctx-size` | Use the compaction proxy, or raise `ctx-size` if VRAM allows. |
| OpenCode: "Compaction summary reached the output token limit" | The model's thinking uses up the output budget while it summarizes a long session | Use a no-thinking model for the compaction agent (`qwen4-compact` in `clients/opencode/opencode.json`), then run `/compact` in the stuck session. |
| OpenCode: "Timed out waiting for response headers" after exactly 5 minutes | A long prompt (often right after a compaction) takes llama.cpp more than 5 minutes to read before the first header | Set `headerTimeout` and `chunkTimeout` on the provider, e.g. 1800000 (30 min). `"timeout": false` does not cover them. |
| Generation suddenly drops to a few tokens/s while the GPU is nearly idle | Another CPU-heavy process runs on the same cores as llama.cpp's expert layers | Pin llama.cpp to its own cores (`--cpuset-cpus`) and keep other heavy containers off them. |
| An agent's tool call times out after about 2 minutes | The client's tool timeout is shorter than a long generation | Raise it. Claude Code: env `MCP_TOOL_TIMEOUT=600000`. OpenCode: `"timeout": false` on the provider. |
| First request after switching models takes about a minute | `--models-max 1` unloads one model and loads the other | Expected. Keep the models on NVMe and give clients a long timeout. |
| Slow generation, GPU mostly idle | Wrong CPU thread count for the expert layers | Set `threads` to the physical cores in the container's CPU set. |
| Model download stops, or a file is corrupt | Unstable connection | `scripts/download-models.sh` resumes and checks SHA256; run it again. |
| Web UI shows an MCP server as failing, but curl works | Missing CORS headers | Allow the web UI's origin and the `Authorization` header on the MCP server. |

`docker logs -f llama-cpp` shows the VRAM use at load, the speed of each request (`eval time ... tokens per
second`) and the MTP draft acceptance rate. `docker logs -f llm-compact` shows each compaction, with the token
count before and after.

## License

MIT for the files in this repo. The models have their own licenses on their Hugging Face pages.
