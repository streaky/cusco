# Cusco

![Two continuations branching from one evaluated prefix at a checkpoint.](docs/assets/context-branches.svg)

Cusco is an experimental inference server for llama.cpp that lets you branch a model context without starting from scratch. Two requests can share the work of reading the same prompt, then generate different continuations. Cusco manages that evaluated state separately from the GPU slot that produced it: it can capture a checkpoint, make room for another context, and restore the checkpoint to continue.

[Quick start](#quick-start) · [Client APIs](#client-apis) · [Service and verification guide](docs/service-guide.md) · [Design outline](docs/outline.md)

> **Experimental · Linux only.** The supported deployment builds from source inside the surrounding Terrane checkout. The production Compose service requests an NVIDIA GPU; the model-free acceptance tests do not need one.

## Quick start

Run these commands from `projects/cusco` in a Terrane checkout containing `packages/http-server` and `packages/template`. You’ll need the `terrane` command, CMake, Ninja and the CUDA toolkit on the host to build, plus Docker Compose and an NVIDIA GPU available to containers to run. Set `CUSCO_GPU_DEVICE_ID` if you want a device other than `0`.

Cusco requires compute capability 6.1 or newer for CUDA placement. On compatible CUDA builds and models, branches use GPU-resident KV pages by default. Pascal cards use snapshots instead; see [resident KV branches](docs/service-guide.md#resident-kv-branches) for the other fallback conditions and hardware verification details.

`tools/build-image.sh` builds the service and its native libraries in the checkout, exactly as the host development runner does, and packages them into the `cusco-server` image; Compose only runs that image. Compose mounts one writable host directory at `/data`. On first setup, put the [example configuration](config.example.yaml) inside that directory as `config.yaml`. Adjust its memory and storage budgets for your machine. Cusco creates `db/`, `models/`, `spill/`, and `user-models/` on startup; it does not generate or overwrite the config.

```sh
mkdir -p "${CUSCO_DATA_DIR:-./data}"
cp config.example.yaml "${CUSCO_DATA_DIR:-./data}/config.yaml"
export CUSCO_BEARER_TOKEN="$(openssl rand -hex 32)"
tools/build-image.sh
docker compose up --wait server
```

For a custom image tag, export `CUSCO_IMAGE` or set it in the Compose `.env`;
the build and launch select the same tag.

**Upgrading from separate mounts?** Copy your existing root `config.yaml` into the data directory instead of copying the example. If you use local model declarations, also copy `config/user.yaml` there as `user.yaml`. Existing `./data` subdirectories stay in place; if you used custom model directories, make their contents available under the new data root before restarting.

**Developing on the host?** From the Cusco checkout, use [`./run-host.trn`](docs/service-guide.md#run-the-daemon-directly). On first setup, copy `config.host.example.yaml` to `./data-dev/config.yaml`. The host example listens on `127.0.0.1:11443` and uses a separate development catalog. Compose still uses `./data` and starts the compiled `cusco-service` directly.

Check the service before downloading a model. The default host port is **11443**; `8080` is the port *inside* the container.

```sh
base=http://127.0.0.1:11443
auth="Authorization: Bearer $CUSCO_BEARER_TOKEN"
curl -fsS "$base/health"                       # ready
curl -fsS -H "$auth" "$base/openai/v1/models"   # installed models
```

### Store a response and continue it

From the same shell, pull the GGUF used by the real-model acceptance tests. If you already have local weights, put them under `user-models/` in the data directory and declare them in `user.yaml` there instead. Omit `user.yaml` if you don’t need local imports.

```sh
model='hf://unsloth/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q3_K_M.gguf'
curl -fsS -H "$auth" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$model\",\"stream\":false}" "$base/cusco/v1/api/pull"
```

With `jq` installed, save the ID from one response and use it as the predecessor of the next. The second request supplies only the new input; it doesn’t resend the conversation.

```sh
respond() {
  curl -fsS -H "$auth" -H 'Content-Type: application/json' \
    --data-binary @- "$base/openai/v1/responses"
}
id=$(jq -n --arg m "$model" \
  '{model:$m, input:"Name a planet with rings.", store:true}' | respond | jq -er .id)
jq -n --arg m "$model" --arg id "$id" \
  '{model:$m, previous_response_id:$id, input:"What are its rings made of?"}' | respond
```

### Inspect GPU memory and cache reuse

Open `/admin` on the running service (by default `http://127.0.0.1:11443/admin`).
If prompted, enter the same bearer token used for the control plane. GPU
memory is a current snapshot for each device, not the configured budget.
Each horizontal bar spans one GPU's total memory: model weights, context
buffers, compute buffers, other used memory, and free memory. When the
breakdown is unavailable, the chart shows only device-wide used and free.

Choose **Analyze sizing** for a read-only assessment of the currently loaded
models and their memory budgets (`GET /cusco/v1/analytics/sizing`). A GPU's
weight allocation is not the model's file size: other tensors may live on
another device or on the host. Compare placement and the measured allocations
before changing `gpu_layers`. Suggested configuration changes are for review,
not applied by the dashboard. A higher capacity is a ceiling, not a request
to allocate that many bytes or to turn all free VRAM into cache immediately.

**Cache residency** is separate. It shows how much represented state Cusco
must protect (including the subset with active bindings) and how much warm
state it can evict, plus capacity reserved for growth and transfers. A shared
representation counts once. Totals follow the lifetime of the cache itself:
a model being loaded contributes as soon as it owns cache, and a removed
model still contributes while a draining session holds it. These are
manager-accounted bytes, not extra VRAM to add to a GPU's bar. Eviction can make space inside a
context buffer without returning that buffer to the driver.
Context occupancy shows the active mappings' logical token positions against
their context capacity. It is not a count of physical KV cells or a per-GPU
byte measurement. A saved branch is not a second live context buffer.

The cache manager updates its byte totals when state changes. Refresh reads
those totals even while a model is running; it does not have to inspect the
model to find out which bytes are protected or warm. Native context occupancy
is a separate measurement: `residency.context_slots` can be `null` while the
cache byte totals are available. Check `context_slots_unavailable_reason`:
`busy` means retry on refresh, `unsupported` means the engine cannot report
occupancy, and `unavailable` means no complete sample was obtained. A successful
occupancy sample has a `null` reason, even when zero positions are in use.

Device-wide memory is still sampled on request. Native allocation and occupancy
samples cover the models currently in the residency registry, not every live cache.
An unavailable allocation breakdown is not zero usage. The GPU memory API
reports `allocation_unavailable_reason` and `residency_unavailable_reason`
separately; an engine without cache accounting reports `unsupported`.

Cache counters cover completed generations since this daemon started, grouped by model and
revision. **Token reuse** is total cached input tokens divided by total input
tokens, not the percentage of requests that hit the cache. Per-response
`usage.prefill.total_ns` measures prompt preparation and prefill work. Neither
decode nor waits between scheduler quanta count toward the dashboard average.

`GET /cusco/v1/analytics/gpu-memory` and `GET /cusco/v1/analytics/cache`
expose the same data. The cache counters reset on restart and contain no
prompts, completions, or user identities.

### Place models on selected GPUs

By default llama.cpp chooses the devices. To make Cusco select one GPU per
resident model, define `gpu_groups` and `gpu_overrides` in `config.yaml`.
The [operator example](config.example.yaml) shows a family selected by GPU
name and an individual card selected by PCI bus ID. A group applies the
same rules to each matching card; it does not pool VRAM or share a cache.
Only devices visible to the daemon can match. Production Compose exposes
one GPU by default; to use several, list their host IDs under the service's
GPU reservation (`deploy.resources.reservations.devices[].device_ids`).

Start with the `execution` defaults. Matching overrides apply in file order
for GPU layers, context size, checkpoint interval, and per-card budget. Each
card has its own budget: its `device_capacity` override, otherwise the base
`execution.device_capacity`. Budgets are not summed across cards, and the
virtual devices of one physical card share that card's budget. Host and
storage capacity remain daemon-wide. Disabling a card is final, and a model
must satisfy every matching allow list and none of the deny lists. These
checks use the catalog model identity, not the alias a client types. A
disabled card remains visible on `/admin` so you can distinguish policy from
a missing device.

When several cards qualify, Cusco prefers the one that can offload the most
layers, then the card with the most room left (its remaining budget, bounded
by currently free memory), so models spread across equally capable cards.
Ties are broken by stable device ID. A resident model
keeps its card for reuse. Spilling a host-backed idle context can relieve host
pressure; spilling a logical mapping does not release its native GPU buffers
or reduce the physical card charge. To free VRAM, Cusco unloads idle models
in at most one eviction round per load. Unloading
happens before the new model loads, so a load that then fails leaves those
idle models unloaded; they reload on their next use. If no card qualifies,
the operation fails instead of loading on a disabled card or silently falling
back to the CPU. A policy therefore needs a visible GPU even when an override
sets `gpu_layers: 0`.

## What makes it Cusco?

**A context is not a GPU allocation.** Cusco records token branches and maps evaluated prefixes to executor checkpoints. A branch can reuse a matching prefix rather than evaluate those tokens again. A checkpoint captures the state the loaded executor actually needs, including sliding-window or recurrent state where applicable. This is distinct from *compaction*, which deliberately rewrites retained context and can change the answer.

**Stored history outlives resident state.** Installed models and aliases live in SQLite; logical contexts and stored Responses are file-backed. A response published with `store: true` can be retrieved and continued after a restart. Live requests, queues, executor mappings, and spill contents do **not** survive as resumable GPU work. Continuing a stored conversation after restart does not promise a warm cache.

**One service, three layers.** The [Terrane application](server/) owns the listener, authentication, controllers, and streaming. The [Rust backend](crates/server/) schedules work and manages models, context residency, and persistence. A [versioned native interface](native/) connects it to llama.cpp for tokenization, sampling, and checkpoint capture and restore. All three run in one process; Rust is not a second HTTP service.

## Client APIs

| Client | Base path | What works today |
| --- | --- | --- |
| OpenAI-compatible clients | `/openai/v1` | Model listing, Completions, Chat Completions, and Responses, including streaming. Use Responses for stored continuation and function calls. |
| Ollama-compatible model managers | `/cusco/v1/api` | Discover, pull, inspect, copy, and delete models; inspect residency. This is **not** an Ollama chat or generate endpoint. |
| Cusco-native clients | `/cusco/v1` | Work with contexts and branches, inspect status and capabilities, and publish transactional context updates. |

For an OpenAI SDK, set the base URL to `http://127.0.0.1:11443/openai/v1` and use the bearer token as the API key. The running service exposes its OpenAPI documents at `/openai/v1/openapi.json` and `/cusco/v1/openapi.json`. Unknown request fields are rejected rather than silently ignored.

Compatibility is selective. Chat and Responses accept inline images for models with a compatible projector. For the Gemma quick start, send a base64 data URI as a Chat `image_url` or Responses `input_image` content part. Remote image URLs and file IDs are not supported. Chat Completions does not return tool calls. Responses supports function-call/result continuation and optional operator-enabled web search through SearXNG, not arbitrary server-side tool execution. Embeddings are not supported.

`execution.slots` sets the maximum number of concurrent slots for a model placement (default: one). Set it globally, for a GPU group, or for matching models within that group. If the requested count exceeds the memory or spill budget, Cusco tries fewer slots rather than shortening the context window. Admitted slots share model weights. See [execution slots](docs/service-guide.md#execution-slots) for sizing and scheduling.

## Verify or explore

- **Without a GPU or CUDA toolkit:** `tools/host-gate.sh acceptance-model-free` exercises the Terrane controllers with a deterministic engine and checks selected Rust contracts. It tests the protocol, not model quality.
- **With a GPU:** `CUSCO_GPU_DEVICE_ID=0 tools/host-gate.sh acceptance` fetches the validation model and checks real execution, including checkpoint continuation, scheduling, and the HTTP API. The report is written to `results/acceptance-report.json`.
- **Operate or develop the service:** the [service guide](docs/service-guide.md) covers direct builds, OpenWebUI setup, diagnostics, shutdown, SDK conformance, and the individual performance proofs. The [design outline](docs/outline.md) explains the model-state architecture in depth.

The gates run on the host against the in-place build from `./run-host.trn`, and need `uv` for the pinned Python test environment.

## License

Cusco is licensed under the [MIT License](LICENSE).
