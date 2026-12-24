# Cusco service and verification guide

Run the commands below from the Cusco repository root. For a first run, start with the [quick start](../README.md#quick-start).

## Architecture

The executable application is `server/package.toml`. Its Terrane `main` loads
the Rust backend, binds the listener, mounts Terrane protocol controllers through
`packages/http-server`, and coordinates graceful shutdown. `packages/template`
compiles the top-level HTML and JSON files in `server/templates/` into the
executable. There is no second backend process, proxy hop, or endpoint-dispatch
JSON bridge between the two languages.

The server and protocol fixture discover the public GET/HEAD handlers for `/`,
`/admin` and `/health` from the application root in `server/src/site.trn`.
Add public pages there without listing handlers or templates in either manifest.
`inference*.trn` owns OpenAI completion/chat/Responses and context-update HTTP
contracts; `management.trn` owns management routes. `policy.trn` owns authorization
and HTTP errors, and `trace.trn` owns diagnostic redaction. Generic body transport,
backpressure, disconnect finalization, and frame observation live in the HTTP package.
The public pages and health endpoint expose no private service state. The
dashboard fetches analytics separately through the protected management API.

Rust exposes typed generation sessions, admission permits, management operations,
and domain results without a Rust HTTP router or HTTP request/response types.
It owns logical contexts, request scheduling, model residency policy,
admission, persistence, prompt preparation, and semantic generation finalization.
A narrow versioned C ABI owns
llama.cpp model execution, tokenization, sampling, sequence mappings, and
checkpoint import/export.

The wall deadline includes planning, hosted search, queueing and execution.
Each inference's active-execution allowance starts only after its admission;
queue wait does not consume it. Hosted-search selection gets its own active
allowance, while selection and provider work also retain the parent wall
deadline and cancellation. Requests invoking hosted search when no provider
is enabled are rejected as `400 invalid_request` before selection inference.
Hosted web search supplies evidence and citation guidance for the final answer;
only declared function tools add function-call JSON instructions.

Unknown request fields are rejected as `400 invalid_request` with the offending
field name; a non-object request reports that an object is required.

The server keeps installed-model and lifecycle metadata in SQLite and currently
keeps logical context records in its local JSON state. Native executor mappings,
active requests, queues, and spill contents are process-local and are rebuilt
or discarded after restart.

Stored Responses are projected as ordinary OpenAI response resources and remain
replayable after restart. Extension-aware clients can discover
`cusco.context_update.v1` at `GET /cusco/v1/capabilities` and submit a typed
`fold` to `POST /cusco/v1/context-updates`. A successful fold atomically
publishes a new stored response with a monotonic lineage revision and portable
message output; stale revisions and competing successors return `409`, while
validation or cancellation before commit leaves the base resource unchanged.
Clients that do not negotiate the extension continue to use standard stored
Responses and `previous_response_id`.

Output-budget exhaustion is retained as `status: incomplete`, including stored
retrieval and `incomplete_details.reason: max_output_tokens`. Such finished
partial responses remain valid lineage predecessors. Streaming distinguishes
`response.incomplete` from `response.completed`; function-call streams announce
empty arguments before their delta/done events so SDK accumulation is portable.

Management results, stored Responses and typed session events cross the native
Serde-to-document boundary with a fixed 16 MiB encoding budget. Oversized values
fail with `state_error` (HTTP 500 before headers), never truncated success. In
particular, context listings include token vectors and are not paginated; keep
their aggregate size within this bound. Pagination or smaller context summaries
would require a separate API contract change; neither is implemented here.

The workspace is split into focused crates:

- `context-store` provides immutable token branches and evaluated-prefix
  mappings;
- `physical-manager` tracks tier capacity, representations, transitions, and
  active bindings;
- `executor-sys` and `executor` expose the native ABI safely to Rust;
- `model-registry` resolves immutable Hugging Face artifacts and local models;
- `server` contains HTTP-free inference services, scheduling, residency, persistence,
  and typed host-application APIs;
- `cli` provides proof and model-management commands; it no longer runs the daemon.

Cached-ratio encoding retains a bounded scalar parse: the exact integer and
decimal constructors accept disjoint normalized number domains, and the core
document API does not expose a general float constructor. Substituting the
decimal constructor alone breaks ordinary ratios of zero or one.

## Platform support

Cusco currently targets Linux. Native Windows and macOS support is not
currently planned; development, packaging, and verification assume a Linux
host. Verification runs on that host; Docker Compose is the production
deployment interface only.

## Run the acceptance gates

Every gate runs against the in-place host build: `tools/host-gate.sh` builds
the native libraries and the service with `./run-host.trn --build-only` and
prepares the pinned Python environment under `.trn/` with `uv`. The canonical
GPU-less contract gate is:

```sh
tools/host-gate.sh acceptance-model-free
```

The canonical real-model/GPU gate is:

```sh
CUSCO_GPU_DEVICE_ID=0 tools/host-gate.sh acceptance
```

GPU acceptance, focused proofs, and API smoke default to `nvidia-smi` GPU
index `0`. They resolve the selected index to a CUDA UUID, so an unavailable
index is an error rather than a CPU fallback. Set `CUSCO_GPU_DEVICE_ID=all`
to opt into multi-card offload. Successful reports include allocations
observed after inference and require model weights on every selected card.
For direct CLI proofs with nonzero `--gpu-layers`, source `tools/host-env.sh`
in Bash and run `cusco_select_gpu required` before invoking the CLI. Use
`--gpu-layers 0` without a GPU selection for an explicitly CPU-only CLI proof.

Both replay the versioned test set in `config/acceptance.json`. The real gate
runs executor continuation, mapped publication, representation scaling,
sustained scheduler, and API smoke workloads, then writes a provenance-indexed
`results/acceptance-report.json`. Focused proofs remain useful diagnostics,
but do not replace the complete gate.

Gates check their report paths before building or running the workload. If
an old container run left a report unwritable, fix its ownership or set
`CUSCO_RESULT_DIR` to a new writable directory. The coverage report stays at
`target/llvm-cov.json`.

The model-free gate checks the public pages, health endpoint, authenticated
API and shutdown against the production service. It also runs the deterministic
protocol fixture with the pinned OpenAI SDK and selected Rust contracts. Rust
selectors must match at least one executable test; an empty filter fails the gate.
`tools/host-gate.sh coverage` merges Rust unit-test and instrumented
protocol-fixture coverage before enforcing the 80% per-file threshold. The
extracted host-boundary files must appear in that report. Both GPU-less gates
select a CPU build (`CUSCO_GGML_CUDA=OFF`) and hide every GPU; neither needs
the CUDA toolkit. To reuse paths from a prebuilt CPU service, export the
three `--build-only` report variables and set `CUSCO_GGML_CUDA=OFF`. The host
tools add both library directories to the loader path even for prebuilt
outputs.

Real-model acceptance resolves the requested Hub model once and records the
immutable revision and GGUF SHA-256. The native proofs and the managed HTTP
smoke must use that same artifact. A cached model with a different digest is
not interchangeable, even if it has the expected filename.

## Run the OpenAI SDK conformance gate

Bootstrap the reviewed `oai-lens` revision, then run the gate. It starts a
model-backed candidate through `tools/host-test.sh`, installs the model, and
runs the pinned runner from its own environment under `.trn/`:

```sh
tools/fetch-oai-lens.sh
tools/host-gate.sh oai-lens
```

The ignored `.tools/oai-lens/` checkout must be clean and at the pinned
revision. The gate installs from the pinned commit archive, not the live
worktree. The upstream exchange report is written to `results/oai-lens-report.json`;
`results/oai-lens-gate.json` records its digest, runner provenance, probe
counts, and changes from `config/oai-lens-expectations.json`. Probe failures
listed as expected failures are advisory. A previously passing probe that now
fails is a regression and fails the gate, as does a harness failure.

Interpret advisory failures by supported contract, not just their total. File
uploads/search, shell/container tools, encrypted reasoning replay,
`parallel_tool_calls` and `prompt_cache_retention` are not accepted capabilities.
Requests containing unsupported fields fail before inference; a failed cache
probe with such a field does not measure cache behavior. A compatible projector
can process inline image data URIs, but not remote URLs or uploaded file IDs.
Deterministic fixture output is not evidence of real-model structured output
or function-call behavior.
The long-cache probes on both endpoints exceeded the 120-second request
timeout with a 32,768-token window and the test config's 32-token checkpoint
interval. Their baseline records timeouts, not incorrect answers or cache misses.
Function parameter declarations are checked as Draft 2020-12 JSON Schemas;
valid declarations are not restricted to the structured-generation grammar
subset. Reclassify real-model probe output separately before claiming broader
compatibility, without relaxing the pinned expectations.

Cusco accepts `prompt_cache_key` strings longer than 64 characters, subject
to the request-body limit. The key is an optional routing hint, not a cache
identity. Some hosted endpoints apply a narrower limit; clients that need to
target both should keep their keys short.

For Gemma 4 text conversations, Cusco renders system and user turns separately
and opens a `model` turn for generation. It uses the `<|turn>` and `<turn|>`
delimiters from the supported GGUF's chat template; the tokenizer supplies BOS.
This is a family-specific renderer, not an interpreter for arbitrary GGUF templates.

Chat Completions and Responses accept `prompt_cache_key` as an optional string
(`null` is equivalent to omission). Responses echo the key in the response,
including streamed response objects and retrieval of stored responses. The key
is a routing hint: Cusco has one worker and one local cache, so there is nowhere
else to route the request. Reuse depends on matching token prefixes, not on
matching keys. Providing or changing a key does not change inference or
guarantee a cache hit.

## Run the representation measurement proof

With the validation GGUF and an NVIDIA GPU available, run:

```sh
tools/host-gate.sh representation-proof
```

The versioned workload in `config/representation-workload.json` crosses several
represented-prefix boundaries. The proof requires exact source-versus-successor
tokens and logits before reporting publication latency and payload-copy deltas
for each boundary. It also verifies export/import continuation and records graph
recapture telemetry as unsupported when the backend exposes no truthful signal.
The reusable correctness and performance artifact is written to
`results/representation-proof.json`.
Import telemetry includes backend-specific validation and rollback copies.
The common lower bound is the imported payload size: a backend that validates
without disturbing active state need not perform a snapshot/restore cycle.

The narrower `mapped-proof` gate remains available as a staged-restore versus
mapped-activation diagnostic. It writes `results/mapped-proof.json` and does not claim
kernel-level graph or cache reuse.

All real-model gates share one artifact:
`hf://unsloth/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q3_K_M.gguf`.
Its file is downloaded once into the ignored `test-models/` store, which the
harness links in as each run's registry file cache; later runs only resolve
the revision. Proofs accept the `hf://` identity directly, and the smoke gate
installs that identity through the model-management API. The registry resolves
and validates the cached local artifact internally; tests do not depend on
cache layout or create copied, hard-linked, or symlinked paths. Run
`tools/host-test.sh python3 tools/test-vision-inference.py` for the real-image
proof. It asks the same question about different pixels, repeats an image
through streaming, and checks that two images are interpreted in order.

For Hub pulls, `vision.projector_preference` is an ordered list of projector
precisions, not an allowlist. For example, `[BF16, F16]` prefers BF16 even
when the Hub manifest pairs the model with F16. Omit the setting, set it to
`[]`, or provide no matching precision to use the Hub manifest's projector.
Cusco checks that the manifest names the selected language-model bytes and
that the companion belongs to the pinned revision; it does not resolve a tie
by repository listing order. Pull again after changing the preference.
Chat Completions (`image_url`) and Responses (`input_image`) accept inline
base64 image data URIs with a compatible selected projector. Use a typed user
message with the text and images in the order the model should see them.
Image requests do not reuse or publish text-only prefix checkpoints.
Image prefill runs as a single scheduler quantum; generation then uses the
normal token-by-token decode path.
Stored image responses can be retrieved, but their pixels are not retained
for continuation. Resend the original images with the next request instead
of using `previous_response_id` or a native text context to replay them.


## Run the unified API smoke report

```sh
CUSCO_GPU_DEVICE_ID=0 tools/host-gate.sh api-smoke
```

`tools/host-test.sh` starts the service on a fresh test data directory
(`/tmp/cusco-test-data` by default) from `config/test.yaml`, installs the model
through the API, and runs the client. This deterministic, model-backed smoke
suite exercises buffered and streaming OpenAI generation, strict structured
output, required tool calls, response lifecycle operations, and the primary
Cusco context, compaction, and status APIs against the standard Gemma test
model. It writes `results/smoke-report.json` with per-scenario status and
latency, request/token totals, semantic-compaction evidence, and aggregate
min/median/max latency. The executor and mapped-execution proofs remain
lower-level engineering diagnostics. Run `tools/host-test.sh` without a command
to keep the test service running for manual requests.

## Run the production Compose service

Choose a writable host data directory (`./data` by default). Put your daemon
configuration there as `config.yaml` and, if needed, local model declarations
as `user.yaml`. For a new installation:

```sh
mkdir -p "${CUSCO_DATA_DIR:-./data}"
cp config.example.yaml "${CUSCO_DATA_DIR:-./data}/config.yaml"
tools/build-image.sh
CUSCO_BEARER_TOKEN='replace-with-a-secret' docker compose up -d server
```

The production service mounts that single directory at `/data`, reads
`/data/config.yaml`, and creates missing storage directories. It listens on
`127.0.0.1:11443` on the host by default (port `8080` inside the container),
persists the SQLite catalog under `/data/db`, and uses bounded storage under
`/data/spill`. Responses with `store: true` are atomically published under
`/data/db/responses` and survive daemon restart; retrieval, deletion,
`previous_response_id` replay, and typed function-call output continuation use
those resources. Requests with `store: false` remain stateless and do not
publish there. Override `CUSCO_LISTEN_ADDRESS`, `CUSCO_PORT`, and
`CUSCO_GPU_DEVICE_ID` as needed.
The default `data/` and `data-dev/` directories are ignored by Git. Keep custom
data directories outside the checkout: setting `CUSCO_DATA_DIR` does not create
a Git ignore rule.

The single writable mount also makes `user-models/` writable by the service.
For read-only operator weights, overlay `/data/user-models` with a separate
read-only bind mount in your Compose override.

Compose never builds or pulls the image. With no argument, `tools/build-image.sh`
builds the same tag that Compose selects for `server` (`cusco-server:latest` by
default), including a `CUSCO_IMAGE` setting in `.env`. If you pass an explicit
tag instead, also set `CUSCO_IMAGE` to that tag when launching Compose.

The script runs `./run-host.trn --build-only`, stages `cusco-service` with the
llama.cpp and ggml libraries from the pinned build and its resolved CUDA toolkit
dependencies (including cuBLAS, the CUDA runtime, and NCCL when linked) by
SONAME under `target/image-context`, then builds the `Dockerfile` on that
context. Nothing is compiled inside Docker. The pinned Arch Linux base
supplies glibc, libstdc++, libgomp and curl of the same generation as the build
host. The NVIDIA container runtime supplies the host driver; no driver,
SDK, compiler, checkout, or model weights are shipped. The image build checks
library resolution, except for driver libraries injected at runtime. Run
`docker compose up --wait server` to check health with the actual GPU driver
and deployment configuration. Bump the base image digest if the host
toolchain moves ahead of it.

For an isolated incremental relink check, run
`bash tools/check-shim-freshness.sh`. It changes only the native shim in a
temporary source copy and looks for the new marker in the rebuilt CPU service.
Pass a disposable image tag to also check the executable packaged in Docker.
Image packaging needs Docker with Compose and GNU binutils (`readelf`).

## Run the daemon directly

`./run-host.trn` is a local development convenience, not a production supervisor
or a Docker entrypoint. For deployment, use the [production Compose service](#run-the-production-compose-service):
the image packages the binary ahead of time and starts `cusco-service` directly.
If the launcher crashes or is killed with SIGKILL, the service can keep
running: it does not receive TERM automatically. Before restarting, identify
the service still listening on the configured port, send that process SIGTERM,
and wait for it to exit. Do not start a second service on the same catalog.

Build from the Cusco directory in the Terrane checkout, with `terrane` on PATH
and the sibling `packages/http-server` and `packages/template` checkouts present.
Install CMake, Ninja, Git, GNU coreutils, a C++ compiler, and the CUDA
development toolkit for GPU builds. Use a Terrane CLI with child process group
and signal support. `./run-host.trn` provisions Terrane's pinned Rust tools,
fetches llama.cpp at the tag in `llama.cpp-version.txt`, and rejects a source
checkout with the wrong HEAD or any local changes. Native CMake trees are
separate for each CUDA mode, tag, and resolved commit. The launcher runs
`terrane fetch server` to prepare locked dependencies for the service, then
builds and starts Cusco. Build outputs stay under `target/` and Terrane's
`server/.trn/` cache. The service build keys its executable on the executor
archive's content so native-only edits trigger relinking.
Set `CUSCO_GGML_CUDA=OFF` for an explicit CPU build without the CUDA toolkit,
or `CUSCO_CUDA_ARCHITECTURES` to override the default `61;70` GPU architectures.

### Resident KV branches

`CUSCO_RESIDENT_KV_BRANCHES` affects both the
launcher build and the running service. Unset (recommended), a CUDA build
includes paging and the service selects it only for compatible text slots.
At build time `0` selects a separate snapshot-only build directory; `1`
requires a CUDA build with paging. For an already-built service, `0` forces
snapshots without rebuilding, while `1` rejects incompatible loads rather
than falling back. CPU builds use snapshots. Resident execution requires
full offload to one GPU and a context size divisible by 256. With several
visible GPUs, bind the load to a specific card; an unbound load uses
snapshots even when every card meets the placement floor. Paging targets causal text
decoders with ordinary or mixed sliding-window KV; recurrent and hybrid state,
vision, and spilling branches to the host or disk are not supported.

The `sm_61` placement floor admits Pascal for **snapshot** execution. The
pre-Volta paged attention path is disabled: it changed a greedy token on
the GTX 1080 Ti against independent fresh prefill. Re-enable it only after
fixing the discrepancy and passing both aligned and unaligned branch proofs
on that card. Comparing two resident-generated answers is not sufficient.
Resident paging has been verified against fresh prefill only on `sm_70`.
Eligible models on Turing and newer GPUs use it automatically, but those
architectures are unverified. Until a passing result is recorded for your
architecture, run `CUSCO_GPU_DEVICE_ID=<index> tools/host-gate.sh branch-proof`
on the target card or set `CUSCO_RESIDENT_KV_BRANCHES=0` to use snapshots.
Single-GPU host acceptance runs the same oracle when paging is built.

In management status, `residency.models[].kv_slots` lists slots in index
order. `mode: snapshot` or `mode: resident` is the selected executor, not a
prediction from configuration. Occupancy and resident page counts reflect the
last completed scheduler step, including while the next step runs. The GPU
allocation breakdown is sampled at slot creation, after a dashboard read at
the next step, and on request completion or cleanup. Reading these figures
does not require an idle inference slot.

Each slot uses its configured KV context as a fixed pool of 64-token pages.
Children read the shared prefix in place, even when it ends partway through
a page. The first write after a fork starts a private page at row zero if the
tail is shared. Descendants retain the pages they read when a parent is
released. Switching branches does not restore a sequence snapshot. The server
rounds its publication interval **up** to a whole page in this mode.
Under pressure it discards idle leaf checkpoints before retrying the append;
live requests and the ancestors they need stay pinned.

Run `bash tools/branch-verify.sh MODEL.gguf 512 268435456 5` on the selected
GPU (`CUSCO_GPU_DEVICE_ID`) to compare fork correctness, resume latency, and
warm capacity with snapshots and stock sequence sharing. The third argument
is the **host archive** budget for the snapshot control; it is not extra GPU
capacity for either resident mode.
The stock shared-sequence control checks top-token agreement only; it does
not establish that its logits meet the numerical tolerances used for Cusco.
Model-free acceptance does not run the ignored CUDA shared-slot, resident-pressure,
or snapshot-handoff proofs. Run the relevant proof on hardware when changing
slot ownership, eviction, or handoff behavior.
Pass the exact fork position after the round count to compare alignment:
run with `4096 268435456 5 1024`, then `4096 268435456 5 1025` after the
model path. The capacity check retains the source, adds a 64-token private
tail to each child, and reports empty rows inside allocated pages separately
from rows in wholly free pages.

For pin reviews, run `python3 tools/llama-inventory.py > before.tsv` before
updating the pin and again afterward into `after.tsv`; compare with
`diff -u before.tsv after.tsv`. The tool reads the tagged Git objects from
the host checkout (`--checkout PATH` selects another local clone). No model,
build or GPU is required. Rows are upstream model factory entries, not every
GGUF name. A memory route lists possible constructors, not a prediction for
a specific file: the default selection uses recurrent/hybrid traits, sliding
window metadata and context mode. `kv-candidate` shortlists possible cache
layouts; it does not certify the model's actual graph, input mode, head
geometry or hardware target. Verify resident execution with the branch proof.

### Build cache

When `sccache` is on PATH, the launcher uses it for C, C++, CUDA, and Terrane's
cacheable Rust compilations. It starts a host daemon on a Unix socket accessible
to Terrane's isolated Cargo builds. Use this for trusted builds only: the
daemon runs compiler requests outside the sandbox. Set `TERRANE_SCCACHE=0`
to disable it. To inspect this daemon's statistics, run
`SCCACHE_SERVER_UDS="${SCCACHE_SERVER_UDS:-${XDG_RUNTIME_DIR:-$HOME/.cache}/cusco/sccache.sock}" sccache --show-stats`.

Cusco's native Cargo workspace deliberately inherits the surrounding Terrane
checkout's `rust-toolchain.toml`; run Cargo from Cusco or the checkout root.
The Terrane service uses `rust-toolchain = "pinned"`, so its Rust dependencies
compile with that Terrane version's exact stable compiler too. The host
launcher runs `terrane toolchain install`; production packaging copies the
already-built service. Nightly generates Rustdoc metadata, not the native service.

Run the launcher from the Cusco repository root. It passes `./data-dev/config.yaml`
to the service without changing its working directory or mounting `/data`. Relative
storage paths resolve from the config file's directory; absolute paths are unchanged.
`CUSCO_DATA_DIR` selects a different host directory. Install the
`sqlite3` CLI for the read-only compatibility check on an existing catalog.

**Migrating from the shell launcher?** Keep the original data directory and
its config intact. If its config or model records refer to `/data`, the
launcher refuses to start. Choose a fresh directory, copy the host example
there, then pull or re-import your models using host paths. The launcher does
not rewrite a Compose catalog. Do not run host and Compose against the same
database.
Keep the host development directory outside `/data`; the launcher reserves
that prefix for container paths, including model paths stored in the catalog.

```sh
mkdir -p data-dev
cp config.host.example.yaml data-dev/config.yaml  # first setup only
./run-host.trn
```

By default the script builds the service incrementally with the host Terrane
toolchain and native libraries described above. To skip compilation, set
`CUSCO_SERVICE_BIN` to a host-compatible executable with its shared libraries
available to the loader. Relative executable paths resolve from the caller's
working directory. Flags such as `--http-debug safe` are forwarded.
Export `CUSCO_BEARER_TOKEN` in the shell; Compose's `.env` and port mapping
are not applied. The host example binds only `127.0.0.1:11443`.

The daemon accepts `--config PATH` (default `/data/config.yaml`), `--http-debug
off|safe|full`, and `--help`. `cargo run -p cusco -- serve` has been removed.
SIGINT/SIGTERM stop admission and new connections, allow in-flight responses to
drain, and cancel remaining inference after `server.shutdown_grace_ms`. Set the
container/process supervisor's stop timeout longer than that grace period.
Ctrl+C, TERM, and terminal hangup request a graceful stop. The launcher waits
for the service to finish; its stdout and stderr are relayed to the terminal.
The daemon is noninteractive and receives EOF on stdin.

Cusco sets `SO_REUSEADDR` before binding. After the old daemon exits, a new
one can listen on the same address while closed HTTP connections are still
in `TIME_WAIT`; it cannot take over a live listener. On Linux the first
restart from a version that did not set this option can still need to wait
for those older sockets to expire.

To run the model-free HTTP suites individually, start in the Cusco root in
Bash. Both suites need the native executor libraries, even when the protocol
fixture supplies deterministic inference. The host helpers build the CPU
service, export the linker and loader paths, and select the pinned Python
environment with `uv`. Run the setup and tests in the same shell:

```bash
source tools/host-env.sh
cusco_host_cpu_build
cusco_host_python

python3 tools/test-hybrid-service.py "$CUSCO_SERVICE_BIN" -v
python3 server/tests/test_protocol_service.py -v
```

The hybrid suite starts the production service with temporary state and no
model. It checks the homepage, dashboard, health endpoint, authenticated API,
context creation and retrieval, startup policy, and SIGTERM exit. Model-backed inference
and GPU acceptance still use the separate gates above.

The protocol suite uses a feature-gated deterministic Rust engine. The driver
stages the fixture with the production controller sources under
`server/.trn/protocol-fixture`; it does not maintain a second route implementation.
After the same setup, run just the cache-key and unsupported-field regressions with:

```sh
python3 server/tests/test_protocol_service.py -v -k prompt_cache_key -k unknown_fields
```

Pass an existing fixture executable as the first argument to skip rebuilding.

Small temporary copies are acceptable when they keep Terrane straightforward.
Typed Serde and canonical socket-address formatting still need native bridges.
The anonymous-listener policy uses the projected address's loopback predicate.
The fragment-joining helper also retains a preallocated native buffer: its output
can span the request, and current source `+` lowering allocates a new buffer per
iteration. Revisit it when source append/builder operations can reuse that buffer.

No storage migration is part of this cutover: the existing SQLite and file-backed
stores remain authoritative. `dbkit` is deliberately not introduced until a
Terrane-owned storage feature needs it.

Unknown, missing, invalid, or unsupported-version configuration is rejected
before model execution starts. `CUSCO_BEARER_TOKEN` may supply the secret
without placing it in the configuration file. Anonymous serving is restricted
to loopback unless the explicit unsafe-public setting is enabled.

HTTP transport diagnostics have three levels selected with
`--http-debug <off|safe|full>` or `CUSCO_HTTP_DEBUG`. An explicit CLI value
overrides the environment; the default is `off`. `safe` writes correlated
JSON-line request, response, and streaming-chunk records to stderr without
buffering the response. It omits request headers, redacts every JSON string
value, preserves only JSON structure and non-string scalars, and omits
non-JSON or body data above 64 KiB. `full` records the complete URI (including
the query), request and response headers, and unredacted request/response body
frames; non-UTF-8 values are represented as hexadecimal. Full mode exposes
credentials and generated content and must be enabled only in a controlled
diagnostic environment. Traced responses include the correlation ID in
`x-request-id`.

If stderr writing fails, further diagnostic capture stops. Requests and graceful
draining continue; after shutdown, the service reports the saved diagnostic
failure through a non-zero process exit. This is deliberate for an explicitly
enabled diagnostic sink, not a claim that every request was captured.

The checked OpenAPI documents are served at `/openai/v1/openapi.json` and
`/cusco/v1/openapi.json`. OpenAI-compatible inference endpoints live under
`/openai/v1/*`. Cusco lifecycle and diagnostics endpoints live under
`/cusco/v1/*`, including an Ollama-compatible model-management profile under
`/cusco/v1/api/*`. The standalone `/ollama/*`, former unprefixed `/v1/*`, and
`/native/*` routes do not exist; the management profile intentionally does not
provide `/api/chat` or `/api/generate`.

For OpenWebUI, keep two connections configured:

- an OpenAI connection with base URL `http://HOST:PORT/openai/v1`, enabled for
  normal inference;
- an Ollama connection with base URL `http://HOST:PORT/cusco/v1`, normally
  disabled.

Enable the Ollama connection only while pulling, inspecting, copying, deleting,
or checking residency for models, then disable it and refresh OpenWebUI's model
list. Duplicate model entries may appear while both connections are enabled.
The Ollama-shaped endpoints are a management compatibility profile, not a
second inference API.

## Execution slots

`execution.slots` defaults to **1**. A slot is an independent native context,
not another copy of the model weights. `slots: 3` with `context_tokens: 32768`
requests three full 32,768-token windows on the same placement. Budget for
all three contexts and their working memory; Cusco does not divide one window
by three. `server.active_requests` still limits admission across the daemon.

The slot count is a maximum. At admission, Cusco can select fewer full
windows if the requested pool exceeds a budget. The scheduler uses the
admitted count, not the configured maximum; an explicit slot outside that
range is rejected. Slots already assigned to a model epoch do not silently
change meaning on reload.

Disk does not substitute for the RAM or VRAM needed to execute a request.
`storage_capacity` bounds checkpoint spill, not the size of the model library.
A 10 GiB budget with a 4 GiB spill reserve can admit two slots (8 GiB),
but not three (12 GiB), regardless of the size of the GGUF. The model must
still fit the relevant RAM and VRAM budgets. The console reports the budget
comparison when placement needs fewer slots or cannot fit one.

`require_competent: true` requires a full transformer-block offload budget,
GPU model and compute buffers, and KV allocated entirely on the GPU for
every slot. It is a placement check, not a trace of where each operation ran.
Host-mapped input weights and host work buffers still count toward the RAM
budget but do not by themselves disqualify a slot. This check applies to the
text model, not the image projector. CPU projection is allowed in either mode.
To prefer GPU projection for a particular model, add its canonical model ID
to `vision.projector_gpu_models` in `config.yaml`. The default is an empty list
(CPU projection); this preference does not change text placement.
GPU projection respects the CUDA compute capability 6.1 minimum and GPU
placement rules. Cusco uses CPU projection if the backend cannot unambiguously
select the eligible bound device (or the sole visible GPU without a binding),
or if projector initialization on that device fails.

When these slots use snapshots, they share one text-prefix cache for the
loaded model. A slot can restore a matching prefix published by another
slot, then generate on its own private branch. An exact hit can reuse the
saved next-token logits too. Restoring a snapshot copies state into the
destination context; it is not a zero-copy GPU page handoff. Image requests
neither read nor populate this cache.

For placement tests, set the top-level `slot_override_peers: ["127.0.0.1"]`
and send `X-Cusco-Slot: 1` on a Chat Completions or Responses request to
select the second slot. Omit the header for normal scheduling. The empty
default permits no overrides. Normal authentication and admission limits
still apply; a busy requested slot does not redirect the request elsewhere.
Only the direct TCP peer is checked, never `Forwarded` or `X-Forwarded-For`.
Allowlisting a reverse proxy therefore authorizes **all** requests it forwards
with this header: strip it there unless the downstream client is authorized.

To verify a cold load on slot 1 followed by a cache hit on slot 0, point
`CUSCO_TEST_MODEL` at the local Gemma GGUF and run
`python3 tools/test-execution-slots.py --snapshot-handoff` in the host test
environment. The proof checks the actual slot in scheduler diagnostics.

Cusco requires compute capability **6.1 (`sm_61`) or later** for CUDA
placement. Older CUDA cards and cards whose CUDA capability cannot be read
remain visible in the inventory but are disabled, even without operator
rules. `enabled: true` cannot override this floor. Meeting it makes a card
eligible for placement; it is not a claim that every model or kernel has
been verified on that architecture.

Use `gpu_overrides[].execution` for card defaults and
`gpu_overrides[].model_overrides` to tune particular canonical model IDs on
the matching card. Model rules change only the execution fields they set;
they do not allow or deny models. Placement restrictions (`enabled`,
`models.allow`, `models.deny`) and the card's `device_capacity` stay on the
GPU rule. The [operator template](../config.example.yaml) shows the syntax.
Across matching rules, GPU defaults are applied first, then model-specific
fields in declaration order. An alias for the same model gets the same slots.

To check one versus three slots with real HTTP clients, run this from the
Cusco checkout in Bash with the test Gemma model installed. The host helpers
set `CUSCO_SERVICE_BIN`, `LD_LIBRARY_PATH`, and the host Python venv; the
proof starts isolated servers and does not edit the development config.

```bash
source tools/host-env.sh
cusco_select_gpu required
cusco_host_build
cusco_host_python
python3 tools/test-execution-slots.py
```

For the resident pressure proof only, set `CUSCO_TEST_MODEL` to the local
text-only Gemma GGUF and run `CUSCO_RESIDENT_KV_BRANCHES=1 python3
tools/test-execution-slots.py --resident-pressure` against the default CUDA
build. This forces paging for the isolated test service, not subsequent
normal server launches. Two HTTP streams
share one 1,024-row slot. The proof compares their text to serial references,
checks scheduler decisions for actual interleaving, and repeats after unrelated
prompts displace cached rows. First-text latency includes HTTP and scheduling.

## Known limitations

- Resident GPU pages are shared between branches in the same slot, not
  between slots. Extra slots enable concurrency but do not promise a speedup.
- Vision accepts inline images, not remote URLs, file IDs, audio, or video.
- Hosted web search currently supports a SearXNG-compatible JSON backend only.
  Shell/container execution, page retrieval, file search, code interpretation,
  vector stores, and other server-executed tools are not available.
- Embeddings are not available until the executor exposes embedding output.
- Physical tier accounting does not yet correspond to independently movable
  native KV and recurrent-state blocks.
- Context records currently use whole-state JSON persistence rather than the
  SQLite catalog used for installed models and lifecycle operations.
- Native model/context allocation is measured for each immutable model,
  executor configuration, accelerator identity, and runtime provenance, then
  persisted in the SQLite catalog and reused for admission. The first load of a
  new profile still requires a conservative bootstrap reservation.

See the [design outline](outline.md) for the storage model and executor design.
