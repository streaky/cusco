# GPU KV block paths

Can Cusco tell llama.cpp **which GPU pages form a model context**, rather than restoring a contiguous sequence snapshot? On Gemma 4 E2B, yes. Two branches can read the same physical trunk and write separate tails. In a separate long-context test, stock CUDA attention with page-table addressing produced **bit-identical logits to stock** even when its pages were shuffled across a 4× larger region. This is a native experiment, not a daemon feature.

## What is a path?

A path lists GPU page IDs **in token order, not address order**. In the [branch proof](proof.cpp), A binds `[6, 2, 8]` and B binds `[6, 2, 4]`. With eight-token pages, both read tokens 0–15 from pages 6 and 2; A writes its continuation to page 8, B to page 4. Only A owns the trunk by llama.cpp sequence ID. B must see those rows through its supplied path, without replaying or copying the trunk. Each branch must agree with its independent same-layout stock reference within the proof's absolute-plus-relative tolerance and have the same top token. The observed maximum error across 48 positions × 262,144 logits was zero; this proof does not require bit equality.

These are groups of addressable KV cells, **not** Cusco's `publication_interval_tokens`. That setting controls when the production executor attempts to save a sequence snapshot. Here, storage is already resident; the problem is how attention finds it. Nothing is evicted to host RAM.

## What it costs

Tesla PG500-216 (Volta, sm_70), Gemma 4 E2B IT Q3_K_M, F16 KV, pinned llama.cpp `b10273`. The [optimized reader](stock-reader.cu) keeps stock's attention arithmetic and logical mask, translating global K/V reads through 64-token pages. Even the identity mapping goes through the lookup. Each trial prefills fixed tokens in batches of 256, then decodes 32 fixed tokens one at a time. Timings are native, synchronized at phase boundaries, with CUDA graphs disabled in both arms. Values are medians of four rotated rounds per layout and length.

| KV layout | 1K prefill (ms) | 1K decode (ms/token) | 4K prefill (ms) | 4K decode (ms/token) |
|---|---:|---:|---:|---:|
| Stock (unbound) | 234.7 | 9.08 | 1,085.8 | 8.98 |
| Page table, packed in order | 236.2 | 9.16 | 1,081.1 | 9.14 |
| Pages shuffled, compact | 236.2 | 9.17 | 1,082.8 | 9.15 |
| Pages shuffled, 4× address span | 236.4 | 9.17 | 1,084.6 | 9.16 |

At 4K the packed, bound path cost about **0.16 ms/token** over the unbound stock path in the same private libraries. Scattering those pages across 4× the space added only **another 0.02 ms/token**. Don't read the slightly lower prefill medians as a speedup. Bound timings include host checks absent from stock: for each ubatch, both caches walk the logical prefix and scan their full cell capacity. The scan costs the same across bound layouts, but these timings do not separate host validation from GPU page lookup.

The [driver](reader-bench.cpp) checks that mapped calls reached all 35 attention layers, then compares the **entire vocabulary** at the last prefill and decode positions: 32 trials, 60 bit-for-bit comparisons passed. This measures the native path, not time to resume a branch through Cusco or how many branches fit under memory pressure.

## Why the reader matters

- **Choosing the right rows is not the same as skipping the holes.** The first implementation used caller-selected writes and a stock attention mask over the occupied physical span. At 4K, packed prefill took 1,057 ms; placing successive pages every fourth page took 1,671 ms. With just one hole halfway through the trunk, 64 empty rows cost 12 ms, while 4,096 empty rows cost 193 ms. Changing the page size from 16 to 256 tokens at *fixed physical rows* changed median prefill by less than 0.03%. The expensive variable was the span, not simply having a page table.
- **Reading only live pages removed most of the placement penalty.** The [first direct reader](reader.cu) took 1,528 ms packed versus 1,538 ms sparse at 4K. It matched its own output across placements but missed the preset decode-logit tolerance against stock. Its benchmark reports that failure rather than treating agreement on the top token as parity.
- **Keep the stock math; don't benchmark the proof machinery by accident.** The [private stock-kernel adapter](stock_reader.py) changes where K/V loads come from, not the order of attention reductions. It restored exact stock logits, but sparse decode initially measured 13.14 ms/token. The [residency check](placement.inc) was asking CUDA for the same device properties for each K and V tensor on every step. Caching the immutable device type, while retaining the tensor and path checks, produced the timings above.
- **Compare sharing with sharing.** In the original masked-span fork benchmark, making B ready with a 64-token private suffix after a 4K trunk took 52 ms packed, versus 1,512 ms to replay the trunk. Stock llama.cpp's own resident sequence sharing did it in 49 ms. The replay saving is not unique to Cusco; the additional capability here is caller control over physical placement.

## Reproduce

Run from the Cusco checkout on Linux with a CUDA-enabled `./run-host.trn --build-only` host build, CMake/Ninja, `patch`, Python 3, and a local Gemma GGUF. The [runner](run.py) reuses the compiler recorded in the host build's Ninja recipe; it does not look up `nvcc` on `PATH`. It uses the clean pinned llama.cpp checkout and existing objects to relink private libraries in a temporary directory, without replacing the service libraries. The optimized reader targets the pinned Volta/Gemma kernels, not arbitrary GPUs or model shapes.

```sh
export CUDA_VISIBLE_DEVICES=0
./run-host.trn --build-only
model=/path/to/gemma-4-E2B-it-Q3_K_M.gguf
runner=native/experiments/block-path/run.py
python3 "$runner" "$model"                 # Two branches, shared physical trunk
python3 "$runner" --stock-reader "$model"  # Optimized reader: stock parity and timings
```

For the comparisons that led to the optimized reader, use the same runner and model with `--benchmark` (stock sharing/replay vs. spaced pages), `--page-sweep` (same rows, different page sizes), `--gap-sweep` (one midpoint hole of varying width), or `--reader-benchmark` (first direct reader; known stock-parity failure on decode). The runner prints timing and correctness records; redirect stdout and stderr to retain a run. Raw measurement logs are local artifacts, not distributed fixtures.

### Measurement provenance

The quoted runs were made on 2026-11-30 while the experiments were under development. The branch proof was captured in `27f9ddd`; the later modes and final measured source were committed together in `456ff09`. In particular, the **before-cache** measurement was an intermediate working tree, not a separate commit. To repeat a row, use `python3 "$runner" MODE "$model"` with the mode below (omit `MODE` for the branch proof). The last column identifies the local run under `results/`.

| Measurement | Mode | Run |
|---|---|---|
| Branch visibility and observed zero error | default | `block-path-dfPpY3/proof.log` |
| Spacing, warm fork and replay | `--benchmark` | `block-cost-Dr0oBs/measure.log` |
| Fixed physical rows, different page sizes | `--page-sweep` | `page-sweep-DVFjiS/run.log` |
| One gap at the midpoint | `--gap-sweep` | `gap-sweep-ciyu1a/run.log` |
| First direct reader, including failed stock parity | `--reader-benchmark` | `paged-reader-Zah6yH/run.log` |
| Stock kernels before device-type caching | `--stock-reader` | `stock-reader-clN3jZ/run.log` |
| Stock kernels after caching (headline table) | `--stock-reader` | `stock-device-cache-z5QpIK/run.log` |

The patched reader indexes full backing allocations beyond the logical tensor view. A production integration would need an operation that exposes page-table dependencies to the scheduler; this private patch does not establish those semantics.

The [block-tree design outline](../../../docs/outline.md#proposed-first-proof-bind-an-intact-path-through-a-shared-block-tree) describes the larger goal. A production allocator, branch switching through the scheduler under a fixed VRAM budget, and host spill/restore are outside this experiment.
