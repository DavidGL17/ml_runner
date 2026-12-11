# Design decisions

Newest first. Each entry: what was decided, why, and what it rules out.

## 2026-12-11: GitHub Releases created by the publish jobs (#18)
After publishing, each publish job runs `gh release create <tag> --verify-tag`
with the notes from `.github/scripts/changelog_section.py <crate|exporter>
<version>` (the `### <version>` entry of that package's CHANGELOG section).
The notes are extracted *before* publishing, so a missing entry stops the
release with nothing published. `gh` (preinstalled on the runners) rather
than a release action, to avoid another third-party dependency. Crate
releases are marked latest, exporter releases `--latest=false`, so the repo's
"latest release" is always the crate. The Rust job also checks the tag
against `Cargo.toml` (the Python job already checked `poetry version`).

## 2026-12-11: `format_version` instead of `deny_unknown_fields` (#4)
The model JSON carries a top-level `format_version` (exporter
`ml_runner_exporter/model.py::FORMAT_VERSION`, crate `FORMAT_VERSION` in
`src/model.rs`; keep them equal). `from_json` and `validate_shapes` reject
versions outside `1..=FORMAT_VERSION`; a missing field is version 1 (exporter
1.2.0 output). **Rule:** bump it whenever the exporter writes something an
older crate would misread or ignore; an additive field the crate may safely
ignore doesn't need a bump. `#[serde(deny_unknown_fields)]` was rejected:
serde doesn't support it together with `#[serde(flatten)]`, which `Node`
uses for the layer fields, and it would turn harmless additions into hard
failures. Fixtures got the field added in place (not regenerated) to keep
their data unchanged.

## 2026-12-11: typed `ml_runner::Error`, hand-written, crate 2.0 (#3)
Public fallible calls return `ml_runner::Error` (`src/error.rs`) instead of
`String` / `serde_json::Error`. It is `#[non_exhaustive]` so variants can be
added in minor releases. `Display`/`Error`/`From` are written by hand rather
than with `thiserror`, to keep the dependency set small for embedded targets.
Breaking, so it ships as 2.0.0 rather than adding deprecated `try_*` twins.
Input/output shape mismatches in `forward` used to `assert!` (panic); they now
return `Error::InputShape` / `Error::OutputShape`. Panics inside layer kernels
are unchanged: they rely on `validate_shapes` having run.

## 2026-11-29: NEON dense picks rows per pass by matrix size
One row per pass for weight matrices of 512 KB or more, 4 rows otherwise. See
`performance.md` for the measurements. A runtime env switch was used only for
the experiment and removed.

## 2026-11-29: no `gemm` crate
Faster on x86 only, slower on the Pi 4 (the main target), and +21 crates.
Revisit only with a Pi-side win, and then as an optional feature.

## 2026-11 (roadmap step 6): weights are base64 only
Float arrays (weights, biases, constants) are base64 strings of little-endian
f32 bytes. The owner explicitly asked that number lists **not** stay
supported: Rust rejects them, the exporter has no list option, and every
fixture uses base64. Consequences:
- JSON from older exporters must be re-exported; the format needs ml_runner
  ≥ 1.4 (1.4.0 unreleased as of 2026-11-29, last tag `rust_1.3.0`).
- Hand-written test JSON must use base64 too (`weights::encode_base64`, or
  `"AACAPw=="` = `[1.0]`).
- The decoder is hand-written (no `base64` crate) to keep dependencies small
  for embedded targets.

## 2026-11 (roadmap step 5): `parallel` is an opt-in feature with its own pool
rayon is optional (`parallel` feature) so embedded builds stay single-threaded
and dependency-light. The pool is crate-owned (`OnceLock<ThreadPool>`), sized
`RAYON_NUM_THREADS` or min(CPUs, 4), so it doesn't fight an application's
global rayon pool. Threshold 2^24 MACs per layer: below that, thread hand-off
costs more than it saves.

## 2026-11 (roadmap step 4): fusion happens in the exporter
`graph_passes.py` folds relu/sigmoid/tanh into the preceding dense/conv2d/add
(the Rust struct's optional `activation` field) and drops relabel nodes whose
Rust shapes are equal. Doing it in the exporter keeps the Rust runtime a plain
in-order executor. Softmax is never fused (not elementwise). A producer whose
output is a graph output, or has other readers, is not fused.

## 2026-11 (roadmap step 3): RNN input projection hoisted, biases folded
Each gate's `W_x · x_t` for all steps is one GEMM up front (per-step matvecs
when the sequence has at most `GEMM_MIN_SEQ_LEN` = 8 steps), with both biases
folded in. For GRU, `b_hn` must stay inside `r * (W_hn·h + b_hn)`, so it is not
folded. Packing the gates into one matrix was planned but skipped: folding
gave the win without changing the JSON layout.

## 2026-11 (roadmap step 1): native CPU flags are repo-local
`.cargo/config.toml` sets `-C target-cpu=native`. It is not shipped in the
crate (excluded in `Cargo.toml` since #8, 2026-12-11; before that it was in
the package but had no effect on dependents since crates.io users build for their own targets), and `benchmark.py` rsyncs
it to the Pis so they build for their own CPU too.

## Conv uses im2col + GEMM on every backend (older)
It beat the direct SIMD kernel on both x86 and the Pi 4, so there is no
`conv/simd.rs`. Convs with a single output position (`out_h * out_w == 1`)
take a matvec path instead.
