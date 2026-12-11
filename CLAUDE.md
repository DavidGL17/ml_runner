# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Two packages in one repo that share a JSON model format:

- **`ml_runner_exporter/`** (Python, Poetry, published to PyPI as `ml-runner-exporter`): converts ONNX models into the JSON format.
- **`src/`** (Rust crate `ml_runner`, published to crates.io): loads that JSON and runs inference. It's meant to be device agnostic and to run on embedded targets, with backends picked at compile time by Cargo feature.

Only `f32` models are supported. Python and Rust are versioned and released separately: tags `python_X.Y.Z` publish to PyPI (the tag must match `poetry version`), and tags `rust_X.Y.Z` publish to crates.io.

## Working notes (`claude_docs/`)

`claude_docs/` holds Claude's longer notes, kept between sessions. It is also Claude's memory for this repo: anything worth remembering across sessions (owner preferences and feedback, project facts, decisions) goes in a file here, committed through a PR like any other change, never in Claude's personal memory directory. Read the file that matches the task before starting, and update it (absolute dates, with the machine and features behind each number) when the work changes what it says:

- `claude_docs/benchmarking.md`: how to measure locally and on the Pis. Never use the owner's `~/ml-runner` on the Pis for ad-hoc runs. Local WSL numbers need interleaved A/B runs.
- `claude_docs/performance.md`: current per-model numbers (x86, Pi 4, Pi 3), where the time goes, and kernel findings (what was tried, what helped, what didn't).
- `claude_docs/decisions.md`: the reasons behind design choices (base64-only weights, `parallel` design, exporter-side fusion, no `gemm` crate, and others).
- `claude_docs/open_work.md`: what's next, ranked by expected payoff.
- `claude_docs/preferences.md`: how the owner wants Claude to work (e.g. no stacked PRs, markdown style). Read it at the start of every session; add new feedback there.
- `claude_docs/scripts/`: `bench_local.sh` and `pi_bench.sh`.

## Workflow (issues → branches → PRs)

Development goes through GitHub issues and pull requests on `DavidGL17/ml_runner`, using the `gh` CLI (already authenticated).

- **Issues.** Either the owner writes one, or we discuss a change in session and Claude drafts it (`/issue`). An issue holds: context/motivation, the proposed approach, acceptance criteria, and the files likely touched. Show the draft to the owner before running `gh issue create`. Labels: `bug`, `enhancement`, `documentation`, `performance` (create a missing one with `gh api -X POST repos/DavidGL17/ml_runner/labels -f name=<label>`; the installed gh 2.4 has no `gh label`).
- **Tackling an issue** (`/tackle <n>`): read it with `gh issue view <n> --comments`. If something is ambiguous, ask in session (or comment on the issue) before coding. Branch off an up-to-date `master` as `issue-<n>-<short-slug>`. Never commit or push to `master` directly.
- **Before pushing**, run the checks CI runs for what changed:
  - Rust: `cargo test -F <f>` for each of `default`, `simd`, `blas`, `simd,parallel` (the CI matrix), plus `cargo clippy` if it's installed.
  - Python: `./lint.sh` and, if fixtures/exporter behaviour changed, regenerate the affected fixtures and rerun the Rust tests.
  - Update `claude_docs/`, README support tables, and `docs/compatibility.md` when the change affects them.
  - Add user-visible changes to the "Unreleased" section of `CHANGELOG.md` (crate and exporter have separate sections).
- **PRs.** Push the branch and `gh pr create --base master`. The body has: a summary, what changed, how it was tested (actual commands and results), and `Closes #<n>`. One issue per PR. Claude never merges PRs and never closes issues by hand; the owner reviews and merges.
- **Review feedback.** When asked to address review on a PR, read it with `gh pr view <n> --comments` and `gh api repos/DavidGL17/ml_runner/pulls/<n>/comments`, push fixes to the same branch, and reply to what was addressed.
- **Releases** (version bumps, `python_X.Y.Z` / `rust_X.Y.Z` tags) are the owner's call; don't tag or bump versions unless the issue says so.

## Commands

Rust:
```sh
cargo build                      # default (scalar/ndarray) backend
cargo build -F simd              # SIMD backend via the `wide` crate
cargo build -F blas              # needs system OpenBLAS + pkg-config (apt: libopenblas-dev pkg-config)
cargo build -F simd,parallel     # `parallel` (rayon) combines with any backend: splits big conv GEMMs / matvecs by output row
cargo test -F <default|simd|blas>  # CI runs each feature separately; `cargo test --all-features` also works
cargo test --test linear_model_tests run_dense_simple_model   # a single integration test
cargo test --lib model::tests::test_validate_shapes_ok        # a single unit test
cargo run -r -F simd -- <model.json> [iterations] [report.json]  # benchmark binary (src/main.rs)
cargo run -r -F simd -- --profile <model.json> [iterations]      # adds a per-node / per-layer-type timing table
```

Python:
```sh
poetry install
./lint.sh                        # ruff check + mypy (same checks as CI)
poetry run ml-runner-export model.onnx -o model.json   # the packaged CLI (ml_runner_exporter/cli.py); main.py is a repo-local wrapper
poetry run python export_fixtures.py [name ...]   # regenerates tests/fixtures/*.json (all, or only the named ones; each run draws new random data)
poetry run python benchmark.py             # PyTorch vs Rust (every feature), optionally on SSH devices; config in benchmark_config.json
```

The exporter's runtime deps are only `onnx` and `numpy` (Python >= 3.11). torch and onnxruntime are dev-only, for fixtures and `benchmark.py`, so `ml_runner_exporter/` must not import them. CI's `install` job checks the built wheel on 3.11 with the oldest allowed onnx/numpy. Ruff runs with `select = ["ALL"]`, and mypy is strict (`disallow_untyped_defs`, etc.) on `ml_runner_exporter`. `export_fixtures.py`, `main.py`, `python_fixtures/` and notebooks are excluded from linting.

## Architecture

### JSON model format (the contract between both sides)
A model is `{format_version, inputs: [IoSpec], outputs: [IoSpec], nodes: [Node]}`. `format_version` (exporter `model.py::FORMAT_VERSION`, crate `model::FORMAT_VERSION`, kept equal) goes up whenever the exporter writes something an older crate would misread or ignore; the crate rejects newer versions. Each node has `id`, `inputs`/`outputs` (tensor names; outputs are positional, with `""` marking an unused slot), and the layer fields flattened in, tagged by `"type"` (`"dense"`, `"conv2d"`, `"lstm"`, ...). On the Rust side, `TensorShape` is `Flat`, `D2` or `D3` (ranks 1 to 3 only). The batch dimension is dropped. `conv2d` has a symmetric `padding` and an optional per-side `pads: [top, left, bottom, right]` that overrides it. The exporter writes `pads` only for asymmetric padding. Float arrays (weights, biases, constants) are base64 strings of little-endian f32 bytes; number lists are rejected. Each such Rust field has `#[serde(with = "crate::weights::f32_vec")]` (or `f32_vecs`), and new float-array fields need it too (hand-written test JSON must use base64 as well). In the exporter, `to_dict` returns float32 ndarrays (`utils.float_array`) and `encode_float_arrays` converts them at the end of `export_onnx`.

### Rust runtime
- `src/layers.rs`: the `define_layers!` macro generates the serde-tagged `Layer` enum along with its `input_shape`/`output_shape` dispatch. `forward` is written by hand because `Add`, `Mul` and `Concat` can take several inputs and `Gru` takes an optional initial hidden state as `inputs[1]`. Every other layer reads `inputs[0]`. `output_shapes`/`forward_all` are hand-written too: `Rnn`/`Gru`/`Lstm` have extra outputs after their primary one (final hidden state `h_n`, then LSTM's final cell state `c_n`); every other layer has exactly one output.
- `src/model.rs`: `Model::forward` runs the nodes in order over a `HashMap<&str, Tensor>` environment, so the nodes must already be topologically sorted. It frees each tensor after its last reader, and when a node is the last reader of its first input and `Layer::supports_owned_input` is true (activation, Add, Mul, Identity, Flatten/Squeeze/Unsqueeze/Reshape), it hands that tensor over by value to `Layer::forward_owned` so the layer works in place. `forward_profiled` also returns per-node timings. `validate_shapes` checks the graph using only the declared shapes. `max_inputs` must stay in sync with `Layer::forward` (and with `_max_data_inputs` in the exporter). Likewise, `Layer::output_shapes` must stay in sync with `_rust_output_names` in the exporter.
- `src/tensor.rs`: `Tensor` wraps `ndarray::ArrayD<f32>`. `lib.rs` re-exports `Model`, `Tensor`, `TensorShape` and `IoSpec` at the crate root, and its crate docs hold a doctest that the README's Rust example mirrors (keep them in sync). `docs/compatibility.md` lists which exporter/crate versions go together; update it, and the README's one-row table, on each release.
- Each layer has its own module directory: `layer.rs` holds the struct and its declared shapes. Compute-heavy layers (linear, maxpool, add) also have `scalar.rs` (`#[cfg(not(feature = "simd"))]`, which uses ndarray and goes through BLAS when `blas` is on) and `simd.rs` (`#[cfg(feature = "simd")]`, which skips ndarray's dot/BLAS). Exactly one of the two gets compiled. `linear/simd.rs` uses NEON intrinsics on aarch64 and `wide` everywhere else. Conv is the exception: `conv/gemm.rs` (im2col + `.dot()`) is used with every feature, because it beat the direct SIMD kernel on both x86 and a Pi 4. The recurrent layers share `rnn/forward.rs` too: each gate's input projection is computed for the whole sequence up front (one `.dot()` GEMM, or per-step matvecs for sequences of at most `GEMM_MIN_SEQ_LEN` steps), with both biases folded in, and only the per-step `W_h . h` matvec switches backend (`general_mat_vec_mul` by default, `linear::dense_forward` with `simd`). Sigmoid, tanh and softmax's exp use the branch-free, auto-vectorisable versions in `activation/math.rs` (~1e-7 error), not libm. Simple tensor ops only have `layer.rs`.
- `.cargo/config.toml` builds with `-C target-cpu=native` (repo-local only, not part of the published crate), and `[profile.release]` uses fat LTO with one codegen unit. Without native flags x86_64 is SSE2-only, so `wide::f32x8` is two 128-bit halves; with AVX it is one register, so kernels need several independent accumulators to avoid a serial FMA chain.
- `src/parallel.rs`: `for_row_chunks` splits a kernel's output rows across a crate-owned rayon pool (`min(CPUs, 4)` threads, or `RAYON_NUM_THREADS`) when the `parallel` feature is on and the work is at least 2^24 multiply-adds; otherwise it runs inline. Conv's GEMM and `linear::matvec_bias` (dense layers, and convs with a single output position) go through it.
- `build.rs` exists only for `blas`. It re-emits the OpenBLAS linker flags directly onto the `ml_runner` bin target, because Cargo's propagation of those flags doesn't reach the bin's link step.

### Python exporter
- `onnx_exporter.export_onnx`: loads the model, runs ONNX shape inference, then repeats several constant-folding passes (`_resolve_constant_*`) until nothing changes. Folded nodes are skipped. Each remaining node is then parsed into a `LayerParser`.
- `node_dispatch.py`: maps ONNX op types to `*LayerParser` classes (`layers/` for the main layers, `layers/onnx/` for ONNX tensor ops). Each parser's `to_dict()` has to match the matching Rust struct's serde fields.
- `graph_passes.py` runs on the finished node list: `drop_noop_relabels` removes Identity/Squeeze/Unsqueeze/Reshape/Flatten nodes whose Rust input and output shapes match (rewiring readers), then `fuse_activations` folds a relu/sigmoid/tanh into the dense/conv2d/add producing its input (the Rust structs' optional `activation` field) when the activation is that output's only reader.
- `NodeContext.rust_dims` tracks the shape each tensor actually has on the Rust side, which differs from the ONNX shape (for example once the batch dimension is dropped or after recurrent outputs). Recurrent outputs are registered with `phantom_axes` (ONNX's size-1 num_directions/batch axes that don't exist in Rust). Squeeze, Gather, Reshape and the elementwise ops (Add, Mul, activations, Identity, via `_propagate_elementwise`) carry that entry forward, and a Gather along a phantom axis is emitted as an Identity.

### Adding a layer end-to-end
1. Add a Python parser in `ml_runner_exporter/layers/` and register it in `node_dispatch.py`.
2. Add a Rust module (`layer.rs`, plus `scalar.rs`/`simd.rs` if it needs them). Add it to `mod` in `lib.rs` and as a `define_layers!` entry and `forward` arm in `layers.rs`.
3. Add a fixture model in `python_fixtures/` and an entry in the `fixtures` list in `export_fixtures.py`, then regenerate the fixtures.
4. Add an integration test in `tests/*_model_tests.rs` using `FixtureModelInput::load_json(...)` and `assert_abs_diff_eq!` (epsilon `1e-4`).
5. Update the support tables in README.md.

### Tests
The integration tests in `tests/` load `tests/fixtures/*.json`. A single-input/single-output fixture holds `{model, test_input, test_output}`, where the inputs and outputs are flat row-major arrays and the reference output comes from PyTorch or onnxruntime. A fixture with several inputs or outputs holds `test_inputs` / `test_outputs` maps keyed by tensor name instead (in `export_fixtures.py`, give `input_shape` as a dict of name to shape). In `tests/test_utils.rs`, `run()` / `test_output()` are for single-output fixtures, and `run_all()` / `assert_outputs_match()` work for any fixture.
