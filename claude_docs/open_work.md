# Open work

State as of 2026-12-11. Roadmap steps 1–7 are closed (step 7 on 2026-12-11: the Pi dense kernel shipped; conv on ARM and int8 live on below as items 1 and 2)

## Next performance work, by expected payoff

1. **Conv GEMM on ARM.** On the Pis `blas` is ~1.7x faster than the default
   matrixmultiply path on every conv model (Pi 4 ResNet18Cifar 97 vs 168 ms).
   Options: pre-pack conv weights once at load into the GEMM's panel layout;
   a NEON micro-kernel; Winograd F(2x2, 3x3) for the 3x3 stride-1 convs that
   dominate ResNet18Cifar. Measure on the Pi 4 first; x86 wins have not
   transferred (see the `gemm` crate note in `performance.md`).
2. **Weight quantization (int8).** Would cut GatedMLP's memory traffic 4x,
   which is its bottleneck. Large: touches the exporter, the JSON format and
   every compute layer. Needs a design decision from the owner first.
3. **Exporter-side packed RNN weights** and LSTM initial state from data flow
   (only constant-zero initial states are supported now).
4. **Run independent nodes at the same time** (requested by the owner,
   2026-11-29). Today `parallel` only splits work *inside* one layer
   (`parallel.rs`), and `Model::forward` runs nodes strictly one after another.
   Many graphs have branches that don't depend on each other:
   - GatedMLP: each `values.N` / `gates.N` dense pair reads the same input.
     Its 1024x1024 layers are under the 2^24 threshold, so today they get no
     threading at all.
   - SqueezeNetLite: the expand 1x1 and expand 3x3 convs of each fire module.
   - ResNet18Cifar: the shortcut 1x1 conv next to the main 3x3 path in each
     downsampling block.

   Rough design:
   - At load time, group the nodes into dependency levels: each node goes one
     level above the deepest node it reads from.
   - Run each level's nodes concurrently on the crate pool (`rayon::scope` /
     `join`). Nested intra-layer splitting on the same pool is fine, since
     rayon's work stealing handles it.
   - Gate it behind the `parallel` feature, and only fan out when a level has
     enough total work (the same kind of threshold as `MIN_PARALLEL_WORK`).
     Otherwise small models just pay thread overhead.

   Points to handle:
   - The executor's `env: HashMap<&str, Tensor>` is mutated per node. Each
     level needs to read its inputs shared, collect the outputs, then insert
     them and free dead tensors once the level is done.
   - The `forward_owned` move-in is only safe when no other node in the same
     level reads that tensor. "Last reader" has to mean "last level that
     reads it", and the node must be its only reader within that level.
   - Measure on the Pi 4 and the Pi 3. With 4 cores shared between levels and
     intra-layer chunks, the gains may only show on GatedMLP and
     SqueezeNetLite.

## Smaller items

- **`src/main.rs` re-declares every module** (`mod layers; mod model; ...`)
  instead of `use ml_runner::...`, so the crate is compiled twice (lib + bin)
  and each new module must be added in both places (found in #3, 2026-12-11).
  The bin uses some private items (e.g. layer type names for `--profile`), so
  switching needs a small public accessor or a `#[doc(hidden)]` export.

Older items: Fixed on 2026-12-11: the clippy warnings, asymmetric conv
padding (`Conv2DLayer.pads`) and multi-input/multi-output test fixtures.
CI still doesn't run clippy.

## Exporter coverage gaps (found while writing the README table, 2026-12-11)

Each one stops the export with a `ValueError` today. Roughly by how often
real models hit them:

- **Grouped / depthwise conv** (`group > 1`): MobileNet, EfficientNet and
  most efficient CNNs for small boards need it. The most valuable addition
  for the embedded audience.
- **Unfolded `BatchNormalization`** (see the examples follow-up above).
- **Bidirectional RNN/GRU/LSTM** (`direction="bidirectional"`), common in
  audio/text classifiers.
- **Pooling with `ceil_mode=1`**, non-square kernels and per-axis strides
  (conv and pools).
- **Dilated conv** (audio / segmentation models).
- **Global pooling ops** (`GlobalAveragePool`, `GlobalMaxPool`): PyTorch's
  `AdaptiveAvgPool2d(1)` exports to `GlobalAveragePool`; the benchmark
  models work around it with a kernel-matched conv or `AvgPool`.

## Adoption and documentation (planned 2026-12-11)

Done on 2026-12-11 (not yet released): working README/doctest example, crate
docs and root re-exports (`ml_runner::{Model, Tensor, TensorShape, IoSpec}`),
`ml-runner-export` CLI, exporter deps cut to `onnx` + `numpy` (torch and
onnxruntime are dev-only), Python >= 3.11 (checked: all 47 fixture models
export byte-identically on 3.11 / onnx 1.16 / numpy 1.26 and 3.14 / onnx
1.23), CI `install` job, `docs/compatibility.md`, absolute README links.

The owner picks from these, roughly by payoff:

1. **Release:** crate 2.0.0 and exporter 1.3.0 published 2026-12-11 (tags
   `rust_2.0.0`, `python_1.3.0`). Follow-up: #18, have the publish jobs create
   a GitHub Release from the CHANGELOG section (and check the Rust tag against
   `Cargo.toml`); then backfill releases for 2.0.0 / 1.3.0.
2. **Make format mismatches loud:** done in #4 (2026-12-11), `format_version`
   = 2. Follow-up: the exporter has no Python unit tests at all (only the
   Rust fixture tests exercise it); a small pytest suite for `graph_passes`,
   `rust_dims` tracking and `format_version` would catch regressions without
   regenerating fixtures.
3. **README second pass:** done in #6 (2026-12-11). MSRV checked with
   `cargo +1.88 check --all-targets` on every feature set: it is **1.88**, not
   1.85 as the edition suggests (`slice::as_chunks` in `weights.rs` is 1.88,
   `is_multiple_of` in `parallel.rs` is 1.87). Follow-ups: a CI job that
   builds with the MSRV toolchain so it can't drift silently; the README's
   comparison with tract has no numbers behind it (benchmarking tract on the
   Pi 4 with the same models would make it concrete).
4. **Benchmarks page:** done in #7 (2026-12-11), now `docs/benchmarks.md`,
   with text tables generated from `benchmark_results/1.4_results.json`.
   Follow-ups: refresh it for the 2.0 release (Pi runs; the 2026-11-29 run
   predates the final NEON dense kernel, which shipped in 1.4.0, so the Pi
   dense numbers on the page are pessimistic); have
   `benchmark.py --print-result` emit the same per-device tables so the page
   can be regenerated instead of hand-edited; the module docstring of
   `benchmark.py` still describes a `--device` flag that no longer exists.
5. **Package metadata:** done in #8 (2026-12-11), plus a package clean-up:
   the crate used to ship `.claude/skills/`, `.cargo/config.toml` and 740 KB
   of `img/*.png`; serde moved off the yanked 1.0.229. Still owner-only:
   GitHub repo description, topics and social preview image. Follow-up: the
   local Poetry is 1.5.1, too old to know the 3.13/3.14 classifiers
   (`poetry check` fails locally, CI uses a current Poetry).
6. **Examples:** done in #5 (2026-12-11): `examples/run_model.rs`,
   `examples/onnx_to_rust/`, `examples/pytorch_to_rust/`. Follow-ups found
   while writing them:
   - **torch.export-based ONNX (`dynamo=True`) is untested.** It is PyTorch's
     default since 2.9, and the TorchScript path (`dynamo=False`, used by
     `export_fixtures.py` and the example) warns that it is deprecated. Needs
     `onnxscript` as a dev dependency, then a run of every fixture model
     through the new exporter. The output differs (e.g. BatchNorm is not
     folded into conv, different op patterns), so expect gaps.
   - **No `BatchNormalization` parser.** It only works today because the
     TorchScript exporter folds BN into the preceding conv in eval mode. A BN
     that isn't folded (after a Linear, `dynamo=True` output, other
     frameworks) fails with "Unsupported layer type". Folding it in the
     exporter (into the previous conv/dense, else a per-channel affine op)
     would cover it.
7. **Error type:** done in #3 (2026-12-11), ships in crate 2.0.0. Follow-up:
   the ~90 `unwrap`/`expect`/`panic!` inside layer kernels still panic on
   malformed models that skip `validate_shapes` (e.g. weight vectors whose
   length doesn't match `input_size * output_size`). Validating weight
   lengths at load time would make "valid JSON → no panic" hold.
8. **Project files:** done in #9 (2026-12-11): `CHANGELOG.md` (backfilled
   from the tags), `CONTRIBUTING.md`, issue forms in `.github/ISSUE_TEMPLATE/`.
   Keep the CHANGELOG's "Unreleased" sections up to date in each PR.
9. **`no_std` study** (a stated goal): what blocks it (`HashMap`,
   `serde_json`, `ndarray` without std, `std::time` in profiling, rayon) and
   what an `alloc`-only build would look like. Design note first.
10. **Promotion,** after items 1 to 4: arewelearningyet.com PR, awesome-rust,
   "Crate of the Week" thread, r/rust, r/embedded, r/raspberry_pi, and a
   blog post on the Pi kernel work (possibly a Show HN).

