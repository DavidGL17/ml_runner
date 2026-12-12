# Contributing

Thanks for helping. Bug reports, op requests and pull requests are all welcome. For anything bigger than a small fix, open an issue first so we can agree on the approach.

## Repository layout

The repository holds two packages that share a JSON model format:

- `ml_runner_exporter/` (Python, published to PyPI as `ml-runner-exporter`) converts ONNX models to the JSON format.
- `src/` (Rust, published to crates.io as `ml_runner`) loads that JSON and runs inference.

Other directories: `tests/` (Rust integration tests and their JSON fixtures; `tests/exporter/` holds the exporter's pytest suite), `python_fixtures/` and `export_fixtures.py` (the PyTorch / ONNX models the fixtures are generated from), `examples/`, `docs/`, and `benchmark.py` with `benchmark_results/`.

## Setup

```sh
# Rust: a toolchain >= 1.88
cargo build

# Optional, for the `blas` feature (Debian/Ubuntu):
sudo apt install libopenblas-dev pkg-config

# Python >= 3.11 with Poetry
poetry install
```

## Checks to run before a pull request

These are what CI runs:

```sh
cargo test -F default
cargo test -F simd
cargo test -F blas            # needs OpenBLAS
cargo test -F simd,parallel
cargo clippy --all-targets -F simd,parallel -- -D warnings  # CI runs it for every feature set
cargo +1.88 build --all-targets                             # the MSRV (`rust-version`), every feature set in CI

./lint.sh                     # ruff (all rules) + strict mypy on ml_runner_exporter
poetry run pytest             # exporter unit tests (tests/exporter/)
```

## Test fixtures

Each file in `tests/fixtures/` holds an exported model, an input and the reference output from PyTorch (or onnxruntime), and the Rust tests check ml_runner's output against it within 1e-4. If you change what the exporter writes, regenerate the affected fixtures and rerun the Rust tests:

```sh
poetry run python export_fixtures.py                 # all fixtures
poetry run python export_fixtures.py dense_simple_model # only the named ones
poetry run python export_fixtures.py --dynamo-only      # only the tests/fixtures/dynamo/ variants
```

Each run draws new random weights and inputs, so regenerate only the fixtures your change affects.

PyTorch has two ONNX exporters that write different op patterns: the TorchScript one (`dynamo=False`) and the `torch.export` one (`dynamo=True`, the default since PyTorch 2.9). Fixtures built from a PyTorch module go through both: the TorchScript export is the main fixture, and the dynamo export goes into `tests/fixtures/dynamo/`, which `tests/dynamo_model_tests.rs` runs in full. Modules the dynamo path can't handle yet are listed, with the reason, in `DYNAMO_KNOWN_GAPS` in `export_fixtures.py`.

## Adding an operator

1. **Exporter:** add a parser in `ml_runner_exporter/layers/` (or `layers/onnx/` for tensor ops) and register it in `node_dispatch.py`. Its `to_dict()` must match the Rust struct's serde fields. Float arrays are returned as float32 numpy arrays; the exporter encodes them as base64.
2. **Runtime:** add a module in `src/` with a `layer.rs` (the struct, its input and output shapes, and `forward`), plus `scalar.rs` / `simd.rs` if it's compute-heavy. Register it in `lib.rs`, as a `define_layers!` entry and a `forward` arm in `layers.rs`. Float array fields need `#[serde(with = "crate::weights::f32_vec")]`. Give the struct a `validate_params` method (helpers in `src/validate.rs`) that checks every invariant its `forward` relies on (weight lengths, sizes at least 1, axes in range, ...), so a malformed model fails in `Model::from_json` instead of panicking; `tests/malformed_model_tests.rs` sweeps corrupted fields of every fixture to check it.
3. **Fixture:** add a small model in `python_fixtures/`, an entry in the `fixtures` list of `export_fixtures.py`, and generate it.
4. **Test:** add an integration test in `tests/*_model_tests.rs`.
5. **Docs:** add the op to the README's "Supported operators" table.

If the exporter starts writing something older crates would misread or ignore, bump `FORMAT_VERSION` in both `ml_runner_exporter/model.py` and `src/model.rs` (see [docs/compatibility.md](docs/compatibility.md)).

## Pull requests

- Branch off `master`, one topic per pull request, and reference the issue it closes (`Closes #12`).
- Describe how you tested it (the commands above and their results).
- Add a line to the "Unreleased" section of [CHANGELOG.md](CHANGELOG.md) for user-visible changes.
- Performance changes: give before/after timings with the machine, the feature flags and the model (`cargo run -r -F <features> -- model.json 100`).

Releases are made by the maintainer: tags `rust_X.Y.Z` publish the crate and `python_X.Y.Z` the exporter, then create a GitHub Release whose notes are that version's CHANGELOG entry. The publish job stops before publishing if the tag doesn't match the package version or if CHANGELOG.md has no `### X.Y.Z` entry for that package, so rename the "Unreleased" heading before tagging.
