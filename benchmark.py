"""
Benchmark a set of small dense, conv and recurrent models in PyTorch (locally) and in
the Rust runner (via `cargo run`, across the `default`, `simd`, and `blas`
features), then print a single combined Markdown comparison table.

Optionally, the same PyTorch + Rust benchmarks can also be run on one or more
remote devices over SSH (e.g. a Raspberry Pi), listed under "devices" in the
config file. This is generic:
any host you can reach with a plain `ssh <host>` (no interactive login, e.g. an
SSH key + `~/.ssh/config` alias) can be plugged in.

Before the per-model loop, the PyTorch benchmark runs once on each
configured device for all selected models (by re-invoking this same script
there with skip_rust and a "models" filter), and the rows are pulled back.

Flow per model:
  1. Run the PyTorch forward-pass benchmark locally.
  2. Export the model to the Rust runner's JSON format.
  3. For each Rust feature set (default / simd / blas):
       - `cargo run --release [--features <feature>] -- <export.json> <iters> <report.json>`
       - read back <report.json>
  4. For each entry of "other_runtimes" (local only): time the same .onnx
     file with tract or ONNX Runtime via the bench_compare/ harness, which
     times like the Rust runner and checks its output against ml_runner.
  5. For each configured device:
       - Add that model's row from the device's PyTorch run above.
       - scp the exported model JSON to the device and run the Rust runner
         there for each of the device's feature sets, pulling back the report.
  6. Collect every run (python, rust x features, and remote equivalents per
     device) into one list of dict rows.
  7. Print results for the model in md format.

At the end, all rows (all models, all backends, all devices) are:
  - saved to a combined JSON file (so results persist across executions)

Configuration
-------------
By default, every setting is read from a JSON config file next to this
script (benchmark_config.json), so once that file is set up you can just run:

    python3 benchmark.py

with no arguments at all. Example benchmark_config.json:

{
  "iterations": 1000,
  "seed": 42,
  "rust_dir": ".",
  "rust_features": ["default", "simd", "blas"],
  "work_dir": "bench_work",
  "results_file": "combined_benchmark_results.json",
  "skip_rust": false,
  "local_project_dir": null,
  "device_timeout": 1800,
  "models": ["LeNet5", "GRUClassifier"],
  "devices": [
    {
      "name": "pi4",
      "host": "pi4",
      "dir": "/home/pi/ml-runner",
      "python": "python3",
      "rust_dir": ".",
      "features": ["default", "simd"],
      "sync": true,
      "skip_python": false,
      "skip_rust": false
    }
  ]
}

"models" restricts the run to those models (default: all of ALL_MODELS).

"other_runtimes" lists other ONNX runtimes to time locally, as
"<runtime>:<threads>" with runtime "tract" (1 thread only) or "ort" (ONNX
Runtime, loaded from the onnxruntime Python package), e.g.
["tract:1", "ort:1", "ort:4"]. Default: none. Remote devices ignore it.

Any field can be omitted (falls back to the same hardcoded default as
before), and `--config <path>` points at a different config file.

Every remote command (preflight checks, `poetry install`, the Python
benchmark re-invocation, and the Rust `cargo run`) is executed as
`bash -lc '<command>'` over ssh rather than being handed to ssh directly.
Plain `ssh host "cmd"` runs a non-interactive, non-login shell on most
systems, which typically does NOT source ~/.bashrc or ~/.profile - so
anything whose PATH entry is only added there (Poetry installed to
~/.local/bin is the classic example: `poetry` works fine when you SSH in
interactively, but `command -v poetry` mysteriously fails from a script)
will appear "missing" even though it's installed. Forcing a login shell
(`-l`) makes bash source the login profile files, picking up the same PATH
the interactive shell has.

Before benchmarking a device, this script provisions its Poetry
environment rather than assuming it's already set up: it copies the
local pyproject.toml (and poetry.lock, if present) to the device's
remote_dir, then runs `poetry install` there. This is a genuine
dependency check - it actually installs whatever the lockfile calls for,
rather than just probing for one importable module - and it runs whether
or not "sync" does a full project rsync, so it also covers devices you've
pointed at a directory you manage by hand.

How to run :

# Simplest case: everything comes from ./benchmark_config.json
python3 benchmark.py

# Point at a different config file
python3 benchmark.py --config ./configs/pi_only.json
"""

import argparse
import json
import os
import random
import shlex
import statistics
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.onnx as torch_onnx
from torch import nn

from ml_runner_exporter import export_onnx
from python_fixtures.benchmark_fixtures import (
    AlexNetLite,
    ElmanRNNClassifier,
    GatedMLP,
    GRUClassifier,
    LeNet5,
    LeNet300100,
    LSTMClassifier,
    ResNet18Cifar,
    RNNoiseLike,
    SqueezeNetLite,
)

RUST_FEATURES = ["default", "simd", "blas"]

# Every benchmark model, as (name, class). Classes rather than instances so
# a run restricted with the "models" config key only builds what it uses.
# A model's seed is `seed + its index here`, so keep the order stable:
# filtering with "models" (as the remote PyTorch runs do) then still feeds
# each model the same inputs.
ALL_MODELS: list[tuple[str, type[nn.Module]]] = [
    # Classic dense-only baseline from LeCun et al. 1998: three Linear
    # layers over a flattened 28x28 input (784 -> 300 -> 100 -> 10).
    ("LeNet300100", LeNet300100),
    # Classic conv architecture from the same paper: two Conv2d+MaxPool2d
    # stages over a 32x32 single-channel input, feeding into three Linear
    # layers.
    ("LeNet5", LeNet5),
    # ResNet-18 (He et al. 2015): 8 BasicBlocks (2 per stage x 4 stages),
    # conv + BatchNorm + residual add throughout. CIFAR-sized stem/input
    # so a full run stays quick.
    ("ResNet18Cifar", ResNet18Cifar),
    # A 2-layer LSTM (Hochreiter & Schmidhuber, 1997) classifier over a
    # short synthetic sequence - the recurrent counterpart to the conv
    # and dense models above.
    ("LSTMClassifier", LSTMClassifier),
    # AlexNet (Krizhevsky et al. 2012)-style: 5 conv layers + 3 Linear
    # layers, scaled down to a 64x64 input so 1000 iterations stay
    # reasonable on something like a Raspberry Pi.
    ("AlexNetLite", AlexNetLite),
    # SqueezeNet 1.1 (Iandola et al. 2016)-style: Fire modules (channel
    # Concat of 1x1 and 3x3 expand convs) and a global AvgPool2d head.
    ("SqueezeNetLite", SqueezeNetLite),
    # The GRU counterpart of LSTMClassifier, with a Softmax head.
    ("GRUClassifier", GRUClassifier),
    # A 2-layer tanh Elman RNN over a 50-step sequence.
    ("ElmanRNNClassifier", ElmanRNNClassifier),
    # RNNoise (Valin 2018) topology, one audio frame per call: tanh and
    # sigmoid Dense layers around three GRUs fed by Concats.
    ("RNNoiseLike", RNNoiseLike),
    # Gated Linear Unit blocks (Dauphin et al. 2017): elementwise Mul of a
    # Linear branch and a sigmoid-gated Linear branch.
    ("GatedMLP", GatedMLP),
]

# Default config file location: next to this script, so `python3
# benchmark.py` with no arguments works regardless of cwd.
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "benchmark_config.json"

# ssh/scp options shared by every remote invocation: fail fast instead of
# hanging on a password prompt, and don't wait forever for a dead host.
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]


def fmt_ns(ns: float) -> str:
    """Match the Rust fmt_ns: ms >= 1e6, µs >= 1e3, else ns."""
    if ns >= 1_000_000.0:
        return f"{ns / 1_000_000.0:.3f} ms"
    if ns >= 1_000.0:
        return f"{ns / 1_000.0:.3f} \u00b5s"
    return f"{ns:.1f} ns"


def compute_stats(samples_ns: list[float]) -> dict:
    runs = len(samples_ns)
    return {
        "runs": runs,
        "min_ns": min(samples_ns),
        "max_ns": max(samples_ns),
        "mean_ns": statistics.mean(samples_ns),
        "median_ns": statistics.median(samples_ns),
        # population stddev to match the Rust implementation, which divides
        # the sum of squared deviations by `runs` (not `runs - 1`)
        "std_dev_ns": statistics.pstdev(samples_ns),
    }


def backend_name() -> str:
    return f"PyTorch {torch.__version__} (CPU, {torch.get_num_threads()} threads)"


def resolve_batched_shape(input_shape: Any, batch: int = 1) -> tuple[int, ...]:
    """Resolve a model's `get_input_dims()` return value to a full batched
    tensor shape, using one consistent convention everywhere a random input
    is built for a model (local benchmarking, remote benchmarking - which
    just re-runs this same code on the device - and ONNX export):

      - a 3-tuple (C, H, W) is image-shaped -> (batch, C, H, W)
      - a 2-tuple (seq_len, feature_size) is sequence data -> (seq_len, batch, feature_size)
      - anything else (a bare int) is a flat dense feature vector -> (batch, input_shape)

    Previously only export_and_run_model() had this branching; the local
    PyTorch benchmark hardcoded a flat (1, input_dim) shape regardless of
    what get_input_dims() returned, which silently only worked for
    dense-only models. Centralizing it here means adding a conv or
    sequence model only requires implementing get_input_dims() correctly -
    every caller resolves it the same way.
    """
    if isinstance(input_shape, tuple) and len(input_shape) == 3:
        return (batch, *input_shape)
    if isinstance(input_shape, tuple) and len(input_shape) == 2:
        seq_len, feature_size = input_shape
        return (seq_len, batch, feature_size)
    return (batch, input_shape)


def benchmark_model_local(model: nn.Module, input_shape: Any, iterations: int, seed: int, name: str) -> dict:
    """Run the PyTorch forward-pass benchmark and return one result row."""
    warmup = min(10, max(iterations - 1, 0))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    batched_shape = resolve_batched_shape(input_shape)

    model.eval()
    samples_ns: list[float] = []
    errors = 0
    output_shape = None

    with torch.no_grad():
        for i in range(iterations):
            # Input generation happens outside the timed region, matching
            # the Rust benchmark (random_tensor() is called before Instant::now()).
            x = torch.rand(batched_shape, generator=gen) * 2.0 - 1.0

            start = time.perf_counter_ns()
            try:
                out = model(x)
                elapsed = time.perf_counter_ns() - start
            except Exception as e:  # noqa: BLE001
                errors += 1
                print(f"[python/{name}] Error during forward pass (iteration {i}): {e}")
                continue

            if output_shape is None:
                output_shape = list(out.shape)

            if i >= warmup:
                samples_ns.append(float(elapsed))

    row = {
        "runner": "python",
        "backend": backend_name(),
        "input_shape": list(batched_shape),
        "output_shape": output_shape,
        "warmup": warmup,
        "errors": errors,
    }

    if not samples_ns:
        row["runs"] = 0
        row["error_message"] = f"No successful forward passes to report on (errors: {errors})."
        return row

    row.update(compute_stats(samples_ns))
    return row


def export_and_run_model(model: nn.Module, input_shape: Any, onnx_path: Path, export_path: Path) -> Path:
    """Export a PyTorch model to ONNX, then convert it to the Rust runner's
    JSON model format at `export_path`. Returns `export_path`."""
    dummy_input_data = torch.randn(resolve_batched_shape(input_shape))

    model.eval()
    torch_onnx.export(
        model,
        dummy_input_data,  # type: ignore[arg-type]
        str(onnx_path),
        export_params=True,
        opset_version=17,
        dynamo=False,
    )
    output_model = export_onnx(str(onnx_path))
    with open(export_path, "w") as f:
        json.dump(output_model, f, indent=2)

    return export_path


def run_rust_benchmark(rust_dir: Path, export_path: Path, iterations: int, feature: str, report_path: Path) -> dict:
    """Build+run the Rust runner for a single feature set and return the
    parsed JSON report as one result row. On failure, returns a row carrying
    the error instead of raising, so one bad feature build doesn't kill the
    rest of the comparison."""
    cmd = ["cargo", "run", "--release"]
    if feature != "default":
        cmd += ["--features", feature]
    cmd += ["--", str(export_path.resolve()), str(iterations), str(report_path.resolve())]

    try:
        result = subprocess.run(cmd, cwd=rust_dir, capture_output=True, text=True, check=True)
    except OSError as e:
        # Covers a missing --rust-dir and a missing `cargo` executable alike.
        return {
            "runner": "rust",
            "backend": feature,
            "runs": 0,
            "errors": None,
            "error_message": f"failed to launch cargo in '{rust_dir}': {e}",
        }

    if result.returncode != 0:
        return {
            "runner": "rust",
            "backend": feature,
            "runs": 0,
            "errors": None,
            "error_message": f"cargo run failed (exit {result.returncode}): {result.stderr.strip()[-500:]}",
        }

    if not report_path.exists():
        return {
            "runner": "rust",
            "backend": feature,
            "runs": 0,
            "errors": None,
            "error_message": f"cargo run succeeded but '{report_path}' was not written. stdout tail: {result.stdout.strip()[-500:]}",
        }

    with open(report_path) as f:
        report = json.load(f)

    return {
        "runner": "rust",
        "backend": report.get("backend", feature),
        "input_shape": report.get("input_shape"),
        "output_shape": report.get("output_shape"),
        "runs": report.get("runs"),
        "warmup": report.get("warmup"),
        "errors": report.get("errors"),
        "min_ns": report.get("min_ns"),
        "max_ns": report.get("max_ns"),
        "mean_ns": report.get("mean_ns"),
        "median_ns": report.get("median_ns"),
        "std_dev_ns": report.get("std_dev_ns"),
    }


BENCH_COMPARE_DIR = Path(__file__).resolve().parent / "bench_compare"


def onnxruntime_library() -> Path:
    """The ONNX Runtime shared library shipped in the onnxruntime Python
    package (a dev dependency): bench_compare loads it through
    ORT_DYLIB_PATH, so the version timed is the installed package's."""
    import onnxruntime  # type: ignore[import-untyped]  # noqa: PLC0415 (dev-only, needed only for "ort" runs)

    libs = sorted((Path(onnxruntime.__file__).parent / "capi").glob("libonnxruntime.so*"))
    if not libs:
        raise FileNotFoundError("libonnxruntime.so not found in the onnxruntime package")
    return libs[0]


def build_bench_compare() -> str | None:
    """Build bench_compare once. Returns an error message, or None."""
    cmd = ["cargo", "build", "--release", "--manifest-path", str(BENCH_COMPARE_DIR / "Cargo.toml")]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as e:
        return f"failed to launch cargo: {e}"
    if result.returncode != 0:
        return f"bench_compare build failed (exit {result.returncode}): {result.stderr.strip()[-500:]}"
    return None


def run_other_benchmark(onnx_path: Path, export_path: Path, runtime: str, threads: int, iterations: int, report_path: Path) -> dict:
    """Time the model's .onnx with tract or ONNX Runtime through
    bench_compare, and check its output against ml_runner (export_path).
    Returns one result row; failures become error rows."""
    runner = OTHER_RUNTIME_NAMES[runtime]
    backend = f"{threads} thread" + ("s" if threads > 1 else "")
    binary = BENCH_COMPARE_DIR / "target" / "release" / "bench_compare"
    cmd = [str(binary), str(onnx_path.resolve()), runtime, str(threads), str(iterations), str(report_path.resolve()), "--check", str(export_path.resolve())]
    env = dict(os.environ)
    try:
        if runtime == "ort":
            env["ORT_DYLIB_PATH"] = str(onnxruntime_library())
        report_path.unlink(missing_ok=True)
        result = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
    except (OSError, ImportError) as e:
        return {"runner": runner, "backend": backend, "runs": 0, "errors": None, "error_message": f"failed to run bench_compare: {e}"}
    if result.returncode != 0 or not report_path.exists():
        return {"runner": runner, "backend": backend, "runs": 0, "errors": None, "error_message": f"bench_compare failed (exit {result.returncode}): {result.stderr.strip()[-500:]}"}
    if result.stderr.strip():
        print(result.stderr.strip())

    with open(report_path) as f:
        report = json.load(f)
    row = {"runner": runner, "backend": backend}
    for key in ("runs", "warmup", "errors", "min_ns", "max_ns", "mean_ns", "median_ns", "std_dev_ns", "max_abs_diff"):
        row[key] = report.get(key)
    return row


# --------------------------------------------------------------------------
# Remote (SSH) device support
#
# A "device" is anything reachable with a plain, non-interactive
# `ssh <host> <command>` (key-based auth, or a ~/.ssh/config Host alias that
# needs no password) - a Raspberry Pi, another workstation, a cloud box, etc.
#
# The project directory is rsync'd to the device, then:
#   - the PyTorch benchmark is run by re-invoking *this same script* on the
#     device with skip_rust (once per device, for every selected model), and
#     reading back its results file.
#   - the Rust benchmark is run by scp-ing the exported model JSON over and
#     invoking `cargo run` on the device, then scp-ing the report back.
#
# Every remote Python invocation goes through `poetry run <python_bin>`
# (see RemoteDevice.python_invocation), so the remote project must be
# Poetry-managed (a pyproject.toml next to benchmark.py, with `poetry
# install` already run there at least once).
# --------------------------------------------------------------------------


@dataclass
class RemoteDevice:
    name: str
    host: str  # ssh destination: hostname, IP, or ~/.ssh/config alias
    remote_dir: str  # project root on the device (contains this script + the Rust crate)
    python_bin: str = "python3"
    rust_subdir: str = "."  # Cargo project dir, relative to remote_dir
    rust_features: list[str] | None = None  # None => reuse the top-level --rust-features
    sync: bool = True  # rsync the local project to remote_dir before running
    skip_python: bool = False
    skip_rust: bool = False

    def python_invocation(self) -> str:
        return f"poetry run {self.python_bin}"


_DEVICE_CONFIG_REQUIRED_FIELDS = ("name", "host", "dir")
_DEVICE_CONFIG_OPTIONAL_FIELDS = ("python", "rust_dir", "features", "sync", "skip_python", "skip_rust")
_DEVICE_CONFIG_ALL_FIELDS = _DEVICE_CONFIG_REQUIRED_FIELDS + _DEVICE_CONFIG_OPTIONAL_FIELDS


def device_from_config(entry: dict, source: str) -> RemoteDevice:
    """Build a RemoteDevice from one object in a config file's "devices" list.
    Same validation spirit as parse_device_spec: unknown keys, missing
    required values, and wrong types are rejected immediately."""
    if not isinstance(entry, dict):
        raise TypeError(f"each item in \"devices\" in '{source}' must be an object, got {entry!r}")

    unknown = [k for k in entry if k not in _DEVICE_CONFIG_ALL_FIELDS]
    if unknown:
        raise ValueError(
            f"device entry in '{source}' has unrecognized field(s): {', '.join(unknown)}. Recognized fields: {', '.join(_DEVICE_CONFIG_ALL_FIELDS)}"
        )

    missing = [k for k in _DEVICE_CONFIG_REQUIRED_FIELDS if not entry.get(k)]
    if missing:
        raise ValueError(f"device entry in '{source}' is missing required field(s): {', '.join(missing)}: {entry}")

    name = entry["name"]
    features = entry.get("features")
    if features is not None and (not isinstance(features, list) or not all(isinstance(x, str) for x in features)):
        raise ValueError(f"device '{name}' in '{source}': \"features\" must be a list of strings, got {features!r}")

    for bool_key in ("sync", "skip_python", "skip_rust"):
        if bool_key in entry and not isinstance(entry[bool_key], bool):
            raise ValueError(f"device '{name}' in '{source}': \"{bool_key}\" must be true/false, got {entry[bool_key]!r}")

    return RemoteDevice(
        name=name,
        host=entry["host"],
        remote_dir=str(entry["dir"]).rstrip("/"),
        python_bin=entry.get("python", "python3"),
        rust_subdir=entry.get("rust_dir", "."),
        rust_features=list(features) if features else None,
        sync=entry.get("sync", True),
        skip_python=entry.get("skip_python", False),
        skip_rust=entry.get("skip_rust", False),
    )


_CONFIG_ALL_FIELDS = (
    "iterations",
    "seed",
    "rust_dir",
    "rust_features",
    "work_dir",
    "results_file",
    "skip_rust",
    "local_project_dir",
    "device_timeout",
    "devices",
    "models",
    "other_runtimes",
)

# Other runtimes `bench_compare` can time, and their runner name in results.
OTHER_RUNTIME_NAMES = {"tract": "tract", "ort": "onnxruntime"}


def parse_other_runtime(spec: str) -> tuple[str, int]:
    """Parse "<runtime>:<threads>" (e.g. "ort:4") into (runtime, threads)."""
    runtime, _, threads = spec.partition(":")
    if runtime not in OTHER_RUNTIME_NAMES or not threads.isdigit() or int(threads) < 1:
        raise ValueError(f"bad other_runtimes entry {spec!r}: expected 'tract:1' or 'ort:<threads>'")
    if runtime == "tract" and int(threads) != 1:
        raise ValueError(f"bad other_runtimes entry {spec!r}: tract is only benchmarked single-threaded")
    return runtime, int(threads)


def load_config_file(path: Path) -> dict:
    """Load and lightly validate a benchmark_config.json. Raises ValueError
    with a clear message on any problem (missing file, bad JSON, unrecognized
    top-level key) rather than letting a typo pass silently."""
    try:
        with open(path) as f:
            data = json.load(f)
    except FileNotFoundError:
        raise ValueError(f"config file '{path}' does not exist") from None
    except json.JSONDecodeError as e:
        raise ValueError(f"failed to parse config file '{path}': {e}") from e

    if not isinstance(data, dict):
        raise TypeError(f"config file '{path}' must contain a JSON object at the top level")

    unknown = [k for k in data if k not in _CONFIG_ALL_FIELDS]
    if unknown:
        raise ValueError(f"config file '{path}' has unrecognized top-level field(s): {', '.join(unknown)}. Recognized fields: {', '.join(_CONFIG_ALL_FIELDS)}")

    models = data.get("models")
    if models is not None:
        known = [name for name, _ in ALL_MODELS]
        if not isinstance(models, list) or not all(isinstance(m, str) for m in models):
            raise ValueError(f"config file '{path}': \"models\" must be a list of model names")
        unknown_models = [m for m in models if m not in known]
        if unknown_models:
            raise ValueError(f"config file '{path}': unknown model(s) {', '.join(unknown_models)}. Known models: {', '.join(known)}")

    others = data.get("other_runtimes")
    if others is not None:
        if not isinstance(others, list) or not all(isinstance(o, str) for o in others):
            raise ValueError(f"config file '{path}': \"other_runtimes\" must be a list of strings")
        for spec in others:
            parse_other_runtime(spec)

    devices_raw = data.get("devices")
    if devices_raw is not None:
        if not isinstance(devices_raw, list):
            raise ValueError(f"config file '{path}': \"devices\" must be a list")
        # Validate eagerly (rather than lazily at use-time) so a bad device
        # entry is reported before any benchmarking has started.
        for entry in devices_raw:
            device_from_config(entry, source=str(path))

    return data


def load_config(path: str) -> tuple[dict, list[RemoteDevice]]:
    """Merge CLI args (highest priority when explicitly given) with the
    config file (fallback), and hardcoded defaults (final fallback).
    Returns (resolved_settings, devices)."""
    config: dict = load_config_file(Path(path))
    devices = [device_from_config(entry, source=str(path)) for entry in config.get("devices", [])]

    # post processing
    resolved = {
        "iterations": config.get("iterations", 1000),
        "seed": config.get("seed") if config.get("seed") is not None else int(time.time()),
        "rust_dir": Path(config.get("rust_dir", ".")),
        "rust_features": config.get("rust_features", RUST_FEATURES),
        "work_dir": Path(config.get("work_dir", "bench_work")),
        "results_file": Path(config.get("results_file", "combined_benchmark_results.json")),
        "skip_rust": config.get("skip_rust", False),
        "local_project_dir": (Path(config["local_project_dir"]) if config.get("local_project_dir") else None),
        "device_timeout": config.get("device_timeout", 1800),
        "models": config.get("models"),
        "other_runtimes": [parse_other_runtime(o) for o in config.get("other_runtimes", [])],
    }

    return resolved, devices


def _wrap_login_shell(command: str) -> str:
    """Wrap a remote command so it runs inside a login shell (`bash -lc`).

    Plain `ssh host "some command"` runs a non-interactive, *non-login*
    shell on most systems, which typically does NOT source ~/.bashrc or
    ~/.profile. Anything whose PATH entry is only added by those files -
    Poetry installed to ~/.local/bin is the classic case - will then look
    "missing" (`command -v poetry` fails) even though it works fine when
    you SSH in and type commands interactively. `bash -lc` forces bash to
    act as a login shell, sourcing the same profile files an interactive
    login would, so it sees the same PATH.
    """
    return f"bash -lc {shlex.quote(command)}"


def run_remote_cmd(host: str, cwd: str, command: str, timeout: float | None = None) -> subprocess.CompletedProcess:
    full_cmd = f"cd {shlex.quote(cwd)} && {command}"
    return subprocess.run(["ssh", *SSH_OPTS, host, _wrap_login_shell(full_cmd)], capture_output=True, text=True, timeout=timeout, check=False)  # noqa :S607


def ensure_remote_dir(host: str, path: str, timeout: float | None = 30) -> None:
    subprocess.run(
        ["ssh", *SSH_OPTS, host, f"mkdir -p {shlex.quote(path)}"],  # noqa :S607
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def scp_to_remote(local_path: Path, host: str, remote_path: str, timeout: float | None = None) -> None:
    subprocess.run(
        ["scp", *SSH_OPTS, str(local_path), f"{host}:{remote_path}"],  # noqa :S607
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def scp_from_remote(host: str, remote_path: str, local_path: Path, timeout: float | None = None) -> None:
    subprocess.run(
        ["scp", *SSH_OPTS, f"{host}:{remote_path}", str(local_path)],  # noqa :S607
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def sync_project_to_remote(local_root: Path, device: RemoteDevice, timeout: float | None = None) -> None:
    """rsync the local project (this script, its Python deps, and the Rust
    crate) to device.remote_dir, so the device can run both benchmarks."""
    ensure_remote_dir(device.host, device.remote_dir, timeout=timeout)
    ssh_cmd = " ".join(["ssh", *SSH_OPTS])
    cmd = [
        "rsync",
        "-az",
        "--delete",
        "-e",
        ssh_cmd,
        "--exclude",
        ".git",
        "--exclude",
        "target",
        "--exclude",
        "__pycache__",
        "--exclude",
        "bench_work",
        "--exclude",
        "*.onnx",
        "--exclude",
        ".python-version",
        "--exclude",
        "poetry.lock",
        "--exclude",
        "dist",
        "--exclude",
        "target",
        f"{local_root}/",
        f"{device.host}:{device.remote_dir}/",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout)


def preflight_check_device(device: RemoteDevice, timeout: float | None = None) -> str | None:
    """Run a cheap remote check before committing to a full rsync + benchmark
    run: is the host reachable over ssh, and does it have `cargo` if this
    device will run the Rust side?

    Poetry/torch readiness is deliberately *not* probed here anymore - that
    used to just check whether `poetry` was on PATH and whether `import
    torch` happened to succeed already, which says nothing about whether the
    environment actually matches the current pyproject.toml/poetry.lock.
    provision_device_poetry_env() replaces that probe with a real install,
    so any missing/mismatched Python dependency surfaces there instead, with
    the actual `poetry install` output attached to the error.

    Returns an error message describing the problem, or None if the device
    looks reachable and (when needed) has cargo. This exists so a dead host
    or a Pi that never got `cargo` installed fails in a few seconds, instead
    of after several minutes of rsync-ing and building.

    The check message is built with shlex.quote so it is always passed to
    `echo` as a single, fully-quoted argument, and the whole check script is
    run via _wrap_login_shell so it sees the same PATH an interactive SSH
    session would (see that function's docstring for why that matters).
    """
    checks = []
    if not device.skip_rust:
        checks.append("command -v cargo >/dev/null 2>&1 || echo __MISSING__:cargo")
    if not checks:
        return None

    remote_script = " ; ".join(checks)
    try:
        result = subprocess.run(
            ["ssh", *SSH_OPTS, device.host, _wrap_login_shell(remote_script)], capture_output=True, text=True, timeout=timeout, check=False  # noqa :S607
        )
    except (subprocess.TimeoutExpired, OSError) as e:
        return f"could not reach device for preflight check: {_err_tail(e)}"

    missing = [line[len("__MISSING__:") :] for line in result.stdout.splitlines() if line.startswith("__MISSING__:")]
    if missing:
        return f"missing on device: {', '.join(missing)}"
    if result.returncode != 0:
        # ssh (or the shell it ran) failed outright - auth, unknown host, etc.
        return f"ssh preflight check failed (exit {result.returncode}): {result.stderr.strip()[-300:]}"
    return None


def provision_device_poetry_env(device: RemoteDevice, local_project_dir: Path, timeout: float | None = None) -> str | None:  # noqa :PLR0911
    """Copy the local pyproject.toml (and poetry.lock, if present) to
    `device.remote_dir`, then run `poetry install` there.

    This is a genuine dependency check: it actually installs whatever the
    lockfile calls for, rather than just probing for one importable module
    (the old preflight check's `import torch`, which would happily pass on a
    stale environment missing everything else in pyproject.toml). It runs
    regardless of whether `device.sync` does a full project rsync, so it
    also covers devices pointed at a remote_dir you manage by hand and never
    rsync into.

    Returns an error message on failure (including the tail of `poetry
    install`'s stderr), or None if the environment is ready.
    """
    if device.skip_python:
        return None

    pyproject_path = local_project_dir / "pyproject.toml"
    if not pyproject_path.exists():
        return f"local '{pyproject_path}' not found - cannot provision a Poetry env on '{device.name}'"

    try:
        ensure_remote_dir(device.host, device.remote_dir, timeout=timeout)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
        return f"could not create remote dir '{device.remote_dir}': {_err_tail(e)}"

    try:
        scp_to_remote(pyproject_path, device.host, f"{device.remote_dir}/pyproject.toml", timeout=timeout)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
        return f"failed to copy pyproject.toml to '{device.name}': {_err_tail(e)}"

    readme_path = local_project_dir / "README.md"
    if readme_path.exists():
        try:
            scp_to_remote(readme_path, device.host, f"{device.remote_dir}/README.md", timeout=timeout)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
            return f"failed to copy README.md to '{device.name}': {_err_tail(e)}"

    try:
        result = run_remote_cmd(device.host, device.remote_dir, "poetry install", timeout=timeout)
    except (subprocess.TimeoutExpired, OSError) as e:
        return f"failed to run 'poetry install' on '{device.name}': {_err_tail(e)}"

    if result.returncode != 0:
        return f"'poetry install' failed on '{device.name}' (exit {result.returncode}): {result.stderr.strip()[-500:]}"

    return None


def benchmark_models_remote_python(
    device: RemoteDevice, model_names: list[str], iterations: int, seed: int, local_work_dir: Path, timeout: float | None = None
) -> dict[str, dict]:
    """Run the PyTorch benchmark for `model_names` on a remote device in a
    single run, by re-invoking this same script there with skip_rust and a
    "models" filter, then scp-ing the results file back. Returns each
    model's python row, keyed by model name. `seed` is the base seed: the
    remote run derives each model's seed from it exactly like the local one.
    If the run fails, every model gets the same error row."""
    runner = f"python@{device.name}"

    def error_rows(message: str) -> dict[str, dict]:
        return {name: _remote_error_row(runner, device.name, message) for name in model_names}

    remote_scratch = f"{device.remote_dir}/_bench_scratch"
    try:
        ensure_remote_dir(device.host, remote_scratch, timeout=timeout)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
        return error_rows(f"could not prepare remote scratch dir: {_err_tail(e)}")

    remote_results = f"{remote_scratch}/py_only.json"

    # "devices" is deliberately left out, so this run can't recurse into a
    # devices list even if the synced project ships its own
    # benchmark_config.json next to benchmark.py on the device.
    remote_config = {
        "iterations": iterations,
        "seed": seed,
        "skip_rust": True,
        "results_file": remote_results,
        "models": model_names,
    }
    local_config_path = local_work_dir / f"py_only_{device.name}.config.json"
    with open(local_config_path, "w") as f:
        json.dump(remote_config, f)

    remote_config_path = f"{remote_scratch}/py_only.config.json"
    try:
        scp_to_remote(local_config_path, device.host, remote_config_path, timeout=timeout)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
        return error_rows(f"failed to upload remote config: {_err_tail(e)}")

    cmd = f"{device.python_invocation()} benchmark.py --config {shlex.quote(remote_config_path)}"

    try:
        result = run_remote_cmd(device.host, device.remote_dir, cmd, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError) as e:
        return error_rows(f"failed to run remote python benchmark: {_err_tail(e)}")

    if result.returncode != 0:
        return error_rows(f"remote python benchmark failed (exit {result.returncode}): {result.stderr.strip()[-500:]}")

    local_report = local_work_dir / f"py_only_{device.name}.json"
    try:
        scp_from_remote(device.host, remote_results, local_report, timeout=timeout)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
        return error_rows(f"failed to fetch remote results: {_err_tail(e)}")

    with open(local_report) as f:
        data = json.load(f)

    rows = error_rows("remote results file did not contain a python row for this model")
    for model_result in data.get("results", []):
        name = model_result.get("model")
        if name not in rows:
            continue
        for row in model_result.get("results", []):
            if row.get("runner") == "python":
                rows[name] = {**row, "runner": runner}
                break
    return rows


def run_rust_benchmark_remote(
    device: RemoteDevice,
    model_name: str,
    export_path: Path,
    iterations: int,
    feature: str,
    local_work_dir: Path,
    timeout: float | None = None,
) -> dict:
    """scp the exported model JSON to the device, run `cargo run` for one
    feature set there, and scp the report back."""
    remote_rust_dir = f"{device.remote_dir}/{device.rust_subdir}".rstrip("/")
    remote_scratch = f"{device.remote_dir}/_bench_scratch"

    try:
        ensure_remote_dir(device.host, remote_scratch, timeout=timeout)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
        return _remote_error_row(f"rust@{device.name}", feature, f"could not prepare remote scratch dir: {_err_tail(e)}")

    remote_export = f"{remote_scratch}/{export_path.name}"
    remote_report = f"{remote_scratch}/{model_name}_{feature}.report.json"

    try:
        scp_to_remote(export_path, device.host, remote_export, timeout=timeout)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
        return _remote_error_row(f"rust@{device.name}", feature, f"failed to upload exported model: {_err_tail(e)}")

    cmd = "cargo run --release"
    if feature != "default":
        cmd += f" --features {feature}"
    cmd += f" -- {shlex.quote(remote_export)} {iterations} {shlex.quote(remote_report)}"

    try:
        result = run_remote_cmd(device.host, remote_rust_dir, cmd, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError) as e:
        return _remote_error_row(f"rust@{device.name}", feature, f"failed to run remote cargo build/run: {_err_tail(e)}")

    if result.returncode != 0:
        return _remote_error_row(f"rust@{device.name}", feature, f"remote cargo run failed (exit {result.returncode}): {result.stderr.strip()[-500:]}")

    local_report = local_work_dir / f"{model_name}_{feature}_{device.name}.report.json"
    try:
        scp_from_remote(device.host, remote_report, local_report, timeout=timeout)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
        return _remote_error_row(f"rust@{device.name}", feature, f"failed to fetch remote report: {_err_tail(e)}")

    with open(local_report) as f:
        report = json.load(f)

    return {
        "runner": f"rust@{device.name}",
        "backend": report.get("backend", f"{feature}@{device.name}"),
        "input_shape": report.get("input_shape"),
        "output_shape": report.get("output_shape"),
        "runs": report.get("runs"),
        "warmup": report.get("warmup"),
        "errors": report.get("errors"),
        "min_ns": report.get("min_ns"),
        "max_ns": report.get("max_ns"),
        "mean_ns": report.get("mean_ns"),
        "median_ns": report.get("median_ns"),
        "std_dev_ns": report.get("std_dev_ns"),
    }


def _err_tail(e: Exception, n: int = 500) -> str:
    stderr = getattr(e, "stderr", None)
    if stderr:
        return str(stderr).strip()[-n:]
    return str(e)[-n:]


def _remote_error_row(runner: str, backend: str, message: str) -> dict:
    return {"runner": runner, "backend": backend, "runs": 0, "errors": None, "error_message": message}


def print_results(result: dict) -> str:
    header = "| Runner | Backend | Runs | Min | Max | Mean | Median | StdDev | Errors |"
    sep = "|:--------:|:---------:|:------:|:-----:|:-----:|:------:|:--------:|:-------:|:--------:|"
    lines = [header, sep]

    output = "\n"
    output += f"## Results for model : {result['model']}\n"

    for row in result["results"]:
        if not row.get("runs"):
            lines.append(f"| {row.get('runner', '?')} | {row.get('backend', '?')} | 0 | - | - | - | - | - | {row.get('error_message', 'no successful runs')} |")
            continue

        lines.append(
            f"| {row['runner']} | {row['backend']} | {row['runs']} "
            f"| {fmt_ns(row['min_ns'])} | {fmt_ns(row['max_ns'])} | {fmt_ns(row['mean_ns'])} "
            f"| {fmt_ns(row['median_ns'])} | {fmt_ns(row['std_dev_ns'])} | {row.get('errors', 0)} |"
        )
    return output + "\n".join(lines) + "\n"


def main() -> None:  # noqa :C901, PLR0915, PLR0912
    parser = argparse.ArgumentParser(
        description="Benchmark a set of models in PyTorch and in the Rust runner "
        "(default/simd/blas), locally and optionally on remote SSH devices, and print one "
        "combined comparison table.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        metavar="PATH",
        help=f"Path to a JSON config file with all settings (default: {DEFAULT_CONFIG_PATH.name} next to this script, if present)",
    )
    parser.add_argument("--print-result", type=Path, required=False, metavar="PATH", help="Just print the results in markdown based on provided json file")
    args = parser.parse_args()

    if args.print_result:
        try:
            with open(args.print_result) as f:
                data = json.load(f)
        except FileNotFoundError:
            raise ValueError(f"config file '{args.print_result}' does not exist") from None
        except json.JSONDecodeError as e:
            raise ValueError(f"failed to parse config file '{args.print_result}': {e}") from e

        for result in data["results"]:
            print(print_results(result))

        return

    settings, devices = load_config(args.config)
    print(settings)

    torch.set_grad_enabled(False)
    torch.manual_seed(settings["seed"])
    random.seed(settings["seed"])

    settings["work_dir"].mkdir(parents=True, exist_ok=True)

    print(f"Config: {args.config}")
    print(f"Iterations per run: {settings['iterations']} | seed: {settings['seed']}")
    print(f"PyTorch backend: {backend_name()}")
    if not settings["skip_rust"]:
        print(f"Rust runner: {settings['rust_dir']} | features: {settings['rust_features']}")
    if devices:
        print(f"Devices: {[d.name for d in devices]}")
    print()

    # Preflight + sync each device once up front (not once per model) so we
    # don't rsync the whole project twice for two models, and so a device
    # that's missing cargo/python/torch fails in seconds rather than after a
    # full build. A device that fails either step is marked broken and every
    # row for it becomes an error row, rather than aborting the whole run.
    local_project_dir = settings["local_project_dir"] or Path(__file__).resolve().parent
    device_errors: dict[str, str] = {}
    for device in devices:
        print(f"Checking device '{device.name}' ({device.host})...")
        preflight_error = preflight_check_device(device, timeout=settings["device_timeout"])
        if preflight_error:
            print(f"  WARNING: preflight check for '{device.name}' failed, will skip this device: {preflight_error}")
            device_errors[device.name] = preflight_error
            continue

        if not device.sync:
            continue
        print(f"Syncing project to device '{device.name}' ({device.host}:{device.remote_dir})...")
        try:
            sync_project_to_remote(local_project_dir, device, timeout=settings["device_timeout"])
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
            msg = _err_tail(e)
            print(f"  WARNING: sync to '{device.name}' failed, will skip this device: {msg}")
            device_errors[device.name] = msg

        if not device.skip_python:
            print(f"Provisioning Poetry env on device '{device.name}' ({device.host}:{device.remote_dir})...")
            provision_error = provision_device_poetry_env(device, local_project_dir, timeout=settings["device_timeout"])
            if provision_error:
                print(f"  WARNING: Poetry provisioning for '{device.name}' failed, will skip this device: {provision_error}")
                device_errors[device.name] = provision_error
                continue

    if devices:
        print()

    other_build_error = build_bench_compare() if settings["other_runtimes"] else None
    if other_build_error:
        print(f"WARNING: {other_build_error}")

    seeds = {name: settings["seed"] + idx for idx, (name, _) in enumerate(ALL_MODELS)}
    models = [(name, cls) for name, cls in ALL_MODELS if settings["models"] is None or name in settings["models"]]

    # Remote PyTorch runs: one invocation per device for every selected
    # model, rather than one per model.
    remote_python_rows: dict[str, dict[str, dict]] = {}
    for device in devices:
        if device.name in device_errors or device.skip_python:
            continue
        print(f"Running remote PyTorch benchmarks on '{device.name}'...")
        remote_python_rows[device.name] = benchmark_models_remote_python(
            device, [name for name, _ in models], settings["iterations"], settings["seed"], settings["work_dir"], timeout=settings["device_timeout"]
        )

    results = []
    output_to_print = []

    for name, model_cls in models:
        model = model_cls()
        input_shape = model.get_input_dims()  # type: ignore[operator]
        seed = seeds[name]
        rows = []

        # 1. Local PyTorch run.
        print(f"Running local PyTorch benchmark: {name}...")
        local_row = benchmark_model_local(model, input_shape=input_shape, iterations=settings["iterations"], seed=seed, name=name)
        local_row["model"] = name
        rows.append(local_row)

        # 2. Export to the Rust runner's JSON model format, if needed either
        #    locally or by any device.
        needs_export = (not settings["skip_rust"]) or bool(settings["other_runtimes"]) or any(not d.skip_rust and d.name not in device_errors for d in devices)
        export_path = None
        if needs_export:
            onnx_path = settings["work_dir"] / f"{name}.onnx"
            export_path = settings["work_dir"] / f"{name}.json"
            print(f"Exporting {name} -> {export_path}...")
            export_and_run_model(model, input_shape, onnx_path=onnx_path, export_path=export_path)

        # 3. Local Rust runner, once per feature set.
        if not settings["skip_rust"]:
            for feature in settings["rust_features"]:
                report_path = settings["work_dir"] / f"{name}_{feature}.report.json"
                print(f"Running Rust benchmark: {name} [{feature}]...")
                rust_row = run_rust_benchmark(
                    rust_dir=settings["rust_dir"],
                    export_path=export_path,  # type: ignore[arg-type]
                    iterations=settings["iterations"],
                    feature=feature,
                    report_path=report_path,
                )
                # Rust doesn't know the friendly model name (it only sees the
                # exported file path) - stamp it with ours for the combined table.
                rust_row["model"] = name
                rows.append(rust_row)

        # 4. Other runtimes (tract, ONNX Runtime) on the same .onnx, locally.
        for runtime, threads in settings["other_runtimes"]:
            runner = OTHER_RUNTIME_NAMES[runtime]
            if other_build_error:
                rows.append({"runner": runner, "backend": f"{threads}t", "runs": 0, "errors": None, "model": name, "error_message": other_build_error})
                continue
            print(f"Running {runner} benchmark: {name} [{threads} thread(s)]...")
            other_row = run_other_benchmark(
                onnx_path,
                export_path,  # type: ignore[arg-type]
                runtime,
                threads,
                settings["iterations"],
                settings["work_dir"] / f"{name}_{runtime}{threads}.report.json",
            )
            other_row["model"] = name
            rows.append(other_row)

        # 5. Remote devices: PyTorch, then Rust per feature set.
        for device in devices:
            if device.name in device_errors:
                rows.append(
                    {
                        "runner": f"?@{device.name}",
                        "backend": device.name,
                        "runs": 0,
                        "errors": None,
                        "model": name,
                        "error_message": f"device unavailable, skipped: {device_errors[device.name]}",
                    }
                )
                continue

            if not device.skip_python:
                remote_py_row = remote_python_rows[device.name][name]
                remote_py_row["model"] = name
                rows.append(remote_py_row)

            if not device.skip_rust:
                device_features = device.rust_features if device.rust_features is not None else settings["rust_features"]
                for feature in device_features:
                    print(f"Running remote Rust benchmark: {name} [{feature}] on '{device.name}'...")
                    remote_rust_row = run_rust_benchmark_remote(
                        device, name, export_path, settings["iterations"], feature, settings["work_dir"], timeout=settings["device_timeout"]  # type: ignore[arg-type]
                    )
                    remote_rust_row["model"] = name
                    rows.append(remote_rust_row)

        result = {"model": name, "results": rows}
        output_to_print.append(print_results(result))
        results.append(result)

    for output in output_to_print:
        print(output)

    with open(settings["results_file"], "w") as f:
        json.dump(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "iterations": settings["iterations"],
                "seed": settings["seed"],
                "devices": [d.name for d in devices],
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\nSaved combined results to '{settings['results_file']}'.")


if __name__ == "__main__":
    main()
