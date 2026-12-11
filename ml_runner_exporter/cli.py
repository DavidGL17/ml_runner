"""Command-line entry point: `ml-runner-export model.onnx -o model.json`."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from ml_runner_exporter.onnx_exporter import export_onnx


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ml-runner-export",
        description="Export an ONNX model to the JSON format run by the ml_runner Rust crate.",
    )
    parser.add_argument("model_path", type=Path, help="path to the input .onnx model")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="path of the JSON file to write (default: the model path with a .json extension)",
    )
    args = parser.parse_args(argv)

    model_path: Path = args.model_path
    output_path: Path = args.output or model_path.with_suffix(".json")
    exported = export_onnx(str(model_path))
    with output_path.open("w") as f:
        json.dump(exported, f)
    print(f"Model exported to {output_path}")


if __name__ == "__main__":
    main()
