"""Repo-local shortcut for the `ml-runner-export` command.

    poetry run python main.py --model-path model.onnx --output-path export.json
"""

import argparse

from ml_runner_exporter.cli import main

parser = argparse.ArgumentParser(description="Export ONNX model to JSON")
parser.add_argument("--model-path", type=str, required=True, help="Path to the input ONNX model")
parser.add_argument("--output-path", type=str, required=True, help="Path to the output JSON file")
args = parser.parse_args()

main([args.model_path, "--output", args.output_path])
