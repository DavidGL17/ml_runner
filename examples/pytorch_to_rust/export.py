"""PyTorch -> ONNX -> ml_runner JSON, plus reference data to check the Rust
output against.

Defines a small CNN classifier, exports it to ONNX with `torch.onnx.export`,
converts that with `ml_runner_exporter.export_onnx`, and saves one input with
PyTorch's output for it. Swap `SmallCnn` for your own trained model (load its
weights, call `.eval()`) and the rest stays the same.

Usage: python export.py [output_dir]
Writes model.onnx, model.json and reference.json into output_dir (default: .).
Needs: pip install torch onnx ml-runner-exporter
"""

import json
import sys
from pathlib import Path

import torch
from torch import nn

from ml_runner_exporter import export_onnx


class SmallCnn(nn.Module):
    """3x32x32 image -> 10 class scores."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 8 * 8, 32),
            nn.ReLU(),
            nn.Linear(32, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    model = SmallCnn().eval()  # eval(): BatchNorm uses its running stats, as at inference
    example = torch.randn(1, 3, 32, 32)  # batch of 1; ml_runner drops the batch dimension

    # 1. PyTorch -> ONNX. Input/output names become the tensor names in Rust.
    # dynamo=False picks the TorchScript-based exporter, which is what
    # ml-runner-exporter is tested against. PyTorch >= 2.9 defaults to the
    # torch.export-based one and warns that this path is deprecated.
    onnx_path = out_dir / "model.onnx"
    torch.onnx.export(
        model,
        (example,),
        str(onnx_path),
        input_names=["image"],
        output_names=["scores"],
        opset_version=17,
        dynamo=False,
    )

    # 2. ONNX -> ml_runner JSON (same as `ml-runner-export model.onnx -o model.json`).
    exported = export_onnx(str(onnx_path))
    (out_dir / "model.json").write_text(json.dumps(exported))

    # 3. Reference data: flat, row-major, without the batch dimension.
    with torch.no_grad():
        scores = model(example)
    reference = {
        "inputs": {"image": example.reshape(-1).tolist()},
        "outputs": {"scores": scores.reshape(-1).tolist()},
    }
    (out_dir / "reference.json").write_text(json.dumps(reference))
    print(f"Wrote {onnx_path}, {out_dir / 'model.json'} and {out_dir / 'reference.json'}")


if __name__ == "__main__":
    main()
