"""Convert the HW2 TorchScript model to ONNX and check that both give the same predictions.

    python export_onnx.py          # models/lab2/model.pt -> models/lab3/model.onnx
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "models" / "lab2", ROOT / "models" / "lab3"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model = torch.jit.load(str(SRC / "model.pt"), map_location="cpu").eval()
    images = np.load(SRC / "sample_images.npy")
    labels = np.load(SRC / "sample_labels.npy")

    torch.onnx.export(
        model,
        (torch.from_numpy(images[:2]),),
        str(OUT / "model.onnx"),
        input_names=["images"],
        output_names=["probs"],
        dynamic_axes={"images": {0: "batch"}, "probs": {0: "batch"}},
        opset_version=17,
    )
    classes = json.loads((SRC / "model_info.json").read_text())["classes"]
    (OUT / "classes.json").write_text(json.dumps(classes) + "\n")

    session = ort.InferenceSession(str(OUT / "model.onnx"), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        expected = model(torch.from_numpy(images)).numpy()
    for batch in (1, 7, len(images)):  # the batch dimension really is dynamic
        got = session.run(["probs"], {"images": images[:batch]})[0]
        np.testing.assert_allclose(got, expected[:batch], atol=1e-4)
    accuracy = (expected.argmax(1) == labels).mean()
    print(f"{OUT / 'model.onnx'}: matches TorchScript; accuracy on the {len(images)} sample images {accuracy:.3f}")


if __name__ == "__main__":
    main()
