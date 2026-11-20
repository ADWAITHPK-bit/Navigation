"""Export the exact pinned lane checkpoint once. The Jetson needs only OpenCV DNN."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parents[1] / "src/igvc_vehicle"
sys.path.insert(0, str(PACKAGE))
MODEL_DIR = PACKAGE / "igvc_vehicle/model"
CHECKPOINT_SHA = "4cf416c118b377151e21f5ee164acc5cf0282649417655e340cd84e0331cdea8"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MODEL_DIR / "v2_best.onnx")
    args = parser.parse_args()
    checkpoint = MODEL_DIR / "v2_best.pth"
    if sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA:
        raise ValueError("Lane checkpoint hash mismatch")
    import torch
    import onnx
    import cv2
    import numpy as np
    from igvc_vehicle.model.model import MobileNetV2_UNet

    torch.set_num_threads(2)
    model = MobileNetV2_UNet()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    model.eval()
    example = torch.randn(1, 3, 256, 512, generator=torch.Generator().manual_seed(7))
    temporary = args.output.with_suffix(".tmp.onnx")
    try:
        torch.onnx.export(model, example, str(temporary), input_names=["rgb"],
                          output_names=["probability"], opset_version=11, dynamo=False)
        onnx.checker.check_model(str(temporary))
        net = cv2.dnn.readNetFromONNX(str(temporary))
        cv2.setNumThreads(2)
        net.setInput(example.numpy())
        actual = net.forward()
        with torch.no_grad():
            expected = model(example).numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=2e-5)
        temporary.replace(args.output)
        print(f"{args.output} SHA256 {sha256(args.output.read_bytes()).hexdigest()}")
        print(f"Maximum absolute PyTorch/OpenCV difference {np.max(np.abs(actual-expected)):.8f}")
    finally:
        if temporary.exists():
            temporary.unlink()


if __name__ == "__main__":
    main()
