"""
Score an identity document with the multi-task ResNet50 from train_idnet.py.

    python predict_idnet.py path/to/image.png [--model idnet_r50.pt]

As a library:
    from predict_idnet import IdnetClassifier
    IdnetClassifier().predict("doc.png")
    # {"label": "fake", "fake_probability": 0.91, "document_type": "passport", "document_type_confidence": 0.99}
"""

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from agent import idnet_data as D  # noqa: E402
from train_idnet import NORM, MultiTaskResNet  # noqa: E402


class IdnetClassifier:
    def __init__(self, weights=HERE / "idnet_r50.pt", threshold=0.5):
        ck = torch.load(weights, map_location="cpu")
        self.model = MultiTaskResNet(pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.doc_types, self.threshold = ck["doc_types"], threshold
        self.tf = transforms.Compose([transforms.ToTensor(), NORM])

    def predict(self, path):
        im = Image.fromarray(D.load_cnn_rgb(path))  # same preprocessing as training
        with torch.no_grad():
            fl, dl = self.model(self.tf(im).unsqueeze(0))
        p = torch.sigmoid(fl).item()
        probs = torch.softmax(dl, 1)[0]
        k = int(probs.argmax())
        return {"label": "fake" if p >= self.threshold else "genuine", "fake_probability": round(p, 4),
                "document_type": self.doc_types[k], "document_type_confidence": round(float(probs[k]), 3)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default=str(HERE / "idnet_r50.pt"))
    a = ap.parse_args()
    print(IdnetClassifier(a.model).predict(a.image))
