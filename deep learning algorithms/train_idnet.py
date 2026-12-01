"""
Train one multi-task ResNet50 on idnet_sample/ (600 real + 600 fake full-size images, 3 document types):
  head 1: is the document fake?  (1 logit)
  head 2: which document type?   (3 logits: passport, drivers_license, national_id)

Trains on a grouped 80% split (a real image and its fake twin stay together), evaluates on the other 20%,
and saves the weights plus the held-out metrics:   python train_idnet.py [--epochs 8]
Outputs: idnet_r50.pt (gitignored) and idnet_r50.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from torchvision import models, transforms

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from agent import idnet_data as D  # noqa: E402

NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


class MultiTaskResNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = models.resnet50(weights="DEFAULT" if pretrained else None)
        n = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.fraud = nn.Linear(n, 1)
        self.doc = nn.Linear(n, len(D.DOC_TYPES))

    def forward(self, x):
        f = self.backbone(x)
        return self.fraud(f).squeeze(1), self.doc(f)


class Docs(torch.utils.data.Dataset):
    def __init__(self, paths, fake, dtype, train):
        self.paths, self.fake, self.dtype = paths, fake, dtype
        aug = [transforms.ColorJitter(0.1, 0.1)] if train else []  # no flips/rotations: they would distort the text
        self.tf = transforms.Compose([*aug, transforms.ToTensor(), NORM])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.fromarray(D.load_cnn_rgb(self.paths[i]))
        return self.tf(im), float(self.fake[i]), int(self.dtype[i])


def evaluate(model, loader, dev):
    model.eval()
    pf, pd_ = [], []
    with torch.no_grad():
        for x, _, _ in loader:
            fl, dl = model(x.to(dev))
            pf.append(torch.sigmoid(fl).cpu())
            pd_.append(torch.softmax(dl, 1).cpu())
    return torch.cat(pf).numpy(), torch.cat(pd_).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--name", default="idnet_r50")
    args = ap.parse_args()

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    paths, fake, dtype, groups = D.load_samples()
    tr, te = D.split_indices(fake, dtype, groups)
    print(f"device {dev}; {len(paths)} images; train {len(tr)}, test {len(te)}", flush=True)

    torch.manual_seed(D.SEED)
    model = MultiTaskResNet().to(dev)
    for m in (model.backbone.conv1, model.backbone.bn1, model.backbone.layer1):  # frozen: saves memory and time
        for prm in m.parameters():
            prm.requires_grad = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    bce, ce = nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss()
    mk = lambda idx, train: torch.utils.data.DataLoader(  # noqa: E731
        Docs([paths[i] for i in idx], fake[idx], dtype[idx], train), batch_size=args.bs, shuffle=train)
    train_dl, test_dl = mk(tr, True), mk(te, False)

    ckpt = HERE / f"{args.name}.ckpt"  # saved every epoch so a crash or OS kill can resume instead of restarting
    start = 0
    if ckpt.exists():
        c = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(c["model"])
        model.to(dev)
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        start = c["epoch"]
        print(f"resumed from epoch {start}", flush=True)

    for ep in range(start, args.epochs):
        model.train()
        for m in model.modules():  # a batch of 4 is too small to estimate batch-norm statistics: keep the pretrained ones
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        tot, t0 = 0.0, time.time()
        for step, (x, yf, yd) in enumerate(train_dl):
            x, yf, yd = x.to(dev), yf.float().to(dev), yd.to(dev)
            opt.zero_grad()
            fl, dl = model(x)
            loss = bce(fl, yf) + ce(dl, yd)
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
            if dev.type == "mps" and step % 10 == 0:
                torch.mps.empty_cache()  # keeps unified memory from creeping into swap
        sched.step()
        pf, _ = evaluate(model, test_dl, dev)
        print(f"  epoch {ep + 1}/{args.epochs} loss {tot / len(tr):.4f}  test auc {roc_auc_score(fake[te], pf):.3f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep + 1}, ckpt)

    pf, pdoc = evaluate(model, test_dl, dev)
    pred = (pf >= 0.5).astype(int)
    y, td = fake[te], dtype[te]
    res = {
        "model": "ResNet50 (multi-task)",
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, pf),
        "confusion_matrix [[TN,FP],[FN,TP]]": confusion_matrix(y, pred).tolist(),
        "accuracy_by_document_type": {t: float((pred[td == i] == y[td == i]).mean()) for i, t in enumerate(D.DOC_TYPES)},
        "document_type_accuracy": float((pdoc.argmax(1) == td).mean()),
        "document_type_confusion": confusion_matrix(td, pdoc.argmax(1)).tolist(),
        "document_types": D.DOC_TYPES,
        "args": vars(args),
    }
    print(json.dumps(res, indent=2))
    (HERE / f"{args.name}.json").write_text(json.dumps(res, indent=2))
    np.savez(HERE / f"{args.name}_probs.npz", probs=pf, labels=y, paths=np.array([paths[i] for i in te]))
    torch.save({"state_dict": model.cpu().state_dict(), "doc_types": D.DOC_TYPES, "hw": D.CNN_HW},
               HERE / f"{args.name}.pt")
    ckpt.unlink(missing_ok=True)
    print(f"saved {HERE / args.name}.pt")


if __name__ == "__main__":
    main()
