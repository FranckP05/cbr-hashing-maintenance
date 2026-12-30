#!/usr/bin/env python3
"""Extract 512-D ResNet18 (ImageNet) features for M5 lesion patches.

Input: m5_lesion_work/m5_lesion_patch_manifest.csv (selected patches, labels
from CAMELYON16 XML polygons). Output: features_m5_lesion.npz (X float32
[N,512], y int64, row_index int64) + manifest JSON.
Test slides are never used for fitting anything; feature extraction is
label-agnostic and deterministic.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision import models, transforms
import torchvision
from openslide import OpenSlide

BASE_DIR = Path("/teamspace/studios/this_studio/rev_experiments")
WORK = BASE_DIR / "m5_lesion_work"
WSI_DIR = BASE_DIR / "camelyon16_wsi_selected"
LOG = BASE_DIR / "logs" / "m5_lesion_extract_features.log"


def main():
    t_start = time.perf_counter()
    torch.set_num_threads(4)
    df = pd.read_csv(WORK / "m5_lesion_patch_manifest.csv")
    assert df["row_index"].tolist() == list(range(len(df)))
    assert df["patch_id"].is_unique
    N = len(df)
    print(f"Patches: {N}; counts by role/label: "
          f"{df.groupby(['role', 'label']).size().to_dict()}", flush=True)
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=list(weights.transforms().mean),
                             std=list(weights.transforms().std)),
    ])
    X = np.zeros((N, 512), dtype=np.float32)
    bs = 32
    for sid, g in df.groupby("slide_id", sort=False):
        t0 = time.perf_counter()
        wsi = OpenSlide(str(WSI_DIR / f"{sid}.tif"))
        rows = g.to_dict("records")
        feats = []
        for s in range(0, len(rows), bs):
            chunk = rows[s:s + bs]
            imgs = []
            for r in chunk:
                im = wsi.read_region((int(r["x_level0"]), int(r["y_level0"])),
                                     int(r["read_level"]),
                                     (int(r["read_size_px"]), int(r["read_size_px"])))
                imgs.append(tf(im.convert("RGB")))
            batch = torch.stack(imgs)
            with torch.no_grad():
                f = model(batch).cpu().numpy().astype(np.float32)
            feats.append(f)
        wsi.close()
        f = np.concatenate(feats, axis=0)
        assert f.shape == (len(rows), 512)
        idx = g["row_index"].to_numpy(dtype=np.int64)
        X[idx] = f
        print(f"  {sid:10s} n={len(rows):4d} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    assert np.isfinite(X).all()
    np.savez_compressed(WORK / "features_m5_lesion.npz",
                        X=X, y=df["label"].to_numpy(dtype=np.int64),
                        row_index=df["row_index"].to_numpy(dtype=np.int64))
    # readback verification from disk
    z = np.load(WORK / "features_m5_lesion.npz")
    X2 = z["X"]
    assert X2.shape == (N, 512) and np.isfinite(X2).all()
    assert np.array_equal(z["y"], df["label"].to_numpy(dtype=np.int64))
    meta = {
        "script": str(Path(__file__).resolve()),
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "feature_extractor": "torchvision resnet18(weights=IMAGENET1K_V1), fc=Identity",
        "feature_dim": 512,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "weights": str(weights),
        "preprocess": {"ToTensor": True,
                       "Normalize_mean": list(weights.transforms().mean),
                       "Normalize_std": list(weights.transforms().std)},
        "input_patch": "224x224 at openslide level 1 (~20x); level0 origin in manifest",
        "n_patches": N,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "features_npz": str(WORK / "features_m5_lesion.npz"),
        "readback_verified": True,
        "finite": True,
    }
    with open(WORK / "manifest_m5_lesion_features.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"Saved {WORK/'features_m5_lesion.npz'} shape={X2.shape} finite=True "
          f"elapsed={time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
