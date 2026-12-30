#!/usr/bin/env python3
"""M5 CAMELYON16 lesion-level patch selection with XML polygon labels.

Protocol:
- Only exhaustively annotated tumor slides from the paper split are used
  (README of CAMELYON16 excludes 20 non-exhaustive slides; none selected).
- Roles (disjoint slides, all from paper split via split_slides(seed=42)):
    base:   test_114, test_073, tumor_058, test_026       (base split)
    stream: tumor_078, test_040                           (base split)
    val:    test_016, tumor_031                           (validation split)
    test:   tumor_064, tumor_011, test_027, test_002,
            test_108, tumor_102                           (test split)
- Patch: 224x224 pixels at level 1 (~20x, mpp ~0.45); level-0 footprint
  448x448 px; non-overlapping grid aligned to multiples of 448 at level 0.
- Label from XML polygons rasterized at tissue-mask grid (~1/8 of level 0):
    positive (1): Tumor polygon coverage of patch >= 0.50
    negative (0): coverage == 0 AND tissue fraction >= 0.50
    partial/background: excluded from the labelled dataset and reported.
  Exclusion polygons are erased from Tumor (official CAMELYON16 definition).
- Equal numbers of positive and negative patches sampled per slide
  (up to 120 each) with deterministic per-slide RNG; IDs/coords/coverage saved.
"""
import glob
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from openslide import OpenSlide

BASE_DIR = Path("/teamspace/studios/this_studio/rev_experiments")
WSI_DIR = BASE_DIR / "camelyon16_wsi_selected"
ANN_DIR = BASE_DIR / "camelyon16_annotations"
OUT_DIR = BASE_DIR / "m5_lesion_work"
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "overlays").mkdir(parents=True, exist_ok=True)

ROLES = {
    "base": ["test_114", "test_073", "tumor_058", "test_026"],
    "stream": ["tumor_078", "test_040"],
    "val": ["test_016", "tumor_031"],
    "test": ["tumor_064", "tumor_011", "test_027", "test_002", "test_108", "tumor_102"],
}
NON_EXHAUSTIVE = {
    "tumor_010", "tumor_015", "tumor_018", "tumor_020", "tumor_025", "tumor_029",
    "tumor_033", "tumor_034", "tumor_044", "tumor_046", "tumor_051", "tumor_054",
    "tumor_055", "tumor_056", "tumor_067", "tumor_079", "tumor_085", "tumor_092",
    "tumor_095", "tumor_110",
}
TARGET_PER_CLASS = 120
READ_LEVEL = 1
PATCH_SIZE_LEVEL1 = 224
STRIDE_LEVEL0 = 448
SEED_BASE = 20261224


def parse_xml_polygons(sid):
    path = ANN_DIR / f"{sid}.xml"
    root = ET.parse(path).getroot()
    tumor, exclusion = [], []
    counts = Counter()
    groups = Counter()
    for a in root.findall(".//Annotation"):
        typ = a.attrib.get("Type", "")
        grp = a.attrib.get("PartOfGroup", "")
        counts[typ] += 1
        groups[grp] += 1
        if typ != "Polygon":
            continue
        pts = [(float(c.attrib["X"]), float(c.attrib["Y"])) for c in a.findall(".//Coordinate")]
        if len(pts) < 3:
            continue
        if grp == "Tumor":
            tumor.append(pts)
        elif grp == "Exclusion":
            exclusion.append(pts)
    return tumor, exclusion, dict(counts), dict(groups)


def build_raster(sid, tw, th, w, h):
    tumor_polys, excl_polys, counts, groups = parse_xml_polygons(sid)
    img = Image.new("L", (tw, th), 0)
    draw = ImageDraw.Draw(img)
    sx, sy = tw / w, th / h
    for pts in tumor_polys:
        draw.polygon([(x * sx, y * sy) for x, y in pts], fill=1)
    for pts in excl_polys:
        draw.polygon([(x * sx, y * sy) for x, y in pts], fill=0)
    arr = (np.asarray(img) > 0).astype(np.uint8)
    return arr, dict(xml_counts=counts, xml_groups=groups, n_tumor_polys=len(tumor_polys), n_excl_polys=len(excl_polys))


def integral(a):
    return np.pad(a.astype(np.int32).cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32), ((1, 0), (1, 0)))


def box_frac(ii, tw, th, x0, y0, x1, y1):
    x0 = max(0, min(tw, x0)); x1 = max(0, min(tw, x1))
    y0 = max(0, min(th, y0)); y1 = max(0, min(th, y1))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    s = int(ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0])
    return s / float((x1 - x0) * (y1 - y0))


def slide_mask_stats(sid, tw, th, xml_arr, w, h):
    m = OpenSlide(str(WSI_DIR / f"{sid}_mask.tif"))
    best = min(range(m.level_count),
               key=lambda i: abs(m.level_dimensions[i][0] / float(tw) - 1.0))
    dim = m.level_dimensions[best]
    arr = np.asarray(m.read_region((0, 0), best, dim).convert("L"))
    m.close()
    if arr.shape != (th, tw):
        arr = np.asarray(Image.fromarray(arr).resize((tw, th), Image.NEAREST))
    official_tumor = (arr == 2)
    inter = int(np.logical_and(official_tumor, xml_arr > 0).sum())
    union = int(np.logical_or(official_tumor, xml_arr > 0).sum())
    iou = inter / union if union else float("nan")
    return official_tumor, iou


def make_overlay(sid, w, h, xml_arr, tissue_arr, selected_rows):
    """Thumbnail with XML tumor contours + sampled patch boxes + crop montage."""
    wsi = OpenSlide(str(WSI_DIR / f"{sid}.tif"))
    thumb = wsi.get_thumbnail((1100, 1100)).convert("RGB")
    tw, th = thumb.size
    dr = ImageDraw.Draw(thumb)
    sx, sy = tw / w, th / h
    tumor_polys, excl_polys, _, _ = parse_xml_polygons(sid)
    for pts in excl_polys:
        dr.line([(x * sx, y * sy) for x, y in pts] + [(pts[0][0] * sx, pts[0][1] * sy)], fill=(255, 255, 0), width=1)
    for pts in tumor_polys:
        dr.line([(x * sx, y * sy) for x, y in pts] + [(pts[0][0] * sx, pts[0][1] * sy)], fill=(0, 255, 0), width=2)
    for r in selected_rows[:80]:
        x0, y0 = r["x_level0"], r["y_level0"]
        col = (255, 0, 0) if r["label"] == 1 else (0, 128, 255)
        dr.rectangle([x0 * sx, y0 * sy, (x0 + STRIDE_LEVEL0) * sx, (y0 + STRIDE_LEVEL0) * sy], outline=col, width=2)
    thumb.save(OUT_DIR / "overlays" / f"{sid}_overlay.png")
    # montage: 4 positives + 4 negatives crops at level1
    pos = [r for r in selected_rows if r["label"] == 1][:4]
    neg = [r for r in selected_rows if r["label"] == 0][:4]
    crops = pos + neg
    canvas = Image.new("RGB", (4 * 224, 2 * 224), "white")
    for k, r in enumerate(crops):
        im = wsi.read_region((r["x_level0"], r["y_level0"]), READ_LEVEL, (224, 224)).convert("RGB")
        d2 = ImageDraw.Draw(im)
        lab = "T" if r["label"] == 1 else "N"
        d2.rectangle([0, 0, 70, 18], fill=(255, 0, 0) if r["label"] == 1 else (0, 100, 255))
        d2.text((4, 3), f"{lab} {r['xml_tumor_cov']:.2f}", fill="white")
        canvas.paste(im, ((k % 4) * 224, (k // 4) * 224))
    canvas.save(OUT_DIR / "overlays" / f"{sid}_crops.png")
    wsi.close()


def main():
    t_start = time.perf_counter()
    # Validate roles against paper split
    sys.path.insert(0, "/teamspace/studios/this_studio/hecbr_sota_camelyon")
    from data.splitter import split_slides
    from config.seeds import SPLIT_SEED
    root = "/teamspace/studios/this_studio/dsmil-wsi/datasets/Camelyon16"
    slide_labels = {}
    for d, lab in [("0-normal", 0), ("1-tumor", 1)]:
        for p in sorted(glob.glob(os.path.join(root, d, "*.csv"))):
            slide_labels[os.path.splitext(os.path.basename(p))[0]] = lab
    sids = sorted(slide_labels)
    b0, bv, bt = split_slides(sids, slide_labels, seed=SPLIT_SEED)
    split_sets = {"base": set(b0), "stream": set(b0), "val": set(bv), "test": set(bt)}
    all_selected = [s for sl in ROLES.values() for s in sl]
    assert len(all_selected) == len(set(all_selected)) == 14
    for role, sl in ROLES.items():
        for s in sl:
            assert s in split_sets[role], f"{s} not in paper split {role}"
            assert s not in NON_EXHAUSTIVE, f"{s} non-exhaustive"
            assert os.path.exists(WSI_DIR / f"{s}.tif"), s
    print("Split validation OK: 14 slides, all exhaustive, roles match paper split", flush=True)
    print({r: len(v) for r, v in ROLES.items()}, flush=True)

    rows = []
    slide_summary = []
    idx = 0
    for role, slides in ROLES.items():
        for sid in slides:
            idx += 1
            t0 = time.perf_counter()
            wsi = OpenSlide(str(WSI_DIR / f"{sid}.tif"))
            w, h = wsi.dimensions
            tissue_s = OpenSlide(str(WSI_DIR / f"{sid}_tissue.tif"))
            tw, th = tissue_s.dimensions
            tissue_arr = (np.asarray(tissue_s.read_region((0, 0), 0, (tw, th)).convert("L")) > 0).astype(np.uint8)
            tissue_s.close()
            xml_arr, xml_info = build_raster(sid, tw, th, w, h)
            official_tumor, iou = slide_mask_stats(sid, tw, th, xml_arr, w, h)
            ii_xml = integral(xml_arr)
            ii_tis = integral(tissue_arr)

            # grid patches fully inside level0
            ncols = w // STRIDE_LEVEL0
            nrows = h // STRIDE_LEVEL0
            cols0 = np.arange(ncols, dtype=np.int64) * STRIDE_LEVEL0
            rows0 = np.arange(nrows, dtype=np.int64) * STRIDE_LEVEL0
            x0t = np.floor(cols0 * tw / w).astype(np.int64)
            x1t = np.ceil((cols0 + STRIDE_LEVEL0) * tw / w).astype(np.int64)
            y0t = np.floor(rows0 * th / h).astype(np.int64)
            y1t = np.ceil((rows0 + STRIDE_LEVEL0) * th / h).astype(np.int64)
            area = ((y1t - y0t)[:, None] * (x1t - x0t)[None, :]).astype(np.float64)

            def grid_cov(ii):
                s = (ii[np.ix_(y1t, x1t)] - ii[np.ix_(y0t, x1t)]
                     - ii[np.ix_(y1t, x0t)] + ii[np.ix_(y0t, x0t)])
                return s.astype(np.float64) / area

            cov = grid_cov(ii_xml)
            tf = grid_cov(ii_tis)
            pos_mask = cov >= 0.5
            neg_mask = (cov == 0.0) & (tf >= 0.5)
            n_partial = int(np.sum((cov > 0.0) & (cov < 0.5)))
            n_bg = int(np.sum((cov == 0.0) & (tf < 0.5)))
            pos_rc = np.argwhere(pos_mask)
            neg_rc = np.argwhere(neg_mask)
            rng = np.random.default_rng(SEED_BASE + idx)
            pos_sel = np.arange(len(pos_rc)) if len(pos_rc) <= TARGET_PER_CLASS else rng.choice(len(pos_rc), TARGET_PER_CLASS, replace=False)
            neg_sel = np.arange(len(neg_rc)) if len(neg_rc) <= TARGET_PER_CLASS else rng.choice(len(neg_rc), TARGET_PER_CLASS, replace=False)
            for lab, rc, sel, vals in [(1, pos_rc, pos_sel, cov[pos_rc[:, 0], pos_rc[:, 1]]),
                                       (0, neg_rc, neg_sel, cov[neg_rc[:, 0], neg_rc[:, 1]])]:
                chosen = sorted([(int(rc[k, 0]), int(rc[k, 1]), float(vals[k])) for k in sel])
                for rr, cc, val in chosen:
                    x0, y0 = cc * STRIDE_LEVEL0, rr * STRIDE_LEVEL0
                    rows.append({
                        "role": role, "paper_split": "base" if role in {"base", "stream"} else role, "slide_id": sid,
                        "slide_label": int(slide_labels[sid]),
                        "patch_id": f"{sid}_r{rr:04d}_c{cc:04d}",
                        "patch_row": int(rr), "patch_col": int(cc),
                        "x_level0": int(x0), "y_level0": int(y0),
                        "patch_size_level0": STRIDE_LEVEL0,
                        "read_level": READ_LEVEL, "read_size_px": PATCH_SIZE_LEVEL1,
                        "label": int(lab),
                        "xml_tumor_cov": round(float(val), 4),
                        "tissue_cov": round(float(tf[rr, cc]), 4),
                    })
            # save overlays for 2 representative slides
            overlay_info = ""
            if sid in {"test_114", "tumor_064"}:
                make_overlay(sid, w, h, xml_arr, tissue_arr, [r for r in rows if r["slide_id"] == sid])
                overlay_info = f"{sid}_overlay.png/{sid}_crops.png"
            n_pos_av, n_neg_av = len(pos_rc), len(neg_rc)
            pos_pick, neg_pick = pos_sel, neg_sel
            slide_summary.append({
                "role": role, "slide_id": sid, "wsi_dims": [w, h], "tissue_grid": [tw, th],
                "grid_rows": nrows, "grid_cols": ncols,
                "available_positive": n_pos_av, "available_negative": n_neg_av,
                "available_partial": n_partial, "available_background": n_bg,
                "sampled_positive": len(pos_pick), "sampled_negative": len(neg_pick),
                "xml_vs_official_mask_tumor_iou": None if np.isnan(iou) else round(float(iou), 4),
                "overlay": overlay_info,
                **xml_info,
            })
            print(f"[{role:6s}] {sid:10s} dims={w}x{h} grid={nrows}x{ncols} "
                  f"avail pos={n_pos_av} neg={n_neg_av} partial={n_partial} bg={n_bg} "
                  f"sampled=({len(pos_pick)},{len(neg_pick)}) xml IoU={iou:.3f} "
                  f"t={time.perf_counter()-t0:.1f}s", flush=True)
            wsi.close()
            del xml_arr, tissue_arr, official_tumor, ii_xml, ii_tis, cov, tf

    df = pd.DataFrame(rows)
    df["row_index"] = np.arange(len(df), dtype=np.int64)
    csv_path = OUT_DIR / "m5_lesion_patch_manifest.csv"
    df.to_csv(csv_path, index=False)
    # split index arrays
    split_idx = {role: df.index[df["role"] == role].to_numpy(dtype=np.int64) for role in ROLES}
    np.savez_compressed(OUT_DIR / "splits_m5_lesion.npz", **{f"idx_{k}": v for k, v in split_idx.items()})
    summary = {
        "script": str(Path(__file__).resolve()),
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "CAMELYON16 public S3 s3://camelyon-dataset/CAMELYON16/ (CC0)",
        "roles_slides": ROLES,
        "non_exhaustive_excluded": sorted(NON_EXHAUSTIVE),
        "paper_split_seed": int(SPLIT_SEED),
        "patch": {
            "read_level": READ_LEVEL, "read_size_px": PATCH_SIZE_LEVEL1,
            "stride_level0": STRIDE_LEVEL0,
            "effective_mpp": "level1; ~0.45 um/px (20x)",
            "label_rule": "positive if XML Tumor-Exclusion coverage >= 0.50; negative if coverage == 0 and tissue mask coverage >= 0.50; partial (0<cov<0.5) and background excluded; exhaustive slides only",
        },
        "target_per_class_per_slide": TARGET_PER_CLASS,
        "sampling_seed_base": SEED_BASE,
        "per_slide": slide_summary,
        "n_sampled": {r: int((df["role"] == r).sum()) for r in ROLES},
        "n_sampled_by_class": {f"{r}_y{c}": int(((df["role"] == r) & (df["label"] == c)).sum()) for r in ROLES for c in (0, 1)},
        "manifest_csv": str(csv_path),
        "splits_npz": str(OUT_DIR / "splits_m5_lesion.npz"),
    }
    with open(OUT_DIR / "manifest_m5_lesion_patches.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Saved {csv_path} rows={len(df)} cols={list(df.columns)}", flush=True)
    print(f"Rows by role/class: {summary['n_sampled_by_class']}", flush=True)
    print(f"Elapsed {time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
