#!/usr/bin/env python3
"""M5 — audit indépendant de l'expérience lésionnelle CAMELYON16 (XML, splits, features, CSV, protocole).

Relit directement XML/masques/tissus/WSI/features/CSV sur disque et vérifie :
  1. rôles et appartenance au split papier (seed 42), 14 lames exhaustives, aucun chevauchement ;
  2. labels XML Tumor - Exclusion et règle positive/négative, couverture recalculée ;
  3. alignement grille niveau0 448 / niveau1 224, dimensions WSI, IoU XML vs masque officiel ;
  4. caractéristiques (N=3293, d=512, finies, y/row_index alignés) + ré-extraction échantillon ;
  5. CSV M5 (1226 lignes), contrôles E1/E2 appariés, shared_index_vector ;
  6. absence de fuite test (rôles disjoints, code d'expérience inspecté) ;
  7. comparaison structurée HashNetV3 M5 vs train_hecbr_v4.py.

Sorties :
  results_audit_m5.csv, manifest_audit_m5.json, results_audit_m5_comparison.csv
"""
from __future__ import annotations

import gc
import glob
import hashlib
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

BASE_DIR = Path("/teamspace/studios/this_studio/rev_experiments")
WORK = BASE_DIR / "m5_lesion_work"
WSI_DIR = BASE_DIR / "camelyon16_wsi_selected"
ANN_DIR = BASE_DIR / "camelyon16_annotations"
sys.path.insert(0, "/teamspace/studios/this_studio/hecbr_sota_camelyon")
from data.splitter import split_slides
from config.seeds import SPLIT_SEED
from openslide import OpenSlide

STRIDE = 448
READ_LEVEL = 1
READ_PX = 224


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_xml(sid: str):
    root = ET.parse(ANN_DIR / f"{sid}.xml").getroot()
    tumor, exclusion = [], []
    counts, groups = Counter(), Counter()
    for a in root.findall(".//Annotation"):
        typ, grp = a.attrib.get("Type", ""), a.attrib.get("PartOfGroup", "")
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


def build_xml_raster(sid: str, tw: int, th: int, w: int, h: int):
    tumor, exclusion, counts, groups = parse_xml(sid)
    img = Image.new("L", (tw, th), 0)
    draw = ImageDraw.Draw(img)
    sx, sy = tw / w, th / h
    for pts in tumor:
        draw.polygon([(x * sx, y * sy) for x, y in pts], fill=1)
    for pts in exclusion:
        draw.polygon([(x * sx, y * sy) for x, y in pts], fill=0)
    arr = (np.asarray(img) > 0).astype(np.uint8)
    return arr, len(tumor), len(exclusion), counts, groups


def box_fraction(arr, w, h, x0, y0, x1, y1):
    # arr shape (th,tw), mapping level0 -> grid (equivalent to arr sliced)
    th, tw = arr.shape
    gx0 = max(0, int(np.floor(x0 * tw / w)))
    gx1 = min(tw, int(np.ceil(x1 * tw / w)))
    gy0 = max(0, int(np.floor(y0 * th / h)))
    gy1 = min(th, int(np.ceil(y1 * th / h)))
    if gx1 <= gx0 or gy1 <= gy0:
        return 0.0
    return float(arr[gy0:gy1, gx0:gx1].mean())


def slide_mask_iou(sid, xml_arr):
    m = OpenSlide(str(WSI_DIR / f"{sid}_mask.tif"))
    tw = xml_arr.shape[1]
    best = min(range(m.level_count),
               key=lambda i: abs(m.level_dimensions[i][0] / float(tw) - 1.0))
    dim = m.level_dimensions[best]
    arr = np.asarray(m.read_region((0, 0), best, dim).convert("L"))
    m.close()
    if arr.shape != xml_arr.shape:
        arr = np.asarray(Image.fromarray(arr).resize((xml_arr.shape[1], xml_arr.shape[0]), Image.NEAREST))
    official = (arr == 2)
    inter = int(np.logical_and(official, xml_arr > 0).sum())
    union = int(np.logical_or(official, xml_arr > 0).sum())
    return float(inter / union) if union else float("nan")


def main():
    t0 = time.perf_counter()
    df = pd.read_csv(WORK / "m5_lesion_patch_manifest.csv")
    z = np.load(WORK / "features_m5_lesion.npz")
    splits = np.load(WORK / "splits_m5_lesion.npz")
    man_patch = json.load(open(WORK / "manifest_m5_lesion_patches.json"))
    man_feat = json.load(open(WORK / "manifest_m5_lesion_features.json"))
    man_exp = json.load(open(WORK / "manifest_m5_lesion_experiment.json"))
    exp_script = (BASE_DIR / "m5_lesion_experiment.py").read_text()
    v4_script = Path("/teamspace/studios/this_studio/hecbr_sota_camelyon/scripts/train_hecbr_v4.py").read_text()
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": str(detail)})
        print(f"[{'OK' if ok else 'FAIL'}] {name} {detail}", flush=True)
        return bool(ok)

    N = len(df)
    check("manifest_rows_3293", N == 3293, f"n={N}")
    check("manifest_columns_present", set(["role", "paper_split", "slide_id", "slide_label", "patch_id",
          "patch_row", "patch_col", "x_level0", "y_level0", "patch_size_level0", "read_level",
          "read_size_px", "label", "xml_tumor_cov", "tissue_cov", "row_index"]).issubset(df.columns))
    check("row_index_sequential", df["row_index"].tolist() == list(range(N)))
    check("patch_id_unique", df["patch_id"].is_unique)
    check("patch_size_fields", (df["patch_size_level0"] == STRIDE).all() and
          (df["read_level"] == READ_LEVEL).all() and (df["read_size_px"] == READ_PX).all())
    check("grid_alignment", (df["x_level0"] == df["patch_col"] * STRIDE).all() and
          (df["y_level0"] == df["patch_row"] * STRIDE).all())
    check("grid_nonoverlap_coords", not df.duplicated(["slide_id", "patch_row", "patch_col"]).any())
    check("labels_binary", set(df["label"].unique()) == {0, 1})
    check("role_counts", dict(Counter(df["role"])) == {"base": 960, "stream": 480, "val": 480, "test": 1373},
          dict(Counter(df["role"])))
    check("class_counts_by_role", {
        f"{r}_y{c}": int(((df["role"] == r) & (df["label"] == c)).sum())
        for r in ["base", "stream", "val", "test"] for c in [0, 1]} == man_patch["n_sampled_by_class"])

    # 1. Split papier et rôles
    root = "/teamspace/studios/this_studio/dsmil-wsi/datasets/Camelyon16"
    slide_labels = {}
    for d, lab in [("0-normal", 0), ("1-tumor", 1)]:
        for p in sorted(glob.glob(os.path.join(root, d, "*.csv"))):
            slide_labels[os.path.splitext(os.path.basename(p))[0]] = lab
    sids = sorted(slide_labels)
    b0, bv, bt = split_slides(sids, slide_labels, seed=SPLIT_SEED)
    split_sets = {"base": set(b0), "stream": set(b0), "val": set(bv), "test": set(bt)}
    role_slides = {r: sorted(df.loc[df["role"] == r, "slide_id"].unique().tolist())
                   for r in ["base", "stream", "val", "test"]}
    check("total_slides_399", len(sids) == 399, len(sids))
    check("roles_14_unique_slides", sum(len(v) for v in role_slides.values()) == 14 and
          len(set(sum(role_slides.values(), []))) == 14, role_slides)
    check("roles_match_paper_split", all(set(v).issubset(split_sets[r]) for r, v in role_slides.items()))
    check("role_slides_disjoint", all(not (set(role_slides[a]) & set(role_slides[b]))
          for i, a in enumerate(role_slides) for b in list(role_slides)[i + 1:]))
    check("manifest_roles_match_manifest_patch", role_slides == {k: sorted(v) for k, v in man_patch["roles_slides"].items()})
    check("non_exhaustive_none_selected", all(s not in set(man_patch["non_exhaustive_excluded"])
          for v in role_slides.values() for s in v))
    check("slide_labels_match", all(int(df.loc[df["slide_id"] == s, "slide_label"].iloc[0]) == slide_labels[s]
          for s in set(df["slide_id"])))

    # 2. Vérification directe XML / masques / grille / IoU
    max_cov_err = 0.0
    label_errors = 0
    grid_bounds_errors = 0
    ioU_rows = []
    xml_summary = {}
    slide_stored_iou = {x["slide_id"]: x["xml_vs_official_mask_tumor_iou"] for x in man_patch["per_slide"]}
    for sid, g in df.groupby("slide_id", sort=False):
        wsi = OpenSlide(str(WSI_DIR / f"{sid}.tif"))
        w, h = wsi.dimensions
        wsi.close()
        tissue = OpenSlide(str(WSI_DIR / f"{sid}_tissue.tif"))
        tw, th = tissue.dimensions
        tissue_arr = (np.asarray(tissue.read_region((0, 0), 0, (tw, th)).convert("L")) > 0).astype(np.uint8)
        tissue.close()
        xml_arr, n_tum, n_exc, counts, groups = build_xml_raster(sid, tw, th, w, h)
        iou = slide_mask_iou(sid, xml_arr)
        ioU_rows.append({"slide_id": sid, "iou_recomputed": round(float(iou), 4),
                         "iou_manifest": slide_stored_iou.get(sid),
                         "n_tumor_polys": n_tum, "n_excl_polys": n_exc,
                         "xml_counts": json.dumps(counts), "xml_groups": json.dumps(groups)})
        xml_summary[sid] = {"w": w, "h": h, "tw": tw, "th": th, "iou": round(float(iou), 4),
                            "n_tumor": n_tum, "n_excl": n_exc,
                            "xml_exists": (ANN_DIR / f"{sid}.xml").exists(),
                            "mask_exists": (WSI_DIR / f"{sid}_mask.tif").exists(),
                            "tissue_exists": (WSI_DIR / f"{sid}_tissue.tif").exists(),
                            "wsi_exists": (WSI_DIR / f"{sid}.tif").exists()}
        for r in g.itertuples(index=False):
            if r.x_level0 + STRIDE > w or r.y_level0 + STRIDE > h:
                grid_bounds_errors += 1
            cov = box_fraction(xml_arr, w, h, r.x_level0, r.y_level0,
                               r.x_level0 + STRIDE, r.y_level0 + STRIDE)
            tis = box_fraction(tissue_arr, w, h, r.x_level0, r.y_level0,
                               r.x_level0 + STRIDE, r.y_level0 + STRIDE)
            max_cov_err = max(max_cov_err, abs(cov - float(r.xml_tumor_cov)),
                              abs(tis - float(r.tissue_cov)))
            label_ok = ((r.label == 1 and cov >= 0.5) or
                        (r.label == 0 and cov == 0.0 and tis >= 0.5))
            if not label_ok:
                label_errors += 1
        del tissue_arr, xml_arr
        gc.collect()
    check("wsi_xml_masks_exist_all_14", all(all(v[k] for k in ["xml_exists", "mask_exists", "tissue_exists", "wsi_exists"])
          for v in xml_summary.values()))
    check("grid_bounds_inside_wsi", grid_bounds_errors == 0, grid_bounds_errors)
    check("xml_and_tissue_cov_match_manifest", max_cov_err <= 1e-3, f"max_abs_err={max_cov_err:.6f}")
    check("labels_follow_xml_exclusion_rule", label_errors == 0, f"errors={label_errors}")
    iou_err = max(abs(x["iou_recomputed"] - x["iou_manifest"]) for x in ioU_rows
                  if x["iou_manifest"] is not None)
    iou_min = min(x["iou_recomputed"] for x in ioU_rows)
    check("xml_vs_official_mask_iou_matches_manifest", iou_err <= 1e-3,
          f"max_err={iou_err:.5f} min_iou={iou_min:.4f}")

    # 3. Features et splits
    X, y_npz, row_idx = z["X"], z["y"], z["row_index"]
    check("features_shape_512", X.shape == (3293, 512) and X.dtype == np.float32, f"{X.shape} {X.dtype}")
    check("features_finite", bool(np.isfinite(X).all()))
    check("features_row_index_matches_manifest", np.array_equal(row_idx, df["row_index"].to_numpy(np.int64)))
    check("features_y_matches_manifest", np.array_equal(y_npz, df["label"].to_numpy(np.int64)))
    check("features_manifest_metadata", man_feat["feature_dim"] == 512 and man_feat["finite"] is True
          and man_feat["readback_verified"] is True and man_feat["n_patches"] == 3293)
    check("feature_extractor_code_resnet18_identity_imagenet",
          "resnet18(weights=weights)" in (BASE_DIR / "m5_lesion_extract_features.py").read_text()
          and "model.fc = torch.nn.Identity()" in (BASE_DIR / "m5_lesion_extract_features.py").read_text())
    split_ok = True
    all_idx = []
    for k in ["base", "stream", "val", "test"]:
        arr = splits[f"idx_{k}"]
        all_idx.append(arr)
        split_ok &= np.array_equal(arr, np.flatnonzero(df["role"].to_numpy() == k))
    check("splits_npz_match_manifest_roles", split_ok)
    check("splits_disjoint_union_all", len(np.unique(np.concatenate(all_idx))) == 3293 and
          sum(len(a) for a in all_idx) == 3293)

    # Ré-extraction d'un petit échantillon de features (5 patchs de rôles différents)
    sample_rows = [int(df[df["role"] == r].iloc[0]["row_index"]) for r in ["base", "stream", "val", "test"]]
    sample_rows.append(int(df[df["role"] == "test"].iloc[17]["row_index"]))
    try:
        import torch
        from torchvision import models, transforms
        torch.set_num_threads(4)
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        model = models.resnet18(weights=weights)
        model.fc = torch.nn.Identity()
        model.eval()
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=list(weights.transforms().mean), std=list(weights.transforms().std)),
        ])
        cos_sims, max_abs = [], []
        for ri in sample_rows:
            r = df.iloc[ri]
            wsi = OpenSlide(str(WSI_DIR / f"{r['slide_id']}.tif"))
            im = wsi.read_region((int(r["x_level0"]), int(r["y_level0"])), READ_LEVEL, (READ_PX, READ_PX))
            wsi.close()
            inp = tf(im.convert("RGB")).unsqueeze(0)
            with torch.no_grad():
                f = model(inp).cpu().numpy().astype(np.float32)[0]
            ref = X[ri]
            cs = float(np.dot(f, ref) / (np.linalg.norm(f) * np.linalg.norm(ref) + 1e-12))
            cos_sims.append(cs)
            max_abs.append(float(np.max(np.abs(f - ref))))
        sample_ok = min(cos_sims) > 0.9999
        check("features_sample_reextraction_consistent", sample_ok,
              f"n={len(sample_rows)} min_cos={min(cos_sims):.6f} max_abs={max(max_abs):.5f}")
        sample_feat_detail = {"rows": sample_rows, "cos_sims": cos_sims, "max_abs": max_abs}
    except Exception as exc:
        check("features_sample_reextraction_consistent", False, f"exception={exc!r}")
        sample_feat_detail = {"error": repr(exc)}

    # 4. CSV expérience M5 et contrôles appariés
    csvp = BASE_DIR / "results_m5_camelyon_lesion.csv"
    out = pd.read_csv(csvp)
    check("csv_rows_1226", len(out) == 1226, len(out))
    check("csv_required_columns", set(["dataset", "encoder", "L", "model_seed", "stage", "stream_perm_seed",
          "selection_seed", "control_type", "n_base_index", "n_queries", "n_classes", "f1_macro",
          "kept_n", "kept_frac_pct", "rejected_pct", "extra_json", "shared_index_vector"]).issubset(out.columns))
    nan_cols_core = [c for c in out.columns if c not in ("kept_n", "kept_frac_pct", "rejected_pct")]
    expected_nan_stages = {"full", "continuous_knn10", "continuous_logreg"}
    nan_ok = (int(out[nan_cols_core].isna().sum().sum()) == 0
              and set(out.loc[out["kept_n"].isna(), "stage"].unique()).issubset(expected_nan_stages)
              and int(out["kept_n"].isna().sum()) == 20
              and int(out["kept_frac_pct"].isna().sum()) == 20
              and int(out["rejected_pct"].isna().sum()) == 20)
    check("csv_nan_only_expected_kept_fields_for_full_and_continuous", nan_ok,
          f"kept_n_nan={int(out['kept_n'].isna().sum())}")
    check("csv_shared_index_vector_all_true", bool(out["shared_index_vector"].all()))
    exp_cfgs = [(enc, L, s) for L in [32, 48, 64] for enc in ["ITQ", "HashNetV3"] for s in [42, 7, 123]]
    cfg_ok = True
    control_ok = True
    for enc, L, s in exp_cfgs:
        sub = out[(out["encoder"] == enc) & (out["L"] == L) & (out["model_seed"] == s)]
        stages = Counter(sub["stage"])
        if not (stages["full"] == 1 and stages["e2_main"] == 1 and stages["e2_random"] == 10 and
                stages["e1_main"] == 5 and stages["e1_random"] == 50 and stages["e1_add_all"] == 1):
            cfg_ok = False
        e2m = sub[sub["stage"] == "e2_main"].iloc[0]
        e2r = sub[sub["stage"] == "e2_random"]
        if not ((e2r["kept_n"] == e2m["kept_n"]).all() and (e2r["n_base_index"] == e2m["kept_n"]).all()):
            control_ok = False
        e1m = sub[sub["stage"] == "e1_main"]
        e1r = sub[sub["stage"] == "e1_random"]
        for sp, g in e1m.groupby("stream_perm_seed"):
            rg = e1r[e1r["stream_perm_seed"] == sp]
            if len(rg) != 10 or not ((rg["kept_n"] == int(g.iloc[0]["kept_n"])).all()
                                     and (rg["n_base_index"] == 960 + int(g.iloc[0]["kept_n"])).all()):
                control_ok = False
        if (sub[sub["stage"].isin(["e2_main", "e2_random", "e1_main", "e1_random", "full"])]["n_queries"] != 1373).any():
            control_ok = False
    check("csv_all_18_configs_complete", cfg_ok)
    check("csv_e1_e2_controls_matched_sizes", control_ok)
    check("csv_hidden_manifest_configs_18", len(man_exp["configs"]) == 18)

    # 5. Absence de fuite test (analyse de code + rôles)
    scaler_lines = [ln.strip() for ln in exp_script.splitlines() if "StandardScaler" in ln and "fit" in ln]
    fit_lines = [ln.strip() for ln in exp_script.splitlines()
                 if re.search(r"\b(fit_itq|train_hashnet)\(Xb|\.fit\(", ln)]
    leak_patterns = [ln.strip() for ln in exp_script.splitlines()
                     if re.search(r"fit\([^\n]*(Xt|yt|idx\[['\"]test)", ln)]
    check("test_not_used_for_scaler_fit", any("X_raw[idx[\"base\"]]" in ln for ln in scaler_lines)
          and not leak_patterns, scaler_lines)
    check("test_not_used_for_encoder_fit", not leak_patterns and "fit_itq(Xb" in exp_script
          and "train_hashnet(Xb" in exp_script)
    check("roles_base_stream_val_test_disjoint_slides", all(
        not (set(role_slides[a]) & set(role_slides[b]))
        for i, a in enumerate(role_slides) for b in list(role_slides)[i + 1:]))

    # 6. Comparaison HashNetV3 M5 vs train_hecbr_v4
    comparison = [
        {"aspect": "architecture", "m5_hashnetv3": "HashNetFlex: 3 couches cachées 512 + BN + ReLU, sortie tanh; fc final 512->L",
         "train_hecbr_v4": "HashNetV3: identique (3x512 BN+ReLU, tanh), sortie 512->64", "same_or_diff": "identique (archi)"},
        {"aspect": "features d'entrée", "m5_hashnetv3": "ResNet18 ImageNet gelé 512-D, patches lésionnels 224px niveau1 (~20x), 3293 patches / 14 lames",
         "train_hecbr_v4": "Cache SimCLR 512-D Camelyon16 (399 lames, 4 886 434 patches)", "same_or_diff": "différent"},
        {"aspect": "données d'entraînement", "m5_hashnetv3": "rôle base uniquement: 960 patches (4 lames), StandardScaler fit base",
         "train_hecbr_v4": "échantillon M=20 000 tiré de tout trainval b0+bv (359 lames), L2-normalisé cache", "same_or_diff": "différent"},
        {"aspect": "paires positives/négatives", "m5_hashnetv3": "top-K=4 / Nneg=8 sur C=X_train@X_train.T (produit des features standardisées, sans normalisation L2)",
         "train_hecbr_v4": "top-K=4 / Nneg=8 sur C=Xm@Xm.T avec Xm L2-normalisé (similarité cosinus)", "same_or_diff": "différent (métrique des paires)"},
        {"aspect": "perte", "m5_hashnetv3": "ranking ReLU(cos(ua,un)-cos(ua,up)+1) + 1.0*decenter + qw*quant; qw 1e-4->0.2",
         "train_hecbr_v4": "pair_ranking_loss identique + decenter 1.0 + quantification progressive qw 1e-4->0.2", "same_or_diff": "identique (formule)"},
        {"aspect": "époques", "m5_hashnetv3": "80", "train_hecbr_v4": "20", "same_or_diff": "différent"},
        {"aspect": "batch size", "m5_hashnetv3": "128", "train_hecbr_v4": "1024", "same_or_diff": "différent"},
        {"aspect": "learning rate", "m5_hashnetv3": "1e-3", "train_hecbr_v4": "2e-4", "same_or_diff": "différent"},
        {"aspect": "longueurs de code", "m5_hashnetv3": "L ∈ {32, 48, 64}", "train_hecbr_v4": "L=64 fixe", "same_or_diff": "différent"},
        {"aspect": "graines", "m5_hashnetv3": "modèles {42, 7, 123}", "train_hecbr_v4": "seed 0", "same_or_diff": "différent"},
        {"aspect": "usage", "m5_hashnetv3": "expérience lésionnelle distincte (E1/E2, k=10 Hamming, évaluation XML test 1373 patches)",
         "train_hecbr_v4": "encodeur HeCBR original pour le benchmark glissé-lame 1M/300 requêtes", "same_or_diff": "différent"},
    ]
    pd.DataFrame(comparison).to_csv(BASE_DIR / "results_audit_m5_comparison.csv", index=False)
    check("comparison_table_written", len(comparison) == 11)

    # Sortie CSV des contrôles et manifeste
    check_df = pd.DataFrame(checks)
    out_csv = BASE_DIR / "results_audit_m5.csv"
    check_df.to_csv(out_csv, index=False)
    pd.DataFrame(ioU_rows).to_csv(BASE_DIR / "results_audit_m5_iou.csv", index=False)
    manifest = {
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "host": "Lightning",
        "artifacts_sha256": {
            "m5_lesion_patch_manifest.csv": sha256_file(WORK / "m5_lesion_patch_manifest.csv"),
            "features_m5_lesion.npz": sha256_file(WORK / "features_m5_lesion.npz"),
            "splits_m5_lesion.npz": sha256_file(WORK / "splits_m5_lesion.npz"),
            "results_m5_camelyon_lesion.csv": sha256_file(csvp),
            "manifest_m5_lesion_patches.json": sha256_file(WORK / "manifest_m5_lesion_patches.json"),
            "manifest_m5_lesion_features.json": sha256_file(WORK / "manifest_m5_lesion_features.json"),
            "manifest_m5_lesion_experiment.json": sha256_file(WORK / "manifest_m5_lesion_experiment.json"),
            "m5_lesion_experiment.py": sha256_file(BASE_DIR / "m5_lesion_experiment.py"),
            "train_hecbr_v4.py": sha256_file("/teamspace/studios/this_studio/hecbr_sota_camelyon/scripts/train_hecbr_v4.py"),
        },
        "all_checks_ok": bool(check_df["ok"].all()),
        "n_checks": int(len(check_df)),
        "n_failed": int((~check_df["ok"]).sum()),
        "checks": checks,
        "xml_summary": xml_summary,
        "iou": ioU_rows,
        "feature_sample_reextraction": sample_feat_detail,
        "split_roles_slides": role_slides,
        "protocol_comparison": comparison,
        "limits": [
            "Les codes binaires M5 ne sont pas archivés : les contrôles E1/E2 sont audités via CSV/manifest/code, pas recalculés indépendamment pour les 18 configurations.",
            "Les 18 configurations n'ont pas été ré-entraînées ; la ré-extraction de 5 features et les vérifications directes XML/splits/CSV portent l'audit.",
            "L'expérience reste limitée à 14/399 lames, 3293 patches équilibrés artificiellement, un seul extracteur gelé ResNet18 ImageNet.",
        ],
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(BASE_DIR / "manifest_audit_m5.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"\nAUDIT M5: {manifest['n_checks']} checks, {manifest['n_failed']} failed, "
          f"all_ok={manifest['all_checks_ok']} elapsed={manifest['elapsed_s']}s", flush=True)
    if not manifest["all_checks_ok"]:
        print(check_df[~check_df["ok"]].to_string(), flush=True)


if __name__ == "__main__":
    main()
