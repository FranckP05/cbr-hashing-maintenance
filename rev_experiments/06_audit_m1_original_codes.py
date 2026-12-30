"""M1 — audit exact des codes binaires originaux hecbr_codes_v4.npz.

Recharge codes_base / codes_eval (bool, sans labels), reconstruit les labels
depuis le cache Camelyon16 et le split papier (seed 42), puis compte codes et
paires (code, label) sans conversion des uint64 en float (dtype structuré).

Sorties :
- results_m1_original_codes_audit.csv
- manifest_m1_original_codes_audit.json
- logs/06_audit_m1_original_codes.log (via tee)
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path("/teamspace/studios/this_studio/rev_experiments")
sys.path.insert(0, "/teamspace/studios/this_studio/hecbr_sota_camelyon")
from config.seeds import SPLIT_SEED
from data.loader import load_slides
from data.splitter import split_slides

CODES_NPZ = Path("/teamspace/studios/this_studio/hecbr_sota_camelyon/results/raw/hecbr_codes_v4.npz")
SPLITS_NPZ = BASE_DIR / "splits_01_camelyon.npz"
RES_01 = BASE_DIR / "results_01_itq_lengths.csv"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_bool_codes(bits_bool: np.ndarray) -> np.ndarray:
    """(N, 64) bool -> (N,) uint64 exact (little-endian bit order)."""
    assert bits_bool.dtype == np.bool_ and bits_bool.shape[1] == 64
    packed = np.packbits(bits_bool.astype(np.uint8), axis=1)
    return np.ascontiguousarray(packed).view(np.uint64).reshape(-1)


def stats_exact(codes_u64: np.ndarray, y: np.ndarray, bits_bool: np.ndarray) -> dict:
    """Comptages exacts code et (code,label) via dtype structuré uint64/int64."""
    dt_c = np.dtype([("c", np.uint64)])
    dt_p = np.dtype([("c", np.uint64), ("y", np.int64)])
    ca = np.empty(len(codes_u64), dtype=dt_c)
    ca["c"] = codes_u64
    u_codes, counts = np.unique(ca, return_counts=True)
    pa = np.empty(len(codes_u64), dtype=dt_p)
    pa["c"] = codes_u64
    pa["y"] = y.astype(np.int64)
    u_pairs, pair_counts = np.unique(pa, return_counts=True)
    # mixed codes = codes présents avec les deux labels
    cvals, cinv, ccounts = np.unique(u_pairs["c"], return_inverse=True, return_counts=True)
    mixed = int(np.sum(ccounts > 1))  # deux paires (code,0) et (code,1)
    # pureté des codes mixtes : fraction du label majoritaire parmi les cas
    purity_summary = {}
    if mixed:
        fracs = []
        for gi in np.flatnonzero(ccounts > 1):
            pair_mask = (cinv == gi)
            ys = u_pairs["y"][pair_mask]
            ws = pair_counts[pair_mask]
            assert set(ys.tolist()) == {0, 1}
            fracs.append(float(max(ws[0], ws[1]) / ws.sum()))
        fracs = np.asarray(fracs, dtype=np.float64)
        purity_summary = {
            "n_mixed_codes": int(len(fracs)),
            "mixed_majority_frac_mean": float(fracs.mean()),
            "mixed_majority_frac_median": float(np.median(fracs)),
            "mixed_majority_frac_min": float(fracs.min()),
            "mixed_majority_frac_max": float(fracs.max()),
        }
    pr_pair = pair_counts / len(codes_u64)
    H_code_label = float(-np.sum(pr_pair * np.log2(pr_pair)))
    p = bits_bool.mean(axis=0)
    h = -(p * np.log2(p + 1e-12) + (1 - p) * np.log2(1 - p + 1e-12))
    pr = counts / len(codes_u64)
    return {
        "n_cases": int(len(codes_u64)),
        "n_label0": int(np.sum(y == 0)),
        "n_label1": int(np.sum(y == 1)),
        "n_unique_codes": int(len(u_codes)),
        "n_unique_code_label": int(len(u_pairs)),
        "n_codes_mixed_label": mixed,
        "p1_min": float(p.min()),
        "p1_max": float(p.max()),
        "mean_bit_H": float(h.mean()),
        "sum_bit_H": float(h.sum()),
        "H_code": float(-np.sum(pr * np.log2(pr))),
        "H_joint": float(-np.sum(pr * np.log2(pr))),
        "H_code_label_pairs": H_code_label,
        "top1_bucket": int(counts.max()),
        "top5_bucket_cases": int(np.sort(counts)[-5:].sum()),
        "singleton_pct": float(100.0 * np.sum(counts == 1) / len(counts)),
        **purity_summary,
    }


def main() -> None:
    t0 = time.perf_counter()
    print(">>> Chargement NPZ original", CODES_NPZ, flush=True)
    npz = np.load(CODES_NPZ)
    print("clés NPZ:", list(npz.keys()), flush=True)
    cb = npz["codes_base"]
    ce = npz["codes_eval"]
    print(f"codes_base shape={cb.shape} dtype={cb.dtype} | codes_eval shape={ce.shape} dtype={ce.dtype}", flush=True)
    assert cb.dtype == np.bool_ and ce.dtype == np.bool_
    assert cb.shape == (1_000_000, 64) and ce.shape == (300, 64)

    print(">>> Reconstruction des labels depuis le cache + split papier", flush=True)
    sd, sl = load_slides()
    sids = sorted(sl.keys())
    b0, bv, bt = split_slides(sids, sl, seed=SPLIT_SEED)
    print(f"split: base={len(b0)} val={len(bv)} test={len(bt)}", flush=True)
    # Ordre exact : base_ids + val_ids pour X_full ; puis keep ; puis chosen test.
    full_ids = b0 + bv
    sizes = np.array([sd[s].shape[0] for s in full_ids], dtype=np.int64)
    labels = np.array([sl[s] for s in full_ids], dtype=np.int64)
    y_full = np.repeat(labels, sizes)
    keep = np.random.default_rng(SPLIT_SEED + 11).choice(len(y_full), size=1_000_000, replace=False)
    y_base = y_full[keep]

    test_ids = list(bt)
    test_sizes = np.array([sd[s].shape[0] for s in test_ids], dtype=np.int64)
    test_labels = np.array([sl[s] for s in test_ids], dtype=np.int64)
    y_test = np.repeat(test_labels, test_sizes)
    rng_q = np.random.default_rng(SPLIT_SEED + 7)
    ip, ineg = np.flatnonzero(y_test == 1), np.flatnonzero(y_test == 0)
    n_pos, n_neg = min(150, len(ip)), min(150, len(ineg))
    chosen = np.concatenate([rng_q.choice(ip, n_pos, replace=False),
                             rng_q.choice(ineg, n_neg, replace=False)])
    rng_q.shuffle(chosen)
    chosen = chosen[:300]
    y_eval = y_test[chosen]

    # Vérification croisée avec splits_01_camelyon.npz
    splits = np.load(SPLITS_NPZ)
    keep_ok = bool(np.array_equal(splits["keep"], keep.astype(np.int64)))
    chosen_ok = bool(np.array_equal(splits["eval_test_indices"], chosen.astype(np.int64)))
    print(f"keep == splits_01: {keep_ok} | chosen == splits_01: {chosen_ok}", flush=True)
    print(f"y_base counts: c0={int((y_base==0).sum())} c1={int((y_base==1).sum())} | y_eval counts: c0={int((y_eval==0).sum())} c1={int((y_eval==1).sum())}", flush=True)

    print(">>> Comptages exacts codes / paires (code,label)", flush=True)
    pk_b = pack_bool_codes(cb)
    pk_e = pack_bool_codes(ce)
    st_base = stats_exact(pk_b, y_base, cb)
    st_eval = stats_exact(pk_e, y_eval, ce)
    print("BASE:", json.dumps(st_base, indent=2), flush=True)
    print("EVAL:", json.dumps(st_eval, indent=2), flush=True)

    # Confrontation au CSV neuf results_01_itq_lengths.csv (ligne HashNetV3 L=64)
    df01 = pd.read_csv(RES_01)
    row = df01[(df01["encoder"] == "HashNetV3") & (df01["L"] == 64)].iloc[0]
    comparison = {}
    for k in ["n_unique_codes", "n_unique_code_label", "n_codes_mixed_label",
              "sum_bit_H", "H_joint", "top1_bucket", "singleton_pct", "p1_min", "p1_max"]:
        comparison[k] = {"original_npz": st_base[k], "results_01_csv": float(row[k]),
                         "delta": float(st_base[k]) - float(row[k])}
    print("Comparaison CSV results_01 (HashNetV3 L=64):", json.dumps(comparison, indent=2), flush=True)

    # Sortie CSV (une ligne par jeu de codes audité)
    rows = []
    for name, st in [("base", st_base), ("eval", st_eval)]:
        rows.append({"split": name, **st})
    out_csv = BASE_DIR / "results_m1_original_codes_audit.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    manifest = {
        "script": str(Path(__file__).resolve()),
        "source_npz": str(CODES_NPZ),
        "source_npz_sha256": sha256_file(CODES_NPZ),
        "splits_npz": str(SPLITS_NPZ),
        "splits_npz_sha256": sha256_file(SPLITS_NPZ),
        "keep_matches_splits_01": keep_ok,
        "eval_matches_splits_01": chosen_ok,
        "label_order": "full_ids = base_ids + val_ids (ordre du split papier); y_base = y_full[keep]; y_eval = y_test[chosen]",
        "dtype_for_code_label_pairs": "structured [('c','<u8'),('y','<i8')] — pas de conversion float",
        "base_stats": st_base,
        "eval_stats": st_eval,
        "comparison_with_results_01_HashNetV3_L64": comparison,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_man = BASE_DIR / "manifest_m1_original_codes_audit.json"
    with open(out_man, "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"Saved {out_csv} and {out_man} in {manifest['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
