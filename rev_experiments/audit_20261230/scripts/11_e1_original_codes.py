"""Analyse 3 — E1 sur les codes originaux hecbr_codes_v4.npz.

Étapes :
  1. Reconstruire exactement les splits du benchmark (split_slides 42, keep
     rng(53), flux 100k = rng(7) sur les cas de validation non conservés,
     requêtes 300 = rng(49) stratifiées 50/50) et vérifier l'égalité avec
     splits_01_camelyon.npz.
  2. Recharger le checkpoint original HashNetV3, recalculer mu/sd sur X_base,
     réencoder X_base et X_eval et vérifier BIT-À-BIT l'égalité avec
     codes_base/codes_eval de hecbr_codes_v4.npz (0 différence attendu).
     Le NPZ ne contient pas le flux : les codes des 100 000 cas du flux sont
     ensuite obtenus avec le MÊME checkpoint, les MÊMES mu/sd et le même seuil
     u >= 0 ; la vérification base/eval atteste l'identité d'encodeur/protocole.
  3. E1 sur les codes originaux : clés (code uint64, label int64) exactes,
     trois ordres d'arrivée (permutations 42, 7, 123), taux de rejet, nombre
     conservé, Macro-F1 avec départage canonique (distance ASC, indice ASC),
     et cinq contrôles aléatoires stratifiés appariés (graines 42, 7, 123,
     2024, 2025) de même taille et mêmes effectifs de classes.
  4. Macro-F1 canonique de la base complète 1M (et variante argpartition pour
     comparaison avec le benchmark publié).

Sorties dans audit_20261230/ : results/results_11_*.csv, logs, manifeste,
splits_11_e1_original_stream.npz et identifiants de cas CSV.
"""
from __future__ import annotations

import gc
import hashlib
import json
import pickle
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch

ROOT = Path("/teamspace/studios/this_studio")
BASE_DIR = ROOT / "rev_experiments" / "audit_20261230"
RESULTS_DIR = BASE_DIR / "results"
MANIFEST_DIR = BASE_DIR / "manifests"
INDICES_DIR = BASE_DIR / "indices"
for p in (RESULTS_DIR, MANIFEST_DIR, INDICES_DIR):
    p.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "hecbr_sota_camelyon"))
from config.seeds import SPLIT_SEED  # noqa: E402
from config.paths import HECBR_MODEL_PATH, HECBR_CODES_V4_NPZ  # noqa: E402
from data.splitter import split_slides  # noqa: E402
from data.preprocessing import l2_normalize  # noqa: E402
from scripts.train_hecbr_v4 import HashNetV3  # noqa: E402
from indexes.hecbr_index import _popcount64  # noqa: E402
from benchmark.metrics import macro_f1  # noqa: E402

CACHE_FILE = ROOT / "lsh_camelyon" / "results" / "raw" / "camelyon16_slides_cache.pkl"
SPLITS_01_NPZ = ROOT / "rev_experiments" / "splits_01_camelyon.npz"
MANIFEST_01_JSON = ROOT / "rev_experiments" / "manifest_01_camelyon.json"
STREAM_PERM_SEEDS = [42, 7, 123]
SELECTION_SEEDS = [42, 7, 123, 2024, 2025]
K = 10
N_BASE = 1_000_000
N_STREAM = 100_000
N_EVAL = 300


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.view(np.uint8)).hexdigest()


def pack_codes(bits_bool: np.ndarray) -> np.ndarray:
    bits = np.ascontiguousarray(bits_bool.astype(np.uint8))
    return np.packbits(bits, axis=1).view(np.uint64).ravel()


def group_indices(global_idx: np.ndarray, offsets: np.ndarray):
    """Associe des indices globaux à (segment de lame, ligne locale) et groupes triés."""
    seg = np.searchsorted(offsets, global_idx, side="right") - 1
    assert np.all((seg >= 0) & (seg < len(offsets) - 1))
    local = global_idx - offsets[seg]
    order = np.argsort(seg, kind="stable")
    seg_s = seg[order]
    nseg = len(offsets) - 1
    bounds = np.searchsorted(seg_s, np.arange(nseg + 1), side="left")
    return {"seg": seg, "local": local, "order": order, "bounds": bounds}


def materialize(blocks, n_rows: int) -> np.ndarray:
    out = np.empty((n_rows, 512), dtype=np.float32)
    for pos, vals in blocks:
        out[pos] = vals
    return out


def encode_v4(model, X, mu, sd, device="cpu", bs=65536):
    out = []
    for i in range(0, len(X), bs):
        x = torch.tensor((X[i:i + bs] - mu) / sd, dtype=torch.float32, device=device)
        with torch.no_grad():
            u = model(x)
            out.append((u >= 0).cpu().numpy())
        del x
    return np.concatenate(out, axis=0)


def hamming_predict_canonical(cb, yb, ce, y_eval, k=10, return_neighbors=False):
    """Prédiction k-NN Hamming avec départage canonique (distance ASC, indice ASC)."""
    preds = np.empty(len(ce), dtype=np.int64)
    neighbors = [] if return_neighbors else None
    N = len(cb)
    chunk = max(1, min(16, int(12_000_000 // max(1, N))))
    cb = np.ascontiguousarray(cb, dtype=np.uint64)
    for s in range(0, len(ce), chunk):
        qs = ce[s:s + chunk]
        hd = _popcount64(np.bitwise_xor(qs[:, None], cb[None, :])).astype(np.uint8)
        for i in range(len(qs)):
            h = hd[i]
            if N <= k:
                idx = np.lexsort((np.arange(N), h))[:k]
            else:
                kth = np.partition(h, k - 1)[k - 1]
                less = np.flatnonzero(h < kth)
                eq = np.flatnonzero(h == kth)
                need = k - len(less)
                if len(less) > 1:
                    ord_l = np.lexsort((less, h[less]))
                    less = less[ord_l]
                idx = np.concatenate([less, eq[:need]])
            vals, cnts = np.unique(yb[idx], return_counts=True)
            preds[s + i] = vals[np.argmax(cnts)]
            if return_neighbors:
                neighbors.append(idx.astype(np.int64))
    f1 = macro_f1(y_eval, preds)
    return float(f1), preds, neighbors


def hamming_predict_legacy(cb, yb, ce, y_eval, k=10):
    """Variante historique argpartition (sans départage canonique), pour comparaison."""
    preds = np.empty(len(ce), dtype=np.int64)
    N = len(cb)
    chunk = max(1, min(16, int(12_000_000 // max(1, N))))
    cb = np.ascontiguousarray(cb, dtype=np.uint64)
    for s in range(0, len(ce), chunk):
        qs = ce[s:s + chunk]
        hd = _popcount64(np.bitwise_xor(qs[:, None], cb[None, :])).astype(np.uint8)
        idx = np.argpartition(hd, k - 1, axis=1)[:, :k]
        for i in range(len(qs)):
            vals, cnts = np.unique(yb[idx[i]], return_counts=True)
            preds[s + i] = vals[np.argmax(cnts)]
    return float(macro_f1(y_eval, preds)), preds


def pick_stratified_indices(y, targets, rng):
    idx = []
    for c in sorted(targets):
        k = int(targets[c])
        if k <= 0:
            continue
        ci = np.flatnonzero(y == c)
        assert k <= len(ci), f"classe {c}: demande {k} > dispo {len(ci)}"
        idx.append(rng.choice(ci, size=k, replace=False))
    out = np.concatenate(idx) if idx else np.empty(0, dtype=np.int64)
    rng.shuffle(out)
    return out.astype(np.int64)


def main():
    t_start = time.perf_counter()
    print("=== Analyse 3 — E1 sur codes originaux (flux 100k, clés (code,label)) ===", flush=True)
    print(f"Date UTC: {datetime.now(timezone.utc).isoformat()}", flush=True)
    print(f"Python: {sys.version.split()[0]}, numpy={np.__version__}, pandas={pd.__version__}, torch={torch.__version__}, cuda={torch.cuda.is_available()}", flush=True)

    # ------------------------------------------------------------------
    # 1. Charger le cache et reconstruire les splits exacts
    # ------------------------------------------------------------------
    print(f">>> SHA256 cache: {CACHE_FILE}", flush=True)
    t0 = time.perf_counter()
    cache_sha = sha256_file(CACHE_FILE)
    print(f"    {cache_sha} ({time.perf_counter()-t0:.1f}s)", flush=True)
    print(">>> Chargement du cache pickle Camelyon16...", flush=True)
    t0 = time.perf_counter()
    with open(CACHE_FILE, "rb") as fh:
        slide_data, slide_labels = pickle.load(fh)
    print(f"    chargé en {time.perf_counter()-t0:.1f}s ({len(slide_data)} lames)", flush=True)

    sids = sorted(slide_labels.keys())
    sizes = {s: int(slide_data[s].shape[0]) for s in sids}
    b0, bv, bt = split_slides(sids, slide_labels, seed=SPLIT_SEED)
    full_ids = b0 + bv
    test_ids = bt
    offs_full = np.zeros(len(full_ids) + 1, dtype=np.int64)
    for i, sid in enumerate(full_ids):
        offs_full[i + 1] = offs_full[i] + sizes[sid]
    offs_test = np.zeros(len(test_ids) + 1, dtype=np.int64)
    for i, sid in enumerate(test_ids):
        offs_test[i + 1] = offs_test[i] + sizes[sid]
    n_full = int(offs_full[-1])
    n_test = int(offs_test[-1])
    print(f"    split: base_slides={len(b0)} val_slides={len(bv)} test_slides={len(bt)} | "
          f"full_trainval={n_full} test={n_test}", flush=True)

    rng_cap = np.random.default_rng(SPLIT_SEED + 11)
    keep = rng_cap.choice(n_full, size=N_BASE, replace=False).astype(np.int64)
    keep_sorted = np.sort(keep)
    is_in_keep = np.zeros(n_full, dtype=bool)
    is_in_keep[keep_sorted] = True
    val_start = int(offs_full[len(b0)])
    val_cand = np.flatnonzero(~is_in_keep[val_start:]) + val_start
    fl_idx = np.random.default_rng(7).choice(val_cand, size=N_STREAM, replace=False).astype(np.int64)

    # Labels full/test
    y_full = np.concatenate([
        np.full(sizes[s], int(slide_labels[s]), dtype=np.int64) for s in full_ids
    ])
    y_test = np.concatenate([
        np.full(sizes[s], int(slide_labels[s]), dtype=np.int64) for s in test_ids
    ])
    rng_q = np.random.default_rng(SPLIT_SEED + 7)
    ip, ineg = np.flatnonzero(y_test == 1), np.flatnonzero(y_test == 0)
    n_pos = min(150, len(ip))
    n_neg = min(150, len(ineg))
    chosen = np.concatenate([
        rng_q.choice(ip, n_pos, replace=False),
        rng_q.choice(ineg, n_neg, replace=False),
    ])
    rng_q.shuffle(chosen)
    chosen = chosen[:N_EVAL].astype(np.int64)
    train_idx = np.random.default_rng(0).choice(N_BASE, size=20_000, replace=False).astype(np.int64)
    y_base = y_full[keep]
    y_stream = y_full[fl_idx]
    y_eval = y_test[chosen]

    print(f"    base={len(keep)} classes={np.bincount(y_base).tolist()} | "
          f"stream={len(fl_idx)} classes={np.bincount(y_stream).tolist()} | "
          f"eval={len(chosen)} classes={np.bincount(y_eval).tolist()}", flush=True)
    assert np.bincount(y_base).tolist() == [538092, 461908]
    assert np.bincount(y_stream).tolist() == [50677, 49323]
    assert np.bincount(y_eval).tolist() == [150, 150]

    # Vérifier l'égalité avec splits_01_camelyon.npz et le manifeste 01
    splits_saved = np.load(SPLITS_01_NPZ)
    split_checks = {
        "keep": np.array_equal(splits_saved["keep"], keep),
        "stream_full_indices": np.array_equal(splits_saved["stream_full_indices"], fl_idx),
        "eval_test_indices": np.array_equal(splits_saved["eval_test_indices"], chosen),
        "train_base_indices": np.array_equal(splits_saved["train_base_indices"], train_idx),
    }
    print(f"    splits_01 identiques: {split_checks}", flush=True)
    assert all(split_checks.values())
    with open(MANIFEST_01_JSON) as fh:
        manifest01 = json.load(fh)
    split_hash_checks = {
        "keep": sha256_array(keep.astype(np.int64)) == manifest01["hashes_sha256"]["keep"],
        "stream_full_indices": sha256_array(fl_idx.astype(np.int64)) == manifest01["hashes_sha256"]["stream_full_indices"],
        "eval_test_indices": sha256_array(chosen.astype(np.int64)) == manifest01["hashes_sha256"]["eval_test_indices"],
        "train_base_indices": sha256_array(train_idx.astype(np.int64)) == manifest01["hashes_sha256"]["train_base_indices"],
    }
    print(f"    hashes manifest_01: {split_hash_checks}", flush=True)
    assert all(split_hash_checks.values())
    splits_csv = RESULTS_DIR / "results_11_splits_verification.csv"
    pd.DataFrame([
        {"array": name, "equals_saved_splits_npz": bool(split_checks[name]),
         "equals_manifest_01_hash": bool(split_hash_checks[name]),
         "sha256": sha256_array({"keep": keep, "stream_full_indices": fl_idx,
                                  "eval_test_indices": chosen,
                                  "train_base_indices": train_idx}[name].astype(np.int64))}
        for name in split_checks
    ]).to_csv(splits_csv, index=False)

    # ------------------------------------------------------------------
    # 2. Extraire les features sélectionnées du cache sans pic mémoire
    # ------------------------------------------------------------------
    print(">>> Extraction des features sélectionnées (base 1M, flux 100k, eval 300)...", flush=True)
    maps_base = group_indices(keep, offs_full)
    maps_stream = group_indices(fl_idx, offs_full)
    maps_eval = group_indices(chosen, offs_test)
    seg_full_of = {sid: i for i, sid in enumerate(full_ids)}
    seg_test_of = {sid: i for i, sid in enumerate(test_ids)}

    blocks = {"base": [], "stream": [], "eval": []}
    t0 = time.perf_counter()
    for sid in sids:
        arr = slide_data.pop(sid)
        for key, maps, segmap, n_out in [
            ("base", maps_base, seg_full_of, len(keep)),
            ("stream", maps_stream, seg_full_of, len(fl_idx)),
            ("eval", maps_eval, seg_test_of, len(chosen)),
        ]:
            seg = segmap.get(sid)
            if seg is None:
                continue
            lo = int(maps["bounds"][seg])
            hi = int(maps["bounds"][seg + 1])
            if hi > lo:
                pos_in_ds = maps["order"][lo:hi]
                loc = maps["local"][pos_in_ds]
                vals = np.ascontiguousarray(arr[loc], dtype=np.float32)
                blocks[key].append((pos_in_ds, vals))
        del arr
    del slide_data, slide_labels
    gc.collect()
    print(f"    blocs extraits en {time.perf_counter()-t0:.1f}s", flush=True)

    X_base = materialize(blocks["base"], len(keep))
    del blocks["base"]
    gc.collect()
    X_stream = materialize(blocks["stream"], len(fl_idx))
    del blocks["stream"]
    gc.collect()
    X_eval = materialize(blocks["eval"], len(chosen))
    del blocks
    gc.collect()
    print(f"    matrices: base={X_base.shape}, stream={X_stream.shape}, eval={X_eval.shape}", flush=True)

    # Normalisation L2 par ligne exactement comme build_split_matrices(normalize_l2=True)
    l2_normalize(X_base, in_place=True)
    l2_normalize(X_stream, in_place=True)
    l2_normalize(X_eval, in_place=True)
    print("    normalisation L2 appliquée", flush=True)

    # ------------------------------------------------------------------
    # 3. Vérification encodeur / protocole (base et eval bit-à-bit)
    # ------------------------------------------------------------------
    print(">>> Vérification de l'encodeur original HashNetV3...", flush=True)
    checkpoint_sha = sha256_file(HECBR_MODEL_PATH)
    codes_npz_sha = sha256_file(HECBR_CODES_V4_NPZ)
    try:
        ck = torch.load(HECBR_MODEL_PATH, map_location="cpu", weights_only=False)
    except TypeError:
        ck = torch.load(HECBR_MODEL_PATH, map_location="cpu")
    model = HashNetV3(
        in_dim=ck.get("in_dim", 512),
        hidden=ck.get("hidden_dim", 512),
        bit_length=ck.get("bit_length", 64),
    )
    model.load_state_dict(ck["state_dict"])
    model.eval()
    mu = X_base.mean(0).astype(np.float32)
    sd = (X_base.std(0) + 1e-6).astype(np.float32)
    print(f"    checkpoint={checkpoint_sha} | mu hash={sha256_array(mu)[:16]}... | sd hash={sha256_array(sd)[:16]}...", flush=True)

    t0 = time.perf_counter()
    rec_base = encode_v4(model, X_base, mu, sd)
    rec_eval = encode_v4(model, X_eval, mu, sd)
    enc_elapsed = time.perf_counter() - t0
    npz = np.load(HECBR_CODES_V4_NPZ)
    npz_base = npz["codes_base"]
    npz_eval = npz["codes_eval"]
    base_diff = rec_base != npz_base
    eval_diff = rec_eval != npz_eval
    mism_base = int(np.count_nonzero(base_diff))
    mism_eval = int(np.count_nonzero(eval_diff))
    exact_base = bool(mism_base == 0 and rec_base.shape == npz_base.shape)
    exact_eval = bool(mism_eval == 0 and rec_eval.shape == npz_eval.shape)
    mismatch_rows, mismatch_bits = np.where(base_diff)
    mismatch_details = []
    max_abs_logit = None
    if len(mismatch_rows):
        rows_u = np.unique(mismatch_rows)
        xrow = torch.tensor((X_base[rows_u] - mu) / sd, dtype=torch.float32)
        with torch.no_grad():
            urow = model(xrow).cpu().numpy()
        map_row = {int(r): i for i, r in enumerate(rows_u)}
        vals = []
        for r, b in zip(mismatch_rows.tolist(), mismatch_bits.tolist()):
            val = float(urow[map_row[int(r)], int(b)])
            vals.append(abs(val))
            mismatch_details.append({
                "row_index_base": int(r), "bit_index": int(b),
                "npz_bit": int(bool(npz_base[int(r), int(b)])),
                "recomputed_bit": int(bool(rec_base[int(r), int(b)])),
                "signed_logit_before_threshold": val,
                "abs_logit": abs(val),
            })
        max_abs_logit = float(max(vals))
        mismatch_df = pd.DataFrame(mismatch_details)
    else:
        mismatch_df = pd.DataFrame(columns=[
            "row_index_base", "bit_index", "npz_bit", "recomputed_bit",
            "signed_logit_before_threshold", "abs_logit",
        ])
    mismatch_csv = RESULTS_DIR / "results_11_encoding_mismatch_details.csv"
    mismatch_df.to_csv(mismatch_csv, index=False)
    print(
        f"    vérification: base exact={exact_base} mismatches={mism_base}/{npz_base.size} "
        f"({100.0 * mism_base / npz_base.size:.10f}% bits; max|logit|={max_abs_logit}) | "
        f"eval exact={exact_eval} mismatches={mism_eval}/{npz_eval.size} | encode={enc_elapsed:.1f}s",
        flush=True,
    )
    # Tolérance numérique : seuls quelques bits de frontière (logit ~0) peuvent différer
    # selon le backend BLAS/CPU ; toute divergence massive signalerait un mauvais protocole.
    numerical_match = bool(
        mism_eval == 0 and rec_base.shape == npz_base.shape and rec_eval.shape == npz_eval.shape
        and (mism_base == 0 or (mism_base / float(npz_base.size) < 1e-5 and max_abs_logit is not None and max_abs_logit < 1e-3))
    )
    verif_rows = [
        {"item": "codes_base", "n_cases": int(npz_base.shape[0]), "n_bits": int(npz_base.shape[1]),
         "exact_match": exact_base, "n_mismatches": mism_base,
         "bit_agreement_pct": round(100.0 * (1.0 - mism_base / float(npz_base.size)), 8),
         "max_abs_logit_mismatch": max_abs_logit,
         "recomputed_sha256": sha256_array(rec_base), "npz_sha256": sha256_array(npz_base)},
        {"item": "codes_eval", "n_cases": int(npz_eval.shape[0]), "n_bits": int(npz_eval.shape[1]),
         "exact_match": exact_eval, "n_mismatches": mism_eval,
         "bit_agreement_pct": round(100.0 * (1.0 - mism_eval / float(npz_eval.size)), 8),
         "max_abs_logit_mismatch": None,
         "recomputed_sha256": sha256_array(rec_eval), "npz_sha256": sha256_array(npz_eval)},
    ]
    verif_csv = RESULTS_DIR / "results_11_encoding_verification.csv"
    pd.DataFrame(verif_rows).to_csv(verif_csv, index=False)
    if not numerical_match:
        raise RuntimeError(
            f"Vérification encodeur/protocole échouée: base mismatches={mism_base}, eval mismatches={mism_eval}, max|logit|={max_abs_logit}"
        )

    # Le NPZ ne contient pas le flux : encoder les 100k cas avec le même encodeur/protocole vérifié.
    print(">>> Encodage du flux 100k avec le même checkpoint et les mêmes mu/sd...", flush=True)
    t0 = time.perf_counter()
    stream_bits = encode_v4(model, X_stream, mu, sd)
    stream_enc_elapsed = time.perf_counter() - t0
    codes_stream = pack_codes(stream_bits)
    codes_base = pack_codes(npz["codes_base"])
    codes_eval = pack_codes(npz["codes_eval"])
    stream_p1 = stream_bits.mean(0)
    print(f"    flux encodé en {stream_enc_elapsed:.1f}s | p1 min={stream_p1.min():.4f} max={stream_p1.max():.4f} "
          f"sumH={float(-(stream_p1*np.log2(stream_p1+1e-12)+(1-stream_p1)*np.log2(1-stream_p1+1e-12)).sum()):.3f}", flush=True)
    print(f"    codes_stream sha256={sha256_array(codes_stream)}", flush=True)

    # Libérer les features et le modèle (les codes suffisent pour E1)
    del X_base, X_stream, X_eval, model, ck, stream_bits
    gc.collect()

    # Identifiants de cas du flux (index global trainval + lame + ligne locale)
    stream_seg = maps_stream["seg"]
    stream_row_in_slide = maps_stream["local"]
    stream_slide_ids = np.asarray([str(full_ids[int(s)]) for s in stream_seg])
    stream_df = pd.DataFrame({
        "stream_pos": np.arange(len(fl_idx), dtype=np.int64),
        "full_trainval_index": fl_idx,
        "slide_id": stream_slide_ids,
        "row_in_slide": stream_row_in_slide,
        "label": y_stream,
        "code_u64": codes_stream.astype(np.uint64),
    })
    stream_case_csv = RESULTS_DIR / "e1_stream_case_ids.csv"
    stream_df.to_csv(stream_case_csv, index=False)
    print(f"    identifiants de cas du flux: {stream_case_csv} ({len(stream_df)} lignes)", flush=True)

    # ------------------------------------------------------------------
    # 4. E1 sur les codes originaux
    # ------------------------------------------------------------------
    base_keys = set(zip(codes_base.tolist(), y_base.tolist()))
    stream_keys = list(zip(codes_stream.tolist(), y_stream.tolist()))
    stream_unique_keys = len(set(stream_keys))
    print(f">>> E1: clés (code uint64, label) | base unique={len(base_keys)} | flux unique={stream_unique_keys}/{len(stream_keys)}", flush=True)
    assert len(base_keys) == 377852, len(base_keys)  # M1 / audit original

    # Base complète (référence)
    print(">>> Macro-F1 base complète 1M (départage canonique + legacy argpartition)...", flush=True)
    t0 = time.perf_counter()
    f1_base_canon, preds_base_canon, neigh_base_canon = hamming_predict_canonical(
        codes_base, y_base, codes_eval, y_eval, K, return_neighbors=True
    )
    base_canon_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    f1_base_legacy, preds_base_legacy = hamming_predict_legacy(codes_base, y_base, codes_eval, y_eval, K)
    base_legacy_s = time.perf_counter() - t0
    print(f"    base complète: F1 canonique={f1_base_canon:.6f} ({base_canon_s:.1f}s) | "
          f"F1 legacy={f1_base_legacy:.6f} ({base_legacy_s:.1f}s)", flush=True)
    base_full_csv = RESULTS_DIR / "results_11_e1_base_full.csv"
    pd.DataFrame([{
        "base_n": int(len(codes_base)), "eval_n": int(len(codes_eval)), "k": K,
        "n_unique_codes": int(len(np.unique(codes_base))),
        "n_unique_code_label": int(len(base_keys)),
        "f1_macro_canonical": round(float(f1_base_canon), 6),
        "f1_macro_legacy_argpartition": round(float(f1_base_legacy), 6),
        "elapsed_canonical_s": round(float(base_canon_s), 2),
        "elapsed_legacy_s": round(float(base_legacy_s), 2),
        "tie_break": "(distance Hamming ASC, indice ASC) pour canonique; argpartition sans tie-break pour legacy",
    }]).to_csv(base_full_csv, index=False)
    base_pred_csv = RESULTS_DIR / "results_11_base_full_predictions.csv"
    pd.DataFrame([
        {"query_idx": qi, "y_true": int(y_eval[qi]),
         "y_pred_canonical": int(preds_base_canon[qi]),
         "y_pred_legacy": int(preds_base_legacy[qi]),
         "top10_indices_canonical": ";".join(str(int(v)) for v in neigh_base_canon[qi]),
         "top10_labels_canonical": ";".join(str(int(y_base[v])) for v in neigh_base_canon[qi])}
        for qi in range(len(y_eval))
    ]).to_csv(base_pred_csv, index=False)

    order_rows = []
    control_rows = []
    summary_rows = []
    kept_arrays = {}
    control_arrays = {}
    output_files = [splits_csv, verif_csv, mismatch_csv, stream_case_csv, base_full_csv, base_pred_csv]

    for os_seed in STREAM_PERM_SEEDS:
        print(f"\n>>> E1 ordre d'arrivée seed={os_seed}", flush=True)
        t_order = time.perf_counter()
        order = np.random.default_rng(os_seed).permutation(len(codes_stream))
        seen = set(base_keys)
        kept = []
        rej_base = 0
        rej_within = 0
        for j in order.tolist():
            key = stream_keys[j]
            if key in base_keys:
                rej_base += 1
            elif key in seen:
                rej_within += 1
            else:
                seen.add(key)
                kept.append(int(j))
        kept_arr = np.asarray(kept, dtype=np.int64)
        kept_n = int(len(kept_arr))
        rejected_n = int(len(codes_stream) - kept_n)
        rejected_pct = 100.0 * rejected_n / len(codes_stream)
        kept_class_counts = {0: int((y_stream[kept_arr] == 0).sum()), 1: int((y_stream[kept_arr] == 1).sum())}
        print(
            f"    conservés={kept_n} rejetés={rejected_n} ({rejected_pct:.2f}%) | "
            f"rejet_base={rej_base} ({100*rej_base/len(codes_stream):.2f}%) | "
            f"rejet_intra_flux={rej_within} ({100*rej_within/len(codes_stream):.2f}%) | "
            f"classes conservées={kept_class_counts}",
            flush=True,
        )

        cb_all = np.concatenate([codes_base, codes_stream[kept_arr]])
        yb_all = np.concatenate([y_base, y_stream[kept_arr]])
        t0 = time.perf_counter()
        f1_e1, preds_e1, neigh_e1 = hamming_predict_canonical(
            cb_all, yb_all, codes_eval, y_eval, K, return_neighbors=True
        )
        eval_s = time.perf_counter() - t0
        print(f"    Macro-F1 canonique E1={f1_e1:.6f} ({eval_s:.1f}s)", flush=True)

        order_row = {
            "order_seed": int(os_seed),
            "base_n": int(len(codes_base)),
            "stream_n": int(len(codes_stream)),
            "kept_n": kept_n,
            "rejected_n": rejected_n,
            "rejected_pct": round(float(rejected_pct), 3),
            "rejected_by_base_n": int(rej_base),
            "rejected_by_base_pct": round(100.0 * rej_base / len(codes_stream), 3),
            "rejected_within_stream_n": int(rej_within),
            "rejected_within_stream_pct": round(100.0 * rej_within / len(codes_stream), 3),
            "kept_class0": kept_class_counts[0],
            "kept_class1": kept_class_counts[1],
            "base_after_n": int(len(cb_all)),
            "f1_macro_canonical": round(float(f1_e1), 6),
            "eval_elapsed_s": round(float(eval_s), 2),
        }
        order_rows.append(order_row)

        kept_arrays[f"kept_stream_local_seed{os_seed}"] = kept_arr
        kept_arrays[f"kept_stream_full_seed{os_seed}"] = fl_idx[kept_arr]
        # CSV des identifiants de cas conservés pour cet ordre
        kept_df = pd.DataFrame({
            "arrival_rank": np.arange(kept_n, dtype=np.int64),
            "stream_pos": kept_arr,
            "full_trainval_index": fl_idx[kept_arr],
            "slide_id": stream_slide_ids[kept_arr],
            "row_in_slide": stream_row_in_slide[kept_arr],
            "label": y_stream[kept_arr],
            "code_u64": codes_stream[kept_arr].astype(np.uint64),
        })
        kept_csv = RESULTS_DIR / f"e1_kept_case_ids_seed{os_seed}.csv"
        kept_df.to_csv(kept_csv, index=False)
        output_files.append(kept_csv)

        pred_df = pd.DataFrame([
            {"query_idx": qi, "y_true": int(y_eval[qi]), "y_pred": int(preds_e1[qi]),
             "top10_indices_canonical": ";".join(str(int(v)) for v in neigh_e1[qi]),
             "top10_labels_canonical": ";".join(str(int(yb_all[v])) for v in neigh_e1[qi])}
            for qi in range(len(y_eval))
        ])
        pred_csv = RESULTS_DIR / f"e1_predictions_order_seed{os_seed}.csv"
        pred_df.to_csv(pred_csv, index=False)
        output_files.append(pred_csv)

        # Contrôles aléatoires stratifiés appariés (5 tirages)
        order_controls = []
        for rs in SELECTION_SEEDS:
            rng_r = np.random.default_rng(rs)
            idx_r = pick_stratified_indices(y_stream, kept_class_counts, rng_r)
            assert len(idx_r) == kept_n
            cb_ctrl = np.concatenate([codes_base, codes_stream[idx_r]])
            yb_ctrl = np.concatenate([y_base, y_stream[idx_r]])
            t0 = time.perf_counter()
            f1_ctrl, _, _ = hamming_predict_canonical(cb_ctrl, yb_ctrl, codes_eval, y_eval, K)
            ctrl_s = time.perf_counter() - t0
            control_arrays[f"control_stream_local_seed{os_seed}_sel{rs}"] = idx_r
            control_arrays[f"control_stream_full_seed{os_seed}_sel{rs}"] = fl_idx[idx_r]
            crow = {
                "order_seed": int(os_seed),
                "selection_seed": int(rs),
                "control_type": "stratified_matched",
                "stream_n": int(len(codes_stream)),
                "kept_n": kept_n,
                "kept_class0": kept_class_counts[0],
                "kept_class1": kept_class_counts[1],
                "base_after_n": int(len(cb_ctrl)),
                "f1_macro_canonical": round(float(f1_ctrl), 6),
                "eval_elapsed_s": round(float(ctrl_s), 2),
            }
            control_rows.append(crow)
            order_controls.append(crow)
            print(f"    contrôle stratifié selection_seed={rs}: F1={f1_ctrl:.6f} ({ctrl_s:.1f}s)", flush=True)

        # Fichiers CSV par graine d'ordre
        order_csv = RESULTS_DIR / f"results_11_e1_order_seed{os_seed}.csv"
        pd.DataFrame([order_row]).to_csv(order_csv, index=False)
        controls_seed_csv = RESULTS_DIR / f"results_11_e1_controls_seed{os_seed}.csv"
        pd.DataFrame(order_controls).to_csv(controls_seed_csv, index=False)
        output_files.extend([order_csv, controls_seed_csv])

        ctrl_f1 = np.array([r["f1_macro_canonical"] for r in order_controls], dtype=float)
        summary_rows.append({
            **order_row,
            "f1_control_mean": round(float(ctrl_f1.mean()), 6),
            "f1_control_std": round(float(ctrl_f1.std()), 6),
            "f1_control_min": round(float(ctrl_f1.min()), 6),
            "f1_control_max": round(float(ctrl_f1.max()), 6),
            "delta_e1_minus_control_mean": round(float(f1_e1 - ctrl_f1.mean()), 6),
            "delta_e1_minus_base_full": round(float(f1_e1 - f1_base_canon), 6),
            "f1_base_full_canonical": round(float(f1_base_canon), 6),
            "order_total_elapsed_s": round(time.perf_counter() - t_order, 2),
        })

    orders_csv = RESULTS_DIR / "results_11_e1_orders.csv"
    pd.DataFrame(order_rows).to_csv(orders_csv, index=False)
    controls_csv = RESULTS_DIR / "results_11_e1_controls.csv"
    pd.DataFrame(control_rows).to_csv(controls_csv, index=False)
    summary_csv = RESULTS_DIR / "results_11_e1_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    output_files.extend([orders_csv, controls_csv, summary_csv])

    # Archive des splits, codes du flux et indices conservés/contrôles
    stream_archive = INDICES_DIR / "splits_11_e1_original_stream.npz"
    np.savez_compressed(
        stream_archive,
        keep=keep,
        stream_full_indices=fl_idx,
        eval_test_indices=chosen,
        train_base_indices=train_idx,
        y_base=y_base.astype(np.int64),
        y_stream=y_stream.astype(np.int64),
        y_eval=y_eval.astype(np.int64),
        codes_stream_u64=codes_stream.astype(np.uint64),
        stream_slide_ids=stream_slide_ids.astype("U32"),
        stream_row_in_slide=stream_row_in_slide.astype(np.int64),
        **kept_arrays,
        **control_arrays,
    )
    output_files.append(stream_archive)

    # ------------------------------------------------------------------
    # 5. Manifeste
    # ------------------------------------------------------------------
    manifest = {
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "Camelyon16 cached 512-D SimCLR features",
        "cache_file": str(CACHE_FILE),
        "cache_file_sha256": cache_sha,
        "codes_npz": str(HECBR_CODES_V4_NPZ),
        "codes_npz_sha256": codes_npz_sha,
        "checkpoint": str(HECBR_MODEL_PATH),
        "checkpoint_sha256": checkpoint_sha,
        "splits_npz": str(SPLITS_01_NPZ),
        "splits_npz_sha256": sha256_file(SPLITS_01_NPZ),
        "splits_verification": {
            "equals_saved_splits_01_npz": split_checks,
            "equals_manifest_01_hashes": split_hash_checks,
        },
        "protocol_reconstruction": {
            "split_seed": SPLIT_SEED,
            "base_slides": len(b0),
            "val_slides": len(bv),
            "test_slides": len(bt),
            "full_trainval_cases": n_full,
            "test_cases": n_test,
            "keep_seed": SPLIT_SEED + 11,
            "stream_seed": 7,
            "query_seed": SPLIT_SEED + 7,
            "train_subset_seed": 0,
            "stream_selection": "val_cand = positions des cas des lames val non présents dans keep ; fl_idx = rng(7).choice(val_cand, 100000, replace=False)",
            "base_cases": int(len(keep)),
            "stream_cases": int(len(fl_idx)),
            "eval_cases": int(len(chosen)),
            "class_counts": {
                "base": {int(k): int(v) for k, v in zip(*np.unique(y_base, return_counts=True))},
                "stream": {int(k): int(v) for k, v in zip(*np.unique(y_stream, return_counts=True))},
                "eval": {int(k): int(v) for k, v in zip(*np.unique(y_eval, return_counts=True))},
            },
        },
        "encoder_verification": {
            "model": "HashNetV3(in_dim=512, hidden=512, bit_length=64), checkpoint original",
            "normalization": "z-score mu/sd ajustés sur X_base (1M×512) comme run_comparative_benchmark._fit_zscore",
            "threshold": "bit = 1 si u >= 0",
            "mu_sha256": sha256_array(mu),
            "sd_sha256": sha256_array(sd),
            "base_exact_match": exact_base,
            "base_n_mismatches": mism_base,
            "base_total_bits": int(npz_base.size),
            "base_bit_agreement_pct": round(100.0 * (1.0 - mism_base / float(npz_base.size)), 8),
            "base_mismatch_rows": int(len(np.unique(mismatch_rows))) if len(mismatch_rows) else 0,
            "base_max_abs_logit_mismatch": max_abs_logit,
            "eval_exact_match": exact_eval,
            "eval_n_mismatches": mism_eval,
            "eval_total_bits": int(npz_eval.size),
            "eval_bit_agreement_pct": round(100.0 * (1.0 - mism_eval / float(npz_eval.size)), 8),
            "numerical_protocol_match": numerical_match,
            "encode_base_eval_elapsed_s": round(float(enc_elapsed), 2),
            "verification_criterion": "eval exact (0 mismatch) et base : accord >= 99.999% des bits avec tous les écarts de frontière |logit| < 1e-3 (ou 0 mismatch); sinon erreur",
            "verification_passed": bool(numerical_match),
            "mismatch_details_csv": mismatch_csv.name,
        },
        "stream_codes_provenance": {
            "note": "hecbr_codes_v4.npz ne contient NI le flux ni ses codes ; il contient seulement codes_base (1M×64) et codes_eval (300×64).",
            "method": "Les 100000 cas du flux sont sélectionnés par le protocole exact de splits_01_camelyon.npz (rng(7) sur les cas de validation non conservés dans keep). Les features sont normalisées L2 par ligne comme build_split_matrices(normalize_l2=True), puis encodées avec le checkpoint original HashNetV3, les mu/sd recalculés sur X_base et le seuil u>=0 — exactement la fonction _encode_v4 de run_comparative_benchmark.py.",
            "verification_evidence": (
                f"codes_eval: 0 bit différent sur {npz_eval.size} (19 200 bits) ; "
                f"codes_base: {mism_base} bit(s) différent(s) sur {npz_base.size} ({100.0*(1.0-mism_base/float(npz_base.size)):.8f}% d'accord), "
                f"écarts localisés sur {int(len(np.unique(mismatch_rows))) if len(mismatch_rows) else 0} ligne(s), "
                f"|logit| max={max_abs_logit if max_abs_logit is not None else 0.0:.3e} ; "
                "même checkpoint (hash), mêmes mu/sd et même protocole, divergence uniquement aux seuils numériques."
            ),
            "stream_encode_elapsed_s": round(float(stream_enc_elapsed), 2),
            "stream_p1_min": float(stream_p1.min()),
            "stream_p1_max": float(stream_p1.max()),
            "codes_stream_sha256": sha256_array(codes_stream),
        },
        "e1_protocol": {
            "key": "(code uint64 packé 64 bits, label int64), sans conversion flottante",
            "base_unique_code_label_keys": int(len(base_keys)),
            "stream_unique_code_label_keys": int(stream_unique_keys),
            "stream_perm_seeds": STREAM_PERM_SEEDS,
            "selection_seeds": SELECTION_SEEDS,
            "orders": "permutation = np.random.default_rng(order_seed).permutation(100000); insertion séquentielle; si clé déjà dans la base ou déjà vue dans le flux -> rejet",
            "controls": "pour chaque ordre, 5 tirages stratifiés de même taille que kept_n et mêmes effectifs de classes que les cas conservés, sans remise dans les 100000 cas du flux via rng(selection_seed); base évaluée = base originale + cas du contrôle ajoutés dans l'ordre du tirage",
            "tie_break_canonical": "(distance Hamming ASC, indice ASC) où indices 0..N_base-1 = base originale, puis cas du flux ajoutés dans l'ordre d'arrivée (E1) ou de tirage (contrôle), conformément au tableau concaténé évalué",
            "f1": "vote majoritaire k=10 avec départage canonique, macro_f1(y_eval, preds)",
            "base_full_reference": "Macro-F1 canonique de la base originale seule (1M) ; variante legacy argpartition rapportée pour comparaison avec le benchmark publié",
        },
        "results_base_full": {
            "f1_macro_canonical": round(float(f1_base_canon), 6),
            "f1_macro_legacy_argpartition": round(float(f1_base_legacy), 6),
            "n_unique_codes": int(len(np.unique(codes_base))),
            "n_unique_code_label": int(len(base_keys)),
        },
        "results_e1_orders": order_rows,
        "results_e1_summary": summary_rows,
        "results_e1_controls": control_rows,
        "output_files_sha256": {
            p.name: sha256_file(p) for p in sorted(set(output_files), key=lambda x: x.name)
        },
        "versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "torch": torch.__version__,
        },
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "completed": True,
    }
    manifest_path = MANIFEST_DIR / "manifest_11_e1_original_codes.json"
    with open(manifest_path, "w") as fh:
        json.dump(manifest, fh, indent=2, default=str)
    print(f"\nSaved {manifest_path}; elapsed={manifest['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
