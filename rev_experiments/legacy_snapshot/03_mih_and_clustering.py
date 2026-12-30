import sys, time
import numpy as np
sys.path.insert(0, "/teamspace/studios/this_studio/hecbr_sota_camelyon")
from indexes.hecbr_index import HeCBRIndex, _popcount64
from scripts.maintenance_common import iter_slide_arrays, assemble_labels_full
from benchmark.metrics import cbr_predict, macro_f1

class MultiIndexHashing64:
    """Exact Hamming k-NN via Multi-Index Hashing (Norouzi et al., CVPR 2012), m=4 x 16-bit substrings."""
    def __init__(self):
        self.codes = None
        self.tables_order = []
        self.tables_starts = []
        self.tables_counts = []
        self.build_time_s = 0.0

    def build(self, codes_u64):
        t0 = time.perf_counter()
        self.codes = np.ascontiguousarray(codes_u64, dtype=np.uint64)
        self.tables_order = []
        self.tables_starts = []
        self.tables_counts = []
        mask = np.uint64(0xFFFF)
        for t in range(4):
            keys = ((self.codes >> np.uint64(16 * t)) & mask).astype(np.int32)
            order = np.argsort(keys, kind="mergesort").astype(np.int32)
            sk = keys[order]
            counts = np.bincount(sk, minlength=65536).astype(np.int32)
            starts = np.zeros(65536, dtype=np.int32)
            starts[1:] = np.cumsum(counts[:-1])
            self.tables_order.append(order)
            self.tables_starts.append(starts)
            self.tables_counts.append(counts)
        self.build_time_s = time.perf_counter() - t0

    def query(self, q64, k=10):
        q = np.uint64(q64)
        seen = []
        # Step 1: r_sub = 0 (covers exact d_H <= 3)
        for t in range(4):
            key = int((q >> np.uint64(16 * t)) & np.uint64(0xFFFF))
            c = self.tables_counts[t][key]
            if c > 0:
                s = self.tables_starts[t][key]
                seen.append(self.tables_order[t][s:s+c])
        cand = np.unique(np.concatenate(seen)) if seen else np.empty(0, dtype=np.int32)
        if len(cand) >= k:
            hd = _popcount64(np.bitwise_xor(self.codes[cand], q))
            kth = np.partition(hd, k - 1)[k - 1]
            if kth <= 3:
                idx = np.argpartition(hd, k - 1)[:k]
                idx = idx[np.argsort(hd[idx])]
                return cand[idx], hd[idx], len(cand), 0
        # Step 2: r_sub = 1 (covers exact d_H <= 7)
        seen2 = [cand] if len(cand) > 0 else []
        for t in range(4):
            base_k = int((q >> np.uint64(16 * t)) & np.uint64(0xFFFF))
            for b in range(16):
                key = base_k ^ (1 << b)
                c = self.tables_counts[t][key]
                if c > 0:
                    s = self.tables_starts[t][key]
                    seen2.append(self.tables_order[t][s:s+c])
        cand = np.unique(np.concatenate(seen2)) if seen2 else np.empty(0, dtype=np.int32)
        if len(cand) >= k:
            hd = _popcount64(np.bitwise_xor(self.codes[cand], q))
            kth = np.partition(hd, k - 1)[k - 1]
            if kth <= 7:
                idx = np.argpartition(hd, k - 1)[:k]
                idx = idx[np.argsort(hd[idx])]
                return cand[idx], hd[idx], len(cand), 1
        # Fallback full scan if kth > 7
        hd = _popcount64(np.bitwise_xor(self.codes, q))
        idx = np.argpartition(hd, k - 1)[:k]
        idx = idx[np.argsort(hd[idx])]
        return idx, hd[idx], len(self.codes), 2

def main():
    meta = {sid: (path, label, n) for sid, path, label, n in iter_slide_arrays()}
    sids = sorted(meta.keys())
    sl = {sid: t[1] for sid, t in meta.items()}
    sz = {sid: t[2] for sid, t in meta.items()}
    y_base, y_eval, _, _ = assemble_labels_full(sids, sl, sz)

    d = np.load("/teamspace/studios/this_studio/hecbr_sota_camelyon/results/raw/hecbr_codes_v4.npz")
    cb = np.packbits((d["codes_base"] > 0).astype(np.uint8), axis=1).view(np.uint64).ravel()
    ce = np.packbits((d["codes_eval"] > 0).astype(np.uint8), axis=1).view(np.uint64).ravel()

    # Exact scan reference
    scan = HeCBRIndex(64)
    scan.build(cb)
    d10 = np.empty(len(ce), dtype=np.int32)
    for i, q in enumerate(ce):
        _, dists = scan.query(np.array([q], dtype=np.uint64), 10)
        d10[i] = int(dists[-1])

    # MIH
    mih = MultiIndexHashing64()
    mih.build(cb)
    # Warmup
    _ = mih.query(ce[0], 10)
    lats, all_idx, cands, steps = [], [], [], []
    for q in ce:
        t0 = time.perf_counter()
        idx, dists, nc, st = mih.query(q, 10)
        lats.append((time.perf_counter() - t0) * 1000.0)
        all_idx.append(idx)
        cands.append(nc)
        steps.append(st)
    y_pred = cbr_predict(y_base, all_idx)
    f1 = macro_f1(y_eval, y_pred)
    tie_rec = np.mean([np.mean(_popcount64(np.bitwise_xor(cb[all_idx[i]], ce[i])) <= d10[i]) for i in range(len(ce))])
    print(f"MIH: build={mih.build_time_s:.2f}s | lat_med={np.median(lats):.2f}ms mean={np.mean(lats):.2f}ms | F1={f1:.4f} | tie_recall={tie_rec:.4f} | mean_cands={np.mean(cands):.1f} | steps={np.bincount(steps).tolist()}")

    # True Hamming ball condensation (r=0, r=1) grouped by (code, label) using MIH
    for rad in [0, 1]:
        t0 = time.perf_counter()
        kept_idx = []
        for cls in [0, 1]:
            cls_mask = np.flatnonzero(y_base == cls)
            cls_codes = cb[cls_mask]
            if rad == 0:
                _, first_occ = np.unique(cls_codes, return_index=True)
                kept_idx.append(cls_mask[first_occ])
            else:
                # True greedy Hamming ball r=1 within class using 4x16-bit MIH tables!
                uniq_c, first_occ = np.unique(cls_codes, return_index=True)
                uniq_orig = cls_mask[first_occ]
                # Build MIH on uniq_c
                m_cls = MultiIndexHashing64()
                m_cls.build(uniq_c)
                covered = np.zeros(len(uniq_c), dtype=bool)
                pivots = []
                mask16 = np.uint64(0xFFFF)
                for i in range(len(uniq_c)):
                    if covered[i]:
                        continue
                    pivots.append(uniq_orig[i])
                    covered[i] = True
                    q = uniq_c[i]
                    # r=1 must match in at least 3 of 4 tables, so checking exact match in all 4 tables finds ALL d_H <= 1!
                    cands_r = []
                    for t in range(4):
                        key = int((q >> np.uint64(16 * t)) & mask16)
                        cnt = m_cls.tables_counts[t][key]
                        if cnt > 0:
                            s = m_cls.tables_starts[t][key]
                            cands_r.append(m_cls.tables_order[t][s:s+cnt])
                    if cands_r:
                        cc = np.unique(np.concatenate(cands_r))
                        cc = cc[~covered[cc]]
                        if len(cc) > 0:
                            hd = _popcount64(np.bitwise_xor(uniq_c[cc], q))
                            covered[cc[hd <= 1]] = True
                kept_idx.append(np.array(pivots, dtype=np.int64))
        kept = np.concatenate(kept_idx)
        bld = time.perf_counter() - t0
        # Eval F1
        sc = HeCBRIndex(64)
        sc.build(cb[kept])
        qlats, qidx = [], []
        for q in ce:
            tq0 = time.perf_counter()
            ii, _ = sc.query(np.array([q], dtype=np.uint64), 10)
            qlats.append((time.perf_counter() - tq0) * 1000.0)
            qidx.append(ii)
        f1_c = macro_f1(y_eval, cbr_predict(y_base[kept], qidx))
        print(f"True class-grouped E2 (r={rad}): kept={len(kept)} ({100*len(kept)/len(cb):.1f}%) | build={bld:.2f}s | lat_med={np.median(qlats):.2f}ms | F1={f1_c:.4f}")

if __name__ == "__main__":
    main()
