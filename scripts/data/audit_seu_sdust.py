"""Data-audit for SEU / SDUST protocols (post 2026-12-04 rebuild).

Checks (read-only, no FedCoSP training involved):
  SDUST
    1) per-window AWGN: rebuild clean TRAIN/TEST windows from raw data (split the
       signal first, then cut windows, then fit a scaler on clean TRAIN) and
       align each stored window to its best clean counterpart. Per-window AWGN
       => ~40-60% of TRAIN windows have corr>0.99 (the clean half); a
       *segment-level* bug would show a whole class at ~0.0 or ~1.0.
       TEST must be ~100% clean.
    2) clean-vs-stored within-condition ceiling: logistic regression on cheap
       features, clean rebuilt TRAIN vs stored TRAIN, same clean TEST.
  SEU
    3) stored TEST cleanliness: corr with clean reconstruction (trim 10%,
       stride 0.5, sub_ratio 0.2) must be >= 0.99.
    4) TRAIN per-class clean-window fraction ~0.5 (per-window AWGN).
    5) scaler sanity: after trimming the startup transient, TEST per-window std
       must return to ~1.0 (the raw records of Health/Comb start with a 10-25x
       transient; the protocol trims the first 10%).

Historical context: before 2026-12-04 the SDUST/SEU/CWRU/HUST processors applied
`random_awgn_augmentation` once per class file (whole TRAIN segment noisy) and
SEU additionally added AWGN to TEST. This script passed only after the rebuild.

Usage:
    python -m scripts.data.audit_seu_sdust
Exit code 1 if any hard check fails (segment-level/missing AWGN, dirty TEST,
clean-vs-stored accuracy gap > 0.10, or scaler still distorted after trim).
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import loadmat
from scipy.stats import kurtosis, skew
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = os.environ.get("FEDCOSP_DATA_ROOT", r"E:\Code\RotateBearing")
PROTO = os.path.join(ROOT, "00Base", "Setting1")
SDUST_ROOT = os.environ.get("SDUST_RAW_ROOT", r"E:\Code\SDUST\轴承数据集")
SEU_ROOT = os.path.join(ROOT, "SEU", "bearingset")

SDUST_DIRS = ["NC", "IF0.2", "IF0.4", "IF0.6", "OF0.2", "OF0.4", "OF0.6",
              "RF0.2", "RF0.4", "RF0.6"]
SEU_CLASSES = ["Health", "Ball", "Inner", "Outer", "Comb"]
SEU_CONDS = ["20_0", "30_2"]

FAIL = []


# ------------------------------------------------------------------ helpers
def resample10(x):
    return signal.resample_poly(x, 10000, 25600).astype(np.float32)


def win(x, L=1024, stride=512):
    s = np.arange(0, len(x) - L + 1, stride)
    return np.stack([x[i:i + L] for i in s])


def split(w, tr=0.6, va=0.2):
    n = len(w); a = int(n * tr); b = int(n * (tr + va))
    return w[:a], w[a:b], w[b:]


def feat(x):
    f = []
    mu = x.mean(1); sd = x.std(1); rms = np.sqrt((x ** 2).mean(1))
    f += [mu, sd, rms, skew(x, axis=1, bias=False), kurtosis(x, axis=1, bias=False),
          np.abs(x).max(1), np.abs(x).mean(1), np.abs(x).max(1) / (rms + 1e-12),
          np.abs(x).mean(1) / (rms + 1e-12), np.abs(x).max(1) / (np.abs(x).mean(1) + 1e-12)]
    spec = np.abs(np.fft.rfft(x, axis=1)) ** 2
    nf = spec.shape[1]
    edges = np.unique(np.floor(np.logspace(0, np.log10(nf - 1), 25)).astype(int))
    for a, b in zip(edges[:-1], edges[1:]):
        f.append(np.log(np.mean(spec[:, a:b], axis=1) + 1e-12))
    zn = spec / (spec.sum(1, keepdims=True) + 1e-12)
    for a, b in zip(edges[:-1], edges[1:]):
        f.append(np.log(np.mean(zn[:, a:b], axis=1) + 1e-12))
    return np.stack(f, axis=1)


def classify(A, ya, B, yb):
    sc = StandardScaler().fit(A)
    clf = LogisticRegression(max_iter=3000, C=0.5, multi_class="multinomial", n_jobs=-1)
    clf.fit(sc.transform(A), ya)
    return accuracy_score(yb, clf.predict(sc.transform(B)))


def _maxcorr(Sw, Cw):
    """Max Pearson corr of each stored window against clean windows."""
    S = np.asarray(Sw).reshape(len(Sw), -1).astype(np.float64)
    C = np.asarray(Cw).reshape(len(Cw), -1).astype(np.float64)
    S = S - S.mean(1, keepdims=True)
    S /= np.linalg.norm(S, axis=1, keepdims=True) + 1e-12
    C = C - C.mean(1, keepdims=True)
    C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-12
    return (S @ C.T).max(1)


def _fit_scale(tr):
    x = tr.reshape(len(tr), -1).astype(np.float64)
    mean = x.mean(0)
    std = x.std(0)
    return mean, np.where(std < 1e-8, 1.0, std)


def load_stored(client, split_name):
    base = os.path.join(PROTO, client)
    x = np.load(os.path.join(base, "%s_inputs.npy" % split_name)).squeeze(-1)
    y = np.load(os.path.join(base, "%s_labels.npy" % split_name))
    return x, y


# ------------------------------------------------------------------ SDUST
def audit_sdust():
    print("\n== SDUST: per-class AWGN corruption ==")
    for client, cond in (("Client7", "1000"), ("Client8", "1500"), ("Client9", "2000")):
        st, sy = load_stored(client, "TRAIN")
        stt, sy_t = load_stored(client, "TEST")
        clean_tr, clean_te = {}, {}
        for c, folder in enumerate(SDUST_DIRS):
            vals = np.asarray(loadmat(os.path.join(
                SDUST_ROOT, folder, "%s %s 20.mat" % (folder, cond)))[
                "Signal"][0, 0]["y_values"][0, 0]["values"], dtype=np.float64)
            x = resample10(vals[:, 0])
            a_sig, _b_sig, c_sig = split(x)
            clean_tr[c] = win(a_sig)
            clean_te[c] = win(c_sig)[:159]
        # -- corruption check: per-window clean fraction (expect ~0.5) --
        all_tr = np.concatenate([clean_tr[c] for c in range(10)])
        mean, std = _fit_scale(all_tr)
        print("  %s (%s rpm): per-window clean fraction (expect ~0.5):" % (client, cond))
        fracs = []
        for c, folder in enumerate(SDUST_DIRS):
            cw = ((clean_tr[c].reshape(len(clean_tr[c]), -1) - mean) / std)
            corr = _maxcorr(st[sy == c], cw)
            frac = float((corr > 0.99).mean())
            fracs.append(frac)
            print("    %-6s clean_frac=%.2f" % (folder, frac))
        # test must be clean
        cte_all = np.concatenate([clean_te[c] for c in range(10)])
        mean_t, std_t = mean, std
        te_frac = []
        for c in range(10):
            cw = ((clean_te[c].reshape(len(clean_te[c]), -1) - mean_t) / std_t)
            corr = _maxcorr(stt[sy_t == c], cw)
            te_frac.append(float((corr > 0.99).mean()))
        print("    TEST clean fraction: %s" % np.round(te_frac, 2).tolist())
        if any(f < 0.25 for f in fracs):
            FAIL.append("%s some class entirely noisy (segment-level AWGN?) %s"
                        % (client, np.round(fracs, 2).tolist()))
        if all(f > 0.75 for f in fracs):
            FAIL.append("%s augmentation missing (all windows clean) %s"
                        % (client, np.round(fracs, 2).tolist()))
        if min(te_frac) < 0.90:
            FAIL.append("%s TEST not clean %s" % (client, np.round(te_frac, 2).tolist()))
        # -- clean-vs-stored ceiling (hard check) --
        tr = np.concatenate([clean_tr[c] for c in range(10)])
        ytr = np.concatenate([np.full(len(clean_tr[c]), c) for c in range(10)])
        te = np.concatenate([clean_te[c] for c in range(10)])
        yte = np.concatenate([np.full(159, c) for c in range(10)])
        acc_clean = classify(feat(((tr.reshape(len(tr), -1) - mean) / std)), ytr,
                             feat(((te.reshape(len(te), -1) - mean) / std)), yte)
        acc_stored = classify(feat(st), sy, feat(stt), sy_t)
        print("    within-condition acc: clean=%.3f stored=%.3f gap=%.3f"
              % (acc_clean, acc_stored, acc_clean - acc_stored))
        if acc_clean - acc_stored > 0.10:
            FAIL.append("%s clean-vs-stored gap %.3f" % (client, acc_clean - acc_stored))


# ------------------------------------------------------------------ SEU
def read_seu_csv(path, ch=1):
    with open(path, "r", errors="replace") as fh:
        first = fh.readline()
    delim = "\t" if first.count("\t") >= 7 else ","
    df = pd.read_csv(path, sep=delim, header=None, skiprows=16, usecols=[ch],
                     dtype=np.float32)
    return df.to_numpy(dtype=np.float32)[:, 0]


def _row_corr(A, B):
    A = np.asarray(A).reshape(len(A), -1)
    B = np.asarray(B).reshape(len(B), -1)
    Ac = A - A.mean(1, keepdims=True)
    Bc = B - B.mean(1, keepdims=True)
    denom = np.linalg.norm(Ac, axis=1) * np.linalg.norm(Bc, axis=1)
    return (Ac * Bc).sum(1) / np.maximum(denom, 1e-12)


def _seu_reconstruct(cond):
    """Reconstruct clean TRAIN/TEST windows (trim 10%, stride 0.5, sub_ratio 0.2)."""
    trs, tes = [], []
    for cls in SEU_CLASSES:
        x = read_seu_csv(os.path.join(SEU_ROOT, "%s_%s.csv" % (cls.lower(), cond)))
        x = signal.resample_poly(x, 125, 64).astype(np.float32)
        x = x[int(len(x) * 0.1):]
        a_sig, _b_sig, c_sig = split(x)
        a = win(a_sig, 1024, 512)
        c = win(c_sig, 1024, 512)
        # process.py 的 set_samples 每次都重新 get_idx(seed=42)
        ia = np.sort(np.random.default_rng(42).permutation(len(a))[:int(len(a) * 0.2)])
        ic = np.sort(np.random.default_rng(42).permutation(len(c))[:int(len(c) * 0.2)])
        trs.append(a[ia]); tes.append(c[ic])
    return np.concatenate(trs), np.concatenate(tes)


def audit_seu():
    print("\n== SEU: raw startup transient (advisory; protocol trims 10%) ==")
    for cond in SEU_CONDS:
        for cls in SEU_CLASSES:
            x = read_seu_csv(os.path.join(SEU_ROOT, "%s_%s.csv" % (cls.lower(), cond)))
            n = len(x) // 20
            rms0 = float(np.sqrt((x[:n] ** 2).mean()))
            rms_rest = float(np.median([np.sqrt((x[i * n:(i + 1) * n] ** 2).mean())
                                        for i in range(1, 20)]))
            ratio = rms0 / (rms_rest + 1e-12)
            flag = "TRANSIENT" if ratio > 5 else "steady"
            print("  %s %-6s rms_first=%.4f rms_rest=%.4f ratio=%.1f  %s"
                  % (cond, cls, rms0, rms_rest, ratio, flag))
    print("\n== SEU: stored TEST must be clean (corr with clean reconstruction) ==")
    for cond, client in (("20_0", "Client5"), ("30_2", "Client6")):
        clean_tr, clean_te = _seu_reconstruct(cond)
        stored_te = np.load(os.path.join(PROTO, client, "TEST_inputs.npy"))[:, :, 0]
        stored_tr = np.load(os.path.join(PROTO, client, "TRAIN_inputs.npy"))[:, :, 0]
        n = min(len(clean_te), len(stored_te))
        cte = _row_corr(stored_te[:n], clean_te[:n])
        print("  %s TEST corr mean=%.5f min=%.5f" % (client, float(cte.mean()), float(cte.min())))
        if float(cte.mean()) < 0.99:
            FAIL.append("%s stored TEST not clean (corr %.4f)" % (client, float(cte.mean())))
        n = min(len(clean_tr), len(stored_tr))
        ctr = _row_corr(stored_tr[:n], clean_tr[:n])
        per = len(ctr) // len(SEU_CLASSES)
        frac = [float((ctr[i * per:(i + 1) * per] > 0.99).mean())
                for i in range(len(SEU_CLASSES))]
        print("  %s TRAIN per-class clean-window fraction=%s (expect ~0.5, per-window AWGN)"
              % (client, ["%.2f" % v for v in frac]))
        if any(v <= 0.05 for v in frac):
            FAIL.append("%s TRAIN class entirely noisy (segment-level AWGN?)" % client)
        if all(v >= 0.95 for v in frac):
            FAIL.append("%s TRAIN class entirely clean (augmentation not applied?)" % client)

    print("\n== SEU: transient effect on per-position StandardScaler ==")
    for cond, client in (("20_0", "Client5"), ("30_2", "Client6")):
        for trim in (0.0, 0.1):
            trs, tes = [], []
            for cls in SEU_CLASSES:
                x = signal.resample_poly(
                    read_seu_csv(os.path.join(SEU_ROOT, "%s_%s.csv" % (cls.lower(), cond))),
                    125, 64).astype(np.float32)
                x = x[int(len(x) * trim):]
                a, b, c = split(win(x))
                trs.append(a); tes.append(c)
            tr = np.concatenate(trs); te = np.concatenate(tes)
            m = tr.mean(0); s = tr.std(0); s = np.where(s < 1e-8, 1, s)
            std_te = float(np.sqrt((((te - m) / s) ** 2).mean(1)).mean())
            print("  %s trim=%.0f%%  TEST per-window std=%.3f" % (client, trim * 100, std_te))
            if trim > 0 and std_te < 0.8:
                FAIL.append("SEU %s scaler still distorted after trim" % client)


if __name__ == "__main__":
    audit_sdust()
    audit_seu()
    print("\n== SUMMARY ==")
    if FAIL:
        for f in FAIL:
            print("  FAIL:", f)
        sys.exit(1)
    print("  all checks passed")
