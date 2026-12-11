#!/usr/bin/env python3
"""Multi-class decomposition benchmark on the sqqnn LS (LlsSolver) base learner.

Repo components (DataScaler, FeatureMap, LlsSolver, ClassificationPipeline) are imported
read-only from the sqqnn repo (https://github.com/calafite/sqqnn), located via $SQQNN_PATH
(default ~/sqqnn). Needs numpy + scikit-learn.
"""
import sys, time, json, warnings, itertools, os
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # BLAS oversubscription made small SVDs ~100x slower
sys.path.insert(0, os.environ.get("SQQNN_PATH", os.path.expanduser("~/sqqnn")))
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.datasets import load_digits, load_iris, load_wine
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from data.features import FeatureMap, BasisType
from data.scaling import DataScaler
from training.solvers import LlsSolver
from training.pipeline import ClassificationPipeline

OUT = os.path.dirname(os.path.abspath(__file__))
SCALE = float(np.arctanh(1 - 1e-16))  # 18.715: magnitude of the LS regression targets


# ---------------------------------------------------------------- datasets
def make_blobs():
    rng = np.random.default_rng(0)
    centers = np.array([(-4, -4), (0, 0), (4, 4)], float)
    X = np.vstack([c + rng.normal(size=(150, 2)) for c in centers])
    y = np.repeat([0, 1, 2], 150)
    return X, y


DATASETS = {
    "digits": lambda: load_digits(return_X_y=True),
    "iris": lambda: load_iris(return_X_y=True),
    "wine": lambda: load_wine(return_X_y=True),
    "blobs3_collinear": make_blobs,
}


# ---------------------------------------------------------------- base learner
def ls_fit(F, Y, l2):
    """Repo LS learner: W = LlsSolver.fit(F, Y) with Y in {-1,+1} (1-D or 2-D). Raw score = F @ W."""
    return LlsSolver(l2_penalty=l2).fit(F, Y)


def pm1(mask):
    return np.where(mask, 1.0, -1.0)


# ---------------------------------------------------------------- strategies
def ovr(Ftr, ytr, Fte, K, l2):
    Y = -np.ones((len(ytr), K))
    Y[np.arange(len(ytr)), ytr] = 1
    W = ls_fit(Ftr, Y, l2)
    return W, Ftr @ W, Fte @ W


def ovo_scores(Ftr, ytr, Fte, K, l2):
    """S[n,i,j] = score of model (i vs j) (i<j), positive => class i. S[n,j,i] = -S[n,i,j]."""
    S = np.zeros((len(Fte), K, K))
    for i, j in itertools.combinations(range(K), 2):
        m = (ytr == i) | (ytr == j)
        w = ls_fit(Ftr[m], pm1(ytr[m] == i), l2)
        s = Fte @ w
        S[:, i, j] = s
        S[:, j, i] = -s
    return S


def ovo_vote(S):
    K = S.shape[1]
    wins = (S > 0).astype(float)
    wins[:, np.arange(K), np.arange(K)] = 0
    return np.argmax(wins.sum(2), axis=1)  # ties -> lowest index


def ovo_soft(S, kind):
    f = S if kind == "raw" else np.tanh(S)
    return np.argmax(f.sum(2), axis=1)


def ddag(S):
    n, K, _ = S.shape
    out = np.empty(n, int)
    for t in range(n):
        lo, hi = 0, K - 1  # candidate list = classes[lo..hi] (order 0..K-1, eliminate ends)
        cand = list(range(K))
        while len(cand) > 1:
            a, b = cand[0], cand[-1]
            if S[t, a, b] > 0:  # a beats b -> b eliminated
                cand.pop()
            else:
                cand.pop(0)
        out[t] = cand[0]
    return out


def hadamard(n):
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def code_hadamard(K):
    n = 1
    while n < K:
        n *= 2
    return hadamard(n)[:K]  # K rows, n columns; rows orthogonal (M M^T = n I)


def code_exhaustive(K):
    # all 2^(K-1)-1 non-trivial columns with class 0 fixed to +1 (complements removed)
    cols = []
    for bits in range(2 ** (K - 1) - 1):
        c = [1.0] + [1.0 if (bits >> b) & 1 else -1.0 for b in range(K - 1)]
        cols.append(c)
    cols = [c for c in cols if min(c) < 0]
    M = np.array(cols).T
    # include the all-(+1) column dropped; it only adds a constant
    return M


def code_dense(K, seed, tries=300):
    nb = int(np.ceil(10 * np.log2(K)))
    rng = np.random.default_rng(seed)
    best, bestd = None, -1
    for _ in range(tries):
        M = rng.choice([-1.0, 1.0], size=(K, nb))
        for j in range(nb):  # resample constant (useless) columns
            while abs(M[:, j].sum()) == K:
                M[:, j] = rng.choice([-1.0, 1.0], size=K)
        d = min(np.sum(M[a] != M[b]) for a, b in itertools.combinations(range(K), 2))
        if d > bestd:
            best, bestd = M, d
    return best


def ecoc(Ftr, ytr, Fte, M, l2):
    K = M.shape[0]
    Y = M[ytr]  # (n, bits) in +-1
    W = ls_fit(Ftr, Y, l2)
    return Fte @ W  # raw bit scores


def ecoc_decode(Fs, M, how):
    f = Fs / SCALE  # ideal outputs are +-1
    if how == "hamming":
        s = np.sign(f)
        # d_k = sum_j (1 - s_j M_kj)/2 ; zero sign counts as 0.5
        d = 0.5 * (1 - s[:, None, :] * M[None]).sum(2)
    elif how == "linear":
        d = -(f[:, None, :] * M[None]).sum(2)
    else:  # exponential loss
        d = np.exp(np.clip(-f[:, None, :] * M[None], -50, 50)).sum(2)
    return np.argmin(d, axis=1)


def fda(Ftr, ytr, Fte, K, l2):
    Y = -np.ones((len(ytr), K))
    Y[np.arange(len(ytr)), ytr] = 1
    W = ls_fit(Ftr, Y, l2)
    lda = LinearDiscriminantAnalysis().fit(Ftr @ W, ytr)
    return lda.predict(Fte @ W)


# ---- nested dichotomies
class Node:
    __slots__ = ("left", "right", "w", "a", "b", "cl", "cr", "leaf")


def build_nd(Ftr, ytr, classes, l2, rng, balanced):
    node = Node()
    if len(classes) == 1:
        node.leaf = classes[0]
        return node
    node.leaf = None
    cls = list(rng.permutation(classes))
    if balanced:
        h = len(cls) // 2
    else:
        h = int(rng.integers(1, len(cls)))
    L, R = cls[:h], cls[h:]
    m = np.isin(ytr, cls)
    t = pm1(np.isin(ytr[m], L))
    w = ls_fit(Ftr[m], t, l2)
    s = (Ftr[m] @ w) / SCALE
    lr = LogisticRegression(C=10.0, max_iter=500).fit(s[:, None], t > 0)
    node.w, node.a, node.b = w, float(lr.coef_[0, 0]), float(lr.intercept_[0])
    node.left = build_nd(Ftr, ytr, sorted(L), l2, rng, balanced)
    node.right = build_nd(Ftr, ytr, sorted(R), l2, rng, balanced)
    return node


def nd_proba(node, Fte, K, p=None):
    n = len(Fte)
    if p is None:
        p = np.ones(n)
    out = np.zeros((n, K))
    if node.leaf is not None:
        out[:, node.leaf] = p
        return out
    s = (Fte @ node.w) / SCALE
    pl = 1 / (1 + np.exp(-np.clip(node.a * s + node.b, -50, 50)))
    return nd_proba(node.left, Fte, K, p * pl) + nd_proba(node.right, Fte, K, p * (1 - pl))


def nested(Ftr, ytr, Fte, K, l2, seed, balanced, n_trees=10):
    rng = np.random.default_rng(seed)
    P = np.zeros((len(Fte), K))
    for _ in range(n_trees):
        tree = build_nd(Ftr, ytr, list(range(K)), l2, rng, balanced)
        P += nd_proba(tree, Fte, K)
    return np.argmax(P, axis=1)


# ---------------------------------------------------------------- main
METHODS = [
    "a OvR argmax tanh (repo)", "b OvR argmax raw",
    "c1 OvO hard vote", "c2 OvO soft (sum raw)", "c3 OvO soft (sum tanh)", "d DDAG",
    "e1 ECOC Hadamard Hamming", "e2 ECOC Hadamard linear", "e3 ECOC Hadamard exp",
    "e4 ECOC exhaustive Hamming", "e5 ECOC exhaustive linear", "e6 ECOC exhaustive exp",
    "e7 ECOC dense-rand Hamming", "e8 ECOC dense-rand linear", "e9 ECOC dense-rand exp",
    "f FDA (LS fitted vals -> LDA)",
    "g1 Nested dich. (random split) x10", "g2 Nested dich. (balanced) x10",
    "h1 sklearn LogReg (multinomial)", "h2 sklearn LDA",
]


def run_fold(Xtr, ytr, Xte, K, deg, l2, seed, equiv_check=False):
    preds, times, extra = {}, {}, {}
    sc = DataScaler().fit_bounds(Xtr)
    fm = FeatureMap(degree=deg, basis=BasisType.STANDARD)
    Ftr, Fte = fm.build_matrix(sc.scale_data(Xtr)), fm.build_matrix(sc.scale_data(Xte))

    t = time.perf_counter()
    W, Str, Ste = ovr(Ftr, ytr, Fte, K, l2)
    dt = time.perf_counter() - t
    T = np.tanh(Ste)
    preds[METHODS[0]] = np.argmax(T, axis=1)
    preds[METHODS[1]] = np.argmax(Ste, axis=1)
    times[METHODS[0]] = times[METHODS[1]] = dt
    # tie diagnostics
    def tie_stats(Sc):
        Tc = np.tanh(Sc)
        mx = Tc.max(1, keepdims=True)
        tied = (Tc == mx).sum(1) > 1
        sat = (np.abs(Tc) == 1.0)
        diff = np.argmax(Tc, 1) != np.argmax(Sc, 1)
        return dict(n=len(Sc), tied=int(tied.sum()), differ=int(diff.sum()),
                    sat_entries=int(sat.sum()), entries=int(sat.size),
                    max_abs_raw=float(np.abs(Sc).max()))
    extra["ties_test"] = tie_stats(Ste)
    extra["ties_train"] = tie_stats(Str)

    if equiv_check:
        pipe = ClassificationPipeline(feature_map=FeatureMap(degree=deg, basis=BasisType.STANDARD),
                                      solver=LlsSolver(l2_penalty=l2), scale_x=True)
        fitted, _ = pipe.fit(Xtr, ytr)
        pp = fitted.predict(Xte)
        extra["equiv_pred_identical"] = bool(np.array_equal(pp, preds[METHODS[0]]))
        extra["equiv_score_maxdiff"] = float(np.abs(fitted.decision_function(Xte) - T).max())

    t = time.perf_counter()
    S = ovo_scores(Ftr, ytr, Fte, K, l2)
    dt = time.perf_counter() - t
    preds[METHODS[2]] = ovo_vote(S)
    preds[METHODS[3]] = ovo_soft(S, "raw")
    preds[METHODS[4]] = ovo_soft(S, "tanh")
    t2 = time.perf_counter()
    preds[METHODS[5]] = ddag(S)
    for m in METHODS[2:5]:
        times[m] = dt
    times[METHODS[5]] = dt + (time.perf_counter() - t2)

    codes = [("Hadamard", code_hadamard(K), 6), ("exhaustive", code_exhaustive(K), 9),
             ("dense", code_dense(K, seed), 12)]
    for (nm, M, base) in codes:
        t = time.perf_counter()
        Fs = ecoc(Ftr, ytr, Fte, M, l2)
        dt = time.perf_counter() - t
        for k, how in enumerate(["hamming", "linear", "exp"]):
            preds[METHODS[base + k]] = ecoc_decode(Fs, M, how)
            times[METHODS[base + k]] = dt
    def _cid(M):  # M M^T = c I + d 11^T  (=> linear decoding argmax identical to OvR)
        G = M @ M.T
        off = G[~np.eye(K, dtype=bool)]
        return bool(np.allclose(off, off[0]) and np.allclose(np.diag(G), G[0, 0]))
    extra["ecoc_gram_is_scaled_identity"] = {nm: _cid(M) for nm, M, _ in codes}
    extra["ecoc_ncols"] = {nm: int(M.shape[1]) for nm, M, _ in codes}

    t = time.perf_counter()
    preds[METHODS[15]] = fda(Ftr, ytr, Fte, K, l2)
    times[METHODS[15]] = time.perf_counter() - t

    for idx, bal in [(16, False), (17, True)]:
        t = time.perf_counter()
        preds[METHODS[idx]] = nested(Ftr, ytr, Fte, K, l2, seed + idx, bal)
        times[METHODS[idx]] = time.perf_counter() - t

    # reference baselines (same polynomial features minus the constant column; sklearn defaults)
    t = time.perf_counter()
    lr = LogisticRegression(max_iter=3000).fit(Ftr[:, 1:], ytr)
    preds[METHODS[18]] = lr.predict(Fte[:, 1:])
    times[METHODS[18]] = time.perf_counter() - t
    t = time.perf_counter()
    lda = LinearDiscriminantAnalysis().fit(Ftr[:, 1:], ytr)
    preds[METHODS[19]] = lda.predict(Fte[:, 1:])
    times[METHODS[19]] = time.perf_counter() - t
    return preds, times, extra


def main():
    degrees = [1, 2, 3]
    l2s = [0.0, 1e-3]
    res = {}   # (ds,deg,l2) -> dict
    t_start = time.time()
    for ds, loader in DATASETS.items():
        X, y = loader()
        K = len(np.unique(y))
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for deg in degrees:
            for l2 in l2s:
                key = f"{ds}|{deg}|{l2}"
                accs = {m: [] for m in METHODS}
                tms = {m: [] for m in METHODS}
                errs = {}
                pooled_true, pooled_pred = [], {m: [] for m in METHODS}
                agree = {m: [] for m in METHODS}
                extras = []
                for f, (tr, te) in enumerate(skf.split(X, y)):
                    try:
                        preds, times, extra = run_fold(X[tr], y[tr], X[te], K, deg, l2, 42 + f,
                                                       equiv_check=(f == 0))
                    except Exception as e:  # report honestly
                        errs[f] = repr(e)
                        continue
                    extras.append(extra)
                    pooled_true.append(y[te])
                    for m in METHODS:
                        accs[m].append(float(np.mean(preds[m] == y[te])))
                        tms[m].append(times[m])
                        pooled_pred[m].append(preds[m])
                        agree[m].append(float(np.mean(preds[m] == preds[METHODS[1]])))
                yt = np.concatenate(pooled_true) if pooled_true else np.array([])
                rec = {}
                for m in METHODS:
                    if pooled_pred[m]:
                        yp = np.concatenate(pooled_pred[m])
                        rec[m] = [float(np.mean(yp[yt == c] == c)) for c in range(K)]
                res[key] = dict(accs=accs, times=tms, errs=errs, recall=rec, agree=agree, extras=extras)
                print(f"[{time.time()-t_start:6.1f}s] {key} "
                      f"a={np.mean(accs[METHODS[0]]) if accs[METHODS[0]] else None} "
                      f"b={np.mean(accs[METHODS[1]]) if accs[METHODS[1]] else None} errs={errs}", flush=True)
                json.dump(res, open(f"{OUT}/raw_results.json", "w"))
    write_md(res)


def ms(v):
    return f"{100*np.mean(v):.1f}±{100*np.std(v):.1f}" if len(v) else "ERR"


def write_md(res):
    L = []
    L.append("# sqqnn multi-class decomposition benchmark\n")
    L.append("Base learner: repo `DataScaler` (min-max to [-1,1], fit on train fold) -> `FeatureMap` (standard basis, additive, degree K) -> "
             "`LlsSolver` (arctanh of clipped ±1 labels, pinv; ridge if l2>0). 5-fold StratifiedKFold(shuffle, random_state=42). "
             "Accuracy in % (mean±std over folds). Columns `d{degree}/l2={l2}`.\n")
    cols = [(d, l) for d in [1, 2, 3] for l in [0.0, 1e-3]]
    for ds in DATASETS:
        L.append(f"\n## {ds}\n")
        L.append("| method | " + " | ".join(f"d{d}/l2={l:g}" for d, l in cols) + " |")
        L.append("|---|" + "---|" * len(cols))
        for m in METHODS:
            row = []
            for d, l in cols:
                r = res.get(f"{ds}|{d}|{l}")
                row.append(ms(r["accs"][m]) if r else "n/a")
            L.append(f"| {m} | " + " | ".join(row) + " |")
        if any(res.get(f"{ds}|{d}|{l}", {}).get("errs") for d, l in cols):
            L.append("\nErrors: " + json.dumps({f"{d}/{l}": res[f'{ds}|{d}|{l}']['errs'] for d, l in cols if res.get(f'{ds}|{d}|{l}', {}).get('errs')}))

    # timing
    L.append("\n## Rough fit+predict time per fold (seconds, mean over folds and l2 settings)\n")
    L.append("Strategies sharing one fit (a/b; c1-c3/d; each ECOC family's 3 decoders) show the shared time.\n")
    for ds in DATASETS:
        L.append(f"\n**{ds}**\n")
        L.append("| method | d1 | d2 | d3 |")
        L.append("|---|---|---|---|")
        for m in METHODS:
            row = []
            for d in [1, 2, 3]:
                v = [x for l in [0.0, 1e-3] for x in res.get(f"{ds}|{d}|{l}", {}).get("times", {}).get(m, [])]
                row.append(f"{np.mean(v):.3f}" if v else "n/a")
            L.append(f"| {m} | " + " | ".join(row) + " |")

    # tie diagnostics
    L.append("\n## (1) tanh saturation / argmax ties in OvR (summed over the 5 test folds; train counts shown as tied/n)\n")
    L.append("`tied` = test samples whose max tanh output is attained by >1 class (argmax then picks lowest index); "
             "`differ` = samples where argmax(tanh) != argmax(raw); `sat` = fraction of tanh entries exactly ±1.0; "
             "`max|raw|` = largest |XW|.\n")
    L.append("| dataset | deg | l2 | n test | tied (test) | differ (test) | tied (train) | differ (train) | sat entries test | max abs raw |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for ds in DATASETS:
        for d in [1, 2, 3]:
            for l in [0.0, 1e-3]:
                r = res.get(f"{ds}|{d}|{l}")
                if not r or not r["extras"]:
                    continue
                ex = r["extras"]
                g = lambda k, f: sum(e[k][f] for e in ex)
                L.append(f"| {ds} | {d} | {l:g} | {g('ties_test','n')} | {g('ties_test','tied')} | {g('ties_test','differ')} | "
                         f"{g('ties_train','tied')}/{g('ties_train','n')} | {g('ties_train','differ')} | "
                         f"{g('ties_test','sat_entries')/g('ties_test','entries'):.3f} | {max(e['ties_test']['max_abs_raw'] for e in ex):.1f} |")

    # equivalence with repo pipeline
    L.append("\n## Equivalence with repo `ClassificationPipeline` (fold 0 of every dataset/degree/l2)\n")
    eq = []
    for k, r in res.items():
        if r["extras"] and "equiv_pred_identical" in r["extras"][0]:
            eq.append((k, r["extras"][0]["equiv_pred_identical"], r["extras"][0]["equiv_score_maxdiff"]))
    L.append(f"Predictions identical in {sum(e[1] for e in eq)}/{len(eq)} configs; max |tanh score diff| = {max(e[2] for e in eq):.2e}.\n")

    # ECOC == OvR hypothesis
    L.append("\n## (e) ECOC linear decoding vs OvR (raw argmax): fraction of test predictions identical (mean over folds)\n")
    L.append("| dataset | deg | l2 | Hadamard linear | exhaustive linear | dense-random linear | codes with M M^T = cI+d11^T (H/E/D) | #cols (H/E/D) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for ds in DATASETS:
        for d in [1, 2, 3]:
            for l in [0.0, 1e-3]:
                r = res.get(f"{ds}|{d}|{l}")
                if not r or not r["extras"]:
                    continue
                ag = r["agree"]
                e0 = r["extras"][0]
                gi = e0["ecoc_gram_is_scaled_identity"]
                nc = e0["ecoc_ncols"]
                L.append(f"| {ds} | {d} | {l:g} | {np.mean(ag[METHODS[7]]):.4f} | {np.mean(ag[METHODS[10]]):.4f} | {np.mean(ag[METHODS[13]]):.4f} | "
                         f"{gi['Hadamard']}/{gi['exhaustive']}/{gi['dense']} | {nc['Hadamard']}/{nc['exhaustive']}/{nc['dense']} |")

    # masking
    L.append("\n## (2) Masking on blobs3_collinear: per-class recall (%) pooled over folds (class 1 = middle blob)\n")
    for d in [1, 2, 3]:
        for l in [0.0, 1e-3]:
            r = res.get(f"blobs3_collinear|{d}|{l}")
            if not r:
                continue
            L.append(f"\n**degree {d}, l2={l:g}**\n")
            L.append("| method | recall c0 | recall c1 (middle) | recall c2 |")
            L.append("|---|---|---|---|")
            for m in METHODS:
                if m in r["recall"]:
                    rc = r["recall"][m]
                    L.append(f"| {m} | {100*rc[0]:.1f} | {100*rc[1]:.1f} | {100*rc[2]:.1f} |")
    open(f"{OUT}/results.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
