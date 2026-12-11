"""Part A: does 'ECOC collapses to OvR' survive non-LS base learners?"""
from common import *
from sklearn.datasets import load_digits, load_iris, load_wine
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression


def make_blobs():
    rng = np.random.default_rng(0)
    centers = np.array([(-4, -4), (0, 0), (4, 4)], float)
    X = np.vstack([c + rng.normal(size=(150, 2)) for c in centers])
    return X, np.repeat([0, 1, 2], 150)


DATASETS = {"digits": (lambda: load_digits(return_X_y=True), 16),  # PCA16 after min-max, fit inside each fold
            "iris": (lambda: load_iris(return_X_y=True), None),
            "wine": (lambda: load_wine(return_X_y=True), None),
            "blobs3_collinear": (make_blobs, None)}


# ---------------------------------------------------------------- codes (reused from sqqnn_mc/bench.py)
def hadamard(n):
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def code_hadamard(K):
    n = 1
    while n < K:
        n *= 2
    H = hadamard(n)[:K]
    keep = [j for j in range(H.shape[1]) if np.abs(H[:, j].sum()) != K]  # drop constant columns
    return H[:, keep]


def code_exhaustive(K):
    cols = []
    for bits in range(2 ** (K - 1) - 1):
        c = [1.0] + [1.0 if (bits >> b) & 1 else -1.0 for b in range(K - 1)]
        cols.append(c)
    cols = [c for c in cols if min(c) < 0]
    return np.array(cols).T


def code_dense(K, nb, seed, tries=300):
    rng = np.random.default_rng(seed)
    best, bestd = None, -1
    for _ in range(tries):
        M = rng.choice([-1.0, 1.0], size=(K, nb))
        for j in range(nb):
            while abs(M[:, j].sum()) == K:
                M[:, j] = rng.choice([-1.0, 1.0], size=K)
        d = min(np.sum(M[a] != M[b]) for a, b in itertools.combinations(range(K), 2))
        if d > bestd:
            best, bestd = M, d
    return best


def bits_of(n_words, B):
    return np.array([[1.0 if (w >> b) & 1 else -1.0 for b in range(B)] for w in range(n_words)])


def code_minimal_random(K, seed):
    B = int(np.ceil(np.log2(K)))
    rng = np.random.default_rng(seed)
    words = rng.choice(2 ** B, size=K, replace=False)  # random assignment of K distinct codewords
    return bits_of(2 ** B, B)[words]


def code_minimal_confusion(K, C, seed, restarts=60):
    """Assign K distinct B-bit codewords maximising sum_{i<j} S_ij * Hamming(c_i,c_j), S = symmetrised confusion
    counts, so most-confused class pairs get (near-)maximally distant codewords. Random restarts + swap/replace hill-climb."""
    B = int(np.ceil(np.log2(K)))
    allw = bits_of(2 ** B, B)
    Hd = (allw[:, None, :] != allw[None, :, :]).sum(2)  # (2^B,2^B) Hamming
    S = C + C.T
    np.fill_diagonal(S, 0)
    rng = np.random.default_rng(seed)

    def score(a):
        return (S * Hd[np.ix_(a, a)]).sum() / 2

    best, bs = None, -1
    for _ in range(restarts):
        a = rng.choice(2 ** B, size=K, replace=False)
        cur = score(a)
        improved = True
        while improved:
            improved = False
            for i in range(K):
                for w in range(2 ** B):
                    b = a.copy()
                    if w in a:
                        j = int(np.where(a == w)[0][0])
                        if j == i:
                            continue
                        b[i], b[j] = a[j], a[i]
                    else:
                        b[i] = w
                    sc = score(b)
                    if sc > cur + 1e-12:
                        a, cur, improved = b, sc, True
        if cur > bs:
            best, bs = a.copy(), cur
    return allw[best]


# ---------------------------------------------------------------- strategies (generic in the base learner)
def ecoc_fit_scores(L, Ftr, ytr, Fte, M):
    mdl = L.fit(Ftr, M[ytr])
    return mdl.raw(Fte), mdl.bounded(Fte)


def decode(raw, bnd, M, how):
    if how == "hamming":
        s = np.sign(raw)
        d = 0.5 * (1 - s[:, None, :] * M[None]).sum(2)  # sign 0 counts 0.5
    elif how == "squared":  # sum_j (s_j - M_kj)^2
        d = ((bnd[:, None, :] - M[None]) ** 2).sum(2)
    else:  # exponential loss
        d = np.exp(np.clip(-bnd[:, None, :] * M[None], -50, 50)).sum(2)
    return np.argmin(d, axis=1)


def ovr_scores(L, Ftr, ytr, Fte, K):
    Y = -np.ones((len(ytr), K))
    Y[np.arange(len(ytr)), ytr] = 1
    mdl = L.fit(Ftr, Y)
    return mdl.raw(Fte), mdl.bounded(Fte)


def ovo_pred(L, Ftr, ytr, Fte, K):
    pairs = list(itertools.combinations(range(K), 2))
    T = np.zeros((len(ytr), len(pairs)))
    Mk = np.zeros((len(ytr), len(pairs)), bool)
    for c, (i, j) in enumerate(pairs):
        Mk[:, c] = (ytr == i) | (ytr == j)
        T[:, c] = np.where(ytr == i, 1.0, -1.0)
    bnd = np.clip(L.fit(Ftr, T, Mk).bounded(Fte), -1.0, 1.0)  # clip: LS scores extrapolate off-pair
    S = np.zeros((len(Fte), K))
    V = np.zeros((len(Fte), K))
    for c, (i, j) in enumerate(pairs):
        S[:, i] += bnd[:, c]
        S[:, j] -= bnd[:, c]
        V[:, i] += bnd[:, c] > 0
        V[:, j] += bnd[:, c] <= 0
    return np.argmax(S, 1), np.argmax(V, 1)


def nd_pred(L, Ftr, ytr, Fte, K, rng):
    """One balanced random nested dichotomy; node outputs calibrated by a 1-D logistic fit on training scores."""
    nodes = []  # (left classes, right classes)

    def split(cls):
        if len(cls) == 1:
            return
        cls = list(rng.permutation(cls))
        h = len(cls) // 2
        Lc, Rc = sorted(cls[:h]), sorted(cls[h:])
        nodes.append((Lc, Rc))
        split(Lc)
        split(Rc)
    split(list(range(K)))
    T = np.zeros((len(ytr), len(nodes)))
    Mk = np.zeros((len(ytr), len(nodes)), bool)
    for c, (Lc, Rc) in enumerate(nodes):
        Mk[:, c] = np.isin(ytr, Lc + Rc)
        T[:, c] = np.where(np.isin(ytr, Lc), 1.0, -1.0)
    mdl = L.fit(Ftr, T, Mk)
    btr, bte = mdl.bounded(Ftr), mdl.bounded(Fte)
    pl = np.zeros_like(bte)
    for c in range(len(nodes)):
        r = Mk[:, c]
        lr = LogisticRegression(C=10.0, max_iter=500).fit(btr[r, c:c + 1], T[r, c] > 0)
        pl[:, c] = lr.predict_proba(bte[:, c:c + 1])[:, 1]
    P = np.ones((len(Fte), K))
    for c, (Lc, Rc) in enumerate(nodes):
        P[:, Lc] *= pl[:, c:c + 1]
        P[:, Rc] *= 1 - pl[:, c:c + 1]
    return np.argmax(P, 1)


def inner_confusion(L, Ftr, ytr, K, seed):
    """Confusion counts C[true,pred] of an OvR with this base learner, 3-fold inner CV on the training fold."""
    C = np.zeros((K, K))
    for a, b in StratifiedKFold(3, shuffle=True, random_state=seed).split(Ftr, ytr):
        raw, _ = ovr_scores(L, Ftr[a], ytr[a], Ftr[b], K)
        np.add.at(C, (ytr[b], raw.argmax(1)), 1)
    return C


def run_fold(Xtr, ytr, Xte, K, pca, lname, seed):
    Ftr, Fte = build_features(Xtr, Xte, 1, pca)
    L = LEARNERS[lname](seed)
    preds, times = {}, {}
    t = time.perf_counter()
    raw, bnd = ovr_scores(L, Ftr, ytr, Fte, K)
    preds["OvR"] = raw.argmax(1)
    times["OvR"] = time.perf_counter() - t
    t = time.perf_counter()
    preds["OvO (sum clipped scores)"], preds["OvO (hard vote)"] = ovo_pred(L, Ftr, ytr, Fte, K)
    times["OvO (sum clipped scores)"] = times["OvO (hard vote)"] = time.perf_counter() - t
    nb = 15 if K == 10 else max(7, 2 * K)
    codes = {"dense": code_dense(K, nb, seed), "Hadamard": code_hadamard(K), "exhaustive": code_exhaustive(K)}
    for nm, M in codes.items():
        t = time.perf_counter()
        r, b = ecoc_fit_scores(L, Ftr, ytr, Fte, M)
        dt = time.perf_counter() - t
        for how in ["hamming", "squared", "exp"]:
            k = f"ECOC {nm} ({M.shape[1]} bits) {how}"
            preds[k] = decode(r, b, M, how)
            times[k] = dt
    # minimal code: random assignment (3 draws, averaged accuracies later via separate keys) and confusion-guided
    B = int(np.ceil(np.log2(K)))
    for rep in range(3):
        M = code_minimal_random(K, 1000 * seed + rep)
        t = time.perf_counter()
        r, b = ecoc_fit_scores(L, Ftr, ytr, Fte, M)
        dt = time.perf_counter() - t
        for how in ["hamming", "squared"]:
            k = f"ECOC minimal-random ({B} bits) {how} #{rep}"
            preds[k] = decode(r, b, M, how)
            times[k] = dt
    t = time.perf_counter()
    C = inner_confusion(L, Ftr, ytr, K, seed)
    Mc = code_minimal_confusion(K, C, seed)
    r, b = ecoc_fit_scores(L, Ftr, ytr, Fte, Mc)
    dt = time.perf_counter() - t
    for how in ["hamming", "squared"]:
        k = f"ECOC minimal-confusion-guided ({B} bits) {how}"
        preds[k] = decode(r, b, Mc, how)
        times[k] = dt
    t = time.perf_counter()
    preds["Nested dichotomy (balanced, 1 tree)"] = nd_pred(L, Ftr, ytr, Fte, K, np.random.default_rng(seed))
    times["Nested dichotomy (balanced, 1 tree)"] = time.perf_counter() - t
    return preds, times


def run_dataset(ds):
    loader, pca = DATASETS[ds]
    X, y = loader()
    K = len(np.unique(y))
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    res = {}
    t0 = time.time()
    for lname in ["LLS", "LogReg", "Circuit"]:
        accs, agr, tms = {}, {}, {}
        for f, (tr, te) in enumerate(skf.split(X, y)):
            preds, times = run_fold(X[tr], y[tr], X[te], K, pca, lname, 42 + f)
            for k, p in preds.items():
                accs.setdefault(k, []).append(float(np.mean(p == y[te])))
                agr.setdefault(k, []).append(float(np.mean(p == preds["OvR"])))
                tms.setdefault(k, []).append(times[k])
        # collapse the 3 minimal-random draws into one entry (mean over draws within each fold)
        for dct in (accs, agr, tms):
            for how in ["hamming", "squared"]:
                ks = [k for k in dct if k.startswith("ECOC minimal-random") and f" {how} #" in k]
                if ks:
                    stem = ks[0].rsplit(" #", 1)[0]
                    dct[stem] = list(np.mean([dct.pop(k) for k in ks], axis=0))
        res[lname] = dict(acc=accs, agree_vs_ovr=agr, time=tms)
        print(f"[A {ds}] {lname} done at {time.time()-t0:.0f}s OvR={np.mean(accs['OvR']):.4f}", flush=True)
    return dict(dataset=ds, K=K, n=len(y), results=res)


if __name__ == "__main__":
    print(json.dumps(run_dataset(sys.argv[1]))[:300])
