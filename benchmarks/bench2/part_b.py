"""Part B: multi-label vs label-powerset framing."""
from common import *
from sklearn.datasets import make_multilabel_classification
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score

N_FOLDS = 5


def load_dataset(name):
    if name == "syn17":
        return make_multilabel_classification(n_samples=6000, n_features=50, n_classes=17, n_labels=2,
                                              allow_unlabeled=False, random_state=0)
    if name == "syn17_hard":  # more labels per sample, shorter documents, fewer features
        return make_multilabel_classification(n_samples=3000, n_features=30, n_classes=17, n_labels=3, length=30,
                                              allow_unlabeled=False, random_state=0)
    if name == "yeast":  # Mulan yeast.arff (OpenML API returned HTTP 500 from this host; GitHub raw works)
        p = f"{OUT}/data/yeast.arff"
        rows = open(p).read().split("@data")[1].strip().splitlines()
        A = np.array([[float(v) for v in r.split(",")] for r in rows if r.strip()])
        return A[:, :103], A[:, 103:].astype(int)
    raise KeyError(name)


# ---------------------------------------------------------------- helpers
def combo_keys(Y):
    return [tuple(r) for r in Y.astype(int)]


def metrics(Yt, Yp):
    return dict(subset_acc=float(np.mean((Yt == Yp).all(1))),
                hamming_loss=float(np.mean(Yt != Yp)),
                micro_f1=float(f1_score(Yt, Yp, average="micro", zero_division=0)),
                macro_f1=float(f1_score(Yt, Yp, average="macro", zero_division=0)))


def lab_pm(Y):
    return np.where(Y > 0, 1.0, -1.0)


# ---------------------------------------------------------------- methods; each returns (Yhat (n,Q) 0/1)
def br(L, Ftr, Ytr, Fte, thr=None):
    mdl = L.fit(Ftr, lab_pm(Ytr))
    if thr is None:
        return (mdl.raw(Fte) > 0).astype(int)
    return (mdl.bounded(Fte) > thr[None, :]).astype(int)


def tune_thresholds(L, Ftr, Ytr, seed):
    """Per-label threshold on the bounded score maximising F1 on an inner 80/20 split of the training fold."""
    rng = np.random.default_rng(seed)
    p = rng.permutation(len(Ftr))
    nv = len(p) // 5
    va, tr = p[:nv], p[nv:]
    mdl = L.fit(Ftr[tr], lab_pm(Ytr[tr]))
    S = mdl.bounded(Ftr[va])
    grid = np.linspace(-0.9, 0.9, 37)
    thr = np.zeros(Ytr.shape[1])
    for q in range(Ytr.shape[1]):
        best, bt = -1, 0.0
        y = Ytr[va, q] > 0
        for g in grid:
            pr = S[:, q] > g
            tp = np.sum(pr & y)
            f1 = 2 * tp / max(pr.sum() + y.sum(), 1)
            if f1 > best + 1e-12 or (abs(f1 - best) <= 1e-12 and abs(g) < abs(bt)):
                best, bt = f1, g
        thr[q] = bt
    return thr


def chain_fit_predict(L, Ftr, Ytr, Fte, order):
    """Classifier chain: label order[j] sees features + (+-1) previous labels (true at train, thresholded-predicted at test)."""
    Q = Ytr.shape[1]
    Str = lab_pm(Ytr)
    Atr, Ate = Ftr, Fte
    bounded = np.zeros((len(Fte), Q))
    for q in order:
        mdl = L.fit(Atr, Str[:, q:q + 1])
        b = mdl.bounded(Ate)[:, 0]
        r = mdl.raw(Ate)[:, 0]
        bounded[:, q] = b
        Atr = np.hstack([Atr, Str[:, q:q + 1]])
        Ate = np.hstack([Ate, np.where(r > 0, 1.0, -1.0)[:, None]])
    return bounded


def cc(L, Ftr, Ytr, Fte, seed):
    order = np.random.default_rng(seed).permutation(Ytr.shape[1])
    return (chain_fit_predict(L, Ftr, Ytr, Fte, order) > 0).astype(int)


def ecc(L, Ftr, Ytr, Fte, seed, m=5):
    rng = np.random.default_rng(seed)
    S = sum(chain_fit_predict(L, Ftr, Ytr, Fte, rng.permutation(Ytr.shape[1])) for _ in range(m)) / m
    return (S > 0).astype(int)


def lp_fit_predict(L, Ftr, Ytr, Fte, relabel=None, ovo=False):
    """Label powerset: each distinct combination (in train) = one class; OvR argmax. relabel(Ytr)->Ytr' for pruned LP."""
    Yfit = Ytr if relabel is None else relabel(Ytr)
    keys = combo_keys(Yfit)
    uniq = sorted(set(keys))
    idx = {k: i for i, k in enumerate(uniq)}
    y = np.array([idx[k] for k in keys])
    K = len(uniq)
    if ovo:
        from part_a import ovo_pred
        pred = ovo_pred(L, Ftr, y, Fte, K)[0]
    else:
        T = -np.ones((len(y), K))
        T[np.arange(len(y)), y] = 1
        pred = L.fit(Ftr, T).raw(Fte).argmax(1)
    return np.array(uniq)[pred], K


def prune_relabel(Ytr, min_count=5):
    """Pruned-sets idea (Read 2008, simplified): combos with < min_count train examples are re-mapped to the nearest
    frequent combo (Hamming distance between label vectors; ties -> the more frequent). Sample count unchanged."""
    keys = combo_keys(Ytr)
    cnt = {}
    for k in keys:
        cnt[k] = cnt.get(k, 0) + 1
    freq = [k for k, c in cnt.items() if c >= min_count]
    if not freq:
        return Ytr
    FM = np.array(freq)
    fc = np.array([cnt[k] for k in freq])
    mp = {}
    for k, c in cnt.items():
        if c >= min_count:
            mp[k] = k
        else:
            d = (FM != np.array(k)[None]).sum(1)
            best = np.lexsort((-fc, d))[0]
            mp[k] = freq[best]
    return np.array([mp[k] for k in keys])


def rakel(L, Ftr, Ytr, Fte, seed, k=3, thr=0.5):
    Q = Ytr.shape[1]
    m = 2 * Q
    rng = np.random.default_rng(seed)
    votes, hits = np.zeros((len(Fte), Q)), np.zeros(Q)
    for _ in range(m):
        S = np.sort(rng.choice(Q, size=k, replace=False))
        sub = Ytr[:, S]
        keys = combo_keys(sub)
        uniq = sorted(set(keys))
        idx = {c: i for i, c in enumerate(uniq)}
        y = np.array([idx[c] for c in keys])
        if len(uniq) == 1:
            pred = np.zeros(len(Fte), int)
        else:
            T = -np.ones((len(y), len(uniq)))
            T[np.arange(len(y)), y] = 1
            pred = L.fit(Ftr, T).raw(Fte).argmax(1)
        votes[:, S] += np.array(uniq)[pred]
        hits[S] += 1
    avg = votes / np.maximum(hits, 1)
    return ((avg > thr) & (hits > 0)[None]).astype(int)


# ---------------------------------------------------------------- CV driver
def run_dataset(ds):
    X, Y = load_dataset(ds)
    Y = Y.astype(int)
    n, Q = Y.shape
    kf = KFold(N_FOLDS, shuffle=True, random_state=42)  # iterative stratification (skmultilearn) not installed
    all_keys = combo_keys(Y)
    stats = dict(n=n, n_labels=Q, mean_cardinality=float(Y.sum(1).mean()), label_freq_min=float(Y.mean(0).min()),
                 label_freq_max=float(Y.mean(0).max()), distinct_combos_full=len(set(all_keys)))
    fold_stats = []
    out = {}
    strata = ["unseen(0)", "rare(1-4)", "mid(5-19)", "freq(>=20)"]

    def stratum(c):
        return 0 if c == 0 else 1 if c < 5 else 2 if c < 20 else 3

    t0 = time.time()
    for lname in ["LLS", "LogReg"]:
        L = LEARNERS[lname]()
        M = {}  # method -> dict(metrics lists, times, stratum correctness)
        for f, (tr, te) in enumerate(kf.split(X)):
            Ftr, Fte = build_features(X[tr], X[te], 1)
            Ytr, Yte = Y[tr], Y[te]
            ktr = combo_keys(Ytr)
            cnt = {}
            for k in ktr:
                cnt[k] = cnt.get(k, 0) + 1
            cv = np.array(list(cnt.values()))
            if lname == "LLS":
                te_cnt = np.array([cnt.get(k, 0) for k in combo_keys(Yte)])
                fold_stats.append(dict(
                    distinct_train=len(cnt), frac_combos_lt5=float((cv < 5).mean()), frac_combos_lt20=float((cv < 20).mean()),
                    frac_train_samples_in_lt5=float(cv[cv < 5].sum() / cv.sum()), frac_train_samples_in_lt20=float(cv[cv < 20].sum() / cv.sum()),
                    frac_test_unseen_combo=float((te_cnt == 0).mean()), frac_test_in_lt5_or_unseen=float((te_cnt < 5).mean()),
                    frac_test_ge20=float((te_cnt >= 20).mean())))
            st_te = np.array([stratum(cnt.get(k, 0)) for k in combo_keys(Yte)])

            def rec(name, fn):
                t = time.perf_counter()
                r = fn()
                Yp, extra = (r if isinstance(r, tuple) else (r, None))
                dt = time.perf_counter() - t
                d = M.setdefault(name, dict(m={}, time=[], strat_ok=np.zeros(4), strat_n=np.zeros(4), K=[]))
                for k, v in metrics(Yte, Yp).items():
                    d["m"].setdefault(k, []).append(v)
                d["time"].append(dt)
                ok = (Yte == Yp).all(1)
                for s in range(4):
                    d["strat_ok"][s] += ok[st_te == s].sum()
                    d["strat_n"][s] += (st_te == s).sum()
                if extra is not None:
                    d["K"].append(extra)

            rec("BR thr=0", lambda: br(L, Ftr, Ytr, Fte))
            def br_tuned():
                thr = tune_thresholds(L, Ftr, Ytr, 7 + f)
                return br(L, Ftr, Ytr, Fte, thr)
            rec("BR tuned thr", br_tuned)
            rec("CC (random order)", lambda: cc(L, Ftr, Ytr, Fte, 100 + f))
            rec("ECC (5 chains)", lambda: ecc(L, Ftr, Ytr, Fte, 200 + f))
            rec("LP (OvR over combos)", lambda: lp_fit_predict(L, Ftr, Ytr, Fte))
            rec("Pruned LP (<5 -> nearest frequent)", lambda: lp_fit_predict(L, Ftr, Ytr, Fte, relabel=prune_relabel))
            rec("RAkEL (k=3, m=2Q, vote>0.5)", lambda: rakel(L, Ftr, Ytr, Fte, 300 + f))
            if len(cnt) <= 40:
                rec("LP (OvO over combos)", lambda: lp_fit_predict(L, Ftr, Ytr, Fte, ovo=True))
            print(f"[B {ds}] {lname} fold {f} done {time.time()-t0:.0f}s", flush=True)
        out[lname] = {k: dict(metrics=v["m"], time=v["time"],
                              strata={s: (float(v["strat_ok"][i] / v["strat_n"][i]) if v["strat_n"][i] else None) for i, s in enumerate(strata)},
                              strata_n={s: int(v["strat_n"][i]) for i, s in enumerate(strata)},
                              K_classes=v["K"]) for k, v in M.items()}
    stats["fold_stats_mean"] = {k: float(np.mean([fs[k] for fs in fold_stats])) for k in fold_stats[0]}
    return dict(dataset=ds, stats=stats, results=out,
                lp_ovo_note="LP-OvO run only if distinct train combos <= 40 (else skipped: K(K-1)/2 models)")


if __name__ == "__main__":
    r = run_dataset(sys.argv[1])
    print(json.dumps(r["stats"], indent=1))
    for l, d in r["results"].items():
        for k, v in d.items():
            print(l, k, {a: round(float(np.mean(b)), 3) for a, b in v["metrics"].items()}, round(float(np.mean(v["time"])), 1), v["strata"])
