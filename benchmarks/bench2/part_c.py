"""Part C: leakage check for data-driven structure (confusion-guided class tree + K-means subclass split)."""
from common import *
from sklearn.datasets import load_digits, make_multilabel_classification
from sklearn.model_selection import StratifiedKFold
from sklearn.cluster import KMeans

L2 = 1e-3


def lls_ovr(F, y, K):
    Y = -np.ones((len(y), K))
    Y[np.arange(len(y)), y] = 1
    return LlsSolver(l2_penalty=L2).fit(F, Y)


def build_structure(F, y, K, use_kmeans, seed, thr_rule="mean_recall"):
    """All data-driven decisions, computed from (F,y) only:
    1) OvR confusion (resubstitution) -> per-class recall; threshold = mean per-class recall; hard = recall < threshold
    2) [use_kmeans] split each hard class into k=2 subclasses by K-means on its samples
    3) OvR confusion on the (possibly expanded) classes -> agglomerative bottom-up tree (average linkage on symmetrised
       confusion rates); each internal node = one binary LLS model (trained later).
    Returns dict(tree, parent, y_new)."""
    W = lls_ovr(F, y, K)
    pred = (F @ W).argmax(1)
    C = np.zeros((K, K))
    np.add.at(C, (y, pred), 1)
    recall = np.diag(C) / np.maximum(C.sum(1), 1)
    thr = float(recall.mean())
    hard = [c for c in range(K) if recall[c] < thr]
    y_new = y.copy()
    parent = list(range(K))
    if use_kmeans:
        for c in hard:
            idx = np.where(y == c)[0]
            if len(idx) < 6:
                continue
            km = KMeans(2, n_init=5, random_state=seed).fit(F[idx, 1:])
            sub = km.labels_
            if min(np.bincount(sub, minlength=2)) < 2:
                continue
            new_id = len(parent)
            parent.append(c)
            y_new[idx[sub == 1]] = new_id
    K2 = len(parent)
    if K2 > K:
        W2 = lls_ovr(F, y_new, K2)
        pred2 = (F @ W2).argmax(1)
        C2 = np.zeros((K2, K2))
        np.add.at(C2, (y_new, pred2), 1)
    else:
        C2 = C
    n_c = np.maximum(C2.sum(1), 1)
    R = C2 / n_c[:, None]
    S = R + R.T  # symmetrised confusion rate
    np.fill_diagonal(S, 0)
    groups = {i: [i] for i in range(K2)}
    node_of = {i: ("leaf", i) for i in range(K2)}
    while len(groups) > 1:
        keys = sorted(groups)
        best, bp = -1, None
        for a, b in itertools.combinations(keys, 2):
            v = S[np.ix_(groups[a], groups[b])].mean()
            if v > best + 1e-15:
                best, bp = v, (a, b)
        a, b = bp
        node_of[a] = ("node", node_of[a], node_of[b], groups[a], groups[b])
        groups[a] = groups[a] + groups.pop(b)
    return dict(tree=node_of[min(groups)], parent=parent, y_new=y_new, hard=hard, K2=K2, thr=thr)


def fit_tree(tree, F, ynew):
    """One binary LLS model per internal node, trained on samples whose (sub)class lies in the node, left=+1."""
    models = {}

    def rec(nd):
        if nd[0] == "leaf":
            return
        _, l, r, gl, gr = nd
        m = np.isin(ynew, gl + gr)
        t = np.where(np.isin(ynew[m], gl), 1.0, -1.0)
        models[id(nd)] = LlsSolver(l2_penalty=L2).fit(F[m], t)
        rec(l)
        rec(r)
    rec(tree)
    return models


def predict_tree(tree, models, F, parent):
    out = np.empty(len(F), int)

    def rec(nd, idx):
        if len(idx) == 0:
            return
        if nd[0] == "leaf":
            out[idx] = parent[nd[1]]
            return
        s = F[idx] @ models[id(nd)]
        rec(nd[1], idx[s > 0])
        rec(nd[2], idx[s <= 0])
    rec(tree, np.arange(len(F)))
    return out


def scaled_features(X_fit, X_apply):
    sc = DataScaler().fit_bounds(X_fit)
    fm = FeatureMap(degree=1, basis=BasisType.STANDARD)
    return fm.build_matrix(sc.scale_data(X_apply))


def run_config(X, y, reps, seeds_offset=0, subsample=None, n_splits=5):
    """For each repetition: (optionally subsample), then 5-fold stratified CV; arms:
    OvR (plain), tree/leaky, tree/correct, tree+kmeans/leaky, tree+kmeans/correct."""
    arms = ["OvR baseline", "tree leaky", "tree correct", "tree+kmeans leaky", "tree+kmeans correct"]
    acc = {a: [] for a in arms}   # per rep -> mean over folds
    info = []
    for r in range(reps):
        rs = seeds_offset + r
        if subsample:
            from sklearn.model_selection import train_test_split
            _, Xr, _, yr = train_test_split(X, y, test_size=subsample, stratify=y, random_state=rs)
        else:
            Xr, yr = X, y
        classes = np.unique(yr)
        yr = np.searchsorted(classes, yr)
        K = len(classes)
        # leaky structure: computed ONCE from the FULL (sub)sample (all rows, incl. future test rows)
        Ffull = scaled_features(Xr, Xr)
        leaky = {km: build_structure(Ffull, yr, K, km, seed=rs) for km in (False, True)}
        fold_acc = {a: [] for a in arms}
        for f, (tr, te) in enumerate(StratifiedKFold(n_splits, shuffle=True, random_state=1000 + rs).split(Xr, yr)):
            sc = DataScaler().fit_bounds(Xr[tr])
            fm = FeatureMap(degree=1, basis=BasisType.STANDARD)
            Ftr, Fte = fm.build_matrix(sc.scale_data(Xr[tr])), fm.build_matrix(sc.scale_data(Xr[te]))
            fold_acc["OvR baseline"].append(np.mean((Fte @ lls_ovr(Ftr, yr[tr], K)).argmax(1) == yr[te]))
            for km in (False, True):
                tag = "tree+kmeans" if km else "tree"
                # leaky: structure + subclass labels from the full-data computation; node models fit on train rows only
                S = leaky[km]
                mdl = fit_tree(S["tree"], Ftr, S["y_new"][tr])
                fold_acc[f"{tag} leaky"].append(np.mean(predict_tree(S["tree"], mdl, Fte, S["parent"]) == yr[te]))
                # correct: everything (confusion, threshold, K-means, tree) computed on the training fold only
                S = build_structure(Ftr, yr[tr], K, km, seed=rs)
                mdl = fit_tree(S["tree"], Ftr, S["y_new"])
                fold_acc[f"{tag} correct"].append(np.mean(predict_tree(S["tree"], mdl, Fte, S["parent"]) == yr[te]))
                if f == 0:
                    info.append(dict(rep=r, kmeans=km, n_hard_leaky=len(leaky[km]["hard"]), n_hard_correct_fold0=len(S["hard"]),
                                     K=K, K2_leaky=leaky[km]["K2"], K2_correct_fold0=S["K2"],
                                     same_hard_set=bool(set(leaky[km]["hard"]) == set(S["hard"]))))
        for a in arms:
            acc[a].append(float(np.mean(fold_acc[a])))
    res = {a: dict(mean=float(np.mean(v)), std_over_reps=float(np.std(v)), per_rep=v) for a, v in acc.items()}
    gaps = {}
    for tag in ("tree", "tree+kmeans"):
        d = np.array(acc[f"{tag} leaky"]) - np.array(acc[f"{tag} correct"])
        gaps[tag] = dict(mean_gap_pp=float(100 * d.mean()), std_over_reps_pp=float(100 * d.std()),
                         se_pp=float(100 * d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None,
                         reps_leaky_gt_correct=int((d > 0).sum()), reps=len(d))
    return dict(acc=res, gaps=gaps, info=info[:4], K=K, n=len(yr))


def syn_lp_top(N=20):
    X, Y = make_multilabel_classification(n_samples=6000, n_features=50, n_classes=17, n_labels=2,
                                          allow_unlabeled=False, random_state=0)
    keys = [tuple(r) for r in Y.astype(int)]
    from collections import Counter
    top = [k for k, _ in Counter(keys).most_common(N)]
    sel = np.array([k in top for k in keys])
    tid = {k: i for i, k in enumerate(top)}
    return X[sel], np.array([tid[k] for k, s in zip(keys, sel) if s])


def run_all():
    out = {}
    t0 = time.time()
    Xd, yd = load_digits(return_X_y=True)
    out["digits (n=1797, K=10, raw 64 px)"] = run_config(Xd, yd, reps=20)
    print(f"[C] digits full done {time.time()-t0:.0f}s", flush=True)
    out["digits subsample (n=300, K=10, raw 64 px)"] = run_config(Xd, yd, reps=60, subsample=300)
    print(f"[C] digits n=300 done {time.time()-t0:.0f}s", flush=True)
    Xs, ys = syn_lp_top(20)
    out[f"syn17 LP top-20 combos (n={len(ys)}, K=20)"] = run_config(Xs, ys, reps=30)
    print(f"[C] syn LP done {time.time()-t0:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    r = run_all()
    for k, v in r.items():
        print(k, {a: round(d["mean"], 4) for a, d in v["acc"].items()}, v["gaps"])
