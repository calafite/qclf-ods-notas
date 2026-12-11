"""Builds results.md from raw_results.json (observations are read from observations.md if present)."""
import json, os, sys
import numpy as np
OUT = os.path.dirname(os.path.abspath(__file__))


def ms(v, scale=100, nd=1):
    v = np.asarray(v, float)
    return f"{scale*v.mean():.{nd}f}±{scale*v.std():.{nd}f}"


def main():
    raw = json.load(open(f"{OUT}/raw_results.json"))
    L = []
    P = L.append
    P("# sqqnn_mc2: ECOC vs OvR with non-LS learners (A), multi-label vs label-powerset (B), leakage of data-driven structure (C)\n")
    P("Repo `DataScaler`/`FeatureMap`(standard, degree 1)/`LlsSolver` used read-only via `common.py`. `/usr/bin/python3` (numpy, sklearn, scipy), BLAS pinned to 1 thread. "
      "Scripts: `bench2.py` (driver) -> `part_a.py`, `part_b.py`, `part_c.py`, `common.py`, `report.py`. Raw numbers: `raw_results.json`.\n")
    st = raw.get("selftest") or {}
    P(f"Circuit self-test: closed-form <Z> vs 2x2 statevector sim max abs err {st.get('max_abs_err_vs_statevector')}; "
      f"analytic gradient vs central finite differences max abs err {st.get('max_abs_err_grad_vs_finite_diff')}.\n")
    obs = f"{OUT}/observations.md"
    if os.path.exists(obs):
        P(open(obs).read())

    # ------------------------------------------------------------ Part A
    P("\n# Part A: ECOC vs OvR across base learners\n")
    P("Setup: 5-fold StratifiedKFold(shuffle, rs=42); degree-1 additive features (repo FeatureMap, const column = bias); digits: MinMax->PCA16 fit inside each fold, then repo DataScaler. "
      "Learners: **LLS** (repo LlsSolver, l2=1e-3), **LogReg** (L2, C=1, intercept unpenalised, batched L-BFGS, 200 it max), "
      "**Circuit** (1-qubit Ry(a3.x+b3)Rz(a2.x+b2)Ry(a1.x+b1)|0>, score=<Z>, Adam lr 0.05, 200 full-batch epochs, squared loss to ±1, analytic gradients, init N(0,0.5²) / biases U(-π,π), seed=fold seed). "
      "Bounded score s: LLS raw/18.4 (unclipped, so the LS-identity control stays exact), LogReg tanh(z/2), Circuit <Z>. "
      "Decoders: `hamming` (sign), `squared` (argmin Σ(s−M)², which for ±1 codes equals linear/inner-product decoding), `exp` (Σ exp(−M·s)). OvR = argmax raw score. "
      "OvO = sum of clipped bounded pair scores (also hard vote). Dense random: L=15 for K=10 else max(7,2K) (best of 300 draws by min Hamming distance). "
      "Hadamard: rows of Sylvester H (constant col dropped). Exhaustive: all 2^(K−1)−1 columns. Minimal: ⌈log2 K⌉ bits (K=10 -> 4, K=3 -> 2); `random` = mean of 3 random codeword assignments per fold; "
      "`confusion-guided` = codeword assignment maximising Σ S_ij·Hamming(c_i,c_j) (S = symmetrised confusion of an inner 3-fold-CV OvR with the same learner, hill-climb with 60 restarts). "
      "Nested dichotomy = one balanced random tree, node outputs calibrated by 1-D logistic on training scores, argmax of leaf probability. "
      "Cells: accuracy % mean±std over folds | agreement with OvR (fraction of identical test predictions, mean over folds).\n")
    A = raw["A"]
    order = ["blobs3_collinear", "iris", "wine", "digits"]
    P("\n## A.1 Summary (accuracy % | agreement with OvR), squared-loss decoding for ECOC\n")
    keys = [("OvR", "OvR"), ("OvO (sum clipped scores)", "OvO sum"), ("ECOC dense", "dense-sq"), ("ECOC Hadamard", "Had-sq"), ("ECOC exhaustive", "exh-sq"),
            ("ECOC minimal-random", "min-rand-sq"), ("ECOC minimal-confusion-guided", "min-conf-sq"), ("Nested dichotomy", "ND")]

    def find(d, stem, how="squared"):
        for k in d:
            if k.startswith(stem) and (stem in ("OvR", "Nested dichotomy") or stem.startswith("OvO") or k.endswith(" " + how)):
                return k
        return None
    P("| dataset | learner | " + " | ".join(k[1] for k in keys) + " |")
    P("|---|---|" + "---|" * len(keys))
    for ds in order:
        if ds not in A:
            continue
        for ln in ["LLS", "LogReg", "Circuit"]:
            r = A[ds]["results"][ln]
            cells = []
            for stem, _ in keys:
                k = find(r["acc"], stem)
                if k is None:
                    cells.append("n/a")
                    continue
                cells.append(f"{ms(r['acc'][k])}" + ("" if stem == "OvR" else f" \\| {np.mean(r['agree_vs_ovr'][k]):.3f}"))
            P(f"| {ds} (K={A[ds]['K']}) | {ln} | " + " | ".join(cells) + " |")
    P("\n## A.2 Full tables per dataset\n")
    for ds in order:
        if ds not in A:
            continue
        r = A[ds]["results"]
        P(f"\n### {ds} (n={A[ds]['n']}, K={A[ds]['K']})\n")
        P("| strategy | LLS acc | LLS agr | LogReg acc | LogReg agr | Circuit acc | Circuit agr |")
        P("|---|---|---|---|---|---|---|")
        for k in r["LLS"]["acc"]:
            cells = []
            for ln in ["LLS", "LogReg", "Circuit"]:
                cells.append(ms(r[ln]["acc"][k]))
                cells.append("-" if k == "OvR" else f"{np.mean(r[ln]['agree_vs_ovr'][k]):.3f}")
            P(f"| {k} | " + " | ".join(cells) + " |")
    P("\n### A.3 Fit+predict time per fold (s), digits\n")
    if "digits" in A:
        r = A["digits"]["results"]
        P("| strategy | LLS | LogReg | Circuit |")
        P("|---|---|---|---|")
        for k in r["LLS"]["time"]:
            P(f"| {k} | " + " | ".join(f"{np.mean(r[ln]['time'][k]):.2f}" for ln in ["LLS", "LogReg", "Circuit"]) + " |")

    # ------------------------------------------------------------ Part B
    P("\n\n# Part B: multi-label vs label powerset\n")
    P("Setup: KFold(5, shuffle, rs=42) (iterative stratification: `skmultilearn` not installed, so plain shuffled KFold); features scaled by repo DataScaler (train fold) + degree-1 FeatureMap. "
      "Learners: repo LLS (l2=1e-3) and L2 LogReg (C=1). BR thr=0 uses raw score>0; `tuned thr` = per-label threshold on the bounded score (grid −0.9..0.9) maximising F1 on a 20% inner split of the training fold, model then refit on the whole training fold. "
      "CC = one random-order chain (true labels as ±1 extra features in training, thresholded predictions at test); ECC = 5 chains, mean bounded score > 0. "
      "LP = each distinct training combination is a class, OvR argmax over combos (combos unseen in training can never be predicted). Pruned LP = combos with <5 training examples relabelled to the nearest frequent (≥5) combo by Hamming distance (ties: more frequent) — simplified Read-2008 pruned sets (no subset-splitting). "
      "RAkEL: k=3, m=2Q random labelsets, LP-OvR per labelset, label=1 if mean vote of covering models >0.5. "
      "LP-OvO only run if ≤40 distinct training combos (never the case here -> skipped; K(K−1)/2 ≈ 10^4–10^6 models). "
      "Strata = subset accuracy restricted to test samples whose exact label combination occurs 0 / 1–4 / 5–19 / ≥20 times in that training fold. Std is over the 5 folds.\n")
    for ds, d in raw["B"].items():
        s = d["stats"]
        fs = s["fold_stats_mean"]
        P(f"\n## B: {ds}\n")
        P(f"n={s['n']}, labels={s['n_labels']}, mean cardinality={s['mean_cardinality']:.2f}, label prevalence {s['label_freq_min']:.3f}–{s['label_freq_max']:.3f}, distinct combos (full data)={s['distinct_combos_full']}.\n")
        P("Label-combination statistics (training folds, mean over 5 folds):\n")
        P("| distinct train combos | combos with <5 train ex. | combos <20 | train samples in <5-combos | train samples in <20-combos | test samples whose combo is unseen in train | test samples in <5 or unseen | test samples in ≥20-combos |")
        P("|---|---|---|---|---|---|---|---|")
        P(f"| {fs['distinct_train']:.0f} | {100*fs['frac_combos_lt5']:.1f}% | {100*fs['frac_combos_lt20']:.1f}% | {100*fs['frac_train_samples_in_lt5']:.1f}% | "
          f"{100*fs['frac_train_samples_in_lt20']:.1f}% | {100*fs['frac_test_unseen_combo']:.1f}% | {100*fs['frac_test_in_lt5_or_unseen']:.1f}% | {100*fs['frac_test_ge20']:.1f}% |")
        for ln in ["LLS", "LogReg"]:
            r = d["results"][ln]
            P(f"\n**{ln}** — metrics % (subset acc ↑, Hamming loss ↓, micro-F1 ↑, macro-F1 ↑), time s/fold, mean #classes K for LP-type\n")
            P("| method | subset acc | Hamming loss | micro-F1 | macro-F1 | s/fold | mean K |")
            P("|---|---|---|---|---|---|---|")
            for k, v in r.items():
                m = v["metrics"]
                Kc = f"{np.mean(v['K_classes']):.0f}" if v["K_classes"] else "-"
                P(f"| {k} | {ms(m['subset_acc'])} | {ms(m['hamming_loss'])} | {ms(m['micro_f1'])} | {ms(m['macro_f1'])} | {np.mean(v['time']):.1f} | {Kc} |")
            P(f"\n**{ln}** — subset accuracy % by training frequency of the test sample's exact combination (pooled over folds)\n")
            first = next(iter(r.values()))
            sn = first["strata_n"]
            P("| method | " + " | ".join(f"{s} (n={sn[s]})" for s in sn) + " |")
            P("|---|" + "---|" * len(sn))
            for k, v in r.items():
                P(f"| {k} | " + " | ".join("-" if v["strata"][s] is None else f"{100*v['strata'][s]:.1f}" for s in sn) + " |")
    # ------------------------------------------------------------ Part C
    P("\n\n# Part C: leakage check (confusion-guided tree + K-means subclasses)\n")
    P("Procedure (`part_c.py`): OvR LLS (degree 1, l2=1e-3) resubstitution confusion matrix -> per-class recall; threshold = mean per-class recall; hard classes = recall < threshold; "
      "[tree+kmeans only] each hard class split into 2 subclasses by KMeans(k=2, n_init=5) on its samples; OvR confusion on the (expanded) classes -> bottom-up agglomerative tree (average linkage on symmetrised confusion rate, most-confused groups merge first) -> "
      "one binary LLS per internal node (trained on the samples of the node's classes) -> greedy descent at prediction, subclasses mapped back to parent. "
      "**Leaky** = confusion matrix, threshold, K-means, tree computed on the FULL (sub)sample (including future test rows) once per repetition; only node weights are fit on the train fold. "
      "**Correct** = all of the above recomputed inside each training fold. Both arms use the same fold scaler and node learner. Accuracy % = mean over repetitions of the 5-fold mean; "
      "gap = leaky − correct (percentage points), paired by repetition (each repetition = new CV split [and new subsample for n=300]); ± = std over repetitions, [se] = std/√reps. 'OvR baseline' = plain OvR LLS in the same folds.\n")
    C = raw["C"]
    P("| dataset | reps | OvR baseline | tree leaky | tree correct | gap (tree) pp ±std [se], #reps leaky>correct | tree+kmeans leaky | tree+kmeans correct | gap (tree+kmeans) pp ±std [se], #reps leaky>correct |")
    P("|---|---|---|---|---|---|---|---|---|")
    for k, v in C.items():
        a, g = v["acc"], v["gaps"]
        reps = g["tree"]["reps"]
        f = lambda t: f"{g[t]['mean_gap_pp']:+.2f} ±{g[t]['std_over_reps_pp']:.2f} [{g[t]['se_pp']:.2f}], {g[t]['reps_leaky_gt_correct']}/{reps}"
        P(f"| {k} | {reps} | {100*a['OvR baseline']['mean']:.2f} | {100*a['tree leaky']['mean']:.2f} | {100*a['tree correct']['mean']:.2f} | {f('tree')} | "
          f"{100*a['tree+kmeans leaky']['mean']:.2f} | {100*a['tree+kmeans correct']['mean']:.2f} | {f('tree+kmeans')} |")
    P("\nHard-class bookkeeping (first reps): " + "; ".join(f"{k}: " + json.dumps(v["info"][:2]) for k, v in C.items()) + "\n")
    P("\n## Runtime per task (s, wall inside worker)\n")
    P(", ".join(f"{k}: {v:.0f}" for k, v in raw["runtime_s"].items()))
    open(f"{OUT}/results.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
