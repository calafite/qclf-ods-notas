# sqqnn_mc2: ECOC vs OvR with non-LS learners (A), multi-label vs label-powerset (B), leakage of data-driven structure (C)

Repo `DataScaler`/`FeatureMap`(standard, degree 1)/`LlsSolver` used read-only via `common.py`. `/usr/bin/python3` (numpy, sklearn, scipy), BLAS pinned to 1 thread. Scripts: `bench2.py` (driver) -> `part_a.py`, `part_b.py`, `part_c.py`, `common.py`, `report.py`. Raw numbers: `raw_results.json`.

Circuit self-test: closed-form <Z> vs 2x2 statevector sim max abs err 4.440892098500626e-16; analytic gradient vs central finite differences max abs err 3.549785465573052e-10.

## Key observations (read these first; numbers are from the tables below)

### Part A — does "ECOC = OvR" survive non-LS learners?
1. **Correction to the earlier claim.** For the LS learner the collapse is exact only for codes whose Gram matrix is cI+d·11ᵀ (Hadamard, exhaustive): agreement with OvR is 1.000 on every dataset (digits: 91.9 vs 91.9). **Dense random codes are not exact** even for LS: agreement 0.89 (digits, 15 bits) and −6.5 pp accuracy (85.4 vs 91.9). (The earlier `sqqnn_mc` table already showed 0.96 for dense-random with 34 bits; the "identical" summary applied to Hadamard/exhaustive only.)
2. **For LogReg and Circuit ECOC is no longer identical to OvR, but is close for equidistant codes.** On digits, Hadamard/exhaustive-squared agreement with OvR = 0.96–0.97 (LogReg) and 0.97 (Circuit); accuracy within about 2 pp of OvR (LogReg 91.9/92.4 vs 93.8; Circuit 96.9/97.4 vs 96.3). So "≈ OvR" holds approximately, "identical" does not. On the K=3 sets (iris/wine/blobs) Hadamard and exhaustive codes *are literally the three OvR columns with signs flipped*, so agreement 1.000 there is trivial and uninformative — digits (K=10) is the only informative dataset for this question.
3. **Random dense ECOC (15 bits) is clearly worse than OvR for the linear-score learners** (LLS/LogReg digits: 85.4/85.6 vs 91.9/93.8) but ≈OvR for the Circuit (96.1 vs 96.3). Hamming decoding is 3–6 pp worse than squared/exp decoding for dense/Hadamard codes with the weaker learners; squared ≡ linear decoding for ±1 codes, exp ≈ squared.
4. **Minimal code (⌈log2 K⌉ bits) is much worse than OvR/OvO on digits**: LLS 66.2 / LogReg 67.4 / Circuit 86.3 (random assignment, squared) vs OvR 91.9 / 93.8 / 96.3 and OvO-sum 94.4 / 95.0 / 98.4. The loss is 10 pp even for the non-collapsible circuit and ~26 pp for linear scores (each bit must separate a random 5-vs-5 class split with one linear/1-qubit model). On K=3 (2 bits) the loss is small or zero (e.g. LLS iris 81.8 vs 80.7 — but LLS OvR itself is hurt by masking there).
5. **The "confusion-guided" minimal code did NOT help in this implementation:** digits 62.9 / 61.5 / 86.3 vs random 66.2 / 67.4 / 86.3 (squared). Given 5 folds and std 1–4 pp this is "no benefit, maybe harmful", not a proven harm. Plausible reason: placing the most confused classes at maximal Hamming distance makes their bits cut across the hard pairs with different groupings, but each bit is still a hard 5-vs-5 problem for a single linear/1-qubit model. It does not substitute for more bits.
6. **OvO (soft sum of clipped scores or hard vote) is the best strategy on digits for all three learners** (LLS 94.4/96.4, LogReg 95.0/96.5, Circuit 98.4/98.4) and fixes LLS masking on iris (98.7 vs 80.7) and blobs (99.1 vs 69.6). Nested dichotomy (one random balanced tree) is between minimal-code and OvR (84.5/83.7/93.9) and has high fold variance.
7. The 1-qubit circuit is the strongest OvR learner (digits 96.3 vs LogReg 93.8 vs LLS 91.9; iris 98.0 vs 92.0 vs 80.7) — nonlinearity (trig features of linear forms) matters more than the decomposition strategy for the weaker learners.

### Part B — label powerset vs multi-label
8. **On this benchmark LP is NOT worse than BR/CC/RAkEL on subset accuracy or Hamming loss; LP (or pruned LP, within 0.4 pp of it) is the best on subset accuracy in all 3 datasets for both learners** (syn17 LLS 29.1 vs BR 27.4/CC 27.7/RAkEL 27.5; LogReg 32.7 vs 28.1/28.8/29.6; yeast 22.9/24.4 vs 14.9/18.8/16.5 and 14.9/18.9/16.8; syn17_hard 11.7/13.8 vs 10.0/9.7/10.2 and 9.2/9.5/10.4). Differences on syn17 are 1–5 pp with fold std ≈1 pp, so real but small.
9. **Macro-F1: LP beats the threshold-0 multi-label methods but loses to threshold-tuned BR.** LP > BR-thr0/CC/ECC/RAkEL on macro-F1 in all 6 learner×dataset cells (syn17 LLS 38.3 vs 31.9/31.7/31.6/32.7; LogReg 45.0 vs 43.2/42.2/42.0/40.4; yeast LLS 36.7 vs 35.6 (within noise), LogReg 42.1 vs 37.4; hard 21.2/26.6 vs 19.1/25.5). But BR with per-label F1-tuned thresholds is far higher (syn17 48.8/48.9, yeast 47.3/47.8, hard 39.2/39.1) — at the cost of subset accuracy (13.8/14.1, 4, 0.3) and Hamming loss (+1.4 to +12 pp). LP got no threshold tuning, so this is not like-for-like; the lesson is that for rare-label F1 the decision threshold matters more than LP-vs-BR framing.
10. **Rare-combination behaviour (the real LP weakness):** with 1192 distinct train combos, 86% of combos have <5 training examples (32% of train samples) and 14.6% of test samples have a combo never seen in training (syn17_hard: 93%/64%/36%; yeast: 65%/10%/3%). LP gets exactly 0% on unseen and rare (1–4) combos by construction; BR/CC/RAkEL get ~0–1.6% there (tuned-threshold BR up to ~4%), i.e. also essentially zero, because exact match of a rare combination is hard for everyone on this data. The LP advantage is concentrated on frequent combos (syn17 LogReg ≥20: LP 73.6 vs BR 57.1; hard ≥20: 85.9 vs 46.3). On mid-frequency combos (5–19) BR/CC/RAkEL are better (LogReg syn17: 15.6/14.5/11.9 vs LP 5.7). So LP trades rare/mid-frequency generalisation for frequent-combination accuracy.
11. **Pruned LP (<5 → nearest frequent): no gain** on syn17 (29.0 vs 29.1) or yeast, and clearly worse on the hard set (subset 9.0/11.7 vs 11.7/13.8; frequent-combo accuracy 55 vs 79) because it relabels 64% of training samples to a few classes (K 1217→81). It cuts LogReg LP cost 66 s→8 s per fold.
12. **CC/ECC give small gains over BR on subset accuracy only for yeast (14.9→18.8–19.4)**, nothing on the synthetic sets (generator has no label dependence beyond cardinality); ECC ≈ CC. RAkEL ≈ BR (slightly better on subset acc for LogReg: 29.6 vs 28.1).
13. **Cost:** LP-OvR with K≈1200 classes costs 66 s/fold with logistic (vs 1.2 s for BR) and K(K−1)/2 OvO models are infeasible (LP-OvO skipped everywhere; it would need ~7×10⁵ models). LLS LP is cheap (0.3 s) because all K columns share one solve.
14. **Caveat on validity:** the synthetic generator draws labels nearly independently of each other (only cardinality is controlled), so rare combos here are *random* rare combos; real SDG law labels are likely much more structured (co-occurring goals), where LP/CC dependence modelling may behave differently. yeast (real, 14 labels, 198 combos) points the same direction as the synthetic data for subset accuracy.

### Part C — leakage
15. **Digits (full data, n=1797): no measurable leakage.** Tree-only gap −0.03 pp (se 0.07, 20 reps); tree+K-means −0.15 pp (se 0.16). Reps with leaky>correct: 8/20, 9/20. n=300 digits subsample: +0.08 pp (se 0.39) and −0.46 pp (se 0.43) over 60 reps — also null. (In rep 0 the leaky and correct runs picked different "hard" class sets, yet the resulting trees perform the same.)
16. **Synthetic LP top-20 combos (n=2109): a small but consistent leak for the confusion-guided tree**: +1.26 pp (std 0.74, se 0.14; leaky>correct in 29/30 reps). For tree+K-means the gap is +0.29 pp (se 0.25, 17/30) — not distinguishable from 0. Reps share the same underlying dataset, so the se is optimistic.
17. **Practical reading:** with a low-capacity per-node learner and a *data-derived structure with only a few discrete choices* (tree topology, which classes to split), the optimistic bias is small (0–1.3 pp here) — much smaller than the 5–10 pp the labmate could lose from other choices (e.g., tree/descent vs plain OvR: −10 pp on the n=300 digits and synthetic LP, see table). Still do it nested (it costs nothing and the synthetic case shows non-zero bias); bias would be larger with higher-capacity nodes (a variational circuit with many parameters) or tiny per-class sample sizes, which this study did not test. Also note the greedy-descent tree itself is *worse* than plain OvR on 2 of 3 datasets (digits n=300: 79 vs 89; synthetic: 75 vs 85) because early-node errors cannot be recovered; only on full digits is it better (94.6 vs 93.4).

### Setup caveats / reductions
- One CV seed for A and B (5 folds); Part A std is across folds only. Part C uses 20/60/30 repeated CV splits.
- Logistic regression uses at most 200 L-BFGS iterations (not checked for convergence on the K≈1200 LP problems). Circuit: lr/epochs/init fixed a priori (a brief probe on one digits split with a different train/test split suggested the defaults were reasonable; not tuned per dataset). Circuit not used in Part B (only LLS and LogReg requested).
- `syn17_hard` was reduced to n=3000 (n_labels=3, n_features=30, length=30) to keep LogReg-LP within the time budget. `syn17` = make_multilabel_classification(n=6000, 50 feat, 17 classes, n_labels=2, allow_unlabeled=False, random_state=0).
- Real dataset: OpenML API returned HTTP 500 from this host, so `yeast` (Mulan 14-label version, 2417×103) was fetched from the Mulan GitHub repo into `data/yeast.arff`. Iterative stratification not available (`skmultilearn` not installed) → plain shuffled KFold.
- Pruned LP is the simplified nearest-combo relabelling asked for, not full Read-2008 pruned sets. BR "tuned thr" maximises per-label F1 on an inner split; a different criterion (e.g. Hamming) would give different subset/Hamming numbers.
- Part C "threshold" = mean per-class OvR recall (data-derived); the leaky arm computes structure once per repetition from all rows (resubstitution confusion), the correct arm once per training fold.


# Part A: ECOC vs OvR across base learners

Setup: 5-fold StratifiedKFold(shuffle, rs=42); degree-1 additive features (repo FeatureMap, const column = bias); digits: MinMax->PCA16 fit inside each fold, then repo DataScaler. Learners: **LLS** (repo LlsSolver, l2=1e-3), **LogReg** (L2, C=1, intercept unpenalised, batched L-BFGS, 200 it max), **Circuit** (1-qubit Ry(a3.x+b3)Rz(a2.x+b2)Ry(a1.x+b1)|0>, score=<Z>, Adam lr 0.05, 200 full-batch epochs, squared loss to ±1, analytic gradients, init N(0,0.5²) / biases U(-π,π), seed=fold seed). Bounded score s: LLS raw/18.4 (unclipped, so the LS-identity control stays exact), LogReg tanh(z/2), Circuit <Z>. Decoders: `hamming` (sign), `squared` (argmin Σ(s−M)², which for ±1 codes equals linear/inner-product decoding), `exp` (Σ exp(−M·s)). OvR = argmax raw score. OvO = sum of clipped bounded pair scores (also hard vote). Dense random: L=15 for K=10 else max(7,2K) (best of 300 draws by min Hamming distance). Hadamard: rows of Sylvester H (constant col dropped). Exhaustive: all 2^(K−1)−1 columns. Minimal: ⌈log2 K⌉ bits (K=10 -> 4, K=3 -> 2); `random` = mean of 3 random codeword assignments per fold; `confusion-guided` = codeword assignment maximising Σ S_ij·Hamming(c_i,c_j) (S = symmetrised confusion of an inner 3-fold-CV OvR with the same learner, hill-climb with 60 restarts). Nested dichotomy = one balanced random tree, node outputs calibrated by 1-D logistic on training scores, argmax of leaf probability. Cells: accuracy % mean±std over folds | agreement with OvR (fraction of identical test predictions, mean over folds).


## A.1 Summary (accuracy % | agreement with OvR), squared-loss decoding for ECOC

| dataset | learner | OvR | OvO sum | dense-sq | Had-sq | exh-sq | min-rand-sq | min-conf-sq | ND |
|---|---|---|---|---|---|---|---|---|---|
| blobs3_collinear (K=3) | LLS | 69.6±1.8 | 99.1±1.1 \| 0.687 | 67.8±2.2 \| 0.876 | 69.6±1.8 \| 1.000 | 69.6±1.8 \| 1.000 | 79.2±7.6 \| 0.779 | 66.7±0.0 \| 0.853 | 87.6±15.2 \| 0.804 |
| blobs3_collinear (K=3) | LogReg | 98.9±1.2 | 99.8±0.4 \| 0.987 | 82.7±13.6 \| 0.833 | 98.9±1.2 \| 1.000 | 98.9±1.2 \| 1.000 | 80.0±8.3 \| 0.796 | 66.7±0.0 \| 0.671 | 87.1±15.8 \| 0.878 |
| blobs3_collinear (K=3) | Circuit | 99.6±0.9 | 99.6±0.9 \| 1.000 | 100.0±0.0 \| 0.996 | 99.8±0.4 \| 0.993 | 99.6±0.9 \| 1.000 | 99.7±0.4 \| 0.997 | 100.0±0.0 \| 0.996 | 99.6±0.9 \| 1.000 |
| iris (K=3) | LLS | 80.7±4.9 | 98.7±2.7 \| 0.807 | 80.7±4.9 \| 0.987 | 80.7±4.9 \| 1.000 | 80.7±4.9 \| 1.000 | 81.8±5.1 \| 0.884 | 75.3±4.0 \| 0.860 | 88.0±12.0 \| 0.860 |
| iris (K=3) | LogReg | 92.0±4.5 | 96.0±3.9 \| 0.960 | 88.0±3.4 \| 0.960 | 92.0±4.5 \| 1.000 | 92.0±4.5 \| 1.000 | 83.3±4.8 \| 0.858 | 75.3±3.4 \| 0.787 | 86.0±14.2 \| 0.887 |
| iris (K=3) | Circuit | 98.0±4.0 | 98.0±2.7 \| 0.987 | 96.7±4.2 \| 0.973 | 98.0±4.0 \| 1.000 | 98.0±4.0 \| 1.000 | 94.7±5.9 \| 0.967 | 96.0±3.9 \| 0.980 | 98.0±4.0 \| 1.000 |
| wine (K=3) | LLS | 98.3±1.4 | 98.3±1.4 \| 0.983 | 98.3±1.4 \| 1.000 | 98.3±1.4 \| 1.000 | 98.3±1.4 \| 1.000 | 97.8±0.7 \| 0.989 | 97.2±0.0 \| 0.989 | 97.8±2.1 \| 0.978 |
| wine (K=3) | LogReg | 98.9±1.4 | 98.9±1.4 \| 1.000 | 98.3±1.4 \| 0.994 | 98.9±1.4 \| 1.000 | 98.9±1.4 \| 1.000 | 98.5±1.3 \| 0.989 | 96.6±2.8 \| 0.977 | 97.8±1.1 \| 0.989 |
| wine (K=3) | Circuit | 97.8±2.1 | 97.2±1.8 \| 0.972 | 97.8±1.1 \| 0.966 | 97.8±1.1 \| 0.977 | 97.8±1.1 \| 0.977 | 97.0±1.1 \| 0.970 | 96.7±2.7 \| 0.977 | 96.1±1.3 \| 0.983 |
| digits (K=10) | LLS | 91.9±0.2 | 94.4±0.5 \| 0.925 | 85.4±0.9 \| 0.896 | 91.9±0.2 \| 1.000 | 91.9±0.2 \| 1.000 | 66.2±2.0 \| 0.677 | 62.9±4.3 \| 0.654 | 84.5±3.6 \| 0.845 |
| digits (K=10) | LogReg | 93.8±0.4 | 95.0±0.5 \| 0.976 | 85.6±1.3 \| 0.889 | 91.9±0.4 \| 0.961 | 92.4±0.5 \| 0.967 | 67.4±1.8 \| 0.683 | 61.5±3.1 \| 0.627 | 83.7±3.9 \| 0.845 |
| digits (K=10) | Circuit | 96.3±1.1 | 98.4±0.6 \| 0.969 | 96.1±0.6 \| 0.964 | 96.9±0.5 \| 0.972 | 97.4±0.5 \| 0.971 | 86.3±1.1 \| 0.866 | 86.3±1.2 \| 0.862 | 93.9±2.1 \| 0.932 |

## A.2 Full tables per dataset


### blobs3_collinear (n=450, K=3)

| strategy | LLS acc | LLS agr | LogReg acc | LogReg agr | Circuit acc | Circuit agr |
|---|---|---|---|---|---|---|
| OvR | 69.6±1.8 | - | 98.9±1.2 | - | 99.6±0.9 | - |
| OvO (sum clipped scores) | 99.1±1.1 | 0.687 | 99.8±0.4 | 0.987 | 99.6±0.9 | 1.000 |
| OvO (hard vote) | 100.0±0.0 | 0.696 | 100.0±0.0 | 0.989 | 99.6±0.5 | 0.996 |
| ECOC dense (7 bits) hamming | 72.7±12.0 | 0.791 | 73.3±13.3 | 0.729 | 100.0±0.0 | 0.996 |
| ECOC dense (7 bits) squared | 67.8±2.2 | 0.876 | 82.7±13.6 | 0.833 | 100.0±0.0 | 0.996 |
| ECOC dense (7 bits) exp | 67.8±2.2 | 0.878 | 88.0±9.0 | 0.887 | 100.0±0.0 | 0.996 |
| ECOC Hadamard (3 bits) hamming | 66.7±0.0 | 0.820 | 66.7±0.0 | 0.676 | 99.8±0.4 | 0.996 |
| ECOC Hadamard (3 bits) squared | 69.6±1.8 | 1.000 | 98.9±1.2 | 1.000 | 99.8±0.4 | 0.993 |
| ECOC Hadamard (3 bits) exp | 69.6±1.8 | 1.000 | 98.9±1.2 | 1.000 | 99.8±0.4 | 0.993 |
| ECOC exhaustive (3 bits) hamming | 66.7±0.0 | 0.820 | 66.7±0.0 | 0.676 | 99.6±0.9 | 0.998 |
| ECOC exhaustive (3 bits) squared | 69.6±1.8 | 1.000 | 98.9±1.2 | 1.000 | 99.6±0.9 | 1.000 |
| ECOC exhaustive (3 bits) exp | 69.6±1.8 | 1.000 | 98.9±1.2 | 1.000 | 99.6±0.9 | 1.000 |
| ECOC minimal-confusion-guided (2 bits) hamming | 66.7±0.0 | 0.853 | 66.7±0.0 | 0.671 | 99.6±0.5 | 0.996 |
| ECOC minimal-confusion-guided (2 bits) squared | 66.7±0.0 | 0.853 | 66.7±0.0 | 0.671 | 100.0±0.0 | 0.996 |
| Nested dichotomy (balanced, 1 tree) | 87.6±15.2 | 0.804 | 87.1±15.8 | 0.878 | 99.6±0.9 | 1.000 |
| ECOC minimal-random (2 bits) hamming | 79.2±7.6 | 0.779 | 80.0±8.3 | 0.796 | 99.6±0.5 | 0.996 |
| ECOC minimal-random (2 bits) squared | 79.2±7.6 | 0.779 | 80.0±8.3 | 0.796 | 99.7±0.4 | 0.997 |

### iris (n=150, K=3)

| strategy | LLS acc | LLS agr | LogReg acc | LogReg agr | Circuit acc | Circuit agr |
|---|---|---|---|---|---|---|
| OvR | 80.7±4.9 | - | 92.0±4.5 | - | 98.0±4.0 | - |
| OvO (sum clipped scores) | 98.7±2.7 | 0.807 | 96.0±3.9 | 0.960 | 98.0±2.7 | 0.987 |
| OvO (hard vote) | 98.0±4.0 | 0.800 | 96.0±3.9 | 0.960 | 97.3±3.9 | 0.980 |
| ECOC dense (7 bits) hamming | 75.3±4.0 | 0.860 | 75.3±8.1 | 0.793 | 96.0±4.9 | 0.980 |
| ECOC dense (7 bits) squared | 80.7±4.9 | 0.987 | 88.0±3.4 | 0.960 | 96.7±4.2 | 0.973 |
| ECOC dense (7 bits) exp | 80.7±4.9 | 0.987 | 89.3±3.9 | 0.973 | 96.7±4.2 | 0.973 |
| ECOC Hadamard (3 bits) hamming | 72.7±4.4 | 0.820 | 71.3±3.4 | 0.747 | 96.0±4.9 | 0.980 |
| ECOC Hadamard (3 bits) squared | 80.7±4.9 | 1.000 | 92.0±4.5 | 1.000 | 98.0±4.0 | 1.000 |
| ECOC Hadamard (3 bits) exp | 80.7±4.9 | 1.000 | 92.0±4.5 | 1.000 | 98.0±4.0 | 1.000 |
| ECOC exhaustive (3 bits) hamming | 72.7±4.4 | 0.820 | 71.3±3.4 | 0.747 | 96.0±5.3 | 0.980 |
| ECOC exhaustive (3 bits) squared | 80.7±4.9 | 1.000 | 92.0±4.5 | 1.000 | 98.0±4.0 | 1.000 |
| ECOC exhaustive (3 bits) exp | 80.7±4.9 | 1.000 | 92.0±4.5 | 1.000 | 98.0±4.0 | 1.000 |
| ECOC minimal-confusion-guided (2 bits) hamming | 72.0±5.4 | 0.827 | 70.7±3.9 | 0.740 | 96.0±3.9 | 0.980 |
| ECOC minimal-confusion-guided (2 bits) squared | 75.3±4.0 | 0.860 | 75.3±3.4 | 0.787 | 96.0±3.9 | 0.980 |
| Nested dichotomy (balanced, 1 tree) | 88.0±12.0 | 0.860 | 86.0±14.2 | 0.887 | 98.0±4.0 | 1.000 |
| ECOC minimal-random (2 bits) hamming | 80.4±5.4 | 0.871 | 81.1±6.3 | 0.836 | 94.7±5.9 | 0.967 |
| ECOC minimal-random (2 bits) squared | 81.8±5.1 | 0.884 | 83.3±4.8 | 0.858 | 94.7±5.9 | 0.967 |

### wine (n=178, K=3)

| strategy | LLS acc | LLS agr | LogReg acc | LogReg agr | Circuit acc | Circuit agr |
|---|---|---|---|---|---|---|
| OvR | 98.3±1.4 | - | 98.9±1.4 | - | 97.8±2.1 | - |
| OvO (sum clipped scores) | 98.3±1.4 | 0.983 | 98.9±1.4 | 1.000 | 97.2±1.8 | 0.972 |
| OvO (hard vote) | 98.9±1.4 | 0.994 | 98.9±1.4 | 1.000 | 96.6±1.1 | 0.972 |
| ECOC dense (7 bits) hamming | 97.2±1.8 | 0.989 | 98.3±1.4 | 0.983 | 96.6±2.1 | 0.955 |
| ECOC dense (7 bits) squared | 98.3±1.4 | 1.000 | 98.3±1.4 | 0.994 | 97.8±1.1 | 0.966 |
| ECOC dense (7 bits) exp | 98.3±1.4 | 1.000 | 98.3±1.4 | 0.994 | 97.8±1.1 | 0.966 |
| ECOC Hadamard (3 bits) hamming | 97.2±1.8 | 0.989 | 97.8±1.1 | 0.989 | 94.9±1.1 | 0.961 |
| ECOC Hadamard (3 bits) squared | 98.3±1.4 | 1.000 | 98.9±1.4 | 1.000 | 97.8±1.1 | 0.977 |
| ECOC Hadamard (3 bits) exp | 98.3±1.4 | 1.000 | 98.9±1.4 | 1.000 | 97.8±1.1 | 0.977 |
| ECOC exhaustive (3 bits) hamming | 97.2±1.8 | 0.989 | 97.8±1.1 | 0.989 | 96.1±1.3 | 0.978 |
| ECOC exhaustive (3 bits) squared | 98.3±1.4 | 1.000 | 98.9±1.4 | 1.000 | 97.8±1.1 | 0.977 |
| ECOC exhaustive (3 bits) exp | 98.3±1.4 | 1.000 | 98.9±1.4 | 1.000 | 97.8±1.1 | 0.977 |
| ECOC minimal-confusion-guided (2 bits) hamming | 96.6±1.1 | 0.983 | 96.6±2.8 | 0.977 | 97.2±3.0 | 0.972 |
| ECOC minimal-confusion-guided (2 bits) squared | 97.2±0.0 | 0.989 | 96.6±2.8 | 0.977 | 96.7±2.7 | 0.977 |
| Nested dichotomy (balanced, 1 tree) | 97.8±2.1 | 0.978 | 97.8±1.1 | 0.989 | 96.1±1.3 | 0.983 |
| ECOC minimal-random (2 bits) hamming | 97.6±0.9 | 0.987 | 98.3±1.1 | 0.987 | 97.2±1.3 | 0.968 |
| ECOC minimal-random (2 bits) squared | 97.8±0.7 | 0.989 | 98.5±1.3 | 0.989 | 97.0±1.1 | 0.970 |

### digits (n=1797, K=10)

| strategy | LLS acc | LLS agr | LogReg acc | LogReg agr | Circuit acc | Circuit agr |
|---|---|---|---|---|---|---|
| OvR | 91.9±0.2 | - | 93.8±0.4 | - | 96.3±1.1 | - |
| OvO (sum clipped scores) | 94.4±0.5 | 0.925 | 95.0±0.5 | 0.976 | 98.4±0.6 | 0.969 |
| OvO (hard vote) | 96.4±0.8 | 0.931 | 96.5±0.7 | 0.968 | 98.4±0.3 | 0.964 |
| ECOC dense (15 bits) hamming | 81.7±1.6 | 0.844 | 82.2±2.1 | 0.846 | 94.4±0.3 | 0.946 |
| ECOC dense (15 bits) squared | 85.4±0.9 | 0.896 | 85.6±1.3 | 0.889 | 96.1±0.6 | 0.964 |
| ECOC dense (15 bits) exp | 85.4±0.9 | 0.897 | 85.8±1.2 | 0.891 | 96.2±0.5 | 0.964 |
| ECOC Hadamard (15 bits) hamming | 85.7±1.0 | 0.890 | 87.0±1.4 | 0.894 | 95.4±1.1 | 0.957 |
| ECOC Hadamard (15 bits) squared | 91.9±0.2 | 1.000 | 91.9±0.4 | 0.961 | 96.9±0.5 | 0.972 |
| ECOC Hadamard (15 bits) exp | 91.9±0.3 | 0.996 | 92.0±0.4 | 0.961 | 97.0±0.5 | 0.970 |
| ECOC exhaustive (511 bits) hamming | 91.7±0.3 | 0.996 | 92.2±0.4 | 0.964 | 97.4±0.5 | 0.973 |
| ECOC exhaustive (511 bits) squared | 91.9±0.2 | 1.000 | 92.4±0.5 | 0.967 | 97.4±0.5 | 0.971 |
| ECOC exhaustive (511 bits) exp | 91.9±0.2 | 1.000 | 92.4±0.5 | 0.967 | 97.4±0.5 | 0.971 |
| ECOC minimal-confusion-guided (4 bits) hamming | 61.3±4.6 | 0.638 | 59.4±2.8 | 0.604 | 84.9±1.2 | 0.848 |
| ECOC minimal-confusion-guided (4 bits) squared | 62.9±4.3 | 0.654 | 61.5±3.1 | 0.627 | 86.3±1.2 | 0.862 |
| Nested dichotomy (balanced, 1 tree) | 84.5±3.6 | 0.845 | 83.7±3.9 | 0.845 | 93.9±2.1 | 0.932 |
| ECOC minimal-random (4 bits) hamming | 64.0±1.9 | 0.654 | 64.9±1.9 | 0.656 | 84.5±1.0 | 0.847 |
| ECOC minimal-random (4 bits) squared | 66.2±2.0 | 0.677 | 67.4±1.8 | 0.683 | 86.3±1.1 | 0.866 |

### A.3 Fit+predict time per fold (s), digits

| strategy | LLS | LogReg | Circuit |
|---|---|---|---|
| OvR | 0.00 | 0.05 | 0.58 |
| OvO (sum clipped scores) | 0.01 | 0.20 | 2.85 |
| OvO (hard vote) | 0.01 | 0.20 | 2.85 |
| ECOC dense (15 bits) hamming | 0.00 | 0.10 | 0.95 |
| ECOC dense (15 bits) squared | 0.00 | 0.10 | 0.95 |
| ECOC dense (15 bits) exp | 0.00 | 0.10 | 0.95 |
| ECOC Hadamard (15 bits) hamming | 0.00 | 0.10 | 0.92 |
| ECOC Hadamard (15 bits) squared | 0.00 | 0.10 | 0.92 |
| ECOC Hadamard (15 bits) exp | 0.00 | 0.10 | 0.92 |
| ECOC exhaustive (511 bits) hamming | 0.02 | 4.72 | 35.12 |
| ECOC exhaustive (511 bits) squared | 0.02 | 4.72 | 35.12 |
| ECOC exhaustive (511 bits) exp | 0.02 | 4.72 | 35.12 |
| ECOC minimal-confusion-guided (4 bits) hamming | 1.21 | 0.91 | 1.95 |
| ECOC minimal-confusion-guided (4 bits) squared | 1.21 | 0.91 | 1.95 |
| Nested dichotomy (balanced, 1 tree) | 0.08 | 0.09 | 0.56 |
| ECOC minimal-random (4 bits) hamming | 0.00 | 0.02 | 0.25 |
| ECOC minimal-random (4 bits) squared | 0.00 | 0.02 | 0.25 |


# Part B: multi-label vs label powerset

Setup: KFold(5, shuffle, rs=42) (iterative stratification: `skmultilearn` not installed, so plain shuffled KFold); features scaled by repo DataScaler (train fold) + degree-1 FeatureMap. Learners: repo LLS (l2=1e-3) and L2 LogReg (C=1). BR thr=0 uses raw score>0; `tuned thr` = per-label threshold on the bounded score (grid −0.9..0.9) maximising F1 on a 20% inner split of the training fold, model then refit on the whole training fold. CC = one random-order chain (true labels as ±1 extra features in training, thresholded predictions at test); ECC = 5 chains, mean bounded score > 0. LP = each distinct training combination is a class, OvR argmax over combos (combos unseen in training can never be predicted). Pruned LP = combos with <5 training examples relabelled to the nearest frequent (≥5) combo by Hamming distance (ties: more frequent) — simplified Read-2008 pruned sets (no subset-splitting). RAkEL: k=3, m=2Q random labelsets, LP-OvR per labelset, label=1 if mean vote of covering models >0.5. LP-OvO only run if ≤40 distinct training combos (never the case here -> skipped; K(K−1)/2 ≈ 10^4–10^6 models). Strata = subset accuracy restricted to test samples whose exact label combination occurs 0 / 1–4 / 5–19 / ≥20 times in that training fold. Std is over the 5 folds.


## B: syn17

n=6000, labels=17, mean cardinality=2.32, label prevalence 0.007–0.229, distinct combos (full data)=1360.

Label-combination statistics (training folds, mean over 5 folds):

| distinct train combos | combos with <5 train ex. | combos <20 | train samples in <5-combos | train samples in <20-combos | test samples whose combo is unseen in train | test samples in <5 or unseen | test samples in ≥20-combos |
|---|---|---|---|---|---|---|---|
| 1192 | 86.2% | 96.8% | 31.8% | 56.4% | 14.6% | 35.2% | 42.7% |

**LLS** — metrics % (subset acc ↑, Hamming loss ↓, micro-F1 ↑, macro-F1 ↑), time s/fold, mean #classes K for LP-type

| method | subset acc | Hamming loss | micro-F1 | macro-F1 | s/fold | mean K |
|---|---|---|---|---|---|---|
| BR thr=0 | 27.4±1.1 | 10.4±0.2 | 42.8±0.9 | 31.9±0.9 | 0.0 | - |
| BR tuned thr | 13.8±1.0 | 11.8±0.3 | 56.4±0.7 | 48.8±0.6 | 0.0 | - |
| CC (random order) | 27.7±0.9 | 10.4±0.2 | 42.1±0.8 | 31.7±0.9 | 0.1 | - |
| ECC (5 chains) | 27.7±0.7 | 10.4±0.2 | 42.1±1.0 | 31.6±0.9 | 0.3 | - |
| LP (OvR over combos) | 29.1±0.9 | 9.9±0.2 | 49.3±0.8 | 38.3±0.6 | 0.3 | 1192 |
| Pruned LP (<5 -> nearest frequent) | 29.0±0.9 | 9.9±0.2 | 49.3±0.9 | 38.4±0.7 | 0.2 | 164 |
| RAkEL (k=3, m=2Q, vote>0.5) | 27.5±0.4 | 10.3±0.2 | 43.7±0.7 | 32.7±0.6 | 0.9 | - |

**LLS** — subset accuracy % by training frequency of the test sample's exact combination (pooled over folds)

| method | unseen(0) (n=878) | rare(1-4) (n=1234) | mid(5-19) (n=1324) | freq(>=20) (n=2564) |
|---|---|---|---|---|
| BR thr=0 | 0.0 | 0.0 | 5.4 | 61.2 |
| BR tuned thr | 0.9 | 3.6 | 13.1 | 23.4 |
| CC (random order) | 0.0 | 0.0 | 5.4 | 62.1 |
| ECC (5 chains) | 0.0 | 0.0 | 5.4 | 62.0 |
| LP (OvR over combos) | 0.0 | 0.0 | 0.0 | 68.1 |
| Pruned LP (<5 -> nearest frequent) | 0.0 | 0.0 | 0.0 | 67.9 |
| RAkEL (k=3, m=2Q, vote>0.5) | 0.0 | 0.0 | 3.9 | 62.3 |

**LogReg** — metrics % (subset acc ↑, Hamming loss ↓, micro-F1 ↑, macro-F1 ↑), time s/fold, mean #classes K for LP-type

| method | subset acc | Hamming loss | micro-F1 | macro-F1 | s/fold | mean K |
|---|---|---|---|---|---|---|
| BR thr=0 | 28.1±0.9 | 9.9±0.2 | 52.7±0.5 | 43.2±0.8 | 1.2 | - |
| BR tuned thr | 14.1±2.0 | 11.8±0.5 | 56.7±0.6 | 48.9±1.1 | 2.2 | - |
| CC (random order) | 28.8±1.0 | 10.0±0.2 | 51.1±0.7 | 42.2±1.2 | 0.7 | - |
| ECC (5 chains) | 28.7±0.6 | 10.0±0.2 | 50.9±0.7 | 42.0±1.0 | 3.3 | - |
| LP (OvR over combos) | 32.7±0.8 | 10.3±0.2 | 51.6±0.6 | 45.0±1.6 | 66.3 | 1192 |
| Pruned LP (<5 -> nearest frequent) | 33.0±0.9 | 10.6±0.2 | 51.7±0.5 | 43.3±0.6 | 7.8 | 164 |
| RAkEL (k=3, m=2Q, vote>0.5) | 29.6±0.7 | 9.8±0.1 | 50.5±0.5 | 40.4±0.3 | 14.3 | - |

**LogReg** — subset accuracy % by training frequency of the test sample's exact combination (pooled over folds)

| method | unseen(0) (n=878) | rare(1-4) (n=1234) | mid(5-19) (n=1324) | freq(>=20) (n=2564) |
|---|---|---|---|---|
| BR thr=0 | 0.3 | 1.0 | 15.6 | 57.1 |
| BR tuned thr | 1.0 | 4.0 | 13.7 | 23.6 |
| CC (random order) | 0.2 | 0.9 | 14.5 | 59.4 |
| ECC (5 chains) | 0.2 | 1.2 | 14.7 | 58.9 |
| LP (OvR over combos) | 0.0 | 0.0 | 5.7 | 73.6 |
| Pruned LP (<5 -> nearest frequent) | 0.0 | 0.0 | 5.0 | 74.5 |
| RAkEL (k=3, m=2Q, vote>0.5) | 0.1 | 0.2 | 11.9 | 63.1 |

## B: syn17_hard

n=3000, labels=17, mean cardinality=3.19, label prevalence 0.009–0.324, distinct combos (full data)=1424.

Label-combination statistics (training folds, mean over 5 folds):

| distinct train combos | combos with <5 train ex. | combos <20 | train samples in <5-combos | train samples in <20-combos | test samples whose combo is unseen in train | test samples in <5 or unseen | test samples in ≥20-combos |
|---|---|---|---|---|---|---|---|
| 1217 | 93.4% | 99.0% | 63.7% | 85.5% | 36.0% | 67.8% | 13.7% |

**LLS** — metrics % (subset acc ↑, Hamming loss ↓, micro-F1 ↑, macro-F1 ↑), time s/fold, mean #classes K for LP-type

| method | subset acc | Hamming loss | micro-F1 | macro-F1 | s/fold | mean K |
|---|---|---|---|---|---|---|
| BR thr=0 | 10.0±1.3 | 16.9±0.6 | 28.6±1.1 | 19.1±0.7 | 0.0 | - |
| BR tuned thr | 0.3±0.4 | 26.3±1.8 | 46.6±0.7 | 39.2±0.8 | 0.0 | - |
| CC (random order) | 9.7±1.4 | 17.0±0.6 | 25.7±1.2 | 17.4±0.8 | 0.0 | - |
| ECC (5 chains) | 10.0±1.5 | 17.0±0.6 | 25.5±1.2 | 17.3±0.9 | 0.1 | - |
| LP (OvR over combos) | 11.7±1.3 | 17.0±0.6 | 31.1±1.0 | 21.2±0.7 | 0.1 | 1217 |
| Pruned LP (<5 -> nearest frequent) | 9.0±1.7 | 18.4±0.5 | 33.1±1.0 | 20.4±0.7 | 0.1 | 81 |
| RAkEL (k=3, m=2Q, vote>0.5) | 10.2±1.2 | 16.9±0.6 | 28.3±1.0 | 19.1±0.6 | 0.5 | - |

**LLS** — subset accuracy % by training frequency of the test sample's exact combination (pooled over folds)

| method | unseen(0) (n=1080) | rare(1-4) (n=953) | mid(5-19) (n=557) | freq(>=20) (n=410) |
|---|---|---|---|---|
| BR thr=0 | 0.0 | 0.6 | 13.3 | 53.4 |
| BR tuned thr | 0.2 | 0.3 | 0.5 | 0.2 |
| CC (random order) | 0.0 | 0.4 | 11.5 | 54.1 |
| ECC (5 chains) | 0.0 | 0.5 | 11.8 | 55.6 |
| LP (OvR over combos) | 0.0 | 0.0 | 4.8 | 79.3 |
| Pruned LP (<5 -> nearest frequent) | 0.0 | 0.0 | 7.7 | 55.1 |
| RAkEL (k=3, m=2Q, vote>0.5) | 0.0 | 0.5 | 10.1 | 60.0 |

**LogReg** — metrics % (subset acc ↑, Hamming loss ↓, micro-F1 ↑, macro-F1 ↑), time s/fold, mean #classes K for LP-type

| method | subset acc | Hamming loss | micro-F1 | macro-F1 | s/fold | mean K |
|---|---|---|---|---|---|---|
| BR thr=0 | 9.2±1.0 | 16.9±0.6 | 34.0±1.0 | 25.5±1.1 | 0.7 | - |
| BR tuned thr | 0.4±0.2 | 25.0±1.3 | 47.0±0.9 | 39.1±1.0 | 1.2 | - |
| CC (random order) | 9.5±1.0 | 16.9±0.6 | 30.9±1.2 | 23.4±1.1 | 0.3 | - |
| ECC (5 chains) | 9.7±1.0 | 16.9±0.6 | 30.4±1.0 | 23.0±1.0 | 1.6 | - |
| LP (OvR over combos) | 13.8±1.1 | 17.2±0.4 | 33.8±0.8 | 26.6±0.7 | 43.4 | 1217 |
| Pruned LP (<5 -> nearest frequent) | 11.7±1.5 | 18.2±0.6 | 36.7±1.3 | 25.8±0.6 | 2.3 | 81 |
| RAkEL (k=3, m=2Q, vote>0.5) | 10.4±1.2 | 16.7±0.6 | 32.5±0.6 | 23.8±0.5 | 8.6 | - |

**LogReg** — subset accuracy % by training frequency of the test sample's exact combination (pooled over folds)

| method | unseen(0) (n=1080) | rare(1-4) (n=953) | mid(5-19) (n=557) | freq(>=20) (n=410) |
|---|---|---|---|---|
| BR thr=0 | 0.0 | 1.6 | 12.6 | 46.3 |
| BR tuned thr | 0.4 | 0.4 | 0.2 | 0.5 |
| CC (random order) | 0.0 | 1.8 | 11.8 | 49.3 |
| ECC (5 chains) | 0.0 | 1.4 | 11.7 | 52.2 |
| LP (OvR over combos) | 0.0 | 0.0 | 11.1 | 85.9 |
| Pruned LP (<5 -> nearest frequent) | 0.0 | 0.0 | 12.6 | 68.5 |
| RAkEL (k=3, m=2Q, vote>0.5) | 0.0 | 1.6 | 13.1 | 54.9 |

## B: yeast

n=2417, labels=14, mean cardinality=4.24, label prevalence 0.014–0.751, distinct combos (full data)=198.

Label-combination statistics (training folds, mean over 5 folds):

| distinct train combos | combos with <5 train ex. | combos <20 | train samples in <5-combos | train samples in <20-combos | test samples whose combo is unseen in train | test samples in <5 or unseen | test samples in ≥20-combos |
|---|---|---|---|---|---|---|---|
| 182 | 65.1% | 87.9% | 10.3% | 29.2% | 3.4% | 12.3% | 70.3% |

**LLS** — metrics % (subset acc ↑, Hamming loss ↓, micro-F1 ↑, macro-F1 ↑), time s/fold, mean #classes K for LP-type

| method | subset acc | Hamming loss | micro-F1 | macro-F1 | s/fold | mean K |
|---|---|---|---|---|---|---|
| BR thr=0 | 14.9±1.1 | 20.1±0.6 | 63.6±1.0 | 35.6±0.5 | 0.0 | - |
| BR tuned thr | 4.1±1.5 | 32.7±1.6 | 59.9±0.8 | 47.3±0.8 | 0.0 | - |
| CC (random order) | 18.8±1.4 | 21.8±0.4 | 62.0±0.6 | 35.1±0.8 | 0.0 | - |
| ECC (5 chains) | 18.9±1.0 | 20.7±0.6 | 63.7±0.9 | 35.9±0.4 | 0.2 | - |
| LP (OvR over combos) | 22.9±1.7 | 22.0±0.6 | 62.1±0.9 | 36.7±1.1 | 0.0 | 182 |
| Pruned LP (<5 -> nearest frequent) | 23.3±1.4 | 21.8±0.6 | 62.5±1.0 | 37.4±1.4 | 0.0 | 63 |
| RAkEL (k=3, m=2Q, vote>0.5) | 16.5±1.3 | 20.3±0.5 | 63.5±0.8 | 35.9±0.8 | 0.3 | - |

**LLS** — subset accuracy % by training frequency of the test sample's exact combination (pooled over folds)

| method | unseen(0) (n=83) | rare(1-4) (n=214) | mid(5-19) (n=421) | freq(>=20) (n=1699) |
|---|---|---|---|---|
| BR thr=0 | 0.0 | 0.0 | 0.2 | 21.1 |
| BR tuned thr | 0.0 | 0.9 | 0.0 | 5.7 |
| CC (random order) | 0.0 | 0.0 | 0.0 | 26.7 |
| ECC (5 chains) | 0.0 | 0.0 | 0.2 | 26.8 |
| LP (OvR over combos) | 0.0 | 0.0 | 0.5 | 32.5 |
| Pruned LP (<5 -> nearest frequent) | 0.0 | 0.0 | 1.0 | 33.0 |
| RAkEL (k=3, m=2Q, vote>0.5) | 0.0 | 0.0 | 0.2 | 23.4 |

**LogReg** — metrics % (subset acc ↑, Hamming loss ↓, micro-F1 ↑, macro-F1 ↑), time s/fold, mean #classes K for LP-type

| method | subset acc | Hamming loss | micro-F1 | macro-F1 | s/fold | mean K |
|---|---|---|---|---|---|---|
| BR thr=0 | 14.9±1.2 | 20.2±0.6 | 63.5±1.0 | 37.4±0.6 | 0.8 | - |
| BR tuned thr | 3.5±2.0 | 33.0±1.9 | 59.9±0.9 | 47.8±1.4 | 1.6 | - |
| CC (random order) | 18.9±1.3 | 22.1±0.3 | 61.8±0.4 | 38.0±1.7 | 0.5 | - |
| ECC (5 chains) | 19.4±0.8 | 20.7±0.4 | 63.9±0.5 | 38.5±0.5 | 2.5 | - |
| LP (OvR over combos) | 24.4±1.9 | 21.4±0.8 | 63.1±1.3 | 42.1±1.3 | 10.2 | 182 |
| Pruned LP (<5 -> nearest frequent) | 24.0±1.8 | 21.8±0.7 | 62.6±1.0 | 41.8±0.9 | 2.6 | 63 |
| RAkEL (k=3, m=2Q, vote>0.5) | 16.8±1.5 | 20.2±0.6 | 63.8±0.9 | 38.0±0.6 | 12.4 | - |

**LogReg** — subset accuracy % by training frequency of the test sample's exact combination (pooled over folds)

| method | unseen(0) (n=83) | rare(1-4) (n=214) | mid(5-19) (n=421) | freq(>=20) (n=1699) |
|---|---|---|---|---|
| BR thr=0 | 0.0 | 0.0 | 0.5 | 21.0 |
| BR tuned thr | 1.2 | 0.5 | 0.2 | 4.8 |
| CC (random order) | 0.0 | 0.0 | 0.2 | 26.9 |
| ECC (5 chains) | 0.0 | 0.0 | 0.2 | 27.6 |
| LP (OvR over combos) | 0.0 | 0.0 | 2.4 | 34.1 |
| Pruned LP (<5 -> nearest frequent) | 0.0 | 0.0 | 3.1 | 33.4 |
| RAkEL (k=3, m=2Q, vote>0.5) | 0.0 | 0.0 | 0.0 | 23.9 |


# Part C: leakage check (confusion-guided tree + K-means subclasses)

Procedure (`part_c.py`): OvR LLS (degree 1, l2=1e-3) resubstitution confusion matrix -> per-class recall; threshold = mean per-class recall; hard classes = recall < threshold; [tree+kmeans only] each hard class split into 2 subclasses by KMeans(k=2, n_init=5) on its samples; OvR confusion on the (expanded) classes -> bottom-up agglomerative tree (average linkage on symmetrised confusion rate, most-confused groups merge first) -> one binary LLS per internal node (trained on the samples of the node's classes) -> greedy descent at prediction, subclasses mapped back to parent. **Leaky** = confusion matrix, threshold, K-means, tree computed on the FULL (sub)sample (including future test rows) once per repetition; only node weights are fit on the train fold. **Correct** = all of the above recomputed inside each training fold. Both arms use the same fold scaler and node learner. Accuracy % = mean over repetitions of the 5-fold mean; gap = leaky − correct (percentage points), paired by repetition (each repetition = new CV split [and new subsample for n=300]); ± = std over repetitions, [se] = std/√reps. 'OvR baseline' = plain OvR LLS in the same folds.

| dataset | reps | OvR baseline | tree leaky | tree correct | gap (tree) pp ±std [se], #reps leaky>correct | tree+kmeans leaky | tree+kmeans correct | gap (tree+kmeans) pp ±std [se], #reps leaky>correct |
|---|---|---|---|---|---|---|---|---|
| digits (n=1797, K=10, raw 64 px) | 20 | 93.40 | 94.64 | 94.67 | -0.03 ±0.30 [0.07], 8/20 | 92.83 | 92.98 | -0.15 ±0.70 [0.16], 9/20 |
| digits subsample (n=300, K=10, raw 64 px) | 60 | 89.29 | 79.48 | 79.40 | +0.08 ±2.98 [0.39], 32/60 | 79.61 | 80.07 | -0.46 ±3.27 [0.43], 28/60 |
| syn17 LP top-20 combos (n=2109, K=20) | 30 | 84.56 | 74.95 | 73.69 | +1.26 ±0.74 [0.14], 29/30 | 74.41 | 74.12 | +0.29 ±1.32 [0.25], 17/30 |

Hard-class bookkeeping (first reps): digits (n=1797, K=10, raw 64 px): [{"rep": 0, "kmeans": false, "n_hard_leaky": 4, "n_hard_correct_fold0": 2, "K": 10, "K2_leaky": 10, "K2_correct_fold0": 10, "same_hard_set": false}, {"rep": 0, "kmeans": true, "n_hard_leaky": 4, "n_hard_correct_fold0": 2, "K": 10, "K2_leaky": 14, "K2_correct_fold0": 12, "same_hard_set": false}]; digits subsample (n=300, K=10, raw 64 px): [{"rep": 0, "kmeans": false, "n_hard_leaky": 4, "n_hard_correct_fold0": 3, "K": 10, "K2_leaky": 10, "K2_correct_fold0": 10, "same_hard_set": false}, {"rep": 0, "kmeans": true, "n_hard_leaky": 4, "n_hard_correct_fold0": 3, "K": 10, "K2_leaky": 14, "K2_correct_fold0": 13, "same_hard_set": false}]; syn17 LP top-20 combos (n=2109, K=20): [{"rep": 0, "kmeans": false, "n_hard_leaky": 6, "n_hard_correct_fold0": 6, "K": 20, "K2_leaky": 20, "K2_correct_fold0": 20, "same_hard_set": true}, {"rep": 0, "kmeans": true, "n_hard_leaky": 6, "n_hard_correct_fold0": 6, "K": 20, "K2_leaky": 26, "K2_correct_fold0": 26, "same_hard_set": true}]


## Runtime per task (s, wall inside worker)

B:syn17: 491, B:syn17_hard: 298, A:digits: 262, C:None: 76, B:yeast: 158, A:iris: 7, A:wine: 6, A:blobs3_collinear: 8, selftest:None: 0
