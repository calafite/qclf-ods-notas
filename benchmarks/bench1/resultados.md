# sqqnn multi-class decomposition benchmark

## Key observations (written after the run; numbers refer to the tables below)

- Setup caveats: pairwise/ECOC/nested sub-models share the train-fold min-max scaler and feature matrix (not refit per subset). Raw scores are divided by arctanh(1-1e-16)=18.4 before ECOC decoding/Platt so ideal outputs are ±1. Baselines h1/h2 ignore l2 (sklearn defaults, constant column dropped), so their l2 columns are duplicates. Repo working tree had pre-existing uncommitted changes (data/features.py, main.py) that I did not make; the benchmark used the working tree as-is. Nothing in the repo was modified. Blobs data is a single seeded draw (450 pts); 5 folds -> std is large for iris/wine (n<=178).
- Equivalence: my OvR (a) matches `ClassificationPipeline.fit/predict` exactly on fold 0 for all 24 dataset/degree/l2 configs (identical predictions, max tanh diff 0.0).
- (1) tanh ties are real but rare: 0/1 ties on digits d1/d2 (1/1797 test samples), 3-6/1797 on d3. Elsewhere 0. Effect on accuracy <=0.1pt (digits d3 l2=0: 95.5 vs 95.4). ~36-39% of tanh entries on digits are exactly ±1.0, so saturation is common, but a tie needs two classes both saturated at +1 (happens on extrapolated test points, e.g. digits d3 l2=0 has max|XW|=1.3e14 from ill-conditioned pinv; l2=1e-3 reduces it to 357). Switching to raw-score argmax is free and safe, but is NOT the bottleneck.
- (2) Masking confirmed: on collinear blobs at degree 1, OvR (a/b) gets 69.6% with middle-class recall 8.7%; ECOC with Hadamard/exhaustive codes + Hamming gets 66.7% (middle recall 0%). At degree >=2 masking vanishes (98-99%). On real data (iris d1: 80.7% vs 96-98% for OvO/FDA/LDA/LogReg) the same effect shows.
- ECOC hypothesis verified: with linear decoding on raw scores, ECOC with Hadamard codes and with exhaustive codes (M M^T = cI + d·11^T) gives predictions identical to OvR raw argmax (agreement 1.0000 in all configs except digits d3 l2=0: 0.9994, from 1e14-scale numerical noise). Exp decoding is also ~identical to OvR in accuracy. Hamming decoding is worse or equal (digits d1: 90.0 Hadamard, 93.4 exhaustive). Dense random codes do not satisfy the identity (agreement 0.96-1.0) and are slightly worse than OvR on digits (91.8-94.7). ECOC therefore adds nothing over OvR with a linear LS learner.
- What actually helps (mostly at low degree, K>=3): OvO with hard vote (digits d1 98.2 vs 93.4; iris d1 98.0 vs 80.7; blobs d1 100 vs 69.6), OvO soft-sum of tanh outputs (c3, best of OvO: digits 98.3/96.2/96.2/ l2=1e-3 d2 97.6), FDA/LDA-on-fitted-values (blobs d1 100, iris 97-99, digits 95.3-96.2), nested dichotomies (digits 96-97, blobs d1 99.6), and multinomial LogReg (digits 97.2-97.9). DDAG is a bit below OvO vote on digits (97.6/95.0/93.8) and equal on iris/blobs.
- Sum of RAW OvO scores (c2) is bad (digits d2 l2=0: 32%): unbounded extrapolated scores from pinv dominate; bounded transform (tanh) fixes it. Use tanh/sign-bounded confidences for OvO.
- Degree matters differently: on digits OvR improves with degree (93.4 -> 95.1 -> 95.5), but OvO/nested/FDA/LogReg are already strong at d1 and gain little; OvO vote gets WORSE with degree on digits (98.2 -> 96.0 -> 95.7 at l2=0) due to overfitting/ill-conditioning of pinv on small pair subsets; l2=1e-3 helps it (96.9, 96.2) and also cuts degree-3 blow-ups. l2=1e-3 otherwise changes OvR/ECOC/FDA by ~0.
- Cost (digits, per fold fit+predict, d3): OvR 0.014s; OvO/DDAG 0.18s (45 models); ECOC 0.014-0.03s (one multi-output solve); FDA 0.016s; nested x10 ~0.8s (90 LS fits + 90 Platt fits); LogReg 0.08s. OvO/nested cost grows with K(K-1)/2 / trees*(K-1) models.
- Practical ranking for K>=3 with this learner: FDA-on-fitted-values is the cheapest big win over OvR (same single LS solve + a small LDA) and removes masking; OvO tanh-sum/vote is best on digits at degree 1; ECOC with linear-style decoding is a no-op vs OvR.

Base learner: repo `DataScaler` (min-max to [-1,1], fit on train fold) -> `FeatureMap` (standard basis, additive, degree K) -> `LlsSolver` (arctanh of clipped ±1 labels, pinv; ridge if l2>0). 5-fold StratifiedKFold(shuffle, random_state=42). Accuracy in % (mean±std over folds). Columns `d{degree}/l2={l2}`.


## digits

| method | d1/l2=0 | d1/l2=0.001 | d2/l2=0 | d2/l2=0.001 | d3/l2=0 | d3/l2=0.001 |
|---|---|---|---|---|---|---|
| a OvR argmax tanh (repo) | 93.4±0.7 | 93.4±0.7 | 95.1±0.5 | 95.1±0.5 | 95.5±0.8 | 95.5±0.8 |
| b OvR argmax raw | 93.4±0.7 | 93.4±0.7 | 95.1±0.5 | 95.1±0.5 | 95.4±0.8 | 95.5±0.9 |
| c1 OvO hard vote | 98.2±0.5 | 98.2±0.5 | 96.0±0.7 | 96.9±0.6 | 95.7±0.8 | 96.2±0.4 |
| c2 OvO soft (sum raw) | 88.6±2.0 | 89.0±1.8 | 32.0±9.1 | 88.0±1.5 | 31.3±8.1 | 82.7±1.6 |
| c3 OvO soft (sum tanh) | 98.3±0.9 | 98.3±0.9 | 96.2±0.5 | 97.6±0.5 | 96.2±0.7 | 96.8±0.6 |
| d DDAG | 97.6±0.6 | 97.6±0.6 | 95.0±1.2 | 96.2±1.2 | 93.8±1.2 | 94.9±0.7 |
| e1 ECOC Hadamard Hamming | 90.0±0.5 | 90.0±0.5 | 92.8±0.7 | 92.8±0.7 | 92.9±1.2 | 93.0±1.1 |
| e2 ECOC Hadamard linear | 93.4±0.7 | 93.4±0.7 | 95.1±0.5 | 95.1±0.5 | 95.4±0.8 | 95.5±0.9 |
| e3 ECOC Hadamard exp | 93.5±0.7 | 93.5±0.7 | 95.2±0.5 | 95.2±0.5 | 95.2±0.8 | 95.3±0.8 |
| e4 ECOC exhaustive Hamming | 93.4±0.7 | 93.4±0.7 | 95.1±0.4 | 95.1±0.4 | 95.3±0.8 | 95.4±0.8 |
| e5 ECOC exhaustive linear | 93.4±0.7 | 93.4±0.7 | 95.1±0.5 | 95.1±0.5 | 95.4±0.8 | 95.5±0.9 |
| e6 ECOC exhaustive exp | 93.4±0.7 | 93.4±0.7 | 95.1±0.5 | 95.1±0.5 | 95.4±0.8 | 95.5±0.9 |
| e7 ECOC dense-rand Hamming | 90.6±1.1 | 90.6±1.1 | 94.0±0.6 | 94.0±0.6 | 92.8±0.5 | 93.0±0.6 |
| e8 ECOC dense-rand linear | 91.8±0.7 | 91.8±0.7 | 94.7±0.5 | 94.7±0.5 | 94.4±0.3 | 94.5±0.3 |
| e9 ECOC dense-rand exp | 91.8±0.9 | 91.8±0.9 | 94.7±0.7 | 94.7±0.7 | 94.3±0.1 | 94.4±0.3 |
| f FDA (LS fitted vals -> LDA) | 95.3±0.8 | 95.3±0.8 | 96.1±1.0 | 96.1±1.0 | 96.2±0.8 | 96.2±0.8 |
| g1 Nested dich. (random split) x10 | 96.1±0.6 | 96.1±0.6 | 97.3±0.7 | 97.3±0.6 | 96.7±1.1 | 96.8±0.8 |
| g2 Nested dich. (balanced) x10 | 96.6±0.6 | 96.6±0.6 | 96.5±0.6 | 96.8±0.5 | 96.7±0.5 | 96.8±0.6 |
| h1 sklearn LogReg (multinomial) | 97.2±0.6 | 97.2±0.6 | 97.9±1.0 | 97.9±1.0 | 97.8±0.7 | 97.8±0.7 |
| h2 sklearn LDA | 95.3±0.8 | 95.3±0.8 | 96.1±1.0 | 96.1±1.0 | 96.2±0.8 | 96.2±0.8 |

## iris

| method | d1/l2=0 | d1/l2=0.001 | d2/l2=0 | d2/l2=0.001 | d3/l2=0 | d3/l2=0.001 |
|---|---|---|---|---|---|---|
| a OvR argmax tanh (repo) | 80.7±4.9 | 80.7±4.9 | 96.0±4.9 | 96.0±4.9 | 95.3±3.4 | 95.3±3.4 |
| b OvR argmax raw | 80.7±4.9 | 80.7±4.9 | 96.0±4.9 | 96.0±4.9 | 95.3±3.4 | 95.3±3.4 |
| c1 OvO hard vote | 98.0±4.0 | 98.0±4.0 | 97.3±3.9 | 97.3±3.9 | 96.0±3.9 | 96.0±3.9 |
| c2 OvO soft (sum raw) | 58.7±4.5 | 58.7±4.5 | 64.0±3.3 | 64.0±3.3 | 62.0±5.0 | 62.7±3.9 |
| c3 OvO soft (sum tanh) | 98.0±4.0 | 98.0±4.0 | 97.3±3.9 | 97.3±3.9 | 96.0±3.9 | 96.0±3.9 |
| d DDAG | 98.0±4.0 | 98.0±4.0 | 97.3±3.9 | 97.3±3.9 | 96.0±3.9 | 96.0±3.9 |
| e1 ECOC Hadamard Hamming | 72.7±4.4 | 72.7±4.4 | 94.7±5.8 | 94.7±5.8 | 95.3±3.4 | 95.3±3.4 |
| e2 ECOC Hadamard linear | 80.7±4.9 | 80.7±4.9 | 96.0±4.9 | 96.0±4.9 | 95.3±3.4 | 95.3±3.4 |
| e3 ECOC Hadamard exp | 80.7±4.9 | 80.7±4.9 | 96.0±4.9 | 96.0±4.9 | 95.3±3.4 | 95.3±3.4 |
| e4 ECOC exhaustive Hamming | 72.7±4.4 | 72.7±4.4 | 94.7±5.8 | 94.7±5.8 | 95.3±3.4 | 95.3±3.4 |
| e5 ECOC exhaustive linear | 80.7±4.9 | 80.7±4.9 | 96.0±4.9 | 96.0±4.9 | 95.3±3.4 | 95.3±3.4 |
| e6 ECOC exhaustive exp | 80.7±4.9 | 80.7±4.9 | 96.0±4.9 | 96.0±4.9 | 95.3±3.4 | 95.3±3.4 |
| e7 ECOC dense-rand Hamming | 76.7±4.7 | 76.7±4.7 | 95.3±6.2 | 95.3±6.2 | 95.3±3.4 | 95.3±3.4 |
| e8 ECOC dense-rand linear | 81.3±4.5 | 81.3±4.5 | 96.0±4.9 | 96.0±4.9 | 95.3±3.4 | 95.3±3.4 |
| e9 ECOC dense-rand exp | 80.7±4.9 | 80.7±4.9 | 96.0±4.9 | 96.0±4.9 | 95.3±3.4 | 95.3±3.4 |
| f FDA (LS fitted vals -> LDA) | 97.3±3.9 | 97.3±3.9 | 98.7±2.7 | 98.7±2.7 | 95.3±5.0 | 95.3±5.0 |
| g1 Nested dich. (random split) x10 | 92.0±5.0 | 92.0±5.0 | 96.7±3.7 | 96.7±3.7 | 95.3±4.5 | 95.3±4.5 |
| g2 Nested dich. (balanced) x10 | 92.0±3.4 | 92.0±3.4 | 96.7±3.7 | 96.7±3.7 | 95.3±4.5 | 95.3±4.5 |
| h1 sklearn LogReg (multinomial) | 96.0±3.9 | 96.0±3.9 | 96.0±3.9 | 96.0±3.9 | 96.0±3.9 | 96.0±3.9 |
| h2 sklearn LDA | 97.3±3.9 | 97.3±3.9 | 98.7±2.7 | 98.7±2.7 | 95.3±5.0 | 95.3±5.0 |

## wine

| method | d1/l2=0 | d1/l2=0.001 | d2/l2=0 | d2/l2=0.001 | d3/l2=0 | d3/l2=0.001 |
|---|---|---|---|---|---|---|
| a OvR argmax tanh (repo) | 98.3±1.4 | 98.3±1.4 | 98.9±1.4 | 98.9±1.4 | 98.9±1.4 | 98.9±1.4 |
| b OvR argmax raw | 98.3±1.4 | 98.3±1.4 | 98.9±1.4 | 98.9±1.4 | 98.9±1.4 | 98.9±1.4 |
| c1 OvO hard vote | 98.9±1.4 | 98.9±1.4 | 95.5±1.3 | 95.5±1.3 | 96.6±2.1 | 96.6±2.1 |
| c2 OvO soft (sum raw) | 98.3±1.4 | 98.3±1.4 | 97.8±1.1 | 97.8±1.1 | 91.6±3.0 | 94.4±3.5 |
| c3 OvO soft (sum tanh) | 98.9±1.4 | 98.9±1.4 | 95.5±1.3 | 95.5±1.3 | 97.7±2.1 | 97.7±2.1 |
| d DDAG | 98.9±1.4 | 98.9±1.4 | 96.6±1.1 | 96.6±1.1 | 97.7±3.3 | 97.7±3.3 |
| e1 ECOC Hadamard Hamming | 97.2±1.8 | 97.2±1.8 | 96.7±3.2 | 96.7±3.2 | 98.3±1.4 | 98.3±1.4 |
| e2 ECOC Hadamard linear | 98.3±1.4 | 98.3±1.4 | 98.9±1.4 | 98.9±1.4 | 98.9±1.4 | 98.9±1.4 |
| e3 ECOC Hadamard exp | 98.3±1.4 | 98.3±1.4 | 98.9±1.4 | 98.9±1.4 | 98.9±1.4 | 98.9±1.4 |
| e4 ECOC exhaustive Hamming | 97.2±1.8 | 97.2±1.8 | 96.7±3.2 | 96.7±3.2 | 98.3±1.4 | 98.3±1.4 |
| e5 ECOC exhaustive linear | 98.3±1.4 | 98.3±1.4 | 98.9±1.4 | 98.9±1.4 | 98.9±1.4 | 98.9±1.4 |
| e6 ECOC exhaustive exp | 98.3±1.4 | 98.3±1.4 | 98.9±1.4 | 98.9±1.4 | 98.9±1.4 | 98.9±1.4 |
| e7 ECOC dense-rand Hamming | 97.2±1.8 | 97.2±1.8 | 97.2±2.5 | 97.2±2.5 | 98.3±1.4 | 98.3±1.4 |
| e8 ECOC dense-rand linear | 98.3±1.4 | 98.3±1.4 | 98.9±1.4 | 98.9±1.4 | 98.9±1.4 | 98.9±1.4 |
| e9 ECOC dense-rand exp | 98.3±1.4 | 98.3±1.4 | 98.9±1.4 | 98.9±1.4 | 98.9±1.4 | 98.9±1.4 |
| f FDA (LS fitted vals -> LDA) | 98.3±1.4 | 98.3±1.4 | 98.9±1.4 | 98.9±1.4 | 97.7±2.8 | 97.7±2.8 |
| g1 Nested dich. (random split) x10 | 98.9±1.4 | 98.9±1.4 | 98.9±1.4 | 98.9±1.4 | 99.4±1.1 | 99.4±1.1 |
| g2 Nested dich. (balanced) x10 | 98.3±1.4 | 98.3±1.4 | 98.3±1.4 | 98.3±1.4 | 100.0±0.0 | 100.0±0.0 |
| h1 sklearn LogReg (multinomial) | 98.9±1.4 | 98.9±1.4 | 98.9±1.4 | 98.9±1.4 | 99.4±1.1 | 99.4±1.1 |
| h2 sklearn LDA | 98.3±1.4 | 98.3±1.4 | 98.9±1.4 | 98.9±1.4 | 97.7±2.8 | 97.7±2.8 |

## blobs3_collinear

| method | d1/l2=0 | d1/l2=0.001 | d2/l2=0 | d2/l2=0.001 | d3/l2=0 | d3/l2=0.001 |
|---|---|---|---|---|---|---|
| a OvR argmax tanh (repo) | 69.6±1.8 | 69.6±1.8 | 98.4±0.9 | 98.4±0.9 | 98.9±0.7 | 98.9±0.7 |
| b OvR argmax raw | 69.6±1.8 | 69.6±1.8 | 98.4±0.9 | 98.4±0.9 | 98.9±0.7 | 98.9±0.7 |
| c1 OvO hard vote | 100.0±0.0 | 100.0±0.0 | 100.0±0.0 | 100.0±0.0 | 99.1±0.8 | 99.1±0.8 |
| c2 OvO soft (sum raw) | 71.1±4.8 | 71.1±4.8 | 59.6±8.0 | 59.6±8.0 | 83.1±2.6 | 83.3±2.5 |
| c3 OvO soft (sum tanh) | 100.0±0.0 | 100.0±0.0 | 100.0±0.0 | 100.0±0.0 | 99.1±0.8 | 99.1±0.8 |
| d DDAG | 100.0±0.0 | 100.0±0.0 | 100.0±0.0 | 100.0±0.0 | 99.3±0.9 | 99.3±0.9 |
| e1 ECOC Hadamard Hamming | 66.7±0.0 | 66.7±0.0 | 98.0±1.3 | 98.0±1.3 | 97.1±1.1 | 97.1±1.1 |
| e2 ECOC Hadamard linear | 69.6±1.8 | 69.6±1.8 | 98.4±0.9 | 98.4±0.9 | 98.9±0.7 | 98.9±0.7 |
| e3 ECOC Hadamard exp | 69.6±1.8 | 69.6±1.8 | 98.4±0.9 | 98.4±0.9 | 98.9±0.7 | 98.9±0.7 |
| e4 ECOC exhaustive Hamming | 66.7±0.0 | 66.7±0.0 | 98.0±1.3 | 98.0±1.3 | 97.1±1.1 | 97.1±1.1 |
| e5 ECOC exhaustive linear | 69.6±1.8 | 69.6±1.8 | 98.4±0.9 | 98.4±0.9 | 98.9±0.7 | 98.9±0.7 |
| e6 ECOC exhaustive exp | 69.6±1.8 | 69.6±1.8 | 98.4±0.9 | 98.4±0.9 | 98.9±0.7 | 98.9±0.7 |
| e7 ECOC dense-rand Hamming | 72.7±12.0 | 72.7±12.0 | 98.0±1.3 | 98.0±1.3 | 97.8±1.9 | 97.8±1.9 |
| e8 ECOC dense-rand linear | 69.3±3.8 | 69.3±3.8 | 98.4±0.9 | 98.4±0.9 | 98.9±0.7 | 98.9±0.7 |
| e9 ECOC dense-rand exp | 69.3±3.8 | 69.3±3.8 | 98.4±0.9 | 98.4±0.9 | 98.9±0.7 | 98.9±0.7 |
| f FDA (LS fitted vals -> LDA) | 100.0±0.0 | 100.0±0.0 | 99.3±0.9 | 99.3±0.9 | 99.8±0.4 | 99.8±0.4 |
| g1 Nested dich. (random split) x10 | 99.6±0.9 | 99.6±0.9 | 99.3±0.5 | 99.3±0.5 | 99.3±0.5 | 99.3±0.5 |
| g2 Nested dich. (balanced) x10 | 99.3±0.9 | 99.3±0.9 | 99.3±0.5 | 99.3±0.5 | 99.1±0.8 | 99.1±0.8 |
| h1 sklearn LogReg (multinomial) | 100.0±0.0 | 100.0±0.0 | 99.1±0.8 | 99.1±0.8 | 99.1±0.8 | 99.1±0.8 |
| h2 sklearn LDA | 100.0±0.0 | 100.0±0.0 | 99.3±0.9 | 99.3±0.9 | 99.8±0.4 | 99.8±0.4 |

## Rough fit+predict time per fold (seconds, mean over folds and l2 settings)

Strategies sharing one fit (a/b; c1-c3/d; each ECOC family's 3 decoders) show the shared time.


**digits**

| method | d1 | d2 | d3 |
|---|---|---|---|
| a OvR argmax tanh (repo) | 0.002 | 0.006 | 0.014 |
| b OvR argmax raw | 0.002 | 0.006 | 0.014 |
| c1 OvO hard vote | 0.026 | 0.081 | 0.181 |
| c2 OvO soft (sum raw) | 0.026 | 0.081 | 0.181 |
| c3 OvO soft (sum tanh) | 0.026 | 0.081 | 0.181 |
| d DDAG | 0.027 | 0.082 | 0.182 |
| e1 ECOC Hadamard Hamming | 0.002 | 0.006 | 0.014 |
| e2 ECOC Hadamard linear | 0.002 | 0.006 | 0.014 |
| e3 ECOC Hadamard exp | 0.002 | 0.006 | 0.014 |
| e4 ECOC exhaustive Hamming | 0.009 | 0.017 | 0.029 |
| e5 ECOC exhaustive linear | 0.009 | 0.017 | 0.029 |
| e6 ECOC exhaustive exp | 0.009 | 0.017 | 0.029 |
| e7 ECOC dense-rand Hamming | 0.003 | 0.007 | 0.015 |
| e8 ECOC dense-rand linear | 0.003 | 0.007 | 0.015 |
| e9 ECOC dense-rand exp | 0.003 | 0.007 | 0.015 |
| f FDA (LS fitted vals -> LDA) | 0.004 | 0.008 | 0.016 |
| g1 Nested dich. (random split) x10 | 0.277 | 0.501 | 0.889 |
| g2 Nested dich. (balanced) x10 | 0.263 | 0.482 | 0.819 |
| h1 sklearn LogReg (multinomial) | 0.034 | 0.058 | 0.080 |
| h2 sklearn LDA | 0.006 | 0.017 | 0.031 |

**iris**

| method | d1 | d2 | d3 |
|---|---|---|---|
| a OvR argmax tanh (repo) | 0.000 | 0.000 | 0.000 |
| b OvR argmax raw | 0.000 | 0.000 | 0.000 |
| c1 OvO hard vote | 0.000 | 0.000 | 0.000 |
| c2 OvO soft (sum raw) | 0.000 | 0.000 | 0.000 |
| c3 OvO soft (sum tanh) | 0.000 | 0.000 | 0.000 |
| d DDAG | 0.000 | 0.000 | 0.000 |
| e1 ECOC Hadamard Hamming | 0.000 | 0.000 | 0.000 |
| e2 ECOC Hadamard linear | 0.000 | 0.000 | 0.000 |
| e3 ECOC Hadamard exp | 0.000 | 0.000 | 0.000 |
| e4 ECOC exhaustive Hamming | 0.000 | 0.000 | 0.000 |
| e5 ECOC exhaustive linear | 0.000 | 0.000 | 0.000 |
| e6 ECOC exhaustive exp | 0.000 | 0.000 | 0.000 |
| e7 ECOC dense-rand Hamming | 0.000 | 0.000 | 0.000 |
| e8 ECOC dense-rand linear | 0.000 | 0.000 | 0.000 |
| e9 ECOC dense-rand exp | 0.000 | 0.000 | 0.000 |
| f FDA (LS fitted vals -> LDA) | 0.001 | 0.001 | 0.001 |
| g1 Nested dich. (random split) x10 | 0.041 | 0.044 | 0.044 |
| g2 Nested dich. (balanced) x10 | 0.040 | 0.042 | 0.044 |
| h1 sklearn LogReg (multinomial) | 0.003 | 0.003 | 0.003 |
| h2 sklearn LDA | 0.001 | 0.001 | 0.001 |

**wine**

| method | d1 | d2 | d3 |
|---|---|---|---|
| a OvR argmax tanh (repo) | 0.000 | 0.000 | 0.000 |
| b OvR argmax raw | 0.000 | 0.000 | 0.000 |
| c1 OvO hard vote | 0.000 | 0.000 | 0.001 |
| c2 OvO soft (sum raw) | 0.000 | 0.000 | 0.001 |
| c3 OvO soft (sum tanh) | 0.000 | 0.000 | 0.001 |
| d DDAG | 0.000 | 0.001 | 0.001 |
| e1 ECOC Hadamard Hamming | 0.000 | 0.000 | 0.000 |
| e2 ECOC Hadamard linear | 0.000 | 0.000 | 0.000 |
| e3 ECOC Hadamard exp | 0.000 | 0.000 | 0.000 |
| e4 ECOC exhaustive Hamming | 0.000 | 0.000 | 0.000 |
| e5 ECOC exhaustive linear | 0.000 | 0.000 | 0.000 |
| e6 ECOC exhaustive exp | 0.000 | 0.000 | 0.000 |
| e7 ECOC dense-rand Hamming | 0.000 | 0.000 | 0.000 |
| e8 ECOC dense-rand linear | 0.000 | 0.000 | 0.000 |
| e9 ECOC dense-rand exp | 0.000 | 0.000 | 0.000 |
| f FDA (LS fitted vals -> LDA) | 0.001 | 0.002 | 0.002 |
| g1 Nested dich. (random split) x10 | 0.043 | 0.046 | 0.051 |
| g2 Nested dich. (balanced) x10 | 0.043 | 0.047 | 0.053 |
| h1 sklearn LogReg (multinomial) | 0.003 | 0.004 | 0.004 |
| h2 sklearn LDA | 0.001 | 0.001 | 0.002 |

**blobs3_collinear**

| method | d1 | d2 | d3 |
|---|---|---|---|
| a OvR argmax tanh (repo) | 0.000 | 0.000 | 0.000 |
| b OvR argmax raw | 0.000 | 0.000 | 0.000 |
| c1 OvO hard vote | 0.000 | 0.000 | 0.000 |
| c2 OvO soft (sum raw) | 0.000 | 0.000 | 0.000 |
| c3 OvO soft (sum tanh) | 0.000 | 0.000 | 0.000 |
| d DDAG | 0.000 | 0.000 | 0.000 |
| e1 ECOC Hadamard Hamming | 0.000 | 0.000 | 0.000 |
| e2 ECOC Hadamard linear | 0.000 | 0.000 | 0.000 |
| e3 ECOC Hadamard exp | 0.000 | 0.000 | 0.000 |
| e4 ECOC exhaustive Hamming | 0.000 | 0.000 | 0.000 |
| e5 ECOC exhaustive linear | 0.000 | 0.000 | 0.000 |
| e6 ECOC exhaustive exp | 0.000 | 0.000 | 0.000 |
| e7 ECOC dense-rand Hamming | 0.000 | 0.000 | 0.000 |
| e8 ECOC dense-rand linear | 0.000 | 0.000 | 0.000 |
| e9 ECOC dense-rand exp | 0.000 | 0.000 | 0.000 |
| f FDA (LS fitted vals -> LDA) | 0.001 | 0.001 | 0.001 |
| g1 Nested dich. (random split) x10 | 0.045 | 0.046 | 0.047 |
| g2 Nested dich. (balanced) x10 | 0.044 | 0.045 | 0.046 |
| h1 sklearn LogReg (multinomial) | 0.003 | 0.003 | 0.003 |
| h2 sklearn LDA | 0.001 | 0.001 | 0.001 |

## (1) tanh saturation / argmax ties in OvR (summed over the 5 test folds; train counts shown as tied/n)

`tied` = test samples whose max tanh output is attained by >1 class (argmax then picks lowest index); `differ` = samples where argmax(tanh) != argmax(raw); `sat` = fraction of tanh entries exactly ±1.0; `max|raw|` = largest |XW|.

| dataset | deg | l2 | n test | tied (test) | differ (test) | tied (train) | differ (train) | sat entries test | max abs raw |
|---|---|---|---|---|---|---|---|---|---|
| digits | 1 | 0 | 1797 | 1 | 1 | 0/7188 | 0 | 0.361 | 80.2 |
| digits | 1 | 0.001 | 1797 | 1 | 1 | 0/7188 | 0 | 0.361 | 80.1 |
| digits | 2 | 0 | 1797 | 1 | 1 | 0/7188 | 0 | 0.375 | 164.9 |
| digits | 2 | 0.001 | 1797 | 1 | 1 | 0/7188 | 0 | 0.375 | 164.7 |
| digits | 3 | 0 | 1797 | 6 | 5 | 0/7188 | 0 | 0.388 | 127249817433051.7 |
| digits | 3 | 0.001 | 1797 | 3 | 3 | 0/7188 | 0 | 0.387 | 357.1 |
| iris | 1 | 0 | 150 | 0 | 0 | 0/600 | 0 | 0.256 | 35.6 |
| iris | 1 | 0.001 | 150 | 0 | 0 | 0/600 | 0 | 0.256 | 35.6 |
| iris | 2 | 0 | 150 | 0 | 0 | 0/600 | 0 | 0.336 | 48.9 |
| iris | 2 | 0.001 | 150 | 0 | 0 | 0/600 | 0 | 0.336 | 48.9 |
| iris | 3 | 0 | 150 | 0 | 0 | 0/600 | 0 | 0.358 | 43.7 |
| iris | 3 | 0.001 | 150 | 0 | 0 | 0/600 | 0 | 0.358 | 43.7 |
| wine | 1 | 0 | 178 | 0 | 0 | 0/712 | 0 | 0.343 | 42.2 |
| wine | 1 | 0.001 | 178 | 0 | 0 | 0/712 | 0 | 0.343 | 42.2 |
| wine | 2 | 0 | 178 | 0 | 0 | 0/712 | 0 | 0.376 | 41.9 |
| wine | 2 | 0.001 | 178 | 0 | 0 | 0/712 | 0 | 0.376 | 41.9 |
| wine | 3 | 0 | 178 | 0 | 0 | 0/712 | 0 | 0.401 | 48.3 |
| wine | 3 | 0.001 | 178 | 0 | 0 | 0/712 | 0 | 0.401 | 48.3 |
| blobs3_collinear | 1 | 0 | 450 | 0 | 0 | 0/1800 | 0 | 0.209 | 32.6 |
| blobs3_collinear | 1 | 0.001 | 450 | 0 | 0 | 0/1800 | 0 | 0.209 | 32.6 |
| blobs3_collinear | 2 | 0 | 450 | 0 | 0 | 0/1800 | 0 | 0.328 | 51.0 |
| blobs3_collinear | 2 | 0.001 | 450 | 0 | 0 | 0/1800 | 0 | 0.328 | 51.0 |
| blobs3_collinear | 3 | 0 | 450 | 0 | 0 | 0/1800 | 0 | 0.336 | 46.3 |
| blobs3_collinear | 3 | 0.001 | 450 | 0 | 0 | 0/1800 | 0 | 0.336 | 46.3 |

## Equivalence with repo `ClassificationPipeline` (fold 0 of every dataset/degree/l2)

Predictions identical in 24/24 configs; max |tanh score diff| = 0.00e+00.


## (e) ECOC linear decoding vs OvR (raw argmax): fraction of test predictions identical (mean over folds)

| dataset | deg | l2 | Hadamard linear | exhaustive linear | dense-random linear | codes with M M^T = cI+d11^T (H/E/D) | #cols (H/E/D) |
|---|---|---|---|---|---|---|---|
| digits | 1 | 0 | 1.0000 | 1.0000 | 0.9594 | True/True/False | 16/511/34 |
| digits | 1 | 0.001 | 1.0000 | 1.0000 | 0.9594 | True/True/False | 16/511/34 |
| digits | 2 | 0 | 1.0000 | 1.0000 | 0.9700 | True/True/False | 16/511/34 |
| digits | 2 | 0.001 | 1.0000 | 1.0000 | 0.9700 | True/True/False | 16/511/34 |
| digits | 3 | 0 | 0.9994 | 0.9994 | 0.9677 | True/True/False | 16/511/34 |
| digits | 3 | 0.001 | 1.0000 | 1.0000 | 0.9683 | True/True/False | 16/511/34 |
| iris | 1 | 0 | 1.0000 | 1.0000 | 0.9933 | True/True/False | 4/3/16 |
| iris | 1 | 0.001 | 1.0000 | 1.0000 | 0.9933 | True/True/False | 4/3/16 |
| iris | 2 | 0 | 1.0000 | 1.0000 | 1.0000 | True/True/False | 4/3/16 |
| iris | 2 | 0.001 | 1.0000 | 1.0000 | 1.0000 | True/True/False | 4/3/16 |
| iris | 3 | 0 | 1.0000 | 1.0000 | 1.0000 | True/True/False | 4/3/16 |
| iris | 3 | 0.001 | 1.0000 | 1.0000 | 1.0000 | True/True/False | 4/3/16 |
| wine | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | True/True/False | 4/3/16 |
| wine | 1 | 0.001 | 1.0000 | 1.0000 | 1.0000 | True/True/False | 4/3/16 |
| wine | 2 | 0 | 1.0000 | 1.0000 | 1.0000 | True/True/False | 4/3/16 |
| wine | 2 | 0.001 | 1.0000 | 1.0000 | 1.0000 | True/True/False | 4/3/16 |
| wine | 3 | 0 | 1.0000 | 1.0000 | 1.0000 | True/True/False | 4/3/16 |
| wine | 3 | 0.001 | 1.0000 | 1.0000 | 1.0000 | True/True/False | 4/3/16 |
| blobs3_collinear | 1 | 0 | 1.0000 | 1.0000 | 0.9578 | True/True/False | 4/3/16 |
| blobs3_collinear | 1 | 0.001 | 1.0000 | 1.0000 | 0.9578 | True/True/False | 4/3/16 |
| blobs3_collinear | 2 | 0 | 1.0000 | 1.0000 | 1.0000 | True/True/False | 4/3/16 |
| blobs3_collinear | 2 | 0.001 | 1.0000 | 1.0000 | 1.0000 | True/True/False | 4/3/16 |
| blobs3_collinear | 3 | 0 | 1.0000 | 1.0000 | 1.0000 | True/True/False | 4/3/16 |
| blobs3_collinear | 3 | 0.001 | 1.0000 | 1.0000 | 1.0000 | True/True/False | 4/3/16 |

## (2) Masking on blobs3_collinear: per-class recall (%) pooled over folds (class 1 = middle blob)


**degree 1, l2=0**

| method | recall c0 | recall c1 (middle) | recall c2 |
|---|---|---|---|
| a OvR argmax tanh (repo) | 100.0 | 8.7 | 100.0 |
| b OvR argmax raw | 100.0 | 8.7 | 100.0 |
| c1 OvO hard vote | 100.0 | 100.0 | 100.0 |
| c2 OvO soft (sum raw) | 52.0 | 100.0 | 61.3 |
| c3 OvO soft (sum tanh) | 100.0 | 100.0 | 100.0 |
| d DDAG | 100.0 | 100.0 | 100.0 |
| e1 ECOC Hadamard Hamming | 100.0 | 0.0 | 100.0 |
| e2 ECOC Hadamard linear | 100.0 | 8.7 | 100.0 |
| e3 ECOC Hadamard exp | 100.0 | 8.7 | 100.0 |
| e4 ECOC exhaustive Hamming | 100.0 | 0.0 | 100.0 |
| e5 ECOC exhaustive linear | 100.0 | 8.7 | 100.0 |
| e6 ECOC exhaustive exp | 100.0 | 8.7 | 100.0 |
| e7 ECOC dense-rand Hamming | 100.0 | 18.0 | 100.0 |
| e8 ECOC dense-rand linear | 100.0 | 8.0 | 100.0 |
| e9 ECOC dense-rand exp | 100.0 | 8.0 | 100.0 |
| f FDA (LS fitted vals -> LDA) | 100.0 | 100.0 | 100.0 |
| g1 Nested dich. (random split) x10 | 100.0 | 98.7 | 100.0 |
| g2 Nested dich. (balanced) x10 | 100.0 | 98.0 | 100.0 |
| h1 sklearn LogReg (multinomial) | 100.0 | 100.0 | 100.0 |
| h2 sklearn LDA | 100.0 | 100.0 | 100.0 |

**degree 1, l2=0.001**

| method | recall c0 | recall c1 (middle) | recall c2 |
|---|---|---|---|
| a OvR argmax tanh (repo) | 100.0 | 8.7 | 100.0 |
| b OvR argmax raw | 100.0 | 8.7 | 100.0 |
| c1 OvO hard vote | 100.0 | 100.0 | 100.0 |
| c2 OvO soft (sum raw) | 52.0 | 100.0 | 61.3 |
| c3 OvO soft (sum tanh) | 100.0 | 100.0 | 100.0 |
| d DDAG | 100.0 | 100.0 | 100.0 |
| e1 ECOC Hadamard Hamming | 100.0 | 0.0 | 100.0 |
| e2 ECOC Hadamard linear | 100.0 | 8.7 | 100.0 |
| e3 ECOC Hadamard exp | 100.0 | 8.7 | 100.0 |
| e4 ECOC exhaustive Hamming | 100.0 | 0.0 | 100.0 |
| e5 ECOC exhaustive linear | 100.0 | 8.7 | 100.0 |
| e6 ECOC exhaustive exp | 100.0 | 8.7 | 100.0 |
| e7 ECOC dense-rand Hamming | 100.0 | 18.0 | 100.0 |
| e8 ECOC dense-rand linear | 100.0 | 8.0 | 100.0 |
| e9 ECOC dense-rand exp | 100.0 | 8.0 | 100.0 |
| f FDA (LS fitted vals -> LDA) | 100.0 | 100.0 | 100.0 |
| g1 Nested dich. (random split) x10 | 100.0 | 98.7 | 100.0 |
| g2 Nested dich. (balanced) x10 | 100.0 | 98.0 | 100.0 |
| h1 sklearn LogReg (multinomial) | 100.0 | 100.0 | 100.0 |
| h2 sklearn LDA | 100.0 | 100.0 | 100.0 |

**degree 2, l2=0**

| method | recall c0 | recall c1 (middle) | recall c2 |
|---|---|---|---|
| a OvR argmax tanh (repo) | 96.7 | 100.0 | 98.7 |
| b OvR argmax raw | 96.7 | 100.0 | 98.7 |
| c1 OvO hard vote | 100.0 | 100.0 | 100.0 |
| c2 OvO soft (sum raw) | 61.3 | 100.0 | 17.3 |
| c3 OvO soft (sum tanh) | 100.0 | 100.0 | 100.0 |
| d DDAG | 100.0 | 100.0 | 100.0 |
| e1 ECOC Hadamard Hamming | 98.0 | 100.0 | 96.0 |
| e2 ECOC Hadamard linear | 96.7 | 100.0 | 98.7 |
| e3 ECOC Hadamard exp | 96.7 | 100.0 | 98.7 |
| e4 ECOC exhaustive Hamming | 98.0 | 100.0 | 96.0 |
| e5 ECOC exhaustive linear | 96.7 | 100.0 | 98.7 |
| e6 ECOC exhaustive exp | 96.7 | 100.0 | 98.7 |
| e7 ECOC dense-rand Hamming | 97.3 | 100.0 | 96.7 |
| e8 ECOC dense-rand linear | 96.7 | 100.0 | 98.7 |
| e9 ECOC dense-rand exp | 96.7 | 100.0 | 98.7 |
| f FDA (LS fitted vals -> LDA) | 98.7 | 100.0 | 99.3 |
| g1 Nested dich. (random split) x10 | 99.3 | 98.7 | 100.0 |
| g2 Nested dich. (balanced) x10 | 99.3 | 98.7 | 100.0 |
| h1 sklearn LogReg (multinomial) | 98.7 | 99.3 | 99.3 |
| h2 sklearn LDA | 98.7 | 100.0 | 99.3 |

**degree 2, l2=0.001**

| method | recall c0 | recall c1 (middle) | recall c2 |
|---|---|---|---|
| a OvR argmax tanh (repo) | 96.7 | 100.0 | 98.7 |
| b OvR argmax raw | 96.7 | 100.0 | 98.7 |
| c1 OvO hard vote | 100.0 | 100.0 | 100.0 |
| c2 OvO soft (sum raw) | 61.3 | 100.0 | 17.3 |
| c3 OvO soft (sum tanh) | 100.0 | 100.0 | 100.0 |
| d DDAG | 100.0 | 100.0 | 100.0 |
| e1 ECOC Hadamard Hamming | 98.0 | 100.0 | 96.0 |
| e2 ECOC Hadamard linear | 96.7 | 100.0 | 98.7 |
| e3 ECOC Hadamard exp | 96.7 | 100.0 | 98.7 |
| e4 ECOC exhaustive Hamming | 98.0 | 100.0 | 96.0 |
| e5 ECOC exhaustive linear | 96.7 | 100.0 | 98.7 |
| e6 ECOC exhaustive exp | 96.7 | 100.0 | 98.7 |
| e7 ECOC dense-rand Hamming | 97.3 | 100.0 | 96.7 |
| e8 ECOC dense-rand linear | 96.7 | 100.0 | 98.7 |
| e9 ECOC dense-rand exp | 96.7 | 100.0 | 98.7 |
| f FDA (LS fitted vals -> LDA) | 98.7 | 100.0 | 99.3 |
| g1 Nested dich. (random split) x10 | 99.3 | 98.7 | 100.0 |
| g2 Nested dich. (balanced) x10 | 99.3 | 98.7 | 100.0 |
| h1 sklearn LogReg (multinomial) | 98.7 | 99.3 | 99.3 |
| h2 sklearn LDA | 98.7 | 100.0 | 99.3 |

**degree 3, l2=0**

| method | recall c0 | recall c1 (middle) | recall c2 |
|---|---|---|---|
| a OvR argmax tanh (repo) | 98.7 | 99.3 | 98.7 |
| b OvR argmax raw | 98.7 | 99.3 | 98.7 |
| c1 OvO hard vote | 99.3 | 98.0 | 100.0 |
| c2 OvO soft (sum raw) | 86.0 | 98.7 | 64.7 |
| c3 OvO soft (sum tanh) | 99.3 | 98.0 | 100.0 |
| d DDAG | 99.3 | 98.7 | 100.0 |
| e1 ECOC Hadamard Hamming | 99.3 | 99.3 | 92.7 |
| e2 ECOC Hadamard linear | 98.7 | 99.3 | 98.7 |
| e3 ECOC Hadamard exp | 98.7 | 99.3 | 98.7 |
| e4 ECOC exhaustive Hamming | 99.3 | 99.3 | 92.7 |
| e5 ECOC exhaustive linear | 98.7 | 99.3 | 98.7 |
| e6 ECOC exhaustive exp | 98.7 | 99.3 | 98.7 |
| e7 ECOC dense-rand Hamming | 98.7 | 100.0 | 94.7 |
| e8 ECOC dense-rand linear | 98.7 | 99.3 | 98.7 |
| e9 ECOC dense-rand exp | 98.7 | 99.3 | 98.7 |
| f FDA (LS fitted vals -> LDA) | 100.0 | 99.3 | 100.0 |
| g1 Nested dich. (random split) x10 | 99.3 | 98.7 | 100.0 |
| g2 Nested dich. (balanced) x10 | 99.3 | 98.7 | 99.3 |
| h1 sklearn LogReg (multinomial) | 98.7 | 99.3 | 99.3 |
| h2 sklearn LDA | 100.0 | 99.3 | 100.0 |

**degree 3, l2=0.001**

| method | recall c0 | recall c1 (middle) | recall c2 |
|---|---|---|---|
| a OvR argmax tanh (repo) | 98.7 | 99.3 | 98.7 |
| b OvR argmax raw | 98.7 | 99.3 | 98.7 |
| c1 OvO hard vote | 99.3 | 98.0 | 100.0 |
| c2 OvO soft (sum raw) | 86.7 | 98.7 | 64.7 |
| c3 OvO soft (sum tanh) | 99.3 | 98.0 | 100.0 |
| d DDAG | 99.3 | 98.7 | 100.0 |
| e1 ECOC Hadamard Hamming | 99.3 | 99.3 | 92.7 |
| e2 ECOC Hadamard linear | 98.7 | 99.3 | 98.7 |
| e3 ECOC Hadamard exp | 98.7 | 99.3 | 98.7 |
| e4 ECOC exhaustive Hamming | 99.3 | 99.3 | 92.7 |
| e5 ECOC exhaustive linear | 98.7 | 99.3 | 98.7 |
| e6 ECOC exhaustive exp | 98.7 | 99.3 | 98.7 |
| e7 ECOC dense-rand Hamming | 98.7 | 100.0 | 94.7 |
| e8 ECOC dense-rand linear | 98.7 | 99.3 | 98.7 |
| e9 ECOC dense-rand exp | 98.7 | 99.3 | 98.7 |
| f FDA (LS fitted vals -> LDA) | 100.0 | 99.3 | 100.0 |
| g1 Nested dich. (random split) x10 | 99.3 | 98.7 | 100.0 |
| g2 Nested dich. (balanced) x10 | 99.3 | 98.7 | 99.3 |
| h1 sklearn LogReg (multinomial) | 98.7 | 99.3 | 99.3 |
| h2 sklearn LDA | 100.0 | 99.3 | 100.0 |
