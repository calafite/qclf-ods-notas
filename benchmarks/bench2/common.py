"""Shared harness for sqqnn_mc2: repo-backed LLS wrapper + batched logistic + batched 1-qubit circuit.

Repo components (DataScaler, FeatureMap, LlsSolver) are imported read-only from the sqqnn repo
(https://github.com/calafite/sqqnn), located via $SQQNN_PATH (default ~/sqqnn).
Needs numpy, scipy, scikit-learn.
"""
import sys, os, time, json, itertools, warnings
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # BLAS oversubscription made small SVDs ~100x slower (see sqqnn_mc)
sys.path.insert(0, os.environ.get("SQQNN_PATH", os.path.expanduser("~/sqqnn")))
warnings.filterwarnings("ignore")

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from data.features import FeatureMap, BasisType
from data.scaling import DataScaler
from training.solvers import LlsSolver

OUT = os.path.dirname(os.path.abspath(__file__))
SCALE = float(np.arctanh(1 - 1e-16))  # LS regression-target magnitude for +-1 labels


def pm1(mask):
    return np.where(mask, 1.0, -1.0)


def build_features(Xtr, Xte, deg=1, pca=None):
    """(optional MinMax->PCA, fit on train) -> repo DataScaler (fit on train) -> repo FeatureMap. Column 0 = const."""
    if pca:
        from sklearn.preprocessing import MinMaxScaler
        from sklearn.decomposition import PCA
        mm = MinMaxScaler().fit(Xtr)
        p = PCA(n_components=pca, random_state=0).fit(mm.transform(Xtr))
        Xtr, Xte = p.transform(mm.transform(Xtr)), p.transform(mm.transform(Xte))
    sc = DataScaler().fit_bounds(Xtr)
    fm = FeatureMap(degree=deg, basis=BasisType.STANDARD)
    return fm.build_matrix(sc.scale_data(Xtr)), fm.build_matrix(sc.scale_data(Xte))


# ============================================================ base learners
# Common interface: Learner.fit(F, T, M=None) -> model; T (n,m) in {-1,+1}; M (n,m) bool train-mask (None = all rows).
# model.raw(F) -> (n,m) real scores (sign = decision);  model.bounded(F) -> (n,m) ~[-1,1] scores used in sums/losses.

class _Model:
    def __init__(self, raw, bounded):
        self.raw, self.bounded = raw, bounded


class LLSLearner:
    """Repo LlsSolver (arctanh(clip(+-1)) targets, pinv / ridge). bounded = raw / SCALE (ideal output +-1, unclipped)."""
    name = "LLS"

    def __init__(self, l2=1e-3):
        self.l2 = l2

    def fit(self, F, T, M=None):
        T = T.reshape(len(T), -1)
        solver = LlsSolver(l2_penalty=self.l2)
        if M is None:
            W = solver.fit(F, T)
        else:
            W = np.zeros((F.shape[1], T.shape[1]))
            for j in range(T.shape[1]):
                r = M[:, j]
                W[:, j] = solver.fit(F[r], T[r, j])
        return _Model(lambda G: G @ W, lambda G: (G @ W) / SCALE)


class LogRegLearner:
    """L2 logistic regression, sklearn-style objective  sum_i loss_i + ||w||^2/(2C)  (intercept = column 0, unpenalised),
    all columns optimised jointly with L-BFGS (separable objective). z = F@w; P(+1)=sigmoid(z); bounded = tanh(z/2) = 2P-1.
    (A reduced SQQNN qubit has P(|0>) = sigmoid(2z'), i.e. identical up to z = 2z'.)"""
    name = "LogReg"

    def __init__(self, C=1.0, maxiter=200):
        self.C, self.maxiter = C, maxiter

    def fit(self, F, T, M=None):
        T = T.reshape(len(T), -1)
        n, d = F.shape
        m = T.shape[1]
        Mk = np.ones_like(T) if M is None else M.astype(float)
        pen = np.ones(d) / self.C
        pen[0] = 0.0
        # normalise by n for conditioning (same minimiser as the un-normalised objective)
        def fg(w):
            W = w.reshape(d, m)
            Z = F @ W
            L = np.logaddexp(0.0, -T * Z)
            f = (Mk * L).sum() / n + 0.5 * (pen[:, None] * W * W).sum() / n
            G = F.T @ (Mk * (-T) * expit(-T * Z)) / n + pen[:, None] * W / n
            return f, G.ravel()
        res = minimize(fg, np.zeros(d * m), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=self.maxiter, maxcor=15))
        W = res.x.reshape(d, m)
        return _Model(lambda G: G @ W, lambda G: np.tanh((G @ W) / 2))


def circuit_expval(th1, th2, th3):
    """<Z> after Ry(th3) Rz(th2) Ry(th1)|0>  (closed form; checked against a statevector sim in selftest())."""
    return np.cos(th1) * np.cos(th3) - np.sin(th1) * np.cos(th2) * np.sin(th3)


class CircuitLearner:
    """Single-qubit variational circuit  Ry(a3.x+b3) Rz(a2.x+b2) Ry(a1.x+b1)|0>,  score = <Z> in [-1,1].
    Bias b_k = weight of the constant column of F. Batched over m independent circuits; Adam, full batch,
    squared loss to +-1 (mean over each circuit's own training rows), analytic gradients.
    Not collapsible to a linear model: output is a trig-polynomial of linear forms of x."""
    name = "Circuit"

    def __init__(self, epochs=200, lr=0.05, init_scale=0.5, seed=0):
        self.epochs, self.lr, self.init_scale, self.seed = epochs, lr, init_scale, seed

    def fit(self, F, T, M=None):
        T = T.reshape(len(T), -1)
        n, d = F.shape
        m = T.shape[1]
        rng = np.random.default_rng(self.seed)
        A = rng.normal(0, self.init_scale, size=(3, d, m))
        A[:, 0, :] = rng.uniform(-np.pi, np.pi, size=(3, m))  # biases
        Mk = np.ones_like(T) if M is None else M.astype(float)
        cnt = Mk.sum(0)
        cnt[cnt == 0] = 1
        mom, vel = np.zeros_like(A), np.zeros_like(A)
        b1, b2, eps = 0.9, 0.999, 1e-8
        for t in range(1, self.epochs + 1):
            th = [F @ A[k] for k in range(3)]
            c1, s1, c2, s2, c3, s3 = np.cos(th[0]), np.sin(th[0]), np.cos(th[1]), np.sin(th[1]), np.cos(th[2]), np.sin(th[2])
            f = c1 * c3 - s1 * c2 * s3
            g = 2 * Mk * (f - T) / cnt
            d1 = -s1 * c3 - c1 * c2 * s3
            d2 = s1 * s2 * s3
            d3 = -c1 * s3 - s1 * c2 * c3
            grad = np.stack([F.T @ (g * d1), F.T @ (g * d2), F.T @ (g * d3)])
            mom = b1 * mom + (1 - b1) * grad
            vel = b2 * vel + (1 - b2) * grad * grad
            A -= self.lr * (mom / (1 - b1 ** t)) / (np.sqrt(vel / (1 - b2 ** t)) + eps)

        def raw(G):
            return circuit_expval(G @ A[0], G @ A[1], G @ A[2])
        return _Model(raw, raw)


def selftest():
    """Verify circuit closed form vs a 2x2 statevector sim, and analytic gradient vs finite differences."""
    def ry(t):
        c, s = np.cos(t / 2), np.sin(t / 2)
        return np.array([[c, -s], [s, c]], complex)
    def rz(t):
        return np.diag([np.exp(-1j * t / 2), np.exp(1j * t / 2)])
    rng = np.random.default_rng(1)
    err = 0.0
    for _ in range(50):
        t1, t2, t3 = rng.uniform(-4, 4, 3)
        psi = ry(t3) @ rz(t2) @ ry(t1) @ np.array([1, 0], complex)
        ez = abs(psi[0]) ** 2 - abs(psi[1]) ** 2
        err = max(err, abs(ez - circuit_expval(t1, t2, t3)))
    # gradient check on the learner objective
    rng = np.random.default_rng(2)
    F = np.hstack([np.ones((30, 1)), rng.uniform(-1, 1, (30, 3))])
    T = pm1(rng.random((30, 2)) > 0.5)
    A = rng.normal(size=(3, 4, 2))
    def loss(A):
        f = circuit_expval(F @ A[0], F @ A[1], F @ A[2])
        return ((f - T) ** 2).sum(0).sum() / 30
    th = [F @ A[k] for k in range(3)]
    c1, s1, c2, s2, c3, s3 = np.cos(th[0]), np.sin(th[0]), np.cos(th[1]), np.sin(th[1]), np.cos(th[2]), np.sin(th[2])
    f = c1 * c3 - s1 * c2 * s3
    g = 2 * (f - T) / 30
    ana = np.stack([F.T @ (g * (-s1 * c3 - c1 * c2 * s3)), F.T @ (g * (s1 * s2 * s3)), F.T @ (g * (-c1 * s3 - s1 * c2 * c3))])
    num = np.zeros_like(A)
    for idx in np.ndindex(*A.shape):
        Ap, Am = A.copy(), A.copy()
        Ap[idx] += 1e-6
        Am[idx] -= 1e-6
        num[idx] = (loss(Ap) - loss(Am)) / 2e-6
    return dict(max_abs_err_vs_statevector=float(err), max_abs_err_grad_vs_finite_diff=float(np.abs(ana - num).max()))


LEARNERS = {"LLS": lambda seed=0: LLSLearner(1e-3), "LogReg": lambda seed=0: LogRegLearner(1.0),
            "Circuit": lambda seed=0: CircuitLearner(seed=seed)}


if __name__ == "__main__":
    print(selftest())
