import numpy as np

from src.conformal import CQRPredictor, SplitConformalPredictor


class ZeroModel:
    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X))


def make_data(n=1000):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(n, 5))
    noise_scale = 0.35 + 0.25 * np.abs(X[:, 1])
    y = X[:, 0] * 2.0 - X[:, 2] * 0.5 + rng.normal(scale=noise_scale)
    n_tr, n_ca = int(n * 0.7), int(n * 0.15)
    return (
        X[:n_tr],
        y[:n_tr],
        X[n_tr : n_tr + n_ca],
        y[n_tr : n_tr + n_ca],
        X[n_tr + n_ca :],
        y[n_tr + n_ca :],
    )


def test_split_conformal_uses_finite_sample_quantile_plus_one():
    X = np.zeros((4, 1))
    residuals = np.array([0.1, 0.2, 0.3, 0.4])
    cp = SplitConformalPredictor(base_model=ZeroModel(), alpha=0.2)
    cp.fit(X, np.zeros(4), X, residuals)
    assert cp.qhat == 0.4


def test_split_conformal_coverage():
    X_tr, y_tr, X_ca, y_ca, X_te, y_te = make_data()
    cp = SplitConformalPredictor(alpha=0.1)
    cp.fit(X_tr, y_tr, X_ca, y_ca)
    _, lo, hi = cp.predict(X_te)
    cov = float(np.mean((y_te >= lo) & (y_te <= hi)))
    assert cov >= 0.86, f"Coverage {cov:.3f} below 0.86"


def test_cqr_coverage():
    X_tr, y_tr, X_ca, y_ca, X_te, y_te = make_data()
    cqr = CQRPredictor(alpha=0.1)
    cqr.fit(X_tr, y_tr, X_ca, y_ca)
    _, lo, hi = cqr.predict(X_te)
    cov = float(np.mean((y_te >= lo) & (y_te <= hi)))
    assert cov >= 0.86, f"Coverage {cov:.3f} below 0.86"


def test_cqr_is_adaptive():
    X_tr, y_tr, X_ca, y_ca, X_te, _ = make_data()
    cqr = CQRPredictor(alpha=0.1)
    cqr.fit(X_tr, y_tr, X_ca, y_ca)
    _, lo, hi = cqr.predict(X_te)
    widths = hi - lo
    assert cqr.is_adaptive is True
    assert widths.std() > 0, "CQR intervals must vary in width."
