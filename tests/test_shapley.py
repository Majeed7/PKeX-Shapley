from itertools import combinations
from math import factorial

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVC, SVR

from pkexshapley import ESPComputer, HSICExplainer, MMDExplainer, RBFLocalExplainer

D = 6


@pytest.fixture(scope="module")
def regression_data():
    return make_regression(n_samples=150, n_features=D, noise=0.1, random_state=0)


def _models(X, y):
    yield SVR(kernel="rbf").fit(X, y)
    yield KernelRidge(kernel="rbf", gamma=0.1).fit(X, y)
    yield GaussianProcessRegressor(kernel=RBF(length_scale=3.0), optimizer=None).fit(X, y)


@pytest.mark.parametrize("value_function", ["neutral_factor", "interventional"])
@pytest.mark.parametrize("esp_method", ["quadratic", "chebyshev", "fft", "fft_log"])
def test_local_matches_brute_force(regression_data, value_function, esp_method):
    X, y = regression_data
    for model in _models(X, y):
        explainer = RBFLocalExplainer(model, value_function=value_function, esp_method=esp_method)
        for x in X[:3]:
            fast = np.asarray(explainer.explain(x))
            brute = np.asarray(explainer.explain_brute_force(x))
            assert fast.shape == (D,)
            np.testing.assert_allclose(fast, brute, rtol=1e-6, atol=1e-8)


def test_local_classifier():
    X, y = make_classification(n_samples=150, n_features=D, random_state=0)
    explainer = RBFLocalExplainer(SVC(kernel="rbf").fit(X, y))
    np.testing.assert_allclose(
        explainer.explain(X[0]), explainer.explain_brute_force(X[0]), rtol=1e-6, atol=1e-8
    )


def test_esp_mu_sums_to_one_over_coalition_sizes():
    # sum_q C(d-1, q) * mu_q = 1 for the Shapley weights.
    from math import comb

    mu = ESPComputer.precompute_mu(D)
    assert np.isclose(sum(comb(D - 1, q) * mu[q] for q in range(D)), 1.0)


def test_mmd_attributes_shift_to_shifted_feature():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    Z = rng.normal(size=(200, 4))
    Z[:, 0] += 2.0
    phi = np.asarray(MMDExplainer(X=X, Z=Z).explain())
    assert phi.shape == (4,)
    assert np.argmax(phi) == 0


def test_hsic_attributes_dependence_to_relevant_feature():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    y = np.sin(2 * X[:, 2]) + 0.05 * rng.normal(size=200)
    phi = np.asarray(HSICExplainer(X, y).explain())
    assert phi.shape == (4,)
    assert np.argmax(phi) == 2


@pytest.mark.parametrize("esp_method", ["chebyshev", "fft", "fft_log"])
def test_esp_methods_agree_with_quadratic(esp_method):
    rng = np.random.default_rng(1)
    for n, d in [(50, 6), (3, 8), (1, 5)]:
        K = rng.uniform(0.1, 1.0, size=(n, d))
        ref = ESPComputer("quadratic").compute_weight_vectors(K)
        out = ESPComputer(esp_method).compute_weight_vectors(K)
        assert out.shape == ref.shape == (n, d)
        np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("esp_method", ["quadratic", "chebyshev", "fft", "fft_log"])
def test_mmd_esp_methods_agree(esp_method):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 4))
    Z = rng.normal(size=(80, 4)) + [1.0, 0, 0, 0]
    ref = MMDExplainer(X=X, Z=Z).explain()
    out = MMDExplainer(X=X, Z=Z, esp_method=esp_method).explain()
    np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-10)


# ---------------------------------------------------------------------------
# Independent checks against the paper's value functions: build v(S) directly
# from its definition, enumerate all coalitions, and compare.
# ---------------------------------------------------------------------------


def _shapley_by_enumeration(v, d):
    phi = np.zeros(d)
    for j in range(d):
        others = [i for i in range(d) if i != j]
        for size in range(d):
            w = factorial(size) * factorial(d - size - 1) / factorial(d)
            for S in combinations(others, size):
                phi[j] += w * (v(set(S) | {j}) - v(set(S)))
    return phi


def _rbf_factor(a, b, gamma):
    return np.exp(-gamma * (a[:, None] - b[None, :]) ** 2)


@pytest.mark.parametrize("value_function", ["neutral_factor", "interventional"])
def test_local_value_function_definitions(regression_data, value_function):
    X, y = regression_data
    model = SVR(kernel="rbf").fit(X, y)
    explainer = RBFLocalExplainer(model, value_function=value_function)
    Xb, alpha, gamma = model.support_vectors_, model.dual_coef_.ravel(), model._gamma
    x = X[0]
    k = np.stack([_rbf_factor(Xb[:, j], x[j : j + 1], gamma)[:, 0] for j in range(D)], axis=1)
    nu = np.stack([_rbf_factor(Xb[:, j], Xb[:, j], gamma).mean(axis=0) for j in range(D)], axis=1)

    def v(S):
        absent = 1.0 if value_function == "neutral_factor" else nu  # Prop. 2 vs marginal mean
        factors = np.where(np.isin(np.arange(D), list(S))[None, :], k, absent)
        return alpha @ np.prod(factors, axis=1)

    phi = explainer.explain(x)
    np.testing.assert_allclose(phi, _shapley_by_enumeration(v, D), rtol=1e-6, atol=1e-8)
    # Efficiency: the values sum to v(D) - v(empty); under the neutral factor v(D) = f(x) - b.
    np.testing.assert_allclose(phi.sum(), v(set(range(D))) - v(set()), rtol=1e-6, atol=1e-8)
    if value_function == "neutral_factor":
        f_x = model.predict(x[None, :])[0] - model.intercept_[0]
        np.testing.assert_allclose(phi.sum(), f_x - alpha.sum(), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("estimation_type", ["U", "V"])
def test_mmd_neutral_factor_matches_theorem_6(estimation_type):
    rng = np.random.default_rng(3)
    d, n, m = 4, 40, 50
    X = rng.normal(size=(n, d))
    Z = rng.normal(size=(m, d)) + [1.0, 0.0, 0.5, 0.0]
    explainer = MMDExplainer(X=X, Z=Z, estimation_type=estimation_type)
    g = explainer.gamma
    KX = [_rbf_factor(X[:, j], X[:, j], g) for j in range(d)]
    KZ = [_rbf_factor(Z[:, j], Z[:, j], g) for j in range(d)]
    KXZ = [_rbf_factor(X[:, j], Z[:, j], g) for j in range(d)]

    def within(K, size):
        if estimation_type == "U":
            return (K.sum() - np.trace(K)) / (size * (size - 1))
        return K.mean()

    def v(S):
        prod = lambda Ks, shape: np.prod([Ks[j] for j in S], axis=0) if S else np.ones(shape)
        return within(prod(KX, (n, n)), n) + within(prod(KZ, (m, m)), m) - 2 * prod(KXZ, (n, m)).mean()

    phi = explainer.explain()
    np.testing.assert_allclose(phi, _shapley_by_enumeration(v, d), rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(phi.sum(), v(set(range(d))) - v(set()), rtol=1e-6, atol=1e-10)


def test_mmd_interventional_is_disabled():
    X = np.zeros((5, 2))
    with pytest.raises(NotImplementedError):
        MMDExplainer(X=X, Z=X + 1, value_function="interventional")


@pytest.mark.parametrize("value_function", ["neutral_factor", "interventional"])
def test_hsic_matches_theorem_8(value_function):
    rng = np.random.default_rng(4)
    d, n = 4, 50
    X = rng.normal(size=(n, d))
    y = np.sin(2 * X[:, 0]) + X[:, 2] + 0.1 * rng.normal(size=n)
    explainer = HSICExplainer(X, y, value_function=value_function)
    Ks, HLH = explainer.Ks, explainer.HLH
    c = np.array([K.mean() for K in Ks])

    def v(S):
        K_S = np.prod([Ks[j] for j in S], axis=0) if S else np.ones((n, n))
        scale = 1.0 if value_function == "neutral_factor" else np.prod([c[j] for j in range(d) if j not in S])
        return scale * np.trace(HLH @ K_S) / (n - 1) ** 2

    phi = explainer.explain()
    np.testing.assert_allclose(phi, _shapley_by_enumeration(v, d), rtol=1e-6, atol=1e-12)
    # Efficiency: v(empty) = 0 (centering), so the values sum to the HSIC estimate.
    np.testing.assert_allclose(phi.sum(), explainer.total_HSIC, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("Explainer", ["local", "mmd", "hsic"])
def test_default_is_neutral_factor(Explainer, regression_data):
    X, y = regression_data
    if Explainer == "local":
        e = RBFLocalExplainer(SVR().fit(X, y))
    elif Explainer == "mmd":
        e = MMDExplainer(X=X, Z=X + 1)
    else:
        e = HSICExplainer(X, y)
    assert e.value_function == "neutral_factor"
