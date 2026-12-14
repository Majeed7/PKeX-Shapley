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


@pytest.mark.parametrize("value_function", ["observational", "masking"])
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
