# PKeX-Shapley: Amortized Linear-time Exact Shapley Value for Product-Kernel Methods

Official code for the NeurIPS 2026 paper
**[Amortized Linear-time Exact Shapley Value for Product-Kernel Methods](https://neurips.cc/virtual/2026/loc/paris/poster/149276)**
by Majid Mohammadi, Siu Lun (Alan) Chau and Krikamol Muandet.

PKeX-Shapley computes **exact** Shapley values for any model or statistic built on a **product kernel**,
`k(x, x') = k_1(x_1, x'_1) · k_2(x_2, x'_2) · … · k_d(x_d, x'_d)` (for example, the RBF kernel).
Removing a feature replaces its kernel factor with the multiplicative identity 1 (a *neutral factor*), which gives
a value function that needs no background data, sampling or density estimation. The method does not sample
coalitions or fit a surrogate model. Instead, it uses the product structure to rewrite the
sum over all 2^d coalitions in terms of elementary symmetric polynomials of the per-feature kernel values.
Shared recursions then give the Shapley values of all `d` features together in time quadratic in `d`
(amortized linear time per feature), rather than exponential.

The package covers three settings:

| Setting | What is explained | Explainer |
|---|---|---|
| **Local explanations** | A single prediction of a kernel model (SVM/SVR, Gaussian process, kernel ridge regression) | `RBFLocalExplainer` |
| **MMD** | The Maximum Mean Discrepancy between two samples, split into per-feature contributions | `MMDExplainer` |
| **HSIC** | The Hilbert–Schmidt Independence Criterion between features and target, split into per-feature contributions (useful for feature selection) | `HSICExplainer` |

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
  - [Explaining kernel model predictions](#explaining-kernel-model-predictions)
  - [Explaining MMD](#explaining-mmd)
  - [Explaining HSIC](#explaining-hsic)
- [Options](#options)
- [Development](#development)
- [Repository Structure](#repository-structure)
- [License](#license)
- [Citation](#citation)

---

## Installation

```bash
pip install pkexshapley
```

The package depends only on `numpy`, `scipy`, `scikit-learn` and `joblib`, and requires Python 3.10 or later.

---

## Quick Start

### Explaining kernel model predictions

**Demo:** [`demo_localexplainer.ipynb`](https://github.com/Majeed7/PKeX-Shapley/blob/main/demo_localexplainer.ipynb)

`RBFLocalExplainer` takes a fitted scikit-learn model with an RBF kernel and reads its training points
(or support vectors), dual coefficients and bandwidth directly from the model. It supports `SVR`/`SVC`,
`GaussianProcessRegressor`/`GaussianProcessClassifier` and `KernelRidge`.

```python
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR

from pkexshapley import RBFLocalExplainer

X, y = make_regression(n_samples=1000, n_features=20, noise=0.1, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = SVR(kernel="rbf").fit(X_train, y_train)

explainer = RBFLocalExplainer(model)
phi = explainer.explain(X_test[0])   # array of shape (d,): one Shapley value per feature
```

For small `d`, `explainer.explain_brute_force(x)` computes the same values by enumerating every coalition,
which is useful as a correctness check.

### Explaining MMD

**Demo:** [`demo_mmd.ipynb`](https://github.com/Majeed7/PKeX-Shapley/blob/main/demo_mmd.ipynb)

`MMDExplainer` splits the MMD between two samples `X ~ P` and `Z ~ Q` into per-feature contributions,
showing which variables are responsible for a detected distribution shift.

```python
from pkexshapley import MMDExplainer

# X: (n, d) sample from P,  Z: (m, d) sample from Q
explainer = MMDExplainer(X=X, Z=Z)   # RBF bandwidth chosen by the median heuristic
phi = explainer.explain()            # array of shape (d,)
```

### Explaining HSIC

**Demo:** [`demo_HSIC.ipynb`](https://github.com/Majeed7/PKeX-Shapley/blob/main/demo_HSIC.ipynb)

`HSICExplainer` splits the HSIC between the features `X` and a target `y` into per-feature contributions.
Ranking features by these values gives a feature-selection method.

```python
from pkexshapley import HSICExplainer

# X: (n, d) features,  y: (n,) target
explainer = HSICExplainer(X, y)   # RBF bandwidths chosen by the median heuristic
phi = explainer.explain()         # array of shape (d,)
```

---

## Options

All three explainers share these keyword arguments:

| Argument | Default | Description |
|---|---|---|
| `value_function` | `"neutral_factor"` | The cooperative game being explained. `"neutral_factor"` is the paper's value function: an absent feature's kernel factor is replaced by 1. `RBFLocalExplainer` and `HSICExplainer` also accept `"interventional"`, which replaces it by its empirical marginal mean instead; this equals the interventional value function when the absent features are independent. |
| `esp_method` | `"quadratic"` | The algorithm for the elementary symmetric polynomials: `"quadratic"` (scaled recursion, the default), `"chebyshev"`, `"fft"` or `"fft_log"`. All four give the same result up to numerical precision. |
| `esp_kwargs` | `{}` | Extra arguments passed to `pkexshapley.ESPComputer`. |

Other arguments:

- `MMDExplainer`: `gamma` (RBF bandwidth) and `estimation_type` (`"U"` or `"V"` statistic).
- `HSICExplainer`: `gamma_x`, `gamma_y` and `kernel_y`. For classification targets, a delta kernel is used on `y`.
  HSIC is normalized by 1/(n−1)², as in the paper.

The Shapley values always sum to `v(D) − v(∅)`. For `MMDExplainer` and `HSICExplainer` this is the MMD or HSIC
estimate itself. For `RBFLocalExplainer` with the neutral factor it is the prediction `f(x)` minus
`b + Σᵢ αᵢ`, where `b` is the model's intercept and `αᵢ` its dual coefficients.

---

## Development

The project is managed with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Majeed7/PKeX-Shapley.git
cd PKeX-Shapley
uv sync          # creates .venv with the package (editable), pytest and the notebook dependencies
uv run pytest    # run the tests
```

The demo notebooks use the `.venv` kernel that `uv sync` creates.

---

## Repository Structure

```
src/pkexshapley/       # The pip-installable package
  local.py             # ProductKernelLocalExplainer, RBFLocalExplainer
  mmd.py               # MMDExplainer
  hsic.py              # HSICExplainer
  esp.py               # ESPComputer: elementary symmetric polynomial algorithms
tests/                 # pytest suite (fast vs. brute-force Shapley values, ESP agreement)
demo_*.ipynb           # Demo notebooks
pyproject.toml, uv.lock
```

---

## License

MIT. See [LICENSE](https://github.com/Majeed7/PKeX-Shapley/blob/main/LICENSE).

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{mohammadi2026amortized,
  title     = {Amortized Linear-time Exact Shapley Value for Product-Kernel Methods},
  author    = {Mohammadi, Majid and Chau, Siu Lun and Muandet, Krikamol},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```
