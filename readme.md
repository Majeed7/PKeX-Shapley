# PKeX-Shapley: Amortized Linear-time Exact Shapley Values for Product-Kernel Methods

Official code for the **NeurIPS** paper **"Linear-time Exact Shapley Values for Product-Kernel Methods"**.

PKeX-Shapley computes **exact** Shapley values for any model or statistic built on a **product kernel**,
`k(x, x') = k_1(x_1, x'_1) · k_2(x_2, x'_2) · … · k_d(x_d, x'_d)` (for example, the RBF kernel).
It does not sample coalitions or fit a surrogate model. Instead, it uses the product structure to rewrite the
sum over all 2^d coalitions in terms of elementary symmetric polynomials of the per-feature kernel values,
so it runs in time polynomial in the number of features `d` rather than exponential.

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
- [Reproducing the Experiments](#reproducing-the-experiments)
- [Repository Structure](#repository-structure)
- [Citation](#citation)

---

## Installation

```bash
pip install pkexshapley
```

The package depends only on `numpy`, `scipy`, `scikit-learn` and `joblib`, and requires Python 3.10 or later.

### From source, with the experiments

To run the demo notebooks and reproduce the paper's experiments, clone the repository and install the
environment with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Majeed7/PKeX-Shapley.git
cd PKeX-Shapley
uv sync              # creates .venv with the package (editable) and all experiment dependencies
uv run pytest        # run the tests
uv run python compare_shapley_bruteforce.py
```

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
| `value_function` | `"observational"` | The cooperative game being explained. `"observational"` is the value function used in the paper, where features outside the coalition are replaced by their empirical kernel expectations. The alternative baseline/masking game is `"masking"` for `RBFLocalExplainer` and `"baseline"` for `MMDExplainer`/`HSICExplainer`. |
| `esp_method` | `"quadratic"` | The algorithm for the elementary symmetric polynomials: `"quadratic"` (scaled recursion, the default), `"chebyshev"`, `"fft"` or `"fft_log"`. All four give the same result up to numerical precision. |
| `esp_kwargs` | `{}` | Extra arguments passed to `pkexshapley.ESPComputer`. |

Other arguments:

- `MMDExplainer`: `gamma` (RBF bandwidth) and `estimation_type` (`"U"` or `"V"` statistic).
- `HSICExplainer`: `gamma_x`, `gamma_y` and `kernel_y`. For classification targets, a delta kernel is used on `y`.

---

## Reproducing the Experiments

After `uv sync`, run each script from the repository root with `uv run python <script>`.

| Script | Experiment | Output |
|---|---|---|
| `compare_shapley_bruteforce.py` | Runtime and accuracy of PKeX-Shapley against brute-force enumeration | `results/` |
| `bench_esp_stability.py` | Numerical stability of the different ESP algorithms | console |
| `localexp_synthesized.py` | Local explanations on synthetic data, compared with KernelSHAP, LIME, MAPLE, GEMFIX and BiShapley | `results/syn/` |
| `localexp_fd.py` | Local explanations on real datasets and the runtime study | `results/fd/` |
| `hypothesis_testing.py`, `hypothesis_testing_replication.py` | Explaining MMD two-sample tests | `results/mmd/` |
| `hsic_fs.py` | HSIC-based feature selection on real datasets | `fs_importance.xlsx` |
| `incremental_addingfeatures.py` | Predictive performance as the top-ranked features are added one at a time | `results/` |

**Data.** Some datasets are downloaded automatically from OpenML or UCI. Others are read from local files
in `data/` (for example `data/breastcancer.csv.gz`, `data/pol.csv.gz` and `data/ionosphere.mat`). The
`data/` and `trained_models/` folders are not tracked in this repository. See
[`utils/real_datasets.py`](https://github.com/Majeed7/PKeX-Shapley/blob/main/utils/real_datasets.py) for the
full list of datasets and the files each one expects.

---

## Repository Structure

```
src/pkexshapley/       # The pip-installable package
  local.py             # ProductKernelLocalExplainer, RBFLocalExplainer
  mmd.py               # MMDExplainer
  hsic.py              # HSICExplainer
  esp.py               # ESPComputer: elementary symmetric polynomial algorithms
tests/                 # pytest suite (fast vs. brute-force Shapley values, ESP agreement)
otherexplainers/       # Baselines used in the experiments: BiShapley, GEMFIX, MAPLE
utils/                 # Dataset loaders, SVM training, synthetic data generators
demo_*.ipynb           # Demo notebooks
*.py                   # Experiment scripts (see above)
pyproject.toml, uv.lock
```

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{pkexshapley,
  title     = {Linear-time Exact Shapley Values for Product-Kernel Methods},
  author    = {TODO},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {TODO}
}
```
