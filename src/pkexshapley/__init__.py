"""PKeX-Shapley: exact Shapley values for product-kernel methods.

Computes exact Shapley values for predictions of product-kernel models
(SVM/SVR, Gaussian processes, kernel ridge regression) and for kernel
statistics (MMD, HSIC), in time polynomial in the number of features.
"""

from .esp import ESPComputer
from .hsic import HSICExplainer
from .local import ProductKernelLocalExplainer, RBFLocalExplainer
from .mmd import MMDExplainer

__version__ = "0.1.0"

__all__ = [
    "ESPComputer",
    "HSICExplainer",
    "MMDExplainer",
    "ProductKernelLocalExplainer",
    "RBFLocalExplainer",
    "__version__",
]
