"""PKeX-Shapley: amortized linear-time exact Shapley values for product-kernel methods.

Computes exact Shapley values for predictions of product-kernel models
(SVM/SVR, Gaussian processes, kernel ridge regression) and for kernel
statistics (MMD, HSIC), in amortized linear time per feature.

Reference:
    M. Mohammadi, S. L. Chau, K. Muandet. "Amortized Linear-time Exact Shapley Value for Product-Kernel Methods."
    NeurIPS 2026. https://neurips.cc/virtual/2026/loc/paris/poster/149276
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
