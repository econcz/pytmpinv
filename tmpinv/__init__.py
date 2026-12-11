"""pytmpinv: see README.md.

The same estimator is available in R (rtmpinv), Julia (TMPinv.jl), MATLAB
(mtmpinv, mtmpinvl2) and Stata (tmpinv, tmpinvl2).
"""

__version__ = "5.1.2"

from .tmpinv import tmpinv

__all__ = [
    "tmpinv",
    "__version__"
]
