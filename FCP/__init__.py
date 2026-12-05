"""FCP: a fast conservative particle method for the free-space Landau equation."""
from .cayley import cayley, drift_lift
from .diagnostics import check_operator
from .ewald.tuning import choose_parameters, cloud_model, error_bound
from .lanczos import BUDGET, LANCZOS, sample
from .noise import standard_normal
from .pair import MaxwellMoments, PairOperator
from .solvers import FullCayley

__version__ = '1.0.0'
__all__ = ['FullCayley', 'PairOperator', 'MaxwellMoments', 'drift_lift', 'cayley', 'sample', 'LANCZOS', 'BUDGET',
           'standard_normal', 'check_operator', 'choose_parameters', 'cloud_model', 'error_bound']
