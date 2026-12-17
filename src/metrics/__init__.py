"""Compatibility facade for ``axonal_principal_skeleton.metrics``.

The implementation lives in the project package.  These thin modules preserve
the short ``metrics/...`` import path without duplicating code.
"""

from axonal_principal_skeleton.metrics import *  # noqa: F401,F403
from axonal_principal_skeleton.metrics import __all__ as __all__  # noqa: F401
