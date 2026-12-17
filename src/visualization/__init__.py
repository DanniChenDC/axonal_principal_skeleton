"""Compatibility facade for ``axonal_principal_skeleton.visualization``.

The maintained implementation lives in the project package.  These thin
modules preserve the short ``visualization/...`` path used by the step-5 task
brief without duplicating code.
"""

from axonal_principal_skeleton.visualization import *  # noqa: F401,F403
from axonal_principal_skeleton.visualization import __all__ as __all__  # noqa: F401
