"""Compatibility facade for ``axonal_principal_skeleton.extraction``.

The maintained implementation lives in the project package.  These thin
modules preserve the shorter ``src/extraction`` import path used by the task
brief without duplicating algorithm code.
"""

from axonal_principal_skeleton.extraction import *  # noqa: F401,F403
from axonal_principal_skeleton.extraction import __all__ as __all__  # noqa: F401
