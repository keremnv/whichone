"""Deprecated alias for :mod:`whichone`, the project's former working name.

Keeps older scripts working: ``import visual_entity_core`` and ``visual_entity_core.<module>``
resolve to the same module objects as ``whichone`` and ``whichone.<module>``.
New code should import ``whichone``.
"""

from __future__ import annotations

import importlib
import pkgutil
import sys

import whichone as _whichone
from whichone import *  # noqa: F403
from whichone import __all__  # noqa: F401

for _info in pkgutil.walk_packages(_whichone.__path__, "whichone."):
    try:
        _module = importlib.import_module(_info.name)
    except ImportError:  # optional extras (mcp, litellm, ultralytics) may be absent
        continue
    sys.modules["visual_entity_core" + _info.name[len("whichone") :]] = _module
