"""Runtime compatibility shims for vendor-forked dependencies.

verl parses ``vllm.__version__`` with packaging. Vendor builds such as
``0.20.2.AIBoostxLM+v3.20.2`` are not PEP 440 and crash worker init.
"""

from __future__ import annotations

import logging
import re

from packaging.version import InvalidVersion, Version

logger = logging.getLogger(__name__)

_PEP440_PREFIX = re.compile(r"^(\d+\.\d+\.\d+)")


def sanitize_vendor_versions() -> None:
    """Rewrite non-PEP 440 ``vllm.__version__`` to its numeric prefix."""
    _sanitize_module_version("vllm")


def _sanitize_module_version(mod_name: str) -> None:
    try:
        mod = __import__(mod_name)
    except ImportError:
        return
    raw = getattr(mod, "__version__", "") or ""
    try:
        Version(raw)
        return
    except InvalidVersion:
        pass
    match = _PEP440_PREFIX.match(str(raw))
    if not match:
        logger.warning("Cannot sanitize %s.__version__=%r", mod_name, raw)
        return
    cleaned = match.group(1)
    logger.warning(
        "Sanitized %s.__version__ %r -> %r (vendor suffix is not PEP 440)",
        mod_name,
        raw,
        cleaned,
    )
    mod.__version__ = cleaned
