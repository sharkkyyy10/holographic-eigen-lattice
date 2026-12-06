"""Build-time switches.

``MOONSHOT`` controls whether the "hear the shape" commands are listed by default. It is on, because
its acceptance checks pass (see tests/test_fingerprint.py); set ``MOONSHOT=0`` to hide them. The
tests run either way.
"""

from __future__ import annotations

import os

MOONSHOT = os.environ.get("MOONSHOT", "1") == "1"
