"""Dense-cache capacity of the run (rows), set from LEAN_CAP."""
from __future__ import annotations

import os

from pinpoint.engine import engine_run as pir

CAP = int(os.environ.get("LEAN_CAP", str(1048576 + 2048)))
pir.CAP_D = CAP
