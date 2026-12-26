"""Public-view PP45 players with explicit win, net and balanced objectives."""
from pathlib import Path
import sys

# The frozen experiment archive keeps its original package layout.
_ARCHIVE = Path(__file__).resolve().parents[2] / "projects" / "pp45"
if str(_ARCHIVE) not in sys.path:
    sys.path.insert(0, str(_ARCHIVE))

from .objectives import ActionValue, Report, make_player, solve

__all__ = ["ActionValue", "Report", "make_player", "solve"]
