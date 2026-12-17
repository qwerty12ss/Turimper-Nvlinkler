"""Private H13 probe. Copy to E, call install() on both ranks in d7.prepare."""
from pathlib import Path
import runpy

_SOURCE = Path(__file__).resolve().parent / 'trace13.py'
_cleanup = None

def install():
    global _cleanup
    if _cleanup is not None:
        _cleanup()
        _cleanup = None
    marker = Path(__file__).resolve().parent / '.apc13-current'
    if not marker.is_file():
        return
    out = Path(marker.read_text().strip())
    if not (out / 'trace').is_file():
        return
    _cleanup = runpy.run_path(str(_SOURCE))['attach'](out)
