"""Rebind a running experimental worker to the same fixed per-row RMS as the new build."""
import decode.propose as prop
import importlib
old_rms=prop.rms
importlib.reload(prop)
assert prop.rms is not old_rms
