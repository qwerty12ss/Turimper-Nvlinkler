"""Incremental text for the one-user-message Tekken V15 profile only."""

import hashlib
import re

# The exact pretokenizer used by the preview. In this pattern a space
# between two ordinary letters always starts a new regex match. In
# particular we never split a run of numbers (grouped from the right).
PATTERN = "0305512d98da83b06fc2e2373d1608122f5ffcd4dd22a97ba3230fc6905cdee9"
SAFE = re.compile(r"(?<=[a-zA-Zа-яА-ЯёЁ]) (?=[a-zA-Zа-яА-ЯёЁ])")


def tail_ids(session, key, prefix):
    old, effort = prefix.request
    text, requested = key
    if requested != effort or len(old) < 8192:
        return None
    b = session.tok.instruct_tokenizer
    if type(b).__name__ != "InstructTokenizerV15":
        return None
    pattern = getattr(getattr(b.tokenizer, "_model", None), "_pat_str", "")
    if (
        not isinstance(pattern, str)
        or hashlib.sha256(pattern.encode()).hexdigest() != PATTERN
    ):
        return None
    # Limit work on edits. Conservative fallback covers long runs without
    # a boundary, templates with a different header and earlier changes.
    end = min(len(old), len(text))
    if end < 8192 or len(old) - end > 2048:
        return None
    start = end - 2048
    if not text.startswith(old[:start]):
        return None
    boundary = start
    while boundary < end and text[boundary] == old[boundary]:
        boundary += 1
    cut = None
    for hit in SAFE.finditer(old, max(0, boundary - 512), boundary):
        cut = hit.start()
    if cut is None:
        return None
    left = session.encode(old[cut:], effort)
    right = session.encode(text[cut:], effort)
    try:
        n = left.index(b.BEGIN_INST) + 1
    except ValueError:
        return None
    if (
        left[:n] != prefix.ids[:n]
        or left[:n] != right[:n]
        or left[-1] != b.END_INST
        or right[-1] != b.END_INST
    ):
        return None
    pos = len(prefix.ids) - (len(left) - n)
    if pos < n or prefix.ids[pos:] != left[n:]:
        return None
    return prefix.ids[:pos] + right[n:]
