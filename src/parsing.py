"""Reading the integer answer from a model reply (used by every later step)."""

from __future__ import annotations

import re

# Parse labels, from the requested format to the loosest fallback.
# "final_tag" and "final_line" both come from the requested Final: line.
FORMAT_PARSES = {"final_tag", "final_line"}

_FINAL_TAG = re.compile(r"Final:\s*\**\s*\$?\s*(-?\d+)", re.IGNORECASE)
_FINAL_LINE = re.compile(r"Final:[^\n]*", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\{\s*\$?\s*(-?\d+)\s*\}")
_INT = re.compile(r"-?\d+")


def parse_answer(text: str) -> tuple[int | None, str]:
    """Return (integer, how it was found).

    final_tag  - "Final: 12", also "Final: **12**" or "Final: $12"
    final_line - a Final: line with words before the number, e.g. "Final: Ava has 9 apples left."
    boxed      - the last \\boxed{12}
    last_int   - the last integer anywhere in the completion
    fail       - no integer at all
    """
    tagged = list(_FINAL_TAG.finditer(text))
    if tagged:
        return int(tagged[-1].group(1)), "final_tag"
    for line in reversed(_FINAL_LINE.findall(text)):
        nums = _INT.findall(line)
        if nums:
            return int(nums[0]), "final_line"
    boxed = list(_BOXED.finditer(text))
    if boxed:
        return int(boxed[-1].group(1)), "boxed"
    nums = _INT.findall(text)
    if nums:
        return int(nums[-1]), "last_int"
    return None, "fail"
