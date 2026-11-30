"""The gallery's theme tokens: every text colour clears 3:1 in both themes, and nothing fades text with opacity.

WHY (2026-11-30): faint text (types with no view yet, the external-link arrow) sat at 1.7-2.5:1 in light and 2.2:1 in
dark, under the 3:1 floor data-ui/tools/theme_check.py holds every viewer to. This pins the tokens without a browser.
"""

from __future__ import annotations

import re
from pathlib import Path

CSS = (Path(__file__).parents[1] / "src/robot_msg_viz/site/static/site.css").read_text(encoding="utf-8")


def _block(selector: str) -> dict[str, str]:
    body = CSS[CSS.index(selector) :]
    body = body[body.index("{") + 1 : body.index("}")]
    return dict(re.findall(r"--([\w-]+):\s*(#[0-9a-fA-F]{3,6})", body))


def _luminance(hex_colour: str) -> float:
    h = hex_colour.lstrip("#")
    h = "".join(c * 2 for c in h) if len(h) == 3 else h
    channels = [int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast(a: str, b: str) -> float:
    lo, hi = sorted((_luminance(a), _luminance(b)))
    return (hi + 0.05) / (lo + 0.05)


def test_text_tokens_clear_3_to_1_in_both_themes():
    for selector in (":root {", ':root[data-theme="dark"] {', ":root:not([data-theme]) {"):
        tokens = _block(selector)
        for text in ("fg", "fg2", "muted", "faint"):
            for ground in ("bg", "bg-soft", "hover"):
                ratio = _contrast(tokens[text], tokens[ground])
                assert ratio >= 3.0, f"{selector} --{text} on --{ground}: {ratio:.2f}:1"


def test_muted_text_is_not_faded_with_opacity():
    for rule in (".ext {", ".sb-group li.off span {"):
        body = CSS[CSS.index(rule) :]
        assert "opacity" not in body[: body.index("}")], rule
    assert ".card.off .thumb, .card.off .card-body" not in CSS
