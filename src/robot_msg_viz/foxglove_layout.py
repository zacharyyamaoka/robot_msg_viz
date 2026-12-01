"""Foxglove layout JSON, built from plain nodes: the ONE writer every package uses (stdlib only).

    from robot_msg_viz import foxglove_layout as fl

    page = fl.tabs([("Joints", fl.split("row", [fl.plot("elbow °", ["/servo/state.position.data[2].@degrees"]),
                                                 fl.raw("/events")], shares=[2, 1])),
                    ("Events", fl.state_transitions(["/events.name"]))])
    doc = fl.layout(page)            # {"configById", "layout", "globalVariables", "userNodes", "playbackConfig"}
    assert fl.validate(doc, topics={"/servo/state", "/events"}) == []

Foxglove opens it with Layouts ▸ Import from file… (no CLI flag or foxglove:// parameter loads a layout from a file in
3.6.1; `layoutId` takes only a layout saved in the account). WHY one module here: robot_model_viz (per-level tree pages)
and robot_dashboards (layout spec → Foxglove) both write Foxglove layouts and both depend on robot_msg_viz, while
neither imports the other; agreed between those sessions 2026-11-30, so there is one writer, not two.

Every key below is Foxglove 3.6.1's own (its renderer bundle: the Plot panel defaults, `foxglovePanelTitle`, the
mosaic shape of its default layout, the built-in panel types); `validate` checks the rules its layout tool states.
Nodes are plain dicts; panel ids are deterministic from their content, so the same page writes the same file.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from typing import Any

PANEL_TYPES = frozenset({
    "Markdown", "StateTransitions", "Plot", "TransformTree", "3D", "Image", "Audio", "DiagnosticSummary",
    "DiagnosticStatusPanel", "Indicator", "Gauge", "Teleop", "map", "Parameters", "Publish", "CallService",
    "RawMessages", "RosOut", "Table", "TopicGraph", "SourceInfo", "GlobalVariableSliderPanel", "NodePlayground",
    "Tab", "Stack",
})  # fmt: skip

# Foxglove 3.6.1's Plot panel defaults (renderer bundle), plus the series shape it writes itself
PLOT_DEFAULTS = {
    "showXAxisLabels": True, "showYAxisLabels": True, "showYAxisGridLines": True, "showLegend": True,
    "legendDisplay": "floating", "floatingLegendPosition": "top-left", "showPlotValuesInLegend": False,
    "isSynced": True, "xAxisVal": "timestamp", "xAxisDisplayMethod": "relative", "secondaryAxes": [],
}  # fmt: skip


# ── nodes ──────────────────────────────────────────────────────────────────────────────────────────────────────


def panel(kind: str, config: dict[str, Any] | None = None, title: str | None = None) -> dict[str, Any]:
    """Any Foxglove panel by its type name (PANEL_TYPES) and config; `title` is the panel's own title."""
    config = dict(config or {})
    if title:
        # WHY both keys: Foxglove reads foxglovePanelTitle, Lichtblick (its MPL fork) reads lichtblickPanelTitle
        # (found by robot_model_viz's levels session, 2026-11-30); each ignores the other's
        config["foxglovePanelTitle"] = title
        config["lichtblickPanelTitle"] = title
    return {"panel": kind, "config": config}


def plot(title: str, paths: Sequence[str], labels: Sequence[str] | None = None) -> dict[str, Any]:
    """A time plot of message paths, e.g. `/servo/state.position.data[2].@degrees` (receive time = log time)."""
    labels = list(labels or [])
    series = []
    for k, path in enumerate(paths):
        entry = {"value": path, "enabled": True, "timestampMethod": "receiveTime"}
        if k < len(labels) and labels[k]:
            entry["label"] = labels[k]
        series.append(entry)
    return panel("Plot", {**PLOT_DEFAULTS, "paths": series}, title)


def raw(topic: str, title: str | None = None) -> dict[str, Any]:
    return panel("RawMessages", {"topicPath": topic, "diffEnabled": False, "diffMethod": "custom", "diffTopicPath": "",
                                 "showFullMessageForDiff": False, "expansion": "all"}, title or topic)  # fmt: skip


def state_transitions(paths: Sequence[str], title: str | None = None) -> dict[str, Any]:
    return panel("StateTransitions", {"isSynced": True, "paths": [{"value": p, "timestampMethod": "receiveTime"}
                                                                  for p in paths]}, title)  # fmt: skip


def markdown(text: str, title: str | None = None) -> dict[str, Any]:
    return panel("Markdown", {"markdown": text}, title)


def image(topic: str, title: str | None = None) -> dict[str, Any]:
    return panel("Image", {"imageMode": {"imageTopic": topic}}, title or topic)


def three_d(title: str | None = None) -> dict[str, Any]:
    return panel("3D", {}, title)


def split(direction: str, children: Sequence[dict[str, Any]], shares: Sequence[float] | None = None) -> dict[str, Any]:
    """Side by side ("row") or stacked ("column"); n children, relative `shares` (default equal)."""
    if direction not in ("row", "column"):
        raise ValueError(f"direction {direction!r} is not row or column")
    children = list(children)
    if not children:
        raise ValueError("a split needs at least one child")
    shares = list(shares or [1.0] * len(children))
    if len(shares) != len(children) or any(s <= 0 for s in shares):
        raise ValueError("shares: one positive number per child")
    return {"split": direction, "children": children, "shares": shares}


def tabs(pages: Iterable[tuple[str, dict[str, Any]]], active: int = 0) -> dict[str, Any]:
    pages = list(pages)
    if not pages:
        raise ValueError("tabs need at least one page")
    return {"tabs": pages, "active": active}


# ── writing ────────────────────────────────────────────────────────────────────────────────────────────────────


class _Writer:
    def __init__(self) -> None:
        self.config: dict[str, Any] = {}

    def _id(self, kind: str, config: dict[str, Any]) -> str:
        seed = json.dumps(config, sort_keys=True)
        for n in range(10_000):
            pid = f"{kind}!{hashlib.sha1(f'{seed}:{n}'.encode()).hexdigest()[:8]}"
            if pid not in self.config:
                return pid
        raise RuntimeError("panel id space exhausted")

    def write(self, node: dict[str, Any]) -> Any:
        if "panel" in node:
            pid = self._id(node["panel"], node["config"])
            self.config[pid] = node["config"]
            return pid
        if "split" in node:
            return self._mosaic([self.write(c) for c in node["children"]], node["split"], node["shares"])
        if "tabs" in node:
            config = {"activeTabIdx": node.get("active", 0),
                      "tabs": [{"title": title, "layout": self.write(child)} for title, child in node["tabs"]]}
            pid = self._id("Tab", config)
            self.config[pid] = config
            return pid
        raise TypeError(f"not a foxglove_layout node: {sorted(node)}")

    @classmethod
    def _mosaic(cls, children: list[Any], direction: str, shares: list[float]) -> Any:
        """n children -> Foxglove's binary mosaic; each split's percentage keeps the shares on either side."""
        if len(children) == 1:
            return children[0]
        first, rest = shares[0], sum(shares[1:])
        return {"first": children[0], "second": cls._mosaic(children[1:], direction, shares[1:]),
                "direction": direction, "splitPercentage": round(100.0 * first / (first + rest), 2)}


def layout(root: dict[str, Any], *, speed: float = 1.0) -> dict[str, Any]:
    """The layout document Foxglove imports (Layouts ▸ Import from file…)."""
    writer = _Writer()
    tree = writer.write(root)
    return {"configById": writer.config, "globalVariables": {}, "userNodes": {}, "playbackConfig": {"speed": speed},
            "layout": tree}


def dumps(root: dict[str, Any], **options: Any) -> str:
    return json.dumps(layout(root, **options), indent=2)


# ── validation (sign-in free): Foxglove's own layout rules ─────────────────────────────────────────────────────

_PATH = re.compile(r"^/[A-Za-z0-9_/]+(\.[A-Za-z_][A-Za-z0-9_]*(\[\d+\])?)+(\.@[a-z]+(\([^)]*\))?)?$")
_TOPIC = re.compile(r"^/[A-Za-z0-9_/]+$")


def validate(doc: dict[str, Any], topics: set[str] | None = None) -> list[str]:
    """Problems with a layout document; empty = Foxglove 3.6.1 loads it as laid out.

    A leaf without a config, a config no leaf uses, a panel type 3.6.1 lacks, a bad Tab, a split percentage outside
    (0, 100), a message path that does not parse, or (given `topics`) one naming a topic the data lacks."""
    problems: list[str] = []
    configs = doc.get("configById")
    if not isinstance(configs, dict) or "layout" not in doc:
        return ["needs configById and layout"]
    used: set[str] = set()

    def leaves(tree: Any, where: str) -> None:
        if isinstance(tree, str):
            used.add(tree)
            kind = tree.split("!", 1)[0]
            if "!" not in tree or kind not in PANEL_TYPES:
                problems.append(f"{where}: {tree!r} is not a 3.6.1 panel id")
            if tree not in configs:
                problems.append(f"{where}: {tree} has no config")
                return
            if kind == "Tab":
                pages = configs[tree].get("tabs")
                if not isinstance(pages, list) or not pages:
                    problems.append(f"{tree}: Tab without tabs")
                    return
                for k, page in enumerate(pages):
                    if not isinstance(page, dict) or "title" not in page or "layout" not in page:
                        problems.append(f"{tree}: tab {k} needs title and layout")
                    else:
                        leaves(page["layout"], f"{tree}/{page['title']}")
            return
        if not isinstance(tree, dict) or {"first", "second", "direction"} - set(tree):
            problems.append(f"{where}: a split needs first, second, direction")
            return
        if tree["direction"] not in ("row", "column"):
            problems.append(f"{where}: direction {tree['direction']!r}")
        pct = tree.get("splitPercentage", 50)
        if not 0 < float(pct) < 100:
            problems.append(f"{where}: splitPercentage {pct}")
        leaves(tree["first"], where + ".first")
        leaves(tree["second"], where + ".second")

    leaves(doc["layout"], "layout")
    for orphan in sorted(set(configs) - used):
        problems.append(f"{orphan}: config not in the layout")
    for pid, config in configs.items():
        if not isinstance(config, dict):
            continue
        if pid.startswith("RawMessages!"):
            checks = [(config.get("topicPath", ""), _TOPIC)]
        elif pid.startswith("Image!"):
            checks = [((config.get("imageMode") or {}).get("imageTopic", ""), _TOPIC)]
        else:
            checks = [(p.get("value", ""), _PATH) for p in config.get("paths", []) if isinstance(p, dict)]
        for path, pattern in checks:
            if not pattern.match(path or ""):
                problems.append(f"{pid}: path {path!r} does not parse")
            elif topics is not None and path.split(".", 1)[0] not in topics:
                problems.append(f"{pid}: topic {path.split('.', 1)[0]} is not in the data")
    return problems


__all__ = ["PANEL_TYPES", "PLOT_DEFAULTS", "dumps", "image", "layout", "markdown", "panel", "plot", "raw", "split",
           "state_transitions", "tabs", "three_d", "validate"]
