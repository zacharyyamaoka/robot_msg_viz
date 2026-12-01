"""robot_msg_viz.foxglove_layout: the one Foxglove layout writer (robot_model_viz and robot_dashboards both import it)."""

from __future__ import annotations

import copy
import json

import pytest

from robot_msg_viz import foxglove_layout as fl


def _page():
    return fl.tabs([
        ("Joints", fl.split("row", [fl.plot("elbow °", ["/servo/state.position.data[2].@degrees",
                                                        "/servo/command.position.data[2].@degrees"],
                                            ["measured", "command"]),
                                    fl.plot("wrist °", ["/servo/state.position.data[3].@degrees"]),
                                    fl.raw("/events")], shares=[2, 2, 1])),
        ("Events", fl.split("column", [fl.state_transitions(["/events.name"], "Events"), fl.markdown("# Notes")])),
    ])  # fmt: skip


def test_the_document_has_foxglove_3_6_1_keys_and_a_binary_mosaic():
    doc = fl.layout(_page())
    assert set(doc) == {"configById", "layout", "globalVariables", "userNodes", "playbackConfig"}
    tab = doc["configById"][doc["layout"]]
    assert doc["layout"].startswith("Tab!") and [t["title"] for t in tab["tabs"]] == ["Joints", "Events"]
    joints = tab["tabs"][0]["layout"]
    assert joints["direction"] == "row" and joints["splitPercentage"] == 40.0  # 2 of 2+2+1
    assert joints["second"]["splitPercentage"] == pytest.approx(66.67)  # 2 of 2+1
    plot_id = joints["first"]
    plot = doc["configById"][plot_id]
    assert plot_id.startswith("Plot!") and plot["foxglovePanelTitle"] == plot["lichtblickPanelTitle"] == "elbow °"
    assert plot["paths"][0] == {"value": "/servo/state.position.data[2].@degrees", "enabled": True,
                                "timestampMethod": "receiveTime", "label": "measured"}
    assert plot["xAxisVal"] == "timestamp" and plot["legendDisplay"] == "floating"
    assert fl.validate(doc, {"/servo/state", "/servo/command", "/events"}) == []


def test_the_same_page_writes_the_same_file():
    assert fl.dumps(_page()) == fl.dumps(_page())
    json.loads(fl.dumps(_page()))


def test_validate_fails_on_each_rule():
    doc = fl.layout(_page())
    orphan = copy.deepcopy(doc)
    orphan["configById"]["Plot!deadbeef"] = {"paths": []}
    assert any("not in the layout" in p for p in fl.validate(orphan))
    missing = copy.deepcopy(doc)
    leaf = missing["configById"][missing["layout"]]["tabs"][0]["layout"]["first"]
    del missing["configById"][leaf]
    assert any("has no config" in p for p in fl.validate(missing))
    bad_tab = copy.deepcopy(doc)
    bad_tab["configById"][bad_tab["layout"]]["tabs"] = []
    assert any("Tab without tabs" in p for p in fl.validate(bad_tab))
    bad_pct = copy.deepcopy(doc)
    bad_pct["configById"][bad_pct["layout"]]["tabs"][0]["layout"]["splitPercentage"] = 100
    assert any("splitPercentage" in p for p in fl.validate(bad_pct))
    bad_type = copy.deepcopy(doc)
    bad_type["configById"]["Gizmo!1"] = {}
    bad_type["configById"][bad_type["layout"]]["tabs"][1]["layout"]["second"] = "Gizmo!1"
    assert any("not a 3.6.1 panel id" in p for p in fl.validate(bad_type))
    bad_path = copy.deepcopy(doc)
    bad_path["configById"][leaf]["paths"][0]["value"] = "servo state position"
    assert any("does not parse" in p for p in fl.validate(bad_path))
    assert any("not in the data" in p for p in fl.validate(doc, {"/servo/state"}))
    assert fl.validate({"layout": "x"}) == ["needs configById and layout"]


def test_builders_refuse_what_foxglove_cannot_lay_out():
    with pytest.raises(ValueError):
        fl.split("diagonal", [fl.three_d()])
    with pytest.raises(ValueError):
        fl.split("row", [])
    with pytest.raises(ValueError):
        fl.split("row", [fl.three_d(), fl.three_d()], shares=[1])
    with pytest.raises(ValueError):
        fl.tabs([])
    with pytest.raises(TypeError):
        fl.layout({"nope": 1})
