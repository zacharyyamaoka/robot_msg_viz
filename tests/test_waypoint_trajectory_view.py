"""WaypointTrajectory's own view (robot_msgs 070a8cc): the WaypointAction view's table, frames, raw message and grippers, drawn
from the nested params themselves, so a trajectory the flat message cannot hold still draws.

Failing-first (2026-12-05): the view went through `trajectory.to_action()`, which refuses hand angles without arm ones (the
five-bar claw), per-waypoint joint limits, tolerances, impedance and a `hand.grasp` - so the view raised on exactly the
trajectories it was added for, and its table said `motion` joint/line where the message now says `shape` PTP/LIN.
"""

from __future__ import annotations

import json
import math

import rerun as rr
import rerun.blueprint as rrb
from robot_msgs.geometry import PoseStamped
from robot_msgs.std import Header
from robot_msgs.trajectory import (
    ArmParams,
    GraspParams,
    HandParams,
    JointImpedance,
    JointLimits,
    PathParams,
    PathTolerance,
    PointParams,
    Waypoint,
    WaypointParams,
    WaypointTrajectory,
    WaypointTrajectoryParams,
)

import robot_msg_viz as viz
from robot_msg_viz._engine import log
from test_waypoint_action_view import Spy, text_of


def at(x, y, z, yaw=0.0):
    return PoseStamped(Header(0.0, "base"), PoseStamped.from_xyz_rpy(x, y, z, math.pi, 0, yaw).pose)


def five_bar() -> WaypointTrajectory:
    """What the flat WaypointAction cannot hold: a claw angle before the arm's, a slow segment's own limits, a soft close."""
    slow = JointLimits(joint_names=("j1", "j2"), max_velocity=[0.5, 0.5])
    return WaypointTrajectory(
        params=WaypointTrajectoryParams(arm_joints=("j1", "j2"), hand_joints=("claw",), sync_target="close"),
        waypoints=(
            Waypoint(at(0.30, 0.0, 0.30), WaypointParams(label="start", type="start")),
            Waypoint(at(0.40, 0.0, 0.10), WaypointParams(
                label="approach", type="approach", arm=ArmParams(joint_angles=(0.1, -0.2)),
                hand=HandParams(width=0.04, joint_angles=(0.5,), grasp=GraspParams.for_item(0.025, approach_angle=1.0)),
                path=PathParams(shape="PTP"))),
            Waypoint(at(0.40, 0.0, 0.02), WaypointParams(
                label="close", type="close", point=PointParams().set_sync(0.1, (1, 0, 0)),
                arm=ArmParams(joint_limits=slow, tol=PathTolerance(path_tol=0.01, goal_tol=0.002),
                              joint_impedance=JointImpedance(kp_scale=(0.4, 0.4), kd_scale=(1.0, 1.0))),
                hand=HandParams(width=0.0, max_effort=20.0, joint_angles=(0.2,), grasp=GraspParams.for_item(0.025)),
                path=PathParams(shape="LIN", n_interpolation_points=3))),
            Waypoint(at(0.40, 0.0, 0.15), WaypointParams(
                label="lift", type="lift", point=PointParams(sync_at_target_time=True), path=PathParams(shape="LIN"))),
        ),
    )  # fmt: skip


def logged(trajectory: WaypointTrajectory, name: str = "pick") -> Spy:
    spy = Spy()
    log(trajectory, name, recording=spy)
    return spy


def test_a_trajectory_the_flat_message_cannot_hold_still_draws():
    trajectory = five_bar()
    spy = logged(trajectory)
    for i, w in enumerate(trajectory.waypoints):
        assert [row for row in spy.at(f"world/pick/{i}_") if row[0].count("/") == 2], f"waypoint {i} has no frame"
    jaws = [row for row in spy.at("world/pick/grippers/") if any(isinstance(a, rr.LineStrips3D) for a in row[1])]
    assert len(jaws) == 3, "a gripper at every waypoint from the first width on"
    items = [row for row in spy.at("world/pick/items/") if any(isinstance(a, rr.LineStrips3D) for a in row[1])]
    assert len(items) == 2, "the item at each waypoint whose hand carries a GraspParams"
    assert spy.at("world/pick/target_velocity"), "the moving target's arrow, from point.sync_velocity"


def test_the_table_says_shape_and_shows_every_nested_param():
    trajectory = five_bar()
    table = text_of(logged(trajectory).at("notes/pick")[0][1])
    head = [cell.strip() for cell in table.splitlines()[0].strip("|").split("|")]
    # WHY label + type (Zach, 2026-12-05): "the label is the human-readable thing, the type is the semantic meaning"
    assert head[1:3] == ["label", "type"], head
    for header in ("shape", "x (mm)", "rx (deg)", "jaw (mm)", "item (mm)", "approach angle", "effort (N)", "to get here (s)",
                   "sleep (s)", "blend (mm)", "max speed (m/s)", "moving target (m/s)", "tol path/goal", "kp/kd scale",
                   "own limits"):
        assert header in head, (header, head)
    assert head[-2].startswith("arm joints (deg)") and head[-1].startswith("hand joints (deg)"), head
    assert "motion" not in head
    rows = {cells[1].strip(): cells for cells in (line.strip("|").split("|") for line in table.splitlines()[2:] if line.startswith("|"))}
    shape = head.index("shape")
    assert [rows[n][shape].strip() for n in ("start", "approach", "close", "lift")] == ["", "PTP", "LIN", "LIN"]
    assert rows["close"][head.index("item (mm)")].strip() == "25.0"
    assert rows["approach"][head.index("approach angle")].strip() == "1"
    assert rows["close"][head.index("tol path/goal")].strip() == "0.57 / 0.11 deg"  # WHY degrees: angles shown to Zach in degrees, never rad
    assert rows["close"][head.index("kp/kd scale")].strip() == "0.4, 0.4 / 1, 1"
    assert rows["close"][head.index("own limits")].strip() == "yes"
    assert rows["close"][-1].strip() == f"{math.degrees(0.2):.1f}"  # the claw's angle with no arm angles beside it


def test_hover_values_carry_the_shape():
    spy = logged(five_bar())
    hovers = [a for _, row in spy.at("world/pick/2_close") for a in row if isinstance(a, rr.AnyValues)]
    assert hovers
    names = {str(c.component_descriptor()) for c in hovers[0].as_component_batches()}
    assert any("shape" in str(n) for n in names), names
    assert not any("motion" in str(n) for n in names), names


def test_the_raw_message_is_the_trajectory_losslessly():
    trajectory = five_bar()
    text = text_of(logged(trajectory).at("notes/pick_message")[0][1])
    body = text.split("\n", 1)[1].rsplit("```", 1)[0]
    assert WaypointTrajectory.from_dict(json.loads(body)) == trajectory


def test_the_view_and_its_gallery_sample():
    view = viz.view_for(WaypointTrajectory)
    sample = view.sample()
    assert any(w.params.hand.grasp is not None for w in sample.waypoints)
    assert any(w.params.path.shape for w in sample.waypoints)
    views = view.views("pick")
    assert any(isinstance(v, rrb.TextDocumentView) and str(v.origin) == "/notes/pick" for v in views)
    assert any(isinstance(v, rrb.Spatial3DView) for v in views)
    logged(sample)
