"""WaypointAction's stock view shows the whole request, not just its path (Zach, 2026-12-04).

His words: "a standard viz message for a waypoint trajectory ... It should show the cartesian points and path connecting them, and
a table with all of the other parameters associated with each waypoint, or show them on hover if supported. Also a toggle to show
the gripper at each waypoint with its opening size." His bam_msgs GraspPath drew Path + a gripper per waypoint at its width.

Failing-first (2026-12-04): before this, the view drew the path and jaws under each tool frame (no table, no hover values, the jaws
not one toggleable subtree), and a generated trajectory had no documented way onto the same scene.
"""

from __future__ import annotations

import json
import math

import rerun as rr
import rerun.blueprint as rrb
from robot_msgs.geometry import Pose
from robot_msgs.manipulation import Waypoint, WaypointAction
from robot_msgs.std import Header
from robot_msgs.trajectory import PoseTrajectory

import robot_msg_viz as viz
from robot_msg_viz._engine import log


class Spy:
    """A recording that keeps what was logged: (path, archetypes)."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, tuple]] = []

    def log(self, path, *archetypes, static=False, **_):
        self.rows.append((str(path).lstrip("/"), archetypes))

    def __getattr__(self, name):  # anything else the logger may touch (set_time, send_blueprint): a no-op
        return lambda *a, **k: None

    def at(self, prefix: str) -> list[tuple[str, tuple]]:
        return [row for row in self.rows if row[0].startswith(prefix)]


def logged(action: WaypointAction, name: str = "pick") -> Spy:
    spy = Spy()
    log(action, name, recording=spy)
    return spy


def text_of(archetypes) -> str:
    out = []
    for archetype in archetypes:
        if isinstance(archetype, rr.TextDocument):
            out.append(str(archetype.text.as_arrow_array()[0]))
    return "\n".join(out)


def sample() -> WaypointAction:
    return viz.view_for(WaypointAction).sample()


def test_the_table_lists_every_waypoint_with_its_parameters():
    action = sample()
    spy = logged(action)
    notes = spy.at("notes/pick")
    assert notes, "no table under /notes/pick"
    table = text_of(notes[0][1])
    for i, w in enumerate(action.waypoints):
        assert f"| {i} | {w.name}" in table
    for header in ("jaw (mm)", "x (mm)", "motion", "max speed", "to get here (s)", "dwell (s)", "blend (mm)", "joints (deg)"):
        assert header in table, header
    close = action["close"]
    assert f"{close.gripper_width * 1e3:.1f}" in table
    assert any(w.joints for w in action.waypoints), "the gallery sample should show joint targets"
    first = next(w for w in action.waypoints if w.joints)
    assert f"{math.degrees(first.joints[0]):.1f}" in table


def test_the_table_view_is_part_of_the_layout():
    views = viz.view_for(WaypointAction).views("pick")
    assert any(isinstance(v, rrb.TextDocumentView) and str(v.origin) == "/notes/pick" for v in views)
    assert any(isinstance(v, rrb.Spatial3DView) for v in views)


def test_each_waypoint_is_a_hoverable_frame_with_no_ball():
    # Zach 2026-12-05: "remove the balls ... a 6-DOF transform frame only", hover on the frame itself
    action = sample()
    spy = logged(action)
    for i, w in enumerate(action.waypoints):
        rows = [row for row in spy.at(f"world/pick/{i}_") if row[0].count("/") == 2]
        assert rows, f"waypoint {i} has no frame"
        archetypes = [a for _, row in rows for a in row]
        kinds = {type(a).__name__ for a in archetypes}
        assert {"Transform3D", "Arrows3D", "AnyValues"} <= kinds, kinds
        arrows = next(a for a in archetypes if isinstance(a, rr.Arrows3D))
        vectors = arrows.vectors.as_arrow_array().to_pylist()
        assert len(vectors) == 3
        lengths = [math.dist((0, 0, 0), v) for v in vectors]
        assert all(0.030 <= length <= 0.040 for length in lengths), lengths
        colours = [c for c in arrows.colors.as_arrow_array().to_pylist()]
        rgb = [((c >> 24) & 255, (c >> 16) & 255, (c >> 8) & 255) for c in colours]
        assert [max(range(3), key=lambda k: c[k]) for c in rgb] == [0, 1, 2], rgb  # x red, y green, z blue
    for path, archetypes in spy.at("world/pick/"):
        for archetype in archetypes:
            if isinstance(archetype, rr.Points3D) and archetype.radii is not None:
                radii = archetype.radii.as_arrow_array().to_pylist()
                assert all(r <= 0.0 for r in radii), f"a ball at {path}: {radii}"


def test_the_table_has_rx_ry_rz_in_degrees_after_xyz_and_joints_last():
    action = sample()
    table = text_of(logged(action).at("notes/pick")[0][1])
    head = [cell.strip() for cell in table.splitlines()[0].strip("|").split("|")]
    z = head.index("z (mm)")
    assert head[z + 1:z + 4] == ["rx (deg)", "ry (deg)", "rz (deg)"], head
    assert head[-1].startswith("joints (deg)"), head
    first = table.splitlines()[2]
    roll, pitch, yaw = (math.degrees(a) for a in action.waypoints[0].pose.orientation.to_euler())
    cells = [cell.strip().replace("−", "-") for cell in first.strip("|").split("|")]
    assert [float(c) for c in cells[z + 1:z + 4]] == [round(roll, 1), round(pitch, 1), round(yaw, 1)], cells


def test_the_raw_message_sits_beside_the_table():
    action = sample()
    spy = logged(action)
    raw = spy.at("notes/pick_message")
    assert raw, "no raw message under /notes/pick_message"
    text = text_of(raw[0][1])
    body = text.split("\n", 1)[1].rsplit("```", 1)[0]
    assert WaypointAction.from_dict(json.loads(body)) == action, "the raw message must be the whole message, losslessly"
    for w in action.waypoints:
        assert f'"name": "{w.name}"' in text  # every waypoint, not the repr's first three and "… 8 more"
    views = viz.view_for(WaypointAction).views("pick")
    assert any(isinstance(v, rrb.TextDocumentView) and str(v.origin) == "/notes/pick_message" for v in views)


def test_the_grippers_are_one_subtree_with_a_jaw_per_width():
    action = sample()
    spy = logged(action)
    widths = [w for w in action.waypoints if w.gripper_width is not None]
    jaws = [row for row in spy.at("world/pick/grippers/") if any(isinstance(a, rr.LineStrips3D) for a in row[1])]
    assert len(jaws) == len(action.waypoints), "a gripper at EVERY waypoint, at the width it holds there"
    assert widths and not spy.at("world/pick/0_start/jaws")  # no jaws left outside the toggleable subtree


def test_a_held_width_carries_forward_to_later_waypoints():
    # Waypoint.gripper_width None keeps the previous one: the gripper drawn there is the held width, not missing
    action = WaypointAction(header=Header(frame_id="world"), waypoints=(
        Waypoint(name="a", pose=Pose.from_xyz_rpy(0.3, 0, 0.2, math.pi, 0, 0), gripper_width=0.07),
        Waypoint(name="b", pose=Pose.from_xyz_rpy(0.3, 0, 0.1, math.pi, 0, 0)),
    ))
    spy = logged(action)
    assert spy.at("world/pick/grippers/1_b")


def test_a_generated_trajectory_overlays_on_the_same_scene(tmp_path):
    action = sample()
    points = [w.pose for w in action.waypoints]
    generated = PoseTrajectory(t=list(range(len(points))), positions=[p.position.as_array() for p in points],
                               orientations=[[p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w] for p in points],
                               header=Header(frame_id="world"))
    path = viz.save(tmp_path / "pick.rrd", waypoints=action, generated=generated)
    assert path.exists() and path.stat().st_size > 0
    blueprint_views = viz.blueprint(waypoints=action, generated=generated)
    assert blueprint_views is not None
