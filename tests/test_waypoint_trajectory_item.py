"""The WaypointTrajectory view draws the item each grasp closes on as a square of its object_width (2026-12-05)."""

import numpy as np
import rerun as rr

from robot_msg_viz._engine import log
from robot_msg_viz.views import manipulation as m


def test_every_grasp_waypoint_draws_a_square_of_the_items_width(tmp_path):
    trajectory = m.sample_trajectory()
    graspers = [w for w in trajectory.waypoints if w.params.hand.grasp is not None]
    assert len(graspers) == 2
    logged = []
    real = m.item_square
    m.item_square = lambda recording, path, pose, width, colour=m.ITEM: logged.append((path, width)) or real(
        recording, path, pose, width, colour)
    try:
        recording = rr.RecordingStream("item-square-test")
        recording.save(str(tmp_path / "t.rrd"))
        log(trajectory, "pick", recording=recording)
        recording.flush()
    finally:
        m.item_square = real
    assert [w for _, w in logged] == [0.025, 0.025]
    assert all(path.startswith("world/pick/items/") for path, _ in logged)
    assert (tmp_path / "t.rrd").stat().st_size > 0


def test_the_square_is_the_items_width_on_a_side():
    calls = []

    class Spy:
        def log(self, path, *archetypes, static=False):
            calls.append(archetypes)

    from robot_msgs.geometry import Pose

    m.item_square(Spy(), "x", Pose.from_xyz_rpy(0.1, 0.2, 0.3, 0, 0, 0), 0.03)
    strips = next(a for a in calls[0] if isinstance(a, rr.LineStrips3D))
    corners = np.asarray(strips.strips.as_arrow_array().to_pylist()[0])
    assert np.allclose(corners.max(axis=0)[:2] - corners.min(axis=0)[:2], 0.03)
