import numpy as np
import pybullet as p
import pytest

from aerorl.racing.gates import CF2X_CLEARANCE, Gate


def test_yaw_frame_and_coordinate_transform():
    gate = Gate("east", [3, 4, 1], yaw=np.pi / 2, width=1.0, height=0.8)
    np.testing.assert_allclose(gate.normal, [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(np.cross(gate.normal, gate.horizontal), gate.vertical)
    np.testing.assert_allclose(gate.local([2.75, 3.8, 1.3]), [-0.2, 0.25, 0.3])
    assert gate.clearance([2.75, 4, 1.3]) == pytest.approx(0.1)


def test_native_frame_collision_leaves_opening_clear():
    client = p.connect(p.DIRECT)
    try:
        gate = Gate("rotated", [0, 0, 1.5], yaw=np.pi / 2)
        frame = gate.spawn(client)
        assert len(frame) == 4
        assert p.rayTest([0, -1, 1.5], [0, 1, 1.5], physicsClientId=client)[0][0] == -1
        post = (gate.width + gate.thickness) / 2
        assert p.rayTest([post, -1, 1.5], [post, 1, 1.5], physicsClientId=client)[0][0] in frame
        filename = p.getQuaternionFromEuler([0, 0, gate.yaw])
        np.testing.assert_allclose(
            p.getBasePositionAndOrientation(frame[0], physicsClientId=client)[1], filename
        )
    finally:
        p.disconnect(client)


def test_clearance_bounds_installed_collision_cylinder():
    from importlib.resources import files
    from xml.etree import ElementTree

    source = files("gym_pybullet_drones").joinpath("assets", "cf2x.urdf")
    cylinder = ElementTree.fromstring(source.read_text()).find(".//collision/geometry/cylinder")
    assert CF2X_CLEARANCE >= np.hypot(
        float(cylinder.attrib["radius"]), float(cylinder.attrib["length"]) / 2
    )
