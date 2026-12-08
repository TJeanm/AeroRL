import numpy as np
import pytest

from aerorl.racing.gates import Gate, GateCrossing, segment_plane_intersection

GATE = Gate("g", (0, 0, 1), width=1, height=1)


def test_high_speed_segment_interpolates_opening():
    start, end = [-7, 0.3, 1.25], [3, 0.3, 1.25]
    fraction, point = segment_plane_intersection(GATE, start, end)
    assert fraction == pytest.approx(0.7)
    np.testing.assert_allclose(point, [0, 0.3, 1.25], atol=1e-10)
    event = GateCrossing(GATE, start).update(start, end)
    assert event.valid(0.065) and event.clearance == pytest.approx(0.2)


@pytest.mark.parametrize(
    "lateral,margin,valid", [(0.42, 0.065, True), (0.45, 0.065, False), (0.51, 0, False)]
)
def test_margin_limits_center_estimate(lateral, margin, valid):
    start, end = [-1, lateral, 1], [1, lateral, 1]
    event = GateCrossing(GATE, start).update(start, end)
    assert bool(event.valid(margin)) is valid


def test_reverse_and_plane_contact_have_no_forward_credit():
    negative, plane, positive = [-0.1, 0, 1], [0, 0, 1], [0.2, 0, 1]
    reverse = GateCrossing(GATE, positive).update(positive, negative)
    assert reverse.direction == -1 and not reverse.valid(0)
    detector = GateCrossing(GATE, negative)
    assert detector.update(negative, plane) is None
    assert detector.update(plane, negative) is None
    assert detector.update(negative, plane) is None
    event = detector.update(plane, positive)
    assert event.valid(0)
    assert detector.update(positive, [0.3, 0, 1]) is None
    assert GateCrossing(GATE, plane).update(plane, positive) is None


def test_intersection_requires_non_coplanar_segment():
    assert segment_plane_intersection(GATE, [0, 0, 1], [0, 0.2, 1]) is None
    assert segment_plane_intersection(GATE, [1, 0, 1], [2, 0, 1]) is None
