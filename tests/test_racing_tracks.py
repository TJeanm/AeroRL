import numpy as np
import pytest

from aerorl.racing.curriculum import STAGES
from aerorl.racing.gates import Gate
from aerorl.racing.track_generator import generate_track
from aerorl.racing.tracks import PRESETS, Track, preset_track


@pytest.mark.parametrize("name", PRESETS)
def test_every_preset_roundtrips(name, tmp_path):
    track = preset_track(name)
    path = tmp_path / "track.json"
    track.save(path)
    assert Track.load(path) == track


@pytest.mark.parametrize("closed", [False, True])
def test_random_tracks_are_reproducible_with_spacing_heading_and_altitude_bounds(closed):
    def make(seed):
        return generate_track(seed, count=8, closed=closed, altitude_change=0.2, max_turn_deg=65)

    a, b = make(18), make(19)
    assert a == make(18)
    assert [g.center for g in a.gates] != [g.center for g in b.gates]
    for index, gate in enumerate(a.gates):
        if not closed and not index:
            continue
        previous = a.gates[index - 1]
        assert abs(previous.center[2] - gate.center[2]) <= 0.2
        assert previous.normal @ gate.normal >= np.cos(np.deg2rad(65)) - 1e-9
        assert np.linalg.norm(np.asarray(previous.center[:2]) - gate.center[:2]) > 0.5


def test_degenerate_overlapping_and_unsafe_tracks_rejected():
    with pytest.raises(ValueError, match="overlapping"):
        Track(
            "overlap",
            (Gate("a", (1, 0, 1.6), thickness=0.9), Gate("b", (1.55, 0, 1.6), thickness=0.9)),
        )
    with pytest.raises(ValueError, match="altitude"):
        Track("floor", (Gate("a", (1, 0, 0.3)),))
    with pytest.raises(ValueError, match="approach"):
        Track("wrong yaw", (Gate("a", (1, 0, 1.2), yaw=np.pi),))
    with pytest.raises(ValueError, match="unique"):
        Track("duplicate", (Gate("a", (1, 0, 1.2)), Gate("a", (2, 0, 1.2))))
    with pytest.raises(ValueError, match="more gates"):
        generate_track(0, count=4, closed=True, max_turn_deg=45)


def test_invalid_track_file_has_a_readable_error(tmp_path):
    path = tmp_path / "track.json"
    for data in ("[]", '{"name":"example"}', '{"gates":[{"id":"a"}]}'):
        path.write_text(data)
        with pytest.raises(ValueError, match="track JSON"):
            Track.load(path)


def test_curriculum_and_random_stage_factory():
    from aerorl.utils.course_cli import course_parser, environment_factory

    assert list(STAGES) == list(range(9))
    parser = course_parser("racing", training=False)
    for index, stage in STAGES.items():
        args = parser.parse_args(["--stage", str(index)])
        selected, factory = environment_factory("racing", args)
        env = factory()
        try:
            obs, _ = env.reset(seed=0)
            assert selected == stage and type(env) is stage.task
            assert obs.shape == ((19,) if index < 3 else (28,))
            if index == 7:
                assert env.track.closed and len(env.track.gates) == 8
        finally:
            env.close()
