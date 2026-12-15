import pytest

from deepsquat.angles import Measurements
from deepsquat.rep_counter import Phase, RepCounter
from tests.synthetic import squat_angles

FPS = 30.0


def measurement(angle: float | None, ratio: float | None = None) -> Measurements | None:
    if angle is None:
        return None
    return Measurements(angle, None, None, None, ratio, "left")


def run(counter: RepCounter, angles: list[float | None], start: int = 0):
    updates = []
    for i, angle in enumerate(angles, start=start):
        updates.append(counter.update(i, i / FPS, measurement(angle)))
    return updates


def test_counts_full_reps(config):
    counter = RepCounter(config.rep_counter)
    angles = squat_angles(90.0) + squat_angles(70.0) + squat_angles(100.0)
    reps = [u.completed for u in run(counter, angles) if u.completed]
    assert [r.index for r in reps] == [1, 2, 3]
    assert [round(r.min_knee_angle) for r in reps] == [90, 70, 100]
    assert counter.count == 3


def test_rep_records_frames(config):
    counter = RepCounter(config.rep_counter)
    angles = squat_angles(80.0)
    rep = next(u.completed for u in run(counter, angles) if u.completed)
    assert rep.start_frame < rep.bottom_frame < rep.end_frame
    assert angles[rep.bottom_frame] == pytest.approx(80.0)


def test_shallow_movement_is_discarded(config):
    counter = RepCounter(config.rep_counter)
    updates = run(counter, squat_angles(config.rep_counter.min_rep_depth_angle + 5))
    assert not any(u.completed for u in updates)
    assert any(u.discarded for u in updates)
    assert counter.count == 0


def test_jitter_between_thresholds_is_ignored(config):
    counter = RepCounter(config.rep_counter)
    angles = [178.0] + [150.0, 160.0] * 20 + [178.0]
    updates = run(counter, angles)
    assert not any(u.completed for u in updates)


def test_double_bounce_counts_once_with_lowest_angle(config):
    counter = RepCounter(config.rep_counter)
    angles = [178, 150, 120, 80, 95, 110, 90, 70, 100, 140, 170, 178]
    reps = [u.completed for u in run(counter, angles) if u.completed]
    assert len(reps) == 1
    assert reps[0].min_knee_angle == 70


def test_phase_transitions(config):
    counter = RepCounter(config.rep_counter)
    phases = [u.phase for u in run(counter, [178, 150, 120, 90, 105, 150, 170])]
    assert phases == [
        Phase.STANDING,
        Phase.DESCENDING,
        Phase.DESCENDING,
        Phase.DESCENDING,
        Phase.ASCENDING,
        Phase.ASCENDING,
        Phase.STANDING,
    ]


def test_set_ends_after_idle(config):
    counter = RepCounter(config.rep_counter)
    angles = squat_angles(90.0)
    run(counter, angles)
    idle = int(config.rep_counter.set_end_idle_sec * FPS) + 5
    updates = run(counter, [178.0] * idle, start=len(angles))
    assert sum(u.set_ended for u in updates) == 1
    assert counter.count == 0


def test_set_end_also_happens_when_person_leaves(config):
    counter = RepCounter(config.rep_counter)
    angles = squat_angles(90.0)
    run(counter, angles)
    idle = int(config.rep_counter.set_end_idle_sec * FPS) + 5
    updates = run(counter, [None] * idle, start=len(angles))
    assert sum(u.set_ended for u in updates) == 1


def test_losing_person_mid_rep_aborts(config):
    counter = RepCounter(config.rep_counter)
    run(counter, [178, 150, 120, 90])
    lost = int(config.rep_counter.lost_person_reset_sec * FPS) + 2
    updates = run(counter, [None] * lost, start=4)
    assert any(u.discarded for u in updates)
    assert counter.phase is Phase.STANDING
    assert not any(u.completed for u in run(counter, [170, 178], start=100))


def test_feet_moving_mid_rep_discards_it(config):
    counter = RepCounter(config.rep_counter)
    run(counter, [178, 150, 120, 90])
    update = counter.update(4, 4 / FPS, Measurements(178.0, None, None, None, None, None, True))
    assert update.discarded
    assert update.completed is None
    assert counter.phase is Phase.STANDING
    assert counter.count == 0
    assert not any(u.completed for u in run(counter, [178, 178], start=5))


def test_feet_moving_while_standing_changes_nothing(config):
    counter = RepCounter(config.rep_counter)
    update = counter.update(0, 0.0, Measurements(178.0, None, None, None, None, None, True))
    assert not update.discarded
    assert counter.phase is Phase.STANDING


def test_tracks_min_knee_ankle_ratio(config):
    counter = RepCounter(config.rep_counter)
    ratios = [1.0, 1.0, 0.9, 0.7, 0.85, 0.95, 1.0, 1.0]
    angles = [178, 150, 120, 90, 110, 150, 170, 178]
    rep = None
    for i, (angle, ratio) in enumerate(zip(angles, ratios, strict=True)):
        update = counter.update(i, i / FPS, measurement(angle, ratio))
        rep = update.completed or rep
    assert rep.min_knee_ankle_ratio == pytest.approx(0.7)


def test_in_squat_only_after_reaching_squat_depth(config):
    counter = RepCounter(config.rep_counter)
    depth = config.rep_counter.min_rep_depth_angle
    flags = []
    for i, angle in enumerate([178, depth + 10, depth - 10, depth - 30, depth + 5, 178]):
        counter.update(i, i / FPS, measurement(angle))
        flags.append(counter.in_squat)
    assert flags == [False, False, True, True, True, False]
