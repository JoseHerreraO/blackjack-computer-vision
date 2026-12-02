import numpy as np
import pytest

from blackjack_vision.detection_tracking.detection import Detection, box_iou
from blackjack_vision.detection_tracking.tracker import BoxKalmanFilter, CardTracker


def det(x, y, w=20, h=40, label="AH", confidence=0.9):
    return Detection(np.array([x, y, x + w, y + h], dtype=float), label, confidence)


# Boxes ------------------------------------------------------------------------------------------


def test_box_iou():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert box_iou(a, b) == pytest.approx(np.array([[1.0, 1 / 3, 0.0]]))


# Tracker ----------------------------------------------------------------------------------------


def test_kalman_follows_constant_motion():
    kf = BoxKalmanFilter(np.array([0, 0, 20, 40]))
    for step in range(1, 15):
        kf.predict()
        kf.correct(np.array([5 * step, 0, 5 * step + 20, 40]))
    predicted = kf.predict()
    assert predicted[0] == pytest.approx(75, abs=3)
    assert kf.velocity[0] == pytest.approx(5, abs=0.5)


def test_track_keeps_id_and_confirms_once():
    tracker = CardTracker(min_hits=3)
    confirmed = []
    for step in range(6):
        update = tracker.update([det(100 + 3 * step, 100)])
        confirmed += update.confirmed
    assert len(tracker.tracks) == 1
    assert [t.track_id for t in confirmed] == [1]
    assert update.visible[0].label == "AH"


def test_two_cards_get_two_ids():
    tracker = CardTracker(min_hits=1)
    for step in range(4):
        update = tracker.update(
            [det(100 + step, 100, label="AH"), det(300 - step, 100, label="KS")]
        )
    labels = {t.track_id: t.label for t in update.tracks}
    assert labels == {1: "AH", 2: "KS"}


def test_track_survives_short_occlusion():
    tracker = CardTracker(min_hits=2, max_missed=5)
    for _ in range(3):
        tracker.update([det(100, 100)])
    for _ in range(4):  # hidden by a hand
        tracker.update([])
    update = tracker.update([det(100, 100)])
    assert [t.track_id for t in update.tracks] == [1]
    assert update.confirmed == []  # not counted twice


def test_track_is_dropped_after_max_missed():
    tracker = CardTracker(max_missed=2)
    tracker.update([det(100, 100)])
    removed = []
    for _ in range(3):
        removed += tracker.update([]).removed
    assert tracker.tracks == [] and [t.track_id for t in removed] == [1]


def test_head_turn_jump_keeps_the_same_id():
    # The glasses move with the head: between two detections a card jumps further than its
    # own size (no overlap), but it is the same card and must not be counted again.
    tracker = CardTracker(min_hits=2)
    for _ in range(3):
        tracker.update([det(100, 100, label="KH")])
    update = tracker.update([det(150, 130, label="KH")])
    assert [t.track_id for t in update.tracks] == [1]
    assert update.confirmed == []


def test_jump_to_a_different_label_starts_a_new_track():
    tracker = CardTracker(min_hits=1)
    tracker.update([det(100, 100, label="KH")])
    update = tracker.update([det(150, 130, label="5C")])
    assert sorted(t.track_id for t in update.tracks) == [1, 2]


def test_label_vote_ignores_a_single_misread():
    tracker = CardTracker(min_hits=1, label_window=10)
    labels = ["8S"] * 6 + ["3S"] + ["8S"] * 2
    for label in labels:
        update = tracker.update([det(100, 100, label=label, confidence=0.8)])
    track = update.tracks[0]
    assert track.label == "8S"
    assert track.label_confidence == pytest.approx(8 / 9)
