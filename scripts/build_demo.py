"""Build the data of the interactive web demo (``demo/``) from the real code and real glasses frames.

The demo is a static page: it cannot run OpenCV, so every picture and number it shows is computed
here, with the same modules the live assistant uses, and written to ``demo/assets/`` and
``demo/data.js``:

* the 14 glasses frames of ``tests/data/merge_18nov`` (cropped to the table, so no person is in
  the shot), with the cards found by :class:`CardDetector` and the IDs given by
  :class:`CardTracker` after :class:`CameraMotion`;
* the detector's binary mask of one frame and one card straightened by the homography;
* on that card, the dense SIFT grid, the visual word of every descriptor (vocabulary from the real
  crops of ``tests/data/real_crops``) and the spatial-pyramid histogram;
* basic strategy for every hand the demo table can show, taken from
  :func:`~blackjack_vision.blackjack.strategy.basic_strategy`, and the Hi-Lo constants.

Run it again after changing any of those modules::

    python scripts/build_demo.py
    python -m http.server --directory demo 8000      # or open demo/index.html directly
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from blackjack_vision.blackjack import shoe as shoe_module
from blackjack_vision.blackjack.cards import Card, Rank, Suit
from blackjack_vision.blackjack.hand import Hand
from blackjack_vision.blackjack.strategy import Rules, basic_strategy
from blackjack_vision.detection_tracking.card_detector import CardDetector, config_for_view
from blackjack_vision.detection_tracking.detection import Detection
from blackjack_vision.detection_tracking.tracker import CardTracker
from blackjack_vision.vision_classic.camera_motion import CameraMotion
from blackjack_vision.vision_classic.features import BowEncoder, SiftExtractor, Vocabulary
from blackjack_vision.vision_classic.rectify import rectify_card

ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "tests" / "data" / "merge_18nov"
REAL_CROPS = ROOT / "tests" / "data" / "real_crops"
TABLE_TOP = 240
"""Rows cut from the top of every frame: the table only, no people in the demo."""
HERO_FRAME = "00206_1795032592375.jpg"
"""Frame whose two near cards are clean; the right one (the 2 of spades) is followed through."""
DEALER_VALUES = list(range(2, 12))  # 11 = ace


# ---------------------------------------------------------------------------------- strategy
def hand_key(values: list[int]) -> str:
    """Key of a hand for the demo's strategy table. ``demo/app.js`` builds the same key.

    ``values`` are blackjack values with aces as 1. Two cards of the same value are a pair, a hand
    with an ace that can count as 11 is soft, everything else is hard. The last part tells whether
    it is still the first decision (two cards), when doubling is possible.
    """
    hard = sum(values)
    soft = 1 in values and hard + 10 <= 21
    total = hard + 10 if soft else hard
    first = len(values) == 2
    if first and values[0] == values[1]:
        return f"pair:{values[0]}"
    return f"{'soft' if soft else 'hard'}:{total}:{int(first)}"


def _card(value: int) -> Card:
    rank = {1: Rank.ACE, 10: Rank.TEN}.get(value, Rank(str(value)) if 2 <= value <= 9 else None)
    return Card(rank, Suit.SPADES)


def _hands() -> dict[str, list[int]]:
    """One representative hand (blackjack values) for every key the demo can produce."""
    hands: dict[str, list[int]] = {}
    for a in range(1, 11):
        for b in range(1, 11):
            hands.setdefault(hand_key([a, b]), [a, b])
            for c in range(1, 11):
                values = [a, b, c]
                if sum(values) <= 21:
                    hands.setdefault(hand_key(values), values)
                for d in range(1, 11):
                    values = [a, b, c, d]
                    if sum(values) <= 21:
                        hands.setdefault(hand_key(values), values)
    return hands


def strategy_table(rules: Rules) -> dict[str, dict[str, str]]:
    """``{key: {dealer value: action}}`` straight from :func:`basic_strategy`."""
    table: dict[str, dict[str, str]] = {}
    for key, values in sorted(_hands().items()):
        hand = Hand([_card(v) for v in values])
        if hand.total > 21:
            continue
        table[key] = {
            str(dealer): basic_strategy(hand, 1 if dealer == 11 else dealer, rules).value
            for dealer in DEALER_VALUES
        }
    return table


# ---------------------------------------------------------------------------------- vision
def track_frames(out_dir: Path) -> tuple[list[dict], dict]:
    """Detector, camera motion and tracker over the real frames; saves the cropped frames."""
    detector = CardDetector(config_for_view("glasses"))
    motion = CameraMotion()
    tracker = CardTracker()
    frames, hero = [], {}
    for index, path in enumerate(sorted(FRAMES.glob("*.jpg"))):
        image = cv2.imread(str(path))
        result = detector.detect(image)
        detections, corners_of = [], {}
        for card in result.cards:
            x1, y1 = card.corners.min(axis=0)
            x2, y2 = card.corners.max(axis=0)
            det = Detection(np.array([x1, y1, x2, y2], float), "?", 1.0)
            detections.append(det)
            corners_of[id(det)] = card.corners
        update = tracker.update(detections, motion(image))
        cards = []
        for track in update.tracks:
            if track.missed or track.last_detection is None:
                continue
            quad = corners_of.get(id(track.last_detection))
            if quad is None:
                continue
            cards.append(
                {
                    "id": track.track_id,
                    "quad": np.round(quad - [0, TABLE_TOP], 1).tolist(),
                }
            )
        name = f"frame_{index:02d}.jpg"
        cv2.imwrite(str(out_dir / name), image[TABLE_TOP:], [cv2.IMWRITE_JPEG_QUALITY, 88])
        frames.append(
            {
                "src": f"assets/{name}",
                "cards": cards,
                "foreshortening": round(result.foreshortening, 2),
            }
        )
        if path.name == HERO_FRAME:
            near = sorted((c for c in result.cards if c.center[1] > 350), key=lambda c: c.center[0])
            card = near[1]
            mask = result.mask[TABLE_TOP:]
            cv2.imwrite(str(out_dir / "mask.png"), mask)
            crop = rectify_card(image, card.corners)
            cv2.imwrite(str(out_dir / "card.png"), crop)
            hero = {
                "frame": index,
                "quad": np.round(card.corners - [0, TABLE_TOP], 1).tolist(),
                "mask": "assets/mask.png",
                "card": "assets/card.png",
                "crop": crop,
                "foreshortening": round(result.foreshortening, 2),
            }
    return frames, hero


def describe_card(crop: np.ndarray) -> dict:
    """Dense SIFT, visual words and spatial pyramid of the hero card, as the recogniser does."""
    extractor = SiftExtractor()
    training = [cv2.imread(str(p)) for p in sorted(REAL_CROPS.glob("*.png"))] + [crop]
    vocabulary = Vocabulary.fit([extractor(c)[1] for c in training], 300, seed=0)
    points, descriptors = extractor(crop)
    words = vocabulary.assign(descriptors)
    encoder = BowEncoder(vocabulary, (1, 2, 4))
    histogram = encoder.encode(points, descriptors)
    size = len(vocabulary)
    levels, start = [], 0
    for side in (1, 2, 4):
        count = side * side * size
        levels.append(np.round(histogram[start : start + count] * 100, 3).tolist())
        start += count
    return {
        "points": np.round(points).astype(int).tolist(),
        "words": [int(w) for w in words],
        "vocabulary": size,
        "used_words": len({int(w) for w in words}),
        "descriptor_size": int(descriptors.shape[1]),
        "dimension": int(encoder.dimension),
        "pyramid": levels,
    }


# ---------------------------------------------------------------------------------- main
RESULTS = {
    # From explicacion/09_results.md: 52-card glasses recording, 523 held-out crops.
    "recognisers": [
        {"name": "Classical (BoW + SVM)", "rank": 99.2, "suit": 81.5, "card": 81.1},
        {"name": "Embedding (EfficientNet-B0)", "rank": 96.4, "suit": 98.2, "card": 95.2},
        {
            "name": "Hybrid (classical rank + embedding suit)",
            "rank": 99.2,
            "suit": 98.2,
            "card": 97.3,
        },
    ],
    "detection_before": 5.6,
    "detection_after": 11.8,
    "frame_ms": 54,
    "detection_ms": 51,
    "stream_fps": 15,
    "calibration_rms": 0.329,
}


def build(out: Path) -> dict:
    assets = out / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    frames, hero = track_frames(assets)
    crop = hero.pop("crop")
    data = {
        "frames": frames,
        "frame_size": [360, 640 - TABLE_TOP],
        "hero": {**hero, **describe_card(crop)},
        "strategy": strategy_table(Rules()),
        "hilo": {
            "base_advantage": shoe_module.BASE_ADVANTAGE,
            "advantage_per_true_count": shoe_module.ADVANTAGE_PER_TRUE_COUNT,
            "min_decks_remaining": 0.25,
            "max_bet_units": 8,
        },
        "results": RESULTS,
    }
    text = "// Generated by scripts/build_demo.py from the project's own code. Do not edit.\n"
    text += "window.DEMO_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n"
    (out / "data.js").write_text(text, encoding="utf-8")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "demo")
    args = parser.parse_args(argv)
    data = build(args.out)
    tracked = sum(len(f["cards"]) for f in data["frames"])
    print(
        f"{len(data['frames'])} frames, {tracked} tracked cards, "
        f"{len(data['strategy'])} strategy rows -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
