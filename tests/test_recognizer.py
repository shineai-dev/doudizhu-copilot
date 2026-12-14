from pathlib import Path

import cv2
import numpy as np

from doudizhu_copilot.models import Frame, GamePhase, Rank, Seat
from doudizhu_copilot.recognition.layout import LayoutConfig, ROIRect
from doudizhu_copilot.recognition.opencv_template import OpenCVTemplateRecognizer


def _make_glyph(label: str, size: tuple[int, int], color_bgr: tuple[int, int, int]) -> np.ndarray:
    w, h = size
    img = np.full((h, w, 3), 245, dtype=np.uint8)
    cv2.putText(img, label, (2, h - 5), cv2.FONT_HERSHEY_SIMPLEX, min(w, h) / 28.0, color_bgr, 2, cv2.LINE_AA)
    return img


def test_layout_config_roundtrip_and_pixel_projection(tmp_path: Path):
    cfg = LayoutConfig(
        reference_size=(1280, 720),
        rois={"my_hand": ROIRect(0.1, 0.5, 0.8, 0.3)},
        thresholds={"hand": 0.82},
    )
    out = tmp_path / "layout.json"
    cfg.save(out)
    loaded = LayoutConfig.load(out)
    assert loaded.reference_size == (1280, 720)
    assert loaded.rois["my_hand"].to_pixels(1280, 720) == (128, 360, 1024, 216)
    assert loaded.thresholds["hand"] == 0.82


def test_recognizer_detects_three_scales_raised_hand_and_occluded_played_cards(tmp_path: Path):
    templates_dir = tmp_path / "templates"
    for sub in ("hand", "played", "bottom", "icons"):
        (templates_dir / sub).mkdir(parents=True)

    # Create distinct glyphs across 3 scales
    hand_A = _make_glyph("A", (28, 34), (20, 20, 200))
    hand_4 = _make_glyph("4", (28, 34), (20, 20, 20))
    played_9 = _make_glyph("9", (18, 22), (20, 20, 20))
    played_8 = _make_glyph("8", (18, 22), (20, 20, 200))
    bottom_7 = _make_glyph("7", (14, 18), (20, 20, 200))

    cv2.imwrite(str(templates_dir / "hand" / "A_red.png"), hand_A)
    cv2.imwrite(str(templates_dir / "hand" / "4_black.png"), hand_4)
    cv2.imwrite(str(templates_dir / "played" / "9_black.png"), played_9)
    cv2.imwrite(str(templates_dir / "played" / "8_red.png"), played_8)
    cv2.imwrite(str(templates_dir / "bottom" / "7_red.png"), bottom_7)

    layout = LayoutConfig(
        reference_size=(1280, 720),
        rois={
            "my_hand": ROIRect(0.10, 0.55, 0.80, 0.35),
            "bottom_cards": ROIRect(0.40, 0.10, 0.15, 0.12),
            "play_self": ROIRect(0.35, 0.30, 0.30, 0.18),
            "play_right": ROIRect(0.55, 0.30, 0.30, 0.18),
            "play_left": ROIRect(0.12, 0.30, 0.32, 0.18),
            "pass_self": ROIRect(0.42, 0.42, 0.16, 0.08),
            "pass_right": ROIRect(0.70, 0.32, 0.14, 0.08),
            "pass_left": ROIRect(0.15, 0.32, 0.14, 0.08),
            "clock_self": ROIRect(0.45, 0.48, 0.10, 0.10),
            "clock_right": ROIRect(0.76, 0.25, 0.10, 0.10),
            "clock_left": ROIRect(0.14, 0.25, 0.10, 0.10),
            "landlord_self": ROIRect(0.82, 0.56, 0.10, 0.10),
            "landlord_right": ROIRect(0.86, 0.32, 0.10, 0.10),
            "landlord_left": ROIRect(0.04, 0.32, 0.10, 0.10),
            "btn_bid": ROIRect(0.35, 0.48, 0.30, 0.10),
            "btn_double": ROIRect(0.30, 0.48, 0.40, 0.10),
            "btn_play": ROIRect(0.35, 0.48, 0.30, 0.10),
        },
        thresholds={"hand": 0.85, "played": 0.85, "bottom": 0.85, "icon": 0.85},
    )

    canvas = np.full((720, 1280, 3), 120, dtype=np.uint8)
    # Place hand cards: A at normal y=450, 4 raised vertically by 22px (y=428)
    canvas[450:484, 220:248] = hand_A
    canvas[428:462, 270:298] = hand_4
    # Place played_left cards: 9 and 8, with orange effect banner covering bottom half of cards below glyph
    canvas[230:252, 200:218] = played_9
    canvas[230:252, 230:248] = played_8
    cv2.rectangle(canvas, (195, 255), (270, 290), (0, 140, 255), -1)  # "顺子" effect overlay below top-left rank
    # Place 2 bottom cards (7, 7)
    canvas[90:108, 530:544] = bottom_7
    canvas[90:108, 555:569] = bottom_7

    recognizer = OpenCVTemplateRecognizer(layout=layout, templates_dir=templates_dir)
    obs = recognizer.recognize(Frame(image=canvas, timestamp=1.0, source_size=(1280, 720)))

    assert list(obs.my_hand) == [Rank.A, Rank.FOUR]
    assert list(obs.played_cards[Seat.LEFT]) == [Rank.NINE, Rank.EIGHT]
    assert list(obs.bottom_cards) == [Rank.SEVEN, Rank.SEVEN]


def test_recognizer_detects_clock_pass_landlord_and_phase(tmp_path: Path):
    templates_dir = tmp_path / "templates"
    for sub in ("hand", "played", "bottom", "icons"):
        (templates_dir / sub).mkdir(parents=True)

    clock_icon = np.zeros((30, 30, 3), dtype=np.uint8)
    cv2.circle(clock_icon, (15, 15), 12, (0, 165, 255), -1)
    pass_icon = _make_glyph("P", (40, 24), (255, 255, 255))
    landlord_icon = np.zeros((24, 24, 3), dtype=np.uint8)
    cv2.rectangle(landlord_icon, (2, 2), (22, 22), (0, 200, 255), -1)
    btn_play_icon = _make_glyph("GO", (50, 26), (0, 220, 0))

    cv2.imwrite(str(templates_dir / "icons" / "clock.png"), clock_icon)
    cv2.imwrite(str(templates_dir / "icons" / "pass.png"), pass_icon)
    cv2.imwrite(str(templates_dir / "icons" / "landlord.png"), landlord_icon)
    cv2.imwrite(str(templates_dir / "icons" / "btn_play.png"), btn_play_icon)

    layout = LayoutConfig.default_happy_doudizhu()
    canvas = np.full((720, 1280, 3), 90, dtype=np.uint8)

    rx, ry, _, _ = layout.rois["clock_right"].to_pixels(1280, 720)
    canvas[ry + 5 : ry + 35, rx + 5 : rx + 35] = clock_icon

    px, py, _, _ = layout.rois["pass_left"].to_pixels(1280, 720)
    canvas[py + 5 : py + 29, px + 5 : px + 45] = pass_icon

    lx, ly, _, _ = layout.rois["landlord_self"].to_pixels(1280, 720)
    canvas[ly + 5 : ly + 29, lx + 5 : lx + 29] = landlord_icon

    recognizer = OpenCVTemplateRecognizer(layout=layout, templates_dir=templates_dir)
    obs = recognizer.recognize(Frame(image=canvas, timestamp=2.0, source_size=(1280, 720)))

    assert obs.active_seat == Seat.RIGHT
    assert obs.pass_flags[Seat.LEFT] is True
    assert obs.pass_flags[Seat.RIGHT] is False
    assert obs.landlord_seat == Seat.SELF
    assert obs.ui_phase_hint == GamePhase.PLAYING


def test_recognizer_multirow_sort_tolerates_1px_jitter_and_game_over(tmp_path: Path):
    templates_dir = tmp_path / "templates"
    for sub in ("hand", "played", "bottom", "icons"):
        (templates_dir / sub).mkdir(parents=True)

    played_9 = _make_glyph("9", (18, 22), (20, 20, 20))
    played_8 = _make_glyph("8", (18, 22), (20, 20, 200))
    go_icon = _make_glyph("END", (50, 24), (255, 255, 0))
    cv2.imwrite(str(templates_dir / "played" / "9_black.png"), played_9)
    cv2.imwrite(str(templates_dir / "played" / "8_red.png"), played_8)
    cv2.imwrite(str(templates_dir / "icons" / "game_over.png"), go_icon)

    layout = LayoutConfig.default_happy_doudizhu()
    layout.rois["game_over"] = ROIRect(0.40, 0.20, 0.20, 0.12)
    canvas = np.full((720, 1280, 3), 90, dtype=np.uint8)

    # Place 9 at y_rel=21 (bucket 0) and 8 at y_rel=23 (bucket 1 if naive y // 22!), right of 9
    px, py, _, _ = layout.rois["play_left"].to_pixels(1280, 720)
    canvas[py + 21 : py + 43, px + 40 : px + 58] = played_9
    canvas[py + 23 : py + 45, px + 10 : px + 28] = played_8  # 8 is LEFT of 9, 2px lower

    gx, gy, _, _ = layout.rois["game_over"].to_pixels(1280, 720)
    canvas[gy + 5 : gy + 29, gx + 5 : gx + 55] = go_icon

    recognizer = OpenCVTemplateRecognizer(layout=layout, templates_dir=templates_dir)
    obs = recognizer.recognize(Frame(image=canvas, timestamp=3.0, source_size=(1280, 720)))

    assert list(obs.played_cards[Seat.LEFT]) == [Rank.EIGHT, Rank.NINE]
    assert obs.ui_phase_hint == GamePhase.GAME_OVER


def test_recognizer_detects_custom_skin_opponent_clock_without_matching_template(tmp_path: Path):
    templates_dir = tmp_path / "templates"
    for sub in ("hand", "played", "bottom", "icons"):
        (templates_dir / sub).mkdir(parents=True)

    # No clock.png template at all — simulate opponent using a custom purple clock skin
    layout = LayoutConfig.default_happy_doudizhu()
    canvas = np.full((720, 1280, 3), (150, 90, 50), dtype=np.uint8)  # calm table felt
    rx, ry, _, _ = layout.rois["clock_right"].to_pixels(1280, 720)
    # Draw a custom purple polygon/digits clock inside clock_right
    cv2.rectangle(canvas, (rx + 15, ry + 15), (rx + 75, ry + 70), (200, 40, 220), -1)
    cv2.putText(canvas, "18", (rx + 22, ry + 54), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)

    recognizer = OpenCVTemplateRecognizer(layout=layout, templates_dir=templates_dir)
    obs = recognizer.recognize(Frame(image=canvas, timestamp=4.0, source_size=(1280, 720)))
    assert obs.active_seat == Seat.RIGHT
