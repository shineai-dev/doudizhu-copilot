import os
from pathlib import Path

import cv2
import numpy as np

from doudizhu_copilot.models import (
    FULL_DECK,
    BidAdvice,
    GamePhase,
    GameState,
    MoveOption,
    MoveRecommendation,
    Rank,
    Role,
    Seat,
)
from doudizhu_copilot.tools.calibrate import save_template_crop


def test_save_template_crop_writes_expected_png(tmp_path: Path):
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    frame[50:80, 100:124] = (10, 120, 230)
    out = tmp_path / "hand" / "A_red.png"
    save_template_crop(frame, (100, 50, 24, 30), out)
    assert out.exists()
    loaded = cv2.imread(str(out), cv2.IMREAD_COLOR)
    assert loaded.shape == (30, 24, 3)
    assert tuple(loaded[5, 5].tolist()) == (10, 120, 230)


def test_overlay_window_updates_card_counter_and_advice_headless():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from doudizhu_copilot.ui.overlay import PySide6OverlayWindow

    app = QApplication.instance() or QApplication([])
    win = PySide6OverlayWindow()

    rem = FULL_DECK.copy()
    rem[Rank.RED_JOKER] = 0
    rem[Rank.TWO] = 2
    state = GameState(
        phase=GamePhase.PLAYING,
        landlord_seat=Seat.SELF,
        my_role=Role.LANDLORD,
        remaining_cards=rem,
        hand_counts={Seat.SELF: 18, Seat.RIGHT: 16, Seat.LEFT: 15},
        bottom_cards=(Rank.EIGHT, Rank.SEVEN, Rank.SEVEN),
        active_seat=Seat.SELF,
    )
    rec = MoveRecommendation(
        best_move=(Rank.FIVE, Rank.SIX, Rank.SEVEN, Rank.EIGHT, Rank.NINE),
        win_rate=0.72,
        alternatives=(
            MoveOption((Rank.FIVE, Rank.SIX, Rank.SEVEN, Rank.EIGHT, Rank.NINE), 0.72, 0.44),
            MoveOption((Rank.TEN,), 0.58, 0.16),
        ),
    )
    bid = BidAdvice(score=82, action="叫地主 / 抢地主", reason="王炸、2张2")

    win.apply_state_update(state, rec, bid)
    assert win.counter_labels[Rank.RED_JOKER].text() == "0"
    assert win.counter_labels[Rank.TWO].text() == "2"
    assert "5-6-7-8-9" in win.best_move_label.text()
    assert "72%" in win.win_rate_label.text()
    assert "16" in win.seat_status_label.text()
    win.close()
    app.processEvents()


def test_pipeline_clears_recommendation_on_opponent_turn_and_overlay_resets_labels():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from doudizhu_copilot.ui.overlay import PySide6OverlayWindow

    app = QApplication.instance() or QApplication([])
    win = PySide6OverlayWindow()
    win.apply_state_update(
        GameState(phase=GamePhase.PLAYING, active_seat=Seat.SELF),
        MoveRecommendation(best_move=(Rank.A,), win_rate=0.8),
        BidAdvice(score=80, action="叫地主"),
    )
    assert "A" in win.best_move_label.text()

    # Reset to IDLE must clear stale recommendation and bid text
    win.apply_state_update(GameState(phase=GamePhase.IDLE), None, None)
    assert "A" not in win.best_move_label.text()
    assert "--" in win.win_rate_label.text()
    assert "--" in win.bid_label.text()
    assert not hasattr(win, "resync_btn")
    win.close()
    app.processEvents()


def test_overlay_button_states_and_connection_history_persistence(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from doudizhu_copilot.ui.overlay import PySide6OverlayWindow

    app = QApplication.instance() or QApplication([])
    hist_file = tmp_path / "history.json"
    win = PySide6OverlayWindow(on_start=lambda m, t: True, on_stop=lambda: None, history_path=hist_file)

    # Initial idle state: Start enabled, Stop disabled
    assert win.start_btn.isEnabled() is True
    assert win.stop_btn.isEnabled() is False

    # Select WiFi + enter address + Start -> Start disabled, Stop enabled, history saved
    win.source_combo.setCurrentIndex(1)
    win.source_input.setCurrentText("10.200.1.231:39013")
    win._handle_start()
    assert win.start_btn.isEnabled() is False
    assert win.stop_btn.isEnabled() is True
    assert hist_file.exists()

    # Stop -> Start re-enabled, Stop disabled
    win._handle_stop()
    assert win.start_btn.isEnabled() is True
    assert win.stop_btn.isEnabled() is False
    win.close()

    # New window restores last mode and history entry automatically
    win2 = PySide6OverlayWindow(history_path=hist_file)
    assert win2.source_combo.currentIndex() == 1
    assert win2.source_input.currentText() == "10.200.1.231:39013"
    win2.close()
    app.processEvents()


def test_overlay_renders_play_history_and_clears_on_reset():
    import os
    from doudizhu_copilot.models import PlayRecord

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from doudizhu_copilot.ui.overlay import PySide6OverlayWindow

    app = QApplication.instance() or QApplication([])
    win = PySide6OverlayWindow()
    state = GameState(
        phase=GamePhase.PLAYING,
        landlord_seat=Seat.SELF,
        play_history=(
            PlayRecord(seat=Seat.SELF, cards=(Rank.FIVE, Rank.SIX, Rank.SEVEN, Rank.EIGHT, Rank.NINE)),
            PlayRecord(seat=Seat.RIGHT, cards=()),
            PlayRecord(seat=Seat.LEFT, cards=(Rank.A, Rank.A)),
        ),
    )
    win.apply_state_update(state, None, None)
    txt = win.history_view.toPlainText()
    assert "#1" in txt and "我(地主): 5-6-7-8-9" in txt
    assert "#2" in txt and "下家: 不出" in txt
    assert "#3" in txt and "上家: A-A" in txt

    win.apply_state_update(GameState(phase=GamePhase.IDLE), None, None)
    assert win.history_view.toPlainText() == ""
    win.close()
    app.processEvents()
