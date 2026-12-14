from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from doudizhu_copilot.interfaces import CardRecognizer
from doudizhu_copilot.models import (
    DebugBox,
    Frame,
    FrameObservation,
    GamePhase,
    Rank,
    Seat,
)
from doudizhu_copilot.recognition.layout import LayoutConfig


@dataclass(frozen=True)
class _LoadedTemplate:
    rank: Rank | None
    name: str
    image: np.ndarray


def _parse_rank_from_filename(stem: str) -> Rank | None:
    token = stem.split("_")[0].upper()
    try:
        return Rank.from_str(token)
    except ValueError:
        return None


class OpenCVTemplateRecognizer(CardRecognizer):
    """3-scale top-left rank template matcher with horizontal-priority NMS."""

    def __init__(self, layout: LayoutConfig, templates_dir: str | Path) -> None:
        self.layout = layout
        self.templates_dir = Path(templates_dir)
        self._hand_templates = self._load_rank_templates(self.templates_dir / "hand")
        self._played_templates = self._load_rank_templates(self.templates_dir / "played")
        self._bottom_templates = self._load_rank_templates(self.templates_dir / "bottom")
        self._icon_templates = self._load_icon_templates(self.templates_dir / "icons")

    def _load_rank_templates(self, folder: Path) -> list[_LoadedTemplate]:
        templates: list[_LoadedTemplate] = []
        if not folder.exists():
            return templates
        for file in sorted(folder.glob("*.png")):
            rank = _parse_rank_from_filename(file.stem)
            if rank is None:
                continue
            img = cv2.imread(str(file), cv2.IMREAD_COLOR)
            if img is not None and img.size > 0:
                templates.append(_LoadedTemplate(rank=rank, name=file.stem, image=img))
        return templates

    def _load_icon_templates(self, folder: Path) -> dict[str, np.ndarray]:
        icons: dict[str, np.ndarray] = {}
        if not folder.exists():
            return icons
        for file in sorted(folder.glob("*.png")):
            img = cv2.imread(str(file), cv2.IMREAD_COLOR)
            if img is not None and img.size > 0:
                icons[file.stem.lower()] = img
        return icons

    def _crop_roi(self, image: np.ndarray, roi_key: str) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
        rect = self.layout.rois.get(roi_key)
        if rect is None:
            return None
        h, w = image.shape[:2]
        x, y, rw, rh = rect.to_pixels(w, h)
        return image[y : y + rh, x : x + rw], (x, y, rw, rh)

    def _match_cards_in_roi(
        self,
        image: np.ndarray,
        roi_key: str,
        templates: list[_LoadedTemplate],
        threshold: float,
        vertical_tolerant_nms: bool = False,
        debug_boxes: list[DebugBox] | None = None,
    ) -> tuple[Rank, ...]:
        if not templates:
            return ()
        cropped = self._crop_roi(image, roi_key)
        if cropped is None:
            return ()
        roi_img, (ox, oy, rw, rh) = cropped

        raw_hits: list[tuple[float, int, int, int, int, Rank]] = []
        for tpl in templates:
            th, tw = tpl.image.shape[:2]
            if th > rh or tw > rw or tpl.rank is None:
                continue
            res = cv2.matchTemplate(roi_img, tpl.image, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(res >= threshold)
            for y_pos, x_pos in zip(ys.tolist(), xs.tolist()):
                raw_hits.append((float(res[y_pos, x_pos]), x_pos, y_pos, tw, th, tpl.rank))

        if not raw_hits:
            return ()

        # Greedy NMS sorted by descending match score
        raw_hits.sort(key=lambda item: item[0], reverse=True)
        kept: list[tuple[float, int, int, int, int, Rank]] = []
        for hit in raw_hits:
            score, hx, hy, hw, hh, rank = hit
            overlapped = False
            for _, kx, ky, kw, kh, _ in kept:
                min_dx = max(4, int(min(hw, kw) * 0.65))
                dx = abs(hx - kx)
                dy = abs(hy - ky)
                if vertical_tolerant_nms:
                    # Cards in a single hand row cannot share almost the same x even if one is raised
                    if dx < min_dx and dy < max(hh, kh) * 1.8:
                        overlapped = True
                        break
                else:
                    min_dy = max(4, int(min(hh, kh) * 0.65))
                    if dx < min_dx and dy < min_dy:
                        overlapped = True
                        break
            if not overlapped:
                kept.append(hit)

        # Sort left-to-right (single-row hand ignores vertical pop-up; multi-row plays cluster y rows)
        if vertical_tolerant_nms:
            kept.sort(key=lambda item: item[1])
        else:
            kept.sort(key=lambda item: item[2])
            rows: list[list[tuple[float, int, int, int, int, Rank]]] = []
            for item in kept:
                if not rows or abs(item[2] - rows[-1][0][2]) > max(6, int(item[4] * 0.6)):
                    rows.append([item])
                else:
                    rows[-1].append(item)
            kept = [it for row in rows for it in sorted(row, key=lambda x: x[1])]
        if debug_boxes is not None:
            for score, hx, hy, hw, hh, rank in kept:
                debug_boxes.append(
                    DebugBox(
                        label=f"{roi_key}:{rank.value}",
                        rect_px=(ox + hx, oy + hy, hw, hh),
                        score=score,
                        color_bgr=(0, 255, 0),
                    )
                )
        return tuple(item[5] for item in kept)

    def _match_icon_score(
        self,
        image: np.ndarray,
        roi_key: str,
        icon_name: str,
        debug_boxes: list[DebugBox] | None = None,
        scales: tuple[float, ...] = (1.0,),
    ) -> float:
        tpl = self._icon_templates.get(icon_name)
        if tpl is None:
            return 0.0
        cropped = self._crop_roi(image, roi_key)
        if cropped is None:
            return 0.0
        roi_img, (ox, oy, rw, rh) = cropped
        best_score = 0.0
        best_box: tuple[int, int, int, int] | None = None
        for scale in scales:
            if scale == 1.0:
                cur_tpl = tpl
            else:
                nw = max(6, int(round(tpl.shape[1] * scale)))
                nh = max(6, int(round(tpl.shape[0] * scale)))
                cur_tpl = cv2.resize(tpl, (nw, nh), interpolation=cv2.INTER_AREA)
            th, tw = cur_tpl.shape[:2]
            if th > rh or tw > rw:
                continue
            res = cv2.matchTemplate(roi_img, cur_tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            val = float(max_val)
            if val > best_score:
                best_score = val
                best_box = (ox + max_loc[0], oy + max_loc[1], tw, th)

        threshold = self.layout.thresholds.get("icon", 0.80)
        if debug_boxes is not None and best_box is not None and best_score >= threshold:
            debug_boxes.append(
                DebugBox(
                    label=f"{roi_key}:{icon_name}",
                    rect_px=best_box,
                    score=best_score,
                    color_bgr=(0, 200, 255),
                )
            )
        return best_score

    def _has_skin_invariant_clock(self, image: np.ndarray, roi_key: str) -> tuple[bool, float]:
        """Detect any custom-skinned countdown clock against empty table felt."""
        cropped = self._crop_roi(image, roi_key)
        if cropped is None:
            return False, 0.0
        roi_img, _ = cropped
        gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
        std_val = float(gray.std())
        if std_val < 22.0:
            return False, 0.0
        edges = cv2.Canny(gray, 60, 150)
        edge_ratio = float((edges > 0).mean())
        return edge_ratio >= 0.04, edge_ratio

    def recognize(self, frame: Frame) -> FrameObservation:
        img = frame.image
        debug_boxes: list[DebugBox] = []

        hand_thr = self.layout.thresholds.get("hand", 0.85)
        played_thr = self.layout.thresholds.get("played", 0.85)
        bottom_thr = self.layout.thresholds.get("bottom", 0.85)
        icon_thr = self.layout.thresholds.get("icon", 0.80)

        my_hand = self._match_cards_in_roi(
            img, "my_hand", self._hand_templates, hand_thr, vertical_tolerant_nms=True, debug_boxes=debug_boxes
        )
        bottom_cards = self._match_cards_in_roi(
            img, "bottom_cards", self._bottom_templates, bottom_thr, debug_boxes=debug_boxes
        )
        played_cards = {
            Seat.SELF: self._match_cards_in_roi(img, "play_self", self._played_templates, played_thr, debug_boxes=debug_boxes),
            Seat.RIGHT: self._match_cards_in_roi(img, "play_right", self._played_templates, played_thr, debug_boxes=debug_boxes),
            Seat.LEFT: self._match_cards_in_roi(img, "play_left", self._played_templates, played_thr, debug_boxes=debug_boxes),
        }

        pass_flags = {
            Seat.SELF: self._match_icon_score(img, "pass_self", "pass", debug_boxes) >= icon_thr,
            Seat.RIGHT: self._match_icon_score(img, "pass_right", "pass", debug_boxes) >= icon_thr,
            Seat.LEFT: self._match_icon_score(img, "pass_left", "pass", debug_boxes) >= icon_thr,
        }

        clock_scores = {
            Seat.SELF: self._match_icon_score(img, "clock_self", "clock", debug_boxes, scales=(0.88, 1.0)),
            Seat.RIGHT: self._match_icon_score(img, "clock_right", "clock", debug_boxes, scales=(0.78, 0.88, 1.0)),
            Seat.LEFT: self._match_icon_score(img, "clock_left", "clock", debug_boxes, scales=(0.78, 0.88, 1.0)),
        }
        best_clock_seat, best_clock_score = max(clock_scores.items(), key=lambda kv: kv[1])
        active_seat = best_clock_seat if best_clock_score >= icon_thr else None
        # Fallback 1: when "出牌" button is visible, it is definitively SELF's turn (immune to custom clock skins)
        has_play_btn = self._match_icon_score(img, "btn_play", "btn_play", debug_boxes) >= icon_thr
        if has_play_btn:
            active_seat = Seat.SELF
        elif active_seat is None:
            # Fallback 2: skin-invariant clock detection for RIGHT/LEFT when their play/pass area is clear
            best_opp: tuple[Seat | None, float] = (None, 0.0)
            for opp, roi_key in ((Seat.RIGHT, "clock_right"), (Seat.LEFT, "clock_left")):
                if played_cards[opp] or pass_flags[opp]:
                    continue
                present, score = self._has_skin_invariant_clock(img, roi_key)
                if present and score > best_opp[1]:
                    best_opp = (opp, score)
            active_seat = best_opp[0]

        landlord_thr = max(icon_thr, 0.85)
        landlord_scores = {
            Seat.SELF: self._match_icon_score(img, "landlord_self", "landlord", debug_boxes),
            Seat.RIGHT: self._match_icon_score(img, "landlord_right", "landlord", debug_boxes),
            Seat.LEFT: self._match_icon_score(img, "landlord_left", "landlord", debug_boxes),
        }
        best_ll_seat, best_ll_score = max(landlord_scores.items(), key=lambda kv: kv[1])
        landlord_seat = best_ll_seat if best_ll_score >= landlord_thr else None

        has_game_over = self._match_icon_score(img, "game_over", "game_over", debug_boxes) >= icon_thr
        has_bid = self._match_icon_score(img, "btn_bid", "btn_bid", debug_boxes) >= icon_thr
        has_double = self._match_icon_score(img, "btn_double", "btn_double", debug_boxes) >= icon_thr
        has_play = has_play_btn

        if has_game_over:
            phase_hint = GamePhase.GAME_OVER
        elif has_double:
            phase_hint = GamePhase.DOUBLING
        elif has_bid:
            phase_hint = GamePhase.BIDDING
        elif has_play or landlord_seat is not None or active_seat is not None or any(played_cards.values()):
            phase_hint = GamePhase.PLAYING
        elif len(my_hand) == 17:
            phase_hint = GamePhase.BIDDING
        else:
            phase_hint = GamePhase.IDLE

        return FrameObservation(
            my_hand=my_hand,
            bottom_cards=bottom_cards,
            played_cards=played_cards,
            pass_flags=pass_flags,
            active_seat=active_seat,
            landlord_seat=landlord_seat,
            ui_phase_hint=phase_hint,
            debug_boxes=tuple(debug_boxes),
        )
