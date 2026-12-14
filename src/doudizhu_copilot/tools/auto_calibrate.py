from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from doudizhu_copilot.recognition.layout import LayoutConfig, ROIRect
from doudizhu_copilot.tools.calibrate import save_template_crop

DEFAULT_BASELINE_DIR = Path(__file__).resolve().parent.parent / "assets" / "baseline_templates"


@dataclass(frozen=True)
class CalibrationReport:
    screenshots_used: int
    detected_phases: tuple[str, ...]
    extracted_hand_ranks: tuple[str, ...]
    extracted_icons: tuple[str, ...]
    estimated_scale: tuple[float, float]
    missing_items: tuple[str, ...] = field(default_factory=tuple)
    layout_path: Path = Path("config/layout.json")
    templates_dir: Path = Path("config/templates")

    def summary_text(self) -> str:
        lines = [
            f"已分析 {self.screenshots_used} 张截图（自动识别缩放比例: X={self.estimated_scale[0]:.2f}, Y={self.estimated_scale[1]:.2f}）",
            f"识别到的阶段画面: {', '.join(self.detected_phases) or '无'}",
            f"提取原生图标 ({len(self.extracted_icons)}): {', '.join(self.extracted_icons) or '无'}",
            f"提取原生手牌点数 ({len(self.extracted_hand_ranks)}/15): {', '.join(self.extracted_hand_ranks) or '无'}",
            "其余未出镜点数已按本机实测比例自动缩放补齐。",
        ]
        if self.missing_items:
            lines.append("建议补充（可选）: " + "；".join(self.missing_items))
        return "\n".join(lines)


def _swap_ink_color(img: np.ndarray, to_red: bool) -> np.ndarray:
    out = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = gray < 190
    if to_red:
        strength = np.clip((210.0 - gray[mask]) / 180.0, 0.0, 1.0)
        out[mask, 0] = np.clip(235 - strength * 195, 25, 235).astype(np.uint8)
        out[mask, 1] = np.clip(235 - strength * 205, 20, 235).astype(np.uint8)
        out[mask, 2] = np.clip(235 - strength * 35, 175, 235).astype(np.uint8)
    else:
        strength = np.clip((215.0 - out[mask, 1].astype(np.float32)) / 185.0, 0.0, 1.0)
        v = np.clip(235 - strength * 195, 35, 235).astype(np.uint8)
        out[mask, 0] = v
        out[mask, 1] = v
        out[mask, 2] = v
    return out


def _multiscale_search(
    image: np.ndarray,
    tpl: np.ndarray,
    scales_xy: Sequence[tuple[float, float]],
    search_rect: tuple[int, int, int, int] | None = None,
) -> tuple[float, tuple[int, int, int, int], tuple[float, float]]:
    """Search template over (sx, sy) grid inside optional search_rect (x, y, w, h)."""
    h_img, w_img = image.shape[:2]
    if search_rect is not None:
        ox, oy, rw, rh = search_rect
        ox, oy = max(0, ox), max(0, oy)
        roi = image[oy : min(h_img, oy + rh), ox : min(w_img, ox + rw)]
    else:
        ox, oy = 0, 0
        roi = image

    rh_cur, rw_cur = roi.shape[:2]
    best_score = -1.0
    best_box = (0, 0, 0, 0)
    best_scale = (1.0, 1.0)

    for sx, sy in scales_xy:
        tw = max(6, int(round(tpl.shape[1] * sx)))
        th = max(6, int(round(tpl.shape[0] * sy)))
        if tw >= rw_cur or th >= rh_cur:
            continue
        scaled_tpl = cv2.resize(tpl, (tw, th), interpolation=cv2.INTER_AREA if sx < 1.0 else cv2.INTER_CUBIC)
        res = cv2.matchTemplate(roi, scaled_tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        val = float(max_val)
        if val > best_score:
            best_score = val
            best_box = (ox + max_loc[0], oy + max_loc[1], tw, th)
            best_scale = (sx, sy)

    return best_score, best_box, best_scale


def _padded_roi(box: tuple[int, int, int, int], w: int, h: int, pad_x: int = 24, pad_y: int = 18) -> ROIRect:
    x, y, bw, bh = box
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(w, x + bw + pad_x)
    y1 = min(h, y + bh + pad_y)
    return ROIRect(x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h)


def auto_calibrate_from_images(
    image_paths: Sequence[str | Path],
    output_layout: str | Path = "config/layout.json",
    output_templates: str | Path = "config/templates",
    baseline_dir: str | Path = DEFAULT_BASELINE_DIR,
    reference_size: tuple[int, int] = (1280, 720),
) -> CalibrationReport:
    """Automatically classify unlabeled screenshots, calibrate ROIs, and extract native templates."""
    base_dir = Path(baseline_dir)
    if not (base_dir / "icons").exists() or not (base_dir / "hand").exists():
        raise FileNotFoundError(f"Baseline templates not found in {base_dir}")

    rw, rh = reference_size
    frames: list[np.ndarray] = []
    for p in image_paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            frames.append(cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA))
    if not frames:
        raise ValueError("未读取到有效截图，请检查所选图片文件。")

    layout = LayoutConfig.default_happy_doudizhu()
    layout.reference_size = reference_size
    out_tpl_dir = Path(output_templates)
    for sub in ("hand", "played", "bottom", "icons"):
        (out_tpl_dir / sub).mkdir(parents=True, exist_ok=True)

    # Coarse anisotropic scale grid covering 16:9, 19.5:9, 20:9, and letterboxed devices
    icon_scales = [
        (sx, sy)
        for sx in (0.75, 0.85, 0.92, 1.0, 1.10, 1.22)
        for sy in (0.75, 0.85, 0.92, 1.0, 1.10, 1.22)
        if abs(sx - sy) <= 0.25
    ]

    extracted_icons: set[str] = set()
    detected_phases: set[str] = set()
    scale_samples: list[tuple[float, float]] = []

    # 1. Multi-scale icon search across all screenshots (auto-classifies each screenshot!)
    icon_specs = {
        "btn_bid": ((int(rw * 0.25), int(rh * 0.35), int(rw * 0.50), int(rh * 0.30)), 0.72),
        "btn_double": ((int(rw * 0.20), int(rh * 0.35), int(rw * 0.60), int(rh * 0.30)), 0.72),
        "btn_play": ((int(rw * 0.42), int(rh * 0.35), int(rw * 0.40), int(rh * 0.30)), 0.72),
        "clock": ((int(rw * 0.10), int(rh * 0.15), int(rw * 0.80), int(rh * 0.50)), 0.75),
        "pass": ((int(rw * 0.10), int(rh * 0.18), int(rw * 0.80), int(rh * 0.35)), 0.72),
        "landlord": ((0, int(rh * 0.15), rw, int(rh * 0.82)), 0.75),
    }

    best_icon_hits: dict[str, tuple[float, np.ndarray, tuple[int, int, int, int], tuple[float, float]]] = {}
    for icon_name, (search_rect, thr) in icon_specs.items():
        tpl_path = base_dir / "icons" / f"{icon_name}.png"
        if not tpl_path.exists():
            continue
        base_tpl = cv2.imread(str(tpl_path), cv2.IMREAD_COLOR)
        for frame in frames:
            score, box, sc = _multiscale_search(frame, base_tpl, icon_scales, search_rect=search_rect)
            if score >= thr:
                prev = best_icon_hits.get(icon_name)
                if prev is None or score > prev[0]:
                    best_icon_hits[icon_name] = (score, frame, box, sc)

    for icon_name, (score, frame, box, sc) in best_icon_hits.items():
        save_template_crop(frame, box, out_tpl_dir / "icons" / f"{icon_name}.png")
        extracted_icons.add(icon_name)
        scale_samples.append(sc)
        if icon_name == "btn_bid":
            detected_phases.add("叫地主")
            layout.rois["btn_bid"] = _padded_roi(box, rw, rh, pad_x=40, pad_y=24)
        elif icon_name == "btn_double":
            detected_phases.add("加倍")
            layout.rois["btn_double"] = _padded_roi(box, rw, rh, pad_x=120, pad_y=24)
        elif icon_name == "btn_play":
            detected_phases.add("出牌")
            # Cover centered free-lead and right-shifted normal play button
            x, y, bw, bh = box
            layout.rois["btn_play"] = ROIRect(
                max(0.0, min(0.47, (x - 90) / rw)),
                max(0.0, (y - 24) / rh),
                min(0.40, max(0.24, (bw + 200) / rw)),
                min(0.18, (bh + 48) / rh),
            )
        elif icon_name == "pass":
            cx = box[0] + box[2] / 2.0
            roi = _padded_roi(box, rw, rh, pad_x=24, pad_y=18)
            mirrored = ROIRect(max(0.0, 1.0 - (roi.x + roi.w)), roi.y, roi.w, roi.h)
            if cx > rw * 0.5:
                layout.rois["pass_right"] = roi
                layout.rois["pass_left"] = mirrored
            else:
                layout.rois["pass_left"] = roi
                layout.rois["pass_right"] = mirrored
        elif icon_name == "landlord":
            cx, cy = box[0] + box[2] / 2.0, box[1] + box[3] / 2.0
            roi = _padded_roi(box, rw, rh, pad_x=18, pad_y=26)
            if cy > rh * 0.65:
                layout.rois["landlord_self"] = roi
            else:
                mirrored = ROIRect(max(0.0, 1.0 - (roi.x + roi.w)), roi.y, roi.w, roi.h)
                if cx > rw * 0.5:
                    layout.rois["landlord_right"] = roi
                    layout.rois["landlord_left"] = mirrored
                else:
                    layout.rois["landlord_left"] = roi
                    layout.rois["landlord_right"] = mirrored

    # 2. Estimate device card scale (sx, sy) from icon hits or fallback median
    if scale_samples:
        est_sx = float(np.median([s[0] for s in scale_samples]))
        est_sy = float(np.median([s[1] for s in scale_samples]))
    else:
        est_sx, est_sy = 1.0, 1.0

    # Refine card search scales around estimated scale
    hand_scales = [
        (round(est_sx * dx, 3), round(est_sy * dy, 3))
        for dx in (0.94, 1.0, 1.06)
        for dy in (0.94, 1.0, 1.06)
    ]
    hand_search_rect = (int(rw * 0.05), int(rh * 0.45), int(rw * 0.90), int(rh * 0.48))

    extracted_hand_ranks: set[str] = set()
    hand_y_positions: list[tuple[int, int]] = []

    for tpl_path in sorted((base_dir / "hand").glob("*.png")):
        base_tpl = cv2.imread(str(tpl_path), cv2.IMREAD_COLOR)
        if base_tpl is None:
            continue
        best_hit: tuple[float, np.ndarray, tuple[int, int, int, int], tuple[float, float]] | None = None
        for frame in frames:
            score, box, sc = _multiscale_search(frame, base_tpl, hand_scales, search_rect=hand_search_rect)
            if score >= 0.76 and (best_hit is None or score > best_hit[0]):
                best_hit = (score, frame, box, sc)

        out_path = out_tpl_dir / "hand" / tpl_path.name
        if best_hit is not None:
            _, frame, box, _ = best_hit
            save_template_crop(frame, box, out_path)
            rank_token = tpl_path.stem.split("_")[0].upper()
            extracted_hand_ranks.add(rank_token)
            hand_y_positions.append((box[1], box[1] + box[3]))
        else:
            # Scale baseline template to match this device's measured scale
            tw = max(8, int(round(base_tpl.shape[1] * est_sx)))
            th = max(10, int(round(base_tpl.shape[0] * est_sy)))
            cv2.imwrite(str(out_path), cv2.resize(base_tpl, (tw, th), interpolation=cv2.INTER_AREA))

    # Update my_hand ROI vertically based on detected hand card positions
    if hand_y_positions:
        y_min = max(0, min(y0 for y0, _ in hand_y_positions) - 48)
        y_max = min(rh, max(y1 for _, y1 in hand_y_positions) + 120)
        layout.rois["my_hand"] = ROIRect(0.06, y_min / rh, 0.88, (y_max - y_min) / rh)

    # Synthesize missing opposite-color twins from native extractions when available
    for rank in ("3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2"):
        p_b = out_tpl_dir / "hand" / f"{rank}_black.png"
        p_r = out_tpl_dir / "hand" / f"{rank}_red.png"
        if rank in extracted_hand_ranks:
            if p_b.exists() and not p_r.exists():
                cv2.imwrite(str(p_r), _swap_ink_color(cv2.imread(str(p_b)), to_red=True))
            elif p_r.exists() and not p_b.exists():
                cv2.imwrite(str(p_b), _swap_ink_color(cv2.imread(str(p_r)), to_red=False))

    # Populate played/ and bottom/ templates scaled from calibrated hand/ templates
    for p in (out_tpl_dir / "hand").glob("*.png"):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        cv2.imwrite(
            str(out_tpl_dir / "played" / p.name),
            cv2.resize(img, (max(8, int(round(w * 0.74))), max(10, int(round(h * 0.77)))), interpolation=cv2.INTER_AREA),
        )
        cv2.imwrite(
            str(out_tpl_dir / "bottom" / p.name),
            cv2.resize(img, (max(8, int(round(w * 0.53))), max(10, int(round(h * 0.53)))), interpolation=cv2.INTER_AREA),
        )

    # Copy any missing icons scaled from baseline
    for tpl_path in (base_dir / "icons").glob("*.png"):
        dst = out_tpl_dir / "icons" / tpl_path.name
        if not dst.exists():
            base_tpl = cv2.imread(str(tpl_path), cv2.IMREAD_COLOR)
            if base_tpl is not None:
                tw = max(8, int(round(base_tpl.shape[1] * est_sx)))
                th = max(8, int(round(base_tpl.shape[0] * est_sy)))
                cv2.imwrite(str(dst), cv2.resize(base_tpl, (tw, th), interpolation=cv2.INTER_AREA))

    out_layout_path = Path(output_layout)
    layout.save(out_layout_path)

    missing: list[str] = []
    if "btn_bid" not in extracted_icons:
        missing.append("未检测到叫地主界面")
    if "btn_double" not in extracted_icons:
        missing.append("未检测到加倍界面")
    if "btn_play" not in extracted_icons:
        missing.append("未检测到己方出牌界面")
    if "landlord" not in extracted_icons:
        missing.append("未检测到地主徽章")

    return CalibrationReport(
        screenshots_used=len(frames),
        detected_phases=tuple(sorted(detected_phases)),
        extracted_hand_ranks=tuple(sorted(extracted_hand_ranks)),
        extracted_icons=tuple(sorted(extracted_icons)),
        estimated_scale=(est_sx, est_sy),
        missing_items=tuple(missing),
        layout_path=out_layout_path,
        templates_dir=out_tpl_dir,
    )
