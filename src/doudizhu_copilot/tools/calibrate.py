from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from doudizhu_copilot.capture.scrcpy import ScrcpyCapture, ScrcpyConnectionConfig
from doudizhu_copilot.capture.video_file import VideoFileCapture
from doudizhu_copilot.recognition.layout import DEFAULT_ROI_KEYS, LayoutConfig, ROIRect
from doudizhu_copilot.recognition.opencv_template import OpenCVTemplateRecognizer


def save_template_crop(
    frame_bgr: np.ndarray,
    rect_px: tuple[int, int, int, int],
    output_path: str | Path,
) -> Path:
    """Crop (x, y, w, h) from frame_bgr and save as a PNG template."""
    x, y, w, h = rect_px
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid crop size: {rect_px}")
    crop = frame_bgr[y : y + h, x : x + w]
    if crop.size == 0:
        raise ValueError(f"Empty crop at {rect_px} for frame shape {frame_bgr.shape}")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out), crop)
    if not ok:
        raise OSError(f"Failed to write template image to {out}")
    return out


def draw_debug_overlay(frame_bgr: np.ndarray, layout: LayoutConfig, boxes=()) -> np.ndarray:
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    for name, rect in layout.rois.items():
        x, y, rw, rh = rect.to_pixels(w, h)
        cv2.rectangle(canvas, (x, y), (x + rw, y + rh), (255, 180, 0), 1)
        cv2.putText(canvas, name, (x + 2, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 0), 1)
    for box in boxes:
        bx, by, bw, bh = box.rect_px
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), box.color_bgr, 2)
        cv2.putText(
            canvas,
            f"{box.label} ({box.score:.2f})",
            (bx, max(12, by - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            box.color_bgr,
            1,
        )
    return canvas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Interactive ROI & 3-zone template calibrator for doudizhu-copilot")
    parser.add_argument("--video", type=str, help="Path to recorded MP4 match video")
    parser.add_argument("--time", type=float, default=25.0, help="Timestamp (seconds) to grab from --video")
    parser.add_argument("--scrcpy", action="store_true", help="Grab live frame from an existing scrcpy window")
    parser.add_argument("--layout", type=str, default="config/layout.json", help="Output layout.json path")
    parser.add_argument("--templates", type=str, default="config/templates", help="Templates root directory")
    parser.add_argument("--mode", choices=("rois", "template", "preview"), default="preview")
    parser.add_argument("--zone", choices=("hand", "played", "bottom", "icons"), default="hand")
    parser.add_argument("--name", type=str, help="Template filename stem (e.g. A_red, 4_black, clock, pass)")
    args = parser.parse_args(argv)

    layout_path = Path(args.layout)
    layout = LayoutConfig.load(layout_path) if layout_path.exists() else LayoutConfig.default_happy_doudizhu()

    if args.video:
        cap = VideoFileCapture(args.video, target_size=layout.reference_size)
        cap.start()
        frame = cap.frame_at(args.time)
        cap.stop()
    elif args.scrcpy:
        cap = ScrcpyCapture(ScrcpyConnectionConfig(attach_existing=True, target_size=layout.reference_size))
        cap.start()
        frame = cap.get_frame()
        cap.stop()
    else:
        parser.error("Provide either --video <path.mp4> or --scrcpy")
        return 2

    if frame is None:
        print("Failed to capture frame.")
        return 1

    h, w = frame.image.shape[:2]

    if args.mode == "rois":
        print("Select each ROI and press ENTER/SPACE; press C to keep existing ROI.")
        for key in DEFAULT_ROI_KEYS:
            preview = draw_debug_overlay(frame.image, layout)
            x, y, rw, rh = cv2.selectROI(f"Select ROI: {key}", preview, fromCenter=False, showCrosshair=True)
            cv2.destroyAllWindows()
            if rw > 0 and rh > 0:
                layout.rois[key] = ROIRect(x / w, y / h, rw / w, rh / h)
        layout.save(layout_path)
        print(f"Saved layout to {layout_path}")
    elif args.mode == "template":
        if not args.name:
            parser.error("--name is required in template mode (e.g. --zone hand --name A_red)")
        x, y, rw, rh = cv2.selectROI(f"Crop {args.zone}/{args.name}", frame.image, fromCenter=False, showCrosshair=True)
        cv2.destroyAllWindows()
        if rw > 0 and rh > 0:
            out = save_template_crop(frame.image, (int(x), int(y), int(rw), int(rh)), Path(args.templates) / args.zone / f"{args.name}.png")
            print(f"Saved template to {out}")
    else:
        recognizer = OpenCVTemplateRecognizer(layout=layout, templates_dir=args.templates)
        obs = recognizer.recognize(frame)
        print("Detected hand:", [r.value for r in obs.my_hand])
        print("Detected bottom:", [r.value for r in obs.bottom_cards])
        print("Active seat:", obs.active_seat, "| Landlord:", obs.landlord_seat, "| Phase:", obs.ui_phase_hint)
        vis = draw_debug_overlay(frame.image, layout, obs.debug_boxes)
        cv2.imshow("doudizhu-copilot calibration preview (press any key)", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0
