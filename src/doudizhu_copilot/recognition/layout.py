from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path


@dataclass(frozen=True)
class ROIRect:
    x: float
    y: float
    w: float
    h: float

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        px = max(0, int(round(self.x * width)))
        py = max(0, int(round(self.y * height)))
        pw = max(1, int(round(self.w * width)))
        ph = max(1, int(round(self.h * height)))
        pw = min(pw, max(1, width - px))
        ph = min(ph, max(1, height - py))
        return (px, py, pw, ph)

    def to_dict(self) -> dict[str, float]:
        return {"x": round(self.x, 4), "y": round(self.y, 4), "w": round(self.w, 4), "h": round(self.h, 4)}

    @classmethod
    def from_dict(cls, data: dict[str, float]) -> ROIRect:
        return cls(
            x=float(data["x"]),
            y=float(data["y"]),
            w=float(data["w"]),
            h=float(data["h"]),
        )


DEFAULT_ROI_KEYS: tuple[str, ...] = (
    "my_hand",
    "bottom_cards",
    "play_self",
    "play_right",
    "play_left",
    "pass_self",
    "pass_right",
    "pass_left",
    "clock_self",
    "clock_right",
    "clock_left",
    "landlord_self",
    "landlord_right",
    "landlord_left",
    "btn_bid",
    "btn_double",
    "btn_play",
)


@dataclass
class LayoutConfig:
    reference_size: tuple[int, int] = (1280, 720)
    rois: dict[str, ROIRect] = field(default_factory=dict)
    thresholds: dict[str, float] = field(
        default_factory=lambda: {"hand": 0.85, "played": 0.85, "bottom": 0.85, "icon": 0.80}
    )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "reference_size": list(self.reference_size),
            "thresholds": self.thresholds,
            "rois": {k: v.to_dict() for k, v in self.rois.items()},
        }
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> LayoutConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        ref = tuple(int(v) for v in data.get("reference_size", [1280, 720]))
        rois = {k: ROIRect.from_dict(v) for k, v in data.get("rois", {}).items()}
        thresholds = {k: float(v) for k, v in data.get("thresholds", {}).items()}
        return cls(reference_size=(ref[0], ref[1]), rois=rois, thresholds=thresholds)

    @classmethod
    def default_happy_doudizhu(cls) -> LayoutConfig:
        """Normalized 16:9 ROIs derived from the recorded Happy Dou Dizhu match."""
        return cls(
            reference_size=(1280, 720),
            rois={
                "my_hand": ROIRect(0.10, 0.56, 0.82, 0.32),
                "bottom_cards": ROIRect(0.42, 0.12, 0.09, 0.10),
                "play_self": ROIRect(0.32, 0.30, 0.36, 0.18),
                "play_right": ROIRect(0.54, 0.28, 0.32, 0.20),
                "play_left": ROIRect(0.13, 0.28, 0.32, 0.20),
                "pass_self": ROIRect(0.42, 0.42, 0.16, 0.10),
                "pass_right": ROIRect(0.70, 0.30, 0.14, 0.10),
                "pass_left": ROIRect(0.15, 0.30, 0.14, 0.10),
                "clock_self": ROIRect(0.45, 0.45, 0.10, 0.12),
                "clock_right": ROIRect(0.78, 0.25, 0.10, 0.12),
                "clock_left": ROIRect(0.12, 0.25, 0.10, 0.12),
                "landlord_self": ROIRect(0.80, 0.58, 0.12, 0.12),
                "landlord_right": ROIRect(0.86, 0.30, 0.10, 0.12),
                "landlord_left": ROIRect(0.04, 0.30, 0.10, 0.12),
                "btn_bid": ROIRect(0.34, 0.45, 0.32, 0.12),
                "btn_double": ROIRect(0.28, 0.45, 0.44, 0.12),
                "btn_play": ROIRect(0.30, 0.45, 0.40, 0.12),
            },
            thresholds={"hand": 0.85, "played": 0.85, "bottom": 0.85, "icon": 0.80},
        )
