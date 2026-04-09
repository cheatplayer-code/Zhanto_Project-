# Football academy single-player model
# Monolithic single-file version built from the modular source.
# This file contains MODEL CODE ONLY (no Kaggle launcher/orchestration).

from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import copy
import json
import math
import os
import shutil

import cv2
import matplotlib.pyplot as plt
import numpy as np




# ===== MODULE: utils.py =====

import json
from datetime import datetime
from pathlib import Path
import numpy as np
from typing import Any, Dict, Optional


def current_utc_iso() -> str:
    return datetime.utcnow().isoformat() + "Z"


def round_float(x: Optional[float], digits: int = 4) -> Optional[float]:
    if x is None:
        return None
    return round(float(x), digits)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(obj: Any):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return str(obj)


def save_json(data: Dict[str, Any], path: Path | str) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=_json_default)


def clamp_int(value: int, lo: int, hi: int) -> int:
    return max(lo, min(value, hi))


def to_int_or_none(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    return int(round(float(value)))


def normalize_optional_string(value: Any) -> Optional[str]:
    if value is None:
        return None
    value = str(value).strip()
    return value if value else None



# ===== MODULE: geometry.py =====

from typing import Any, Dict, Optional


Bbox = Dict[str, int]
Point = Dict[str, int]


def bbox_center_xy(bbox_xyxy: Bbox) -> Point:
    return {
        "x": int(round((bbox_xyxy["x1"] + bbox_xyxy["x2"]) / 2.0)),
        "y": int(round((bbox_xyxy["y1"] + bbox_xyxy["y2"]) / 2.0)),
    }


def make_valid_bbox_xyxy_or_none(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    image_w: int,
    image_h: int,
) -> Optional[Bbox]:
    if image_w < 2 or image_h < 2:
        return None

    x1 = clamp_int(int(x1), 0, image_w - 1)
    y1 = clamp_int(int(y1), 0, image_h - 1)
    x2 = clamp_int(int(x2), 0, image_w - 1)
    y2 = clamp_int(int(y2), 0, image_h - 1)

    if x1 < x2 and y1 < y2:
        return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}

    if x1 >= x2:
        cx = clamp_int(int(round((x1 + x2) / 2.0)), 0, image_w - 1)
        if cx <= 0:
            x1, x2 = 0, 1
        elif cx >= image_w - 1:
            x1, x2 = image_w - 2, image_w - 1
        else:
            x1, x2 = cx - 1, cx + 1

    if y1 >= y2:
        cy = clamp_int(int(round((y1 + y2) / 2.0)), 0, image_h - 1)
        if cy <= 0:
            y1, y2 = 0, 1
        elif cy >= image_h - 1:
            y1, y2 = image_h - 2, image_h - 1
        else:
            y1, y2 = cy - 1, cy + 1

    x1 = clamp_int(x1, 0, image_w - 1)
    y1 = clamp_int(y1, 0, image_h - 1)
    x2 = clamp_int(x2, 0, image_w - 1)
    y2 = clamp_int(y2, 0, image_h - 1)

    if x1 < x2 and y1 < y2:
        return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
    return None


def expand_bbox_xyxy(
    bbox_xyxy: Bbox,
    image_w: int,
    image_h: int,
    expand_ratio: float = 0.0,
    min_pad_px: int = 0,
    pad_px: Optional[int] = None,
) -> Optional[Bbox]:
    x1, y1, x2, y2 = (
        int(bbox_xyxy["x1"]),
        int(bbox_xyxy["y1"]),
        int(bbox_xyxy["x2"]),
        int(bbox_xyxy["y2"]),
    )
    w = x2 - x1
    h = y2 - y1
    if w <= 0 or h <= 0:
        return None

    if pad_px is None:
        pad_x = max(min_pad_px, int(round(w * float(expand_ratio) / 2.0)))
        pad_y = max(min_pad_px, int(round(h * float(expand_ratio) / 2.0)))
    else:
        pad_x = pad_y = int(pad_px)

    return make_valid_bbox_xyxy_or_none(
        x1=x1 - pad_x,
        y1=y1 - pad_y,
        x2=x2 + pad_x,
        y2=y2 + pad_y,
        image_w=image_w,
        image_h=image_h,
    )


def build_box_from_point(
    point_xy: Point,
    image_w: int,
    image_h: int,
    box_w: int,
    box_h: int,
) -> Optional[Bbox]:
    cx = int(point_xy["x"])
    cy = int(point_xy["y"])
    half_w = max(1, int(round(box_w / 2.0)))
    half_h = max(1, int(round(box_h / 2.0)))
    return make_valid_bbox_xyxy_or_none(
        x1=cx - half_w,
        y1=cy - half_h,
        x2=cx + half_w,
        y2=cy + half_h,
        image_w=image_w,
        image_h=image_h,
    )



# ===== MODULE: video_io.py =====

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import cv2



@dataclass
class VideoReader:
    video_path: Path

    def __post_init__(self) -> None:
        self.video_path = Path(self.video_path)
        self.cap = cv2.VideoCapture(str(self.video_path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video: {self.video_path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self._last_index: Optional[int] = None

    def release(self) -> None:
        if getattr(self, "cap", None) is not None:
            self.cap.release()

    def metadata(self) -> Dict[str, Any]:
        duration_sec = (self.frame_count / self.fps) if self.fps and self.frame_count > 0 else None
        return {
            "video_path": str(self.video_path),
            "fps": self.fps,
            "frame_count": self.frame_count,
            "width": self.width,
            "height": self.height,
            "duration_sec": duration_sec,
        }

    def read_frame(self, frame_index: int) -> Dict[str, Any]:
        if self.frame_count <= 0:
            raise RuntimeError(f"Video has no readable frames: {self.video_path}")
        frame_index = clamp_int(int(frame_index), 0, self.frame_count - 1)
        if self._last_index is None or frame_index != self._last_index + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame_bgr = self.cap.read()
        if not ok or frame_bgr is None:
            raise RuntimeError(f"Failed to read frame {frame_index} from {self.video_path}")
        self._last_index = frame_index
        frame_time_sec = (frame_index / self.fps) if self.fps else None
        return {
            "frame_index": frame_index,
            "frame_bgr": frame_bgr,
            "frame_height": int(frame_bgr.shape[0]),
            "frame_width": int(frame_bgr.shape[1]),
            "frame_time_sec": frame_time_sec,
            "video_fps": self.fps,
            "video_path": str(self.video_path),
        }

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def get_video_metadata(video_path: Path) -> Dict[str, Any]:
    with VideoReader(video_path) as reader:
        meta = reader.metadata()
    return {
        "video_path": meta["video_path"],
        "fps": meta["fps"],
        "frame_count": meta["frame_count"],
        "frame_width": meta["width"],
        "frame_height": meta["height"],
        "duration_sec": meta["duration_sec"],
    }


def read_video_frame_at_index(video_path: Path, frame_index: int) -> Dict[str, Any]:
    with VideoReader(video_path) as reader:
        return reader.read_frame(frame_index)



# ===== MODULE: vision_utils.py =====

from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np



def load_image_bgr(image_path: Path):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Failed to load image: {image_path}")
    return image


def prepare_match_gray(image_bgr) -> np.ndarray:
    if image_bgr is None:
        raise RuntimeError("prepare_match_gray received None image")
    if len(image_bgr.shape) == 2:
        return image_bgr
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)


def crop_bbox_from_frame(frame_bgr, bbox_xyxy: Bbox):
    x1, y1, x2, y2 = bbox_xyxy["x1"], bbox_xyxy["y1"], bbox_xyxy["x2"], bbox_xyxy["y2"]
    if not (x1 < x2 and y1 < y2):
        return None
    crop = frame_bgr[y1:y2, x1:x2]
    if crop is None or crop.size == 0:
        return None
    h, w = crop.shape[:2]
    if w <= 0 or h <= 0:
        return None
    return crop


def draw_bbox(image, bbox_xyxy: Bbox, color, thickness: int, label: Optional[str] = None):
    x1, y1, x2, y2 = bbox_xyxy["x1"], bbox_xyxy["y1"], bbox_xyxy["x2"], bbox_xyxy["y2"]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    if label:
        cv2.putText(
            image,
            label,
            (max(5, x1), max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )


def draw_center(image, center_xy: Point, color, radius: int = 5):
    cv2.circle(image, (center_xy["x"], center_xy["y"]), radius, color, -1)



# ===== MODULE: identity_bank.py =====

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class IdentityEmbeddingConfig:
    full_size: Tuple[int, int] = (48, 96)
    torso_size: Tuple[int, int] = (40, 48)
    hsv_bins: Tuple[int, int, int] = (8, 6, 6)
    lab_bins: Tuple[int, int, int] = (6, 6, 6)
    grad_bins: int = 12
    torso_top_ratio: float = 0.18
    torso_bottom_ratio: float = 0.68
    torso_margin_ratio: float = 0.12
    topk_average_k: int = 3


def _safe_resize(image_bgr: Optional[np.ndarray], size_wh: Tuple[int, int]) -> Optional[np.ndarray]:
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        return None
    w, h = int(size_wh[0]), int(size_wh[1])
    if w <= 0 or h <= 0:
        return None
    return cv2.resize(image_bgr, (w, h), interpolation=cv2.INTER_LINEAR)


def _l2_normalize(vec: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if vec is None:
        return None
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-9:
        return None
    return (vec.astype(np.float32) / norm).astype(np.float32)


def extract_torso_crop(image_bgr: Optional[np.ndarray], cfg: IdentityEmbeddingConfig) -> Optional[np.ndarray]:
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        return None

    h, w = image_bgr.shape[:2]
    if h < 8 or w < 8:
        return None

    y1 = int(round(h * float(cfg.torso_top_ratio)))
    y2 = int(round(h * float(cfg.torso_bottom_ratio)))
    margin = int(round(w * float(cfg.torso_margin_ratio)))
    x1 = int(max(0, margin))
    x2 = int(min(w, w - margin))

    if y2 <= y1 or x2 <= x1:
        return None

    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return crop


def _hist_features(image_bgr: Optional[np.ndarray], color_space: str, bins: Tuple[int, int, int]) -> Optional[np.ndarray]:
    if image_bgr is None or image_bgr.size == 0:
        return None

    if color_space == "hsv":
        converted = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        ranges = [0, 180, 0, 256, 0, 256]
    elif color_space == "lab":
        converted = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        ranges = [0, 256, 0, 256, 0, 256]
    else:
        raise ValueError(f"Unsupported color_space: {color_space}")

    hist = cv2.calcHist([converted], [0, 1, 2], None, list(map(int, bins)), ranges)
    if hist is None:
        return None
    hist = cv2.normalize(hist, None).flatten().astype(np.float32)
    return _l2_normalize(hist)


def _gradient_features(image_bgr: Optional[np.ndarray], grad_bins: int) -> Optional[np.ndarray]:
    if image_bgr is None or image_bgr.size == 0:
        return None

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)

    hist, _ = np.histogram(
        angle.flatten(),
        bins=int(grad_bins),
        range=(0.0, 360.0),
        weights=magnitude.flatten(),
    )
    hist = hist.astype(np.float32)
    return _l2_normalize(hist)


def build_handcrafted_embedding(image_bgr: Optional[np.ndarray], cfg: IdentityEmbeddingConfig, size_wh: Tuple[int, int]) -> Optional[np.ndarray]:
    resized = _safe_resize(image_bgr, size_wh)
    if resized is None:
        return None

    hsv = _hist_features(resized, "hsv", cfg.hsv_bins)
    lab = _hist_features(resized, "lab", cfg.lab_bins)
    grad = _gradient_features(resized, cfg.grad_bins)

    parts: List[np.ndarray] = []
    for p in (hsv, lab, grad):
        if p is not None:
            parts.append(p)

    if not parts:
        return None

    emb = np.concatenate(parts).astype(np.float32)
    return _l2_normalize(emb)


def cosine_similarity(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[float]:
    if a is None or b is None:
        return None
    if a.shape != b.shape:
        return None
    score = float(np.dot(a, b))
    score = max(-1.0, min(1.0, score))
    return (score + 1.0) / 2.0


def make_identity_entry(
    crop_bgr: Optional[np.ndarray],
    source_label: str,
    score_hint: Optional[float] = None,
    cfg: Optional[IdentityEmbeddingConfig] = None,
) -> Optional[Dict[str, Any]]:
    if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
        return None

    cfg = cfg or IdentityEmbeddingConfig()
    torso_bgr = extract_torso_crop(crop_bgr, cfg)

    full_embedding = build_handcrafted_embedding(crop_bgr, cfg, cfg.full_size)
    torso_embedding = build_handcrafted_embedding(torso_bgr, cfg, cfg.torso_size) if torso_bgr is not None else None

    if full_embedding is None and torso_embedding is None:
        return None

    return {
        "source_label": str(source_label),
        "score_hint": float(score_hint) if score_hint is not None else None,
        "full_embedding": full_embedding,
        "torso_embedding": torso_embedding,
    }


def score_identity_entry(candidate_crop_bgr: Optional[np.ndarray], entry: Dict[str, Any], cfg: Optional[IdentityEmbeddingConfig] = None) -> Optional[float]:
    if candidate_crop_bgr is None or entry is None:
        return None

    cfg = cfg or IdentityEmbeddingConfig()
    torso_bgr = extract_torso_crop(candidate_crop_bgr, cfg)
    cand_full = build_handcrafted_embedding(candidate_crop_bgr, cfg, cfg.full_size)
    cand_torso = build_handcrafted_embedding(torso_bgr, cfg, cfg.torso_size) if torso_bgr is not None else None

    sims: List[Tuple[float, float]] = []
    full_sim = cosine_similarity(cand_full, entry.get("full_embedding"))
    torso_sim = cosine_similarity(cand_torso, entry.get("torso_embedding"))

    if full_sim is not None:
        sims.append((float(full_sim), 0.55))
    if torso_sim is not None:
        sims.append((float(torso_sim), 0.45))

    if not sims:
        return None

    total_w = float(sum(w for _, w in sims))
    score = float(sum(v * w for v, w in sims) / total_w)
    return max(0.0, min(1.0, score))


def score_identity_bank(
    candidate_crop_bgr: Optional[np.ndarray],
    bank_entries: Iterable[Dict[str, Any]],
    cfg: Optional[IdentityEmbeddingConfig] = None,
) -> Dict[str, Any]:
    cfg = cfg or IdentityEmbeddingConfig()

    scored: List[Tuple[float, str]] = []
    for entry in bank_entries:
        score = score_identity_entry(candidate_crop_bgr, entry, cfg)
        if score is not None:
            scored.append((float(score), str(entry.get("source_label", "identity_bank"))))

    if not scored:
        return {
            "best_score": None,
            "avg_topk_score": None,
            "best_source": None,
            "match_count": 0,
        }

    scored.sort(key=lambda x: x[0], reverse=True)
    topk = scored[: max(1, int(cfg.topk_average_k))]

    return {
        "best_score": float(scored[0][0]),
        "avg_topk_score": float(np.mean([s for s, _ in topk])),
        "best_source": scored[0][1],
        "match_count": len(scored),
    }



# ===== MODULE: team_color.py =====

from dataclasses import dataclass
from typing import Any, Dict, Optional

import cv2
import numpy as np



@dataclass
class TeamColorConfig:
    hsv_bins: tuple[int, int] = (18, 8)
    green_hue_low: int = 35
    green_hue_high: int = 95
    min_saturation: int = 35
    min_value: int = 35


DEFAULT_TEAM_COLOR_CFG = TeamColorConfig()


def _mask_non_grass_hsv(hsv: np.ndarray, cfg: TeamColorConfig) -> np.ndarray:
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    green_mask = (h >= cfg.green_hue_low) & (h <= cfg.green_hue_high) & (s >= cfg.min_saturation) & (v >= cfg.min_value)
    valid = (~green_mask) & (s >= cfg.min_saturation) & (v >= cfg.min_value)
    return valid.astype(np.uint8)


def build_team_color_signature(crop_bgr, cfg: TeamColorConfig = DEFAULT_TEAM_COLOR_CFG) -> Optional[Dict[str, Any]]:
    if crop_bgr is None or getattr(crop_bgr, 'size', 0) == 0:
        return None
    torso = extract_torso_crop(crop_bgr, IdentityEmbeddingConfig())
    image = torso if torso is not None else crop_bgr
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = _mask_non_grass_hsv(hsv, cfg)
    if int(mask.sum()) < 20:
        mask = None
    hist = cv2.calcHist([hsv], [0, 1], mask, [cfg.hsv_bins[0], cfg.hsv_bins[1]], [0, 180, 0, 256])
    if hist is None:
        return None
    hist = cv2.normalize(hist, None).flatten().astype(np.float32)
    if float(np.linalg.norm(hist)) <= 1e-9:
        return None
    hist /= float(np.linalg.norm(hist))
    return {
        'hist': hist,
        'source': 'torso_hsv_hist',
        'pixel_count': int(mask.sum()) if mask is not None else int(hsv.shape[0] * hsv.shape[1]),
    }


def score_team_color_signature(candidate_crop_bgr, signature: Optional[Dict[str, Any]], cfg: TeamColorConfig = DEFAULT_TEAM_COLOR_CFG) -> Optional[float]:
    if signature is None:
        return None
    cand = build_team_color_signature(candidate_crop_bgr, cfg)
    if cand is None:
        return None
    a = cand.get('hist')
    b = signature.get('hist')
    if a is None or b is None:
        return None
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    if a.shape != b.shape:
        return None
    sim = float(np.dot(a, b))
    sim = max(-1.0, min(1.0, sim))
    return (sim + 1.0) / 2.0


def infer_role_side_hint(role_hint: Optional[str]) -> Optional[str]:
    if not role_hint:
        return None
    role = str(role_hint).strip().lower()
    left_roles = {'lb','lwb','lm','lw','lcm','lcb','lf'}
    right_roles = {'rb','rwb','rm','rw','rcm','rcb','rf'}
    center_roles = {'cb','cm','cam','cdm','cf','st','gk','dm','am'}
    if role in left_roles:
        return 'left'
    if role in right_roles:
        return 'right'
    if role in center_roles:
        return 'center'
    if role.startswith('l'):
        return 'left'
    if role.startswith('r'):
        return 'right'
    return None


def score_role_side_prior(candidate_bbox_xyxy: Optional[Dict[str, int]], frame_width: int, role_hint: Optional[str]) -> Optional[float]:
    side = infer_role_side_hint(role_hint)
    if side is None or candidate_bbox_xyxy is None or frame_width <= 1:
        return None
    cx = bbox_center_xy(candidate_bbox_xyxy)['x'] / float(frame_width)
    if side == 'left':
        return max(0.0, min(1.0, 1.0 - cx))
    if side == 'right':
        return max(0.0, min(1.0, cx))
    # center roles: prefer middle third softly
    return max(0.0, 1.0 - abs(cx - 0.5) * 2.0)



# ===== MODULE: detector_rescue.py =====

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2



@dataclass
class RescueDetectorConfig:
    weights: str = "yolov8n.pt"
    conf: float = 0.15
    iou: float = 0.50
    min_box_area: int = 350
    expand_px: int = 4
    max_candidates: int = 8
    class_person_id: int = 0


_DETECTOR_CACHE: Dict[str, Any] = {}


def _lazy_load_yolo(weights: str):
    cached = _DETECTOR_CACHE.get(weights)
    if cached is not None:
        return cached

    try:
        from ultralytics import YOLO
    except Exception:
        _DETECTOR_CACHE[weights] = None
        return None

    model = YOLO(weights)
    _DETECTOR_CACHE[weights] = model
    return model


def _candidate_center(bbox_xyxy: Dict[str, int]) -> Dict[str, int]:
    return {
        "x": int(round((int(bbox_xyxy["x1"]) + int(bbox_xyxy["x2"])) / 2.0)),
        "y": int(round((int(bbox_xyxy["y1"]) + int(bbox_xyxy["y2"])) / 2.0)),
    }


def detect_player_candidates_in_roi(
    frame_bgr,
    roi_xyxy: Dict[str, int],
    cfg: RescueDetectorConfig,
) -> List[Dict[str, Any]]:
    if frame_bgr is None or roi_xyxy is None:
        return []

    valid_roi = make_valid_bbox_xyxy_or_none(
        x1=int(roi_xyxy['x1']),
        y1=int(roi_xyxy['y1']),
        x2=int(roi_xyxy['x2']),
        y2=int(roi_xyxy['y2']),
        image_w=int(frame_bgr.shape[1]),
        image_h=int(frame_bgr.shape[0]),
    )
    if valid_roi is None:
        return []

    roi_bgr = crop_bbox_from_frame(frame_bgr, valid_roi)
    if roi_bgr is None or roi_bgr.size == 0:
        return []

    model = _lazy_load_yolo(cfg.weights)
    if model is None:
        return []

    results = model.predict(
        source=roi_bgr,
        conf=float(cfg.conf),
        iou=float(cfg.iou),
        verbose=False,
    )
    if not results:
        return []

    raw_boxes = getattr(results[0], "boxes", None)
    if raw_boxes is None:
        return []

    roi_h, roi_w = roi_bgr.shape[:2]
    proposals: List[Dict[str, Any]] = []
    x_off = int(valid_roi["x1"])
    y_off = int(valid_roi["y1"])

    for box in raw_boxes:
        try:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()
        except Exception:
            continue

        if cls_id != int(cfg.class_person_id):
            continue

        bbox = {
            "x1": int(round(x1)) + x_off,
            "y1": int(round(y1)) + y_off,
            "x2": int(round(x2)) + x_off,
            "y2": int(round(y2)) + y_off,
        }
        bbox = expand_bbox_xyxy(
            bbox,
            image_w=int(frame_bgr.shape[1]),
            image_h=int(frame_bgr.shape[0]),
            expand_ratio=1.0,
            pad_px=int(cfg.expand_px),
        )
        bbox = make_valid_bbox_xyxy_or_none(
            x1=int(bbox["x1"]),
            y1=int(bbox["y1"]),
            x2=int(bbox["x2"]),
            y2=int(bbox["y2"]),
            image_w=int(frame_bgr.shape[1]),
            image_h=int(frame_bgr.shape[0]),
        )
        if bbox is None:
            continue

        area = max(0, int(bbox["x2"]) - int(bbox["x1"])) * max(0, int(bbox["y2"]) - int(bbox["y1"]))
        if area < int(cfg.min_box_area):
            continue

        proposals.append({
            "proposal_source": "roi_detector",
            "proposal_template_scale": None,
            "proposal_raw_match_score": float(conf),
            "candidate_bbox_xyxy": bbox,
            "candidate_center_xy": _candidate_center(bbox),
            "candidate_area": int(area),
        })

    proposals.sort(
        key=lambda p: (
            float(p.get("proposal_raw_match_score") or 0.0),
            float(p.get("candidate_area") or 0.0),
        ),
        reverse=True,
    )
    return proposals[: int(cfg.max_candidates)]



# ===== MODULE: seed_pack.py =====

from pathlib import Path
from typing import Any, Dict, Optional

import cv2



def _save_image_if_valid(image_bgr, output_path: Path) -> Optional[str]:
    if image_bgr is None or getattr(image_bgr, 'size', 0) == 0:
        return None
    ensure_dir(output_path.parent)
    ok = cv2.imwrite(str(output_path), image_bgr)
    return str(output_path) if ok else None


def build_seed_identity_pack(
    localization: Dict[str, Any],
    working_video_path: Path,
    preview_root: Path,
) -> Dict[str, Any]:
    frame_index = int(localization['working_video_selection_frame_index'])
    frame_info = read_video_frame_at_index(working_video_path, frame_index)
    frame_bgr = frame_info['frame_bgr']
    frame_w = int(frame_info['frame_width'])
    frame_h = int(frame_info['frame_height'])
    target_bbox = localization['initial_target_region_xyxy']

    base_crop = crop_bbox_from_frame(frame_bgr, target_bbox)
    torso_crop = extract_torso_crop(base_crop, IdentityEmbeddingConfig()) if base_crop is not None else None
    expanded_bbox = expand_bbox_xyxy(target_bbox, image_w=frame_w, image_h=frame_h, expand_ratio=0.35, min_pad_px=4)
    expanded_crop = crop_bbox_from_frame(frame_bgr, expanded_bbox) if expanded_bbox is not None else None

    prev_crop = None
    if frame_index > 0:
        prev_info = read_video_frame_at_index(working_video_path, frame_index - 1)
        prev_crop = crop_bbox_from_frame(prev_info['frame_bgr'], target_bbox)
    next_crop = None
    video_meta = get_video_metadata(working_video_path)
    total_frames = int(video_meta.get('frame_count') or 0)
    if total_frames > 0 and frame_index + 1 < total_frames:
        next_info = read_video_frame_at_index(working_video_path, frame_index + 1)
        next_crop = crop_bbox_from_frame(next_info['frame_bgr'], target_bbox)

    paths = {
        'seed_full_crop': _save_image_if_valid(base_crop, preview_root / 'seed_full_crop.jpg'),
        'seed_torso_crop': _save_image_if_valid(torso_crop, preview_root / 'seed_torso_crop.jpg'),
        'seed_expanded_crop': _save_image_if_valid(expanded_crop, preview_root / 'seed_expanded_crop.jpg'),
        'seed_prev_crop': _save_image_if_valid(prev_crop, preview_root / 'seed_prev_crop.jpg'),
        'seed_next_crop': _save_image_if_valid(next_crop, preview_root / 'seed_next_crop.jpg'),
    }

    team_sig = build_team_color_signature(base_crop)
    seed_identity = {
        'seed_identity_ready': True,
        'selection_frame_index': frame_index,
        'selection_frame_time_sec': localization.get('selection_frame_time_sec'),
        'target_bbox_xyxy': target_bbox,
        'expanded_bbox_xyxy': expanded_bbox,
        'crop_paths': paths,
        'team_color_signature_ready': team_sig is not None,
        'team_color_signature': team_sig,
    }
    return seed_identity



# ===== MODULE: policy_hardening.py =====

from dataclasses import dataclass, replace
from typing import Any, Dict


@dataclass(frozen=True)
class Stage5TuningProfile:
    name: str = "balanced_mvp_v1"
    no_candidate_lost_after: int = 4
    manual_relock_after_lost_frames: int = 18
    weak_visible_composite_min: float = 0.56
    relink_composite_min: float = 0.74
    visible_min_fixed_confirmation: float = 0.28
    visible_min_identity_confirmation: float = 0.58
    relink_min_fixed_confirmation: float = 0.48
    relink_min_identity_confirmation: float = 0.64
    drift_signal_lost_threshold: int = 8
    dangerous_rank_gap_max: float = 0.045
    dangerous_overlap_iou_threshold: float = 0.28
    dangerous_nearby_score_delta_max: float = 0.06
    danger_search_expand_ratio_small: float = 1.75
    danger_search_expand_ratio_large: float = 2.65
    danger_search_growth_per_lost_frame: float = 0.14
    dangerous_visible_min_fixed_confirmation: float = 0.60
    dangerous_visible_min_identity_confirmation: float = 0.72
    dangerous_visible_min_composite: float = 0.78
    dangerous_visible_min_motion: float = 0.76
    safe_update_motion_min: float = 0.87
    safe_update_identity_min: float = 0.64
    safe_update_composite_min: float = 0.74
    ambiguity_hold_reacquire_after: int = 4
    hard_identity_reacquire_after: int = 2
    offscreen_reacquire_after: int = 2


DEFAULT_STAGE5_TUNING_PROFILE = Stage5TuningProfile()


def apply_stage5_tuning_profile(cfg: Any, profile: Stage5TuningProfile = DEFAULT_STAGE5_TUNING_PROFILE) -> Any:
    """Return a cfg object with more conservative MVP-oriented thresholds.

    Works with dataclass-based configs via dataclasses.replace and with mutable objects by
    assigning attributes in place.
    """
    profile_dict = profile.__dict__.copy()
    profile_dict.pop("name", None)

    try:
        return replace(cfg, **profile_dict)
    except Exception:
        for key, value in profile_dict.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
        return cfg


def update_policy_counters(memory: Dict[str, Any], *, dangerous_scene: bool, hard_identity_risk: bool, offscreen_edge: str | None) -> None:
    memory["ambiguity_hold_count"] = int(memory.get("ambiguity_hold_count", 0)) + 1 if dangerous_scene else 0
    memory["hard_identity_risk_count"] = int(memory.get("hard_identity_risk_count", 0)) + 1 if hard_identity_risk else 0
    if offscreen_edge is not None:
        if memory.get("offscreen_expected_edge") == offscreen_edge:
            memory["offscreen_edge_consistency_count"] = int(memory.get("offscreen_edge_consistency_count", 0)) + 1
        else:
            memory["offscreen_edge_consistency_count"] = 1
    else:
        memory["offscreen_edge_consistency_count"] = 0


def clear_policy_counters(memory: Dict[str, Any]) -> None:
    memory["ambiguity_hold_count"] = 0
    memory["hard_identity_risk_count"] = 0
    memory["offscreen_edge_consistency_count"] = 0


def should_escalate_hold_to_reacquire(memory: Dict[str, Any], cfg: Any, *, hard_identity_risk: bool, dangerous_scene: bool, offscreen_edge: str | None) -> bool:
    if hard_identity_risk and int(memory.get("hard_identity_risk_count", 0)) >= int(getattr(cfg, "hard_identity_reacquire_after", 2)):
        return True
    if dangerous_scene and int(memory.get("ambiguity_hold_count", 0)) >= int(getattr(cfg, "ambiguity_hold_reacquire_after", 4)):
        return True
    if offscreen_edge is not None and int(memory.get("offscreen_edge_consistency_count", 0)) >= int(getattr(cfg, "offscreen_reacquire_after", 2)):
        return True
    return False



# ===== MODULE: trust_outputs.py =====

from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np

TRUST_LABELS = ("trusted", "usable", "uncertain", "unusable")


def _coerce_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return float(default)
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip().lower()
    mapping = {
        "high": 0.85,
        "medium": 0.55,
        "low": 0.25,
        "very_high": 0.95,
        "very_low": 0.10,
        "trusted": 0.90,
        "usable": 0.60,
        "uncertain": 0.30,
        "unusable": 0.05,
        "true": 1.0,
        "false": 0.0,
    }
    if text in mapping:
        return float(mapping[text])
    try:
        return float(text)
    except Exception:
        return float(default)


def classify_record_trust(record: Dict[str, Any]) -> str:
    state = str(record.get("state") or "")
    score = _coerce_float(record.get("composite_score"), 0.0)
    certainty = _coerce_float(record.get("tracking_confidence_hint"), 0.0)
    danger = bool(record.get("dangerous_scene"))
    ambiguity = bool(record.get("identity_ambiguity"))
    drift = bool(record.get("drift_signal"))
    collapse = bool(record.get("bbox_collapse"))
    adaptive_ok = bool(record.get("adaptive_update_allowed"))

    if state in {"visible", "relinked"}:
        if (
            score >= 0.72
            and certainty >= 0.60
            and not danger
            and not ambiguity
            and not drift
            and not collapse
            and adaptive_ok
        ):
            return "trusted"
        if score >= 0.58 and certainty >= 0.40 and not collapse:
            return "usable"
        return "uncertain"

    if state == "weak_visible_hold":
        if score >= 0.55 and certainty >= 0.35 and not collapse:
            return "uncertain"
        return "unusable"

    return "unusable"


def annotate_records_with_trust(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    annotated: List[Dict[str, Any]] = []
    for r in records:
        out = dict(r)
        out["trust_label"] = classify_record_trust(out)
        out["usable_for_clips"] = out["trust_label"] in {"trusted", "usable"}
        out["usable_for_metrics"] = out["trust_label"] == "trusted"
        annotated.append(out)
    return annotated


def build_trust_spans(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not records:
        return []

    spans: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None

    for record in records:
        label = record.get("trust_label") or "unusable"
        state = record.get("state")
        frame_index = int(record.get("frame_index") or 0)
        frame_time_sec = record.get("frame_time_sec")
        score = record.get("composite_score")

        key = (label, state)
        if current is None or current["key"] != key:
            if current is not None:
                spans.append(_finalize_trust_span(current))
            current = {
                "key": key,
                "trust_label": label,
                "state": state,
                "start_frame_index": frame_index,
                "end_frame_index": frame_index,
                "start_time_sec": frame_time_sec,
                "end_time_sec": frame_time_sec,
                "frame_count": 1,
                "scores": [_coerce_float(score, 0.0)] if score is not None else [],
            }
        else:
            current["end_frame_index"] = frame_index
            current["end_time_sec"] = frame_time_sec
            current["frame_count"] += 1
            if score is not None:
                current["scores"].append(_coerce_float(score, 0.0))

    if current is not None:
        spans.append(_finalize_trust_span(current))
    return spans


def _finalize_trust_span(span: Dict[str, Any]) -> Dict[str, Any]:
    scores = span.pop("scores", [])
    if scores:
        span["avg_composite_score"] = round_float(float(np.mean(scores)), 4)
        span["max_composite_score"] = round_float(float(np.max(scores)), 4)
    else:
        span["avg_composite_score"] = None
        span["max_composite_score"] = None
    span.pop("key", None)
    return span


def build_clip_candidates(records: List[Dict[str, Any]], min_frames: int = 10) -> List[Dict[str, Any]]:
    spans = build_trust_spans(records)
    clips: List[Dict[str, Any]] = []
    clip_id = 1
    for span in spans:
        if span["trust_label"] not in {"trusted", "usable"}:
            continue
        if int(span["frame_count"]) < int(min_frames):
            continue
        clips.append(
            {
                "clip_id": f"clip_{clip_id:03d}",
                "start_frame_index": span["start_frame_index"],
                "end_frame_index": span["end_frame_index"],
                "start_time_sec": span["start_time_sec"],
                "end_time_sec": span["end_time_sec"],
                "frame_count": span["frame_count"],
                "trust_label": span["trust_label"],
                "source_state": span["state"],
                "priority_score": span["avg_composite_score"],
            }
        )
        clip_id += 1

    clips.sort(
        key=lambda x: (
            0 if x["trust_label"] == "trusted" else 1,
            -(x.get("priority_score") or 0.0),
            -int(x["frame_count"]),
        )
    )
    return clips


def build_quality_summary(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    trust_counts = Counter(str(r.get("trust_label") or "unusable") for r in records)
    state_counts = Counter(str(r.get("state") or "unknown") for r in records)
    scores = [_coerce_float(r.get("composite_score"), 0.0) for r in records if r.get("composite_score") is not None]
    switch_risk_events = sum(1 for r in records if bool(r.get("dangerous_scene")) and bool(r.get("identity_ambiguity")))
    offscreen_frames = sum(1 for r in records if str(r.get("state") or "").startswith("offscreen_"))

    def _pct(n: int):
        return round_float(100.0 * float(n) / float(total), 2) if total > 0 else None

    return {
        "processed_frame_count": total,
        "trust_counts": dict(trust_counts),
        "state_counts": dict(state_counts),
        "trusted_frame_pct": _pct(trust_counts.get("trusted", 0)),
        "usable_plus_trusted_frame_pct": _pct(trust_counts.get("trusted", 0) + trust_counts.get("usable", 0)),
        "uncertain_frame_pct": _pct(trust_counts.get("uncertain", 0)),
        "unusable_frame_pct": _pct(trust_counts.get("unusable", 0)),
        "switch_risk_event_count": int(switch_risk_events),
        "offscreen_frame_count": int(offscreen_frames),
        "average_composite_score_all": round_float(float(np.mean(scores)), 4) if scores else None,
    }


def build_stage5_trust_report(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    annotated = annotate_records_with_trust(records)
    spans = build_trust_spans(annotated)
    clips = build_clip_candidates(annotated)
    summary = build_quality_summary(annotated)
    return {
        "schema_version": "1.0",
        "quality_summary": summary,
        "trust_spans": spans,
        "clip_candidates": clips,
    }



# ===== MODULE: stress_suite.py =====

from typing import Any, Dict, List, Optional


STRESS_CASE_LIBRARY: List[Dict[str, Any]] = [
    {"case_id": "overlap_identity_conflict", "title": "Overlap / identity conflict", "goal": "Check whether the tracker holds identity when nearby players overlap or candidate ambiguity rises.", "core_signals": ["dangerous_overlap", "identity_ambiguity", "hard_identity_risk"]},
    {"case_id": "goalmouth_crowding", "title": "Goalmouth crowding", "goal": "Check whether dense-box scenes trigger false switches or unsafe updates.", "core_signals": ["goalmouth_crowding", "dangerous_scene"]},
    {"case_id": "slow_walk_hold", "title": "Slow-walk hold stability", "goal": "Check whether the tracker keeps the same player during low-motion walking / scanning phases instead of drifting.", "core_signals": ["weak_visible_hold", "low_motion", "no_relink_needed"]},
    {"case_id": "offscreen_exit_return", "title": "Off-screen exit and return", "goal": "Check whether the tracker re-acquires the correct player after edge exits.", "core_signals": ["offscreen_*", "relinked"]},
    {"case_id": "relink_after_ambiguity", "title": "Relink after ambiguity", "goal": "Check whether recovery happens after repeated ambiguity without collapsing into manual relock too early.", "core_signals": ["reacquire_pending", "relinked_confirmed"]},
    {"case_id": "manual_relock_pressure", "title": "Manual relock pressure", "goal": "Measure how often the pipeline escalates to manual relock under stress.", "core_signals": ["manual_relock_needed"]},
]


def build_stage5_stress_report(records: List[Dict[str, Any]], eval_metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    annotated = annotate_records_with_trust(records or [])
    stress_spans = detect_stage5_stress_spans(annotated)
    summary = summarize_stage5_stress(stress_spans, eval_metrics=eval_metrics)
    return {
        "schema_version": "1.0",
        "report_kind": "stage5_stress_report",
        "created_at_utc": current_utc_iso(),
        "case_library": STRESS_CASE_LIBRARY,
        "stress_summary": summary,
        "stress_spans": stress_spans,
    }


def build_eval_pack_spec() -> Dict[str, Any]:
    return {
        "schema_version": "1.0",
        "pack_kind": "stage5_eval_pack",
        "created_at_utc": current_utc_iso(),
        "recommended_cases": STRESS_CASE_LIBRARY,
        "minimum_clip_set": [
            "open_field_run", "slow_walking_player", "overlap_with_teammate", "overlap_with_opponent", "corner_crowd_box", "offscreen_left_return", "offscreen_right_return", "fast_camera_pan", "partial_occlusion", "manual_relock_edge_case",
        ],
        "core_metrics": [
            "trusted_coverage_pct", "usable_coverage_pct", "dangerous_scene_count", "manual_relock_needed_count", "offscreen_entry_count", "stress_span_count", "recovery_rate_pct",
        ],
    }


def detect_stage5_stress_spans(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not records:
        return []
    displacements = _compute_displacements(records)
    specs = [
        ("overlap_identity_conflict", _is_overlap_identity_conflict),
        ("goalmouth_crowding", _is_goalmouth_crowding),
        ("slow_walk_hold", lambda r, i, recs: _is_slow_walk_hold(r, i, recs, displacements)),
        ("offscreen_exit_return", _is_offscreen),
        ("relink_after_ambiguity", _is_relink_after_ambiguity),
        ("manual_relock_pressure", _is_manual_relock),
    ]
    spans: List[Dict[str, Any]] = []
    for case_id, predicate in specs:
        spans.extend(_build_case_spans(records, case_id, predicate))
    spans.sort(key=lambda s: (s.get("start_frame") or 0, s.get("case_id") or ""))
    return spans


def summarize_stage5_stress(stress_spans: List[Dict[str, Any]], eval_metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    severe_count = 0
    critical_count = 0
    recovered_count = 0
    manual_relock_count = 0
    longest_duration_sec = 0.0
    for span in stress_spans:
        cid = normalize_optional_string(span.get("case_id")) or "unknown"
        counts[cid] = counts.get(cid, 0) + 1
        sev = span.get("severity")
        if sev in {"high", "critical"}: severe_count += 1
        if sev == "critical": critical_count += 1
        if bool(span.get("recovered")): recovered_count += 1
        if bool(span.get("manual_relock_needed")): manual_relock_count += 1
        longest_duration_sec = max(longest_duration_sec, float(span.get("duration_sec") or 0.0))
    total = len(stress_spans)
    recovery_rate = None if total == 0 else round_float(100.0 * recovered_count / total, 2)
    readiness = "stable"
    if critical_count > 0 or manual_relock_count > 0:
        readiness = "needs_hardening"
    elif severe_count >= 3:
        readiness = "watch_closely"
    if eval_metrics:
        trusted = float(eval_metrics.get("trusted_coverage_pct") or 0.0)
        usable = float(eval_metrics.get("usable_coverage_pct") or 0.0)
        if trusted < 35.0 or usable < 55.0:
            readiness = "needs_hardening"
    return {
        "readiness": readiness,
        "stress_span_count": total,
        "case_counts": counts,
        "high_or_critical_count": severe_count,
        "critical_count": critical_count,
        "recovered_span_count": recovered_count,
        "recovery_rate_pct": recovery_rate,
        "manual_relock_span_count": manual_relock_count,
        "longest_stress_duration_sec": round_float(longest_duration_sec, 3),
        "top_risks": _top_risk_cases(counts),
    }


def _build_case_spans(records, case_id, predicate):
    spans=[]
    start=None
    for idx, rec in enumerate(records):
        active = bool(predicate(rec, idx, records))
        if active and start is None:
            start = idx
        elif not active and start is not None:
            spans.append(_finalize_span(case_id, records, start, idx-1))
            start = None
    if start is not None:
        spans.append(_finalize_span(case_id, records, start, len(records)-1))
    return spans


def _finalize_span(case_id, records, start_idx, end_idx):
    span_records = records[start_idx:end_idx+1]
    start = span_records[0]
    end = span_records[-1]
    start_time = start.get("frame_time_sec")
    end_time = end.get("frame_time_sec")
    duration_sec = None if start_time is None or end_time is None else max(0.0, float(end_time)-float(start_time))
    severity = _severity_for_span(case_id, span_records)
    recovered, recovery_kind = _recovery_outcome(records, end_idx)
    return {
        "case_id": case_id,
        "title": _case_title(case_id),
        "start_frame": start.get("frame_index"),
        "end_frame": end.get("frame_index"),
        "start_time_sec": round_float(start_time, 3),
        "end_time_sec": round_float(end_time, 3),
        "duration_frames": int(max(0, end_idx-start_idx+1)),
        "duration_sec": round_float(duration_sec, 3),
        "severity": severity,
        "recovered": recovered,
        "recovery_kind": recovery_kind,
        "manual_relock_needed": any(r.get("state") == "manual_relock_needed" for r in span_records),
        "states_seen": sorted({str(r.get("state") or "") for r in span_records}),
        "trust_labels_seen": sorted({str(r.get("trust_label") or "") for r in span_records}),
        "primary_signals": _primary_signals(case_id, span_records),
    }


def _case_title(case_id):
    for item in STRESS_CASE_LIBRARY:
        if item["case_id"] == case_id:
            return item["title"]
    return case_id


def _severity_for_span(case_id, span_records):
    duration = len(span_records)
    if case_id == "manual_relock_pressure":
        return "critical"
    if case_id == "goalmouth_crowding" and duration >= 8:
        return "high"
    if case_id == "overlap_identity_conflict" and any(bool(r.get("hard_identity_risk")) for r in span_records):
        return "high"
    if case_id == "offscreen_exit_return" and duration >= 10:
        return "high"
    if duration >= 12:
        return "medium"
    return "low"


def _recovery_outcome(records, end_idx):
    for rec in records[end_idx+1:end_idx+13]:
        state = str(rec.get("state") or "")
        if state in {"relinked", "visible"} and rec.get("trust_label") in {"trusted", "usable"}:
            return True, state
        if state == "manual_relock_needed":
            return False, "manual_relock_needed"
    return False, None


def _primary_signals(case_id, span_records):
    if case_id == "overlap_identity_conflict":
        out=[]
        if any(bool(r.get("dangerous_overlap")) for r in span_records): out.append("dangerous_overlap")
        if any(bool(r.get("identity_ambiguity")) for r in span_records): out.append("identity_ambiguity")
        if any(bool(r.get("hard_identity_risk")) for r in span_records): out.append("hard_identity_risk")
        return out
    if case_id == "goalmouth_crowding":
        out=[]
        if any(bool(r.get("goalmouth_crowding")) for r in span_records): out.append("goalmouth_crowding")
        if any(bool(r.get("dangerous_scene")) for r in span_records): out.append("dangerous_scene")
        return out
    if case_id == "slow_walk_hold":
        return ["weak_visible_hold", "low_motion"]
    if case_id == "offscreen_exit_return":
        return sorted({str(r.get("state")) for r in span_records if str(r.get("state") or "").startswith("offscreen_")})
    if case_id == "relink_after_ambiguity":
        return ["reacquire_pending", "relinked"]
    if case_id == "manual_relock_pressure":
        return ["manual_relock_needed"]
    return []


def _top_risk_cases(counts):
    return [{"case_id": k, "count": v} for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]


def _compute_displacements(records):
    out=[None]*len(records)
    prev=None
    for idx, rec in enumerate(records):
        center = rec.get("selected_center_xy") or rec.get("predicted_center_xy")
        if isinstance(center, (list, tuple)) and len(center)==2 and prev is not None:
            dx = float(center[0]) - float(prev[0])
            dy = float(center[1]) - float(prev[1])
            out[idx] = (dx*dx + dy*dy) ** 0.5
        if isinstance(center, (list, tuple)) and len(center)==2:
            prev = center
    return out


def _is_overlap_identity_conflict(rec, idx, records):
    return bool(rec.get("dangerous_overlap") or rec.get("identity_ambiguity") or rec.get("hard_identity_risk"))


def _is_goalmouth_crowding(rec, idx, records):
    return bool(rec.get("goalmouth_crowding"))


def _is_slow_walk_hold(rec, idx, records, displacements):
    disp = displacements[idx]
    state = str(rec.get("state") or "")
    nearby = int(rec.get("nearby_candidate_count") or 0)
    return state == "weak_visible_hold" and (disp is None or disp <= 6.0) and nearby <= 1


def _is_offscreen(rec, idx, records):
    return str(rec.get("state") or "").startswith("offscreen_")


def _is_relink_after_ambiguity(rec, idx, records):
    if str(rec.get("state") or "") != "relinked":
        return False
    return any(bool(r.get("identity_ambiguity") or r.get("dangerous_scene") or str(r.get("state") or "") == "reacquire_pending") for r in records[max(0, idx-8):idx])


def _is_manual_relock(rec, idx, records):
    return str(rec.get("state") or "") == "manual_relock_needed"



# ===== MODULE: activity_outputs.py =====

from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import math
import numpy as np


ACTIVITY_LABELS = (
    "stationary_scan",
    "move",
    "active_move",
    "burst_move",
    "uncertain_tracking",
    "offscreen",
)

TRUSTED_ACTIVITY_LABELS = {"stationary_scan", "move", "active_move", "burst_move"}


def _bbox_height(record: Dict[str, Any]) -> Optional[float]:
    bbox = (
        record.get("selected_target_bbox_xyxy")
        or record.get("candidate_bbox_xyxy")
        or None
    )
    if not isinstance(bbox, dict):
        return None
    try:
        y1 = float(bbox.get("y1"))
        y2 = float(bbox.get("y2"))
    except (TypeError, ValueError):
        return None
    h = max(0.0, y2 - y1)
    return h if h > 1.0 else None


def _center_xy(record: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    center = record.get("selected_center_xy") or record.get("predicted_center_xy") or None
    if not isinstance(center, dict):
        return None
    try:
        return float(center.get("x")), float(center.get("y"))
    except (TypeError, ValueError):
        return None


def _normalized_motion(prev_record: Dict[str, Any], record: Dict[str, Any]) -> Optional[float]:
    prev_center = _center_xy(prev_record)
    center = _center_xy(record)
    if prev_center is None or center is None:
        return None
    disp_px = math.dist(prev_center, center)
    height = _bbox_height(record) or _bbox_height(prev_record)
    if height is None or height <= 1.0:
        return None
    return float(disp_px) / float(height)


def classify_activity_label(record: Dict[str, Any], prev_record: Optional[Dict[str, Any]] = None) -> str:
    trust = str(record.get("trust_label") or "unusable")
    state = str(record.get("state") or "")
    if state.startswith("offscreen_"):
        return "offscreen"
    if trust not in {"trusted", "usable"}:
        return "uncertain_tracking"
    if prev_record is None:
        return "move"

    norm_motion = _normalized_motion(prev_record, record)
    motion_hint = record.get("motion_consistency_hint")
    certainty = _coerce_float(record.get("tracking_confidence_hint"), 0.0)

    if norm_motion is None:
        return "move" if certainty >= 0.45 else "uncertain_tracking"

    # Conservative thresholds because this is broadcast-video tracking, not calibrated kinematics.
    if norm_motion < 0.030:
        label = "stationary_scan"
    elif norm_motion < 0.090:
        label = "move"
    elif norm_motion < 0.180:
        label = "active_move"
    else:
        label = "burst_move"

    if motion_hint is not None and float(motion_hint) < 0.20 and label in {"active_move", "burst_move"}:
        label = "move"
    return label


def annotate_records_with_activity(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    annotated: List[Dict[str, Any]] = []
    prev: Optional[Dict[str, Any]] = None
    for record in records:
        out = dict(record)
        if not out.get("trust_label"):
            out["trust_label"] = classify_record_trust(out)
        out["activity_label"] = classify_activity_label(out, prev)
        annotated.append(out)
        prev = out
    return annotated


def build_activity_spans(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not records:
        return []
    spans: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    for record in records:
        label = str(record.get("activity_label") or "uncertain_tracking")
        frame_index = int(record.get("frame_index") or 0)
        frame_time_sec = record.get("frame_time_sec")
        score = record.get("composite_score")
        key = label
        if current is None or current["key"] != key:
            if current is not None:
                spans.append(_finalize_activity_span(current))
            current = {
                "key": key,
                "activity_label": label,
                "start_frame_index": frame_index,
                "end_frame_index": frame_index,
                "start_time_sec": frame_time_sec,
                "end_time_sec": frame_time_sec,
                "frame_count": 1,
                "scores": [float(score)] if score is not None else [],
            }
        else:
            current["end_frame_index"] = frame_index
            current["end_time_sec"] = frame_time_sec
            current["frame_count"] += 1
            if score is not None:
                current["scores"].append(float(score))
    if current is not None:
        spans.append(_finalize_activity_span(current))
    return spans


def _finalize_activity_span(span: Dict[str, Any]) -> Dict[str, Any]:
    scores = span.pop("scores", [])
    if scores:
        span["avg_composite_score"] = round_float(float(np.mean(scores)), 4)
    else:
        span["avg_composite_score"] = None
    span.pop("key", None)
    return span


def build_activity_summary(records: List[Dict[str, Any]], activity_spans: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    counts = Counter(str(r.get("activity_label") or "uncertain_tracking") for r in records)
    trusted_motion = [
        _normalized_motion(records[i - 1], records[i])
        for i in range(1, len(records))
        if str(records[i].get("activity_label") or "") in TRUSTED_ACTIVITY_LABELS
    ]
    trusted_motion = [float(x) for x in trusted_motion if x is not None]

    def _pct(n: int) -> Optional[float]:
        return round_float(100.0 * float(n) / float(total), 2) if total > 0 else None

    return {
        "processed_frame_count": total,
        "activity_counts": dict(counts),
        "stationary_scan_pct": _pct(counts.get("stationary_scan", 0)),
        "move_pct": _pct(counts.get("move", 0)),
        "active_move_pct": _pct(counts.get("active_move", 0)),
        "burst_move_pct": _pct(counts.get("burst_move", 0)),
        "uncertain_tracking_pct": _pct(counts.get("uncertain_tracking", 0)),
        "offscreen_pct": _pct(counts.get("offscreen", 0)),
        "trusted_activity_span_count": int(sum(1 for s in activity_spans if s.get("activity_label") in TRUSTED_ACTIVITY_LABELS)),
        "average_normalized_motion": round_float(float(np.mean(trusted_motion)), 4) if trusted_motion else None,
        "peak_normalized_motion": round_float(float(np.max(trusted_motion)), 4) if trusted_motion else None,
    }


def build_activity_highlights(activity_spans: List[Dict[str, Any]], max_items: int = 8) -> List[Dict[str, Any]]:
    useful = [
        s for s in activity_spans
        if s.get("activity_label") in {"active_move", "burst_move", "move"}
        and int(s.get("frame_count") or 0) >= 8
    ]
    useful.sort(
        key=lambda s: (
            0 if s.get("activity_label") == "burst_move" else 1 if s.get("activity_label") == "active_move" else 2,
            -(s.get("avg_composite_score") or 0.0),
            -int(s.get("frame_count") or 0),
        )
    )
    return useful[:max_items]


def build_stage5_activity_report(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    annotated = annotate_records_with_activity(records)
    spans = build_activity_spans(annotated)
    summary = build_activity_summary(annotated, spans)
    highlights = build_activity_highlights(spans)
    return {
        "schema_version": "1.0",
        "stage": "stage_5_activity_outputs",
        "created_at_utc": current_utc_iso(),
        "activity_summary": summary,
        "activity_spans": spans,
        "activity_highlights": highlights,
        "annotated_records": annotated,
    }



# ===== MODULE: player_card.py =====

from typing import Any, Dict, List, Optional



def _clip_density_score(clip_count: int) -> int:
    return max(35, min(95, int(round(42 + min(clip_count, 8) * 6.5))))


def _scale_pct_to_rating(pct: Optional[float], *, lo: int = 35, hi: int = 95) -> int:
    if pct is None:
        return lo
    value = int(round(lo + (hi - lo) * max(0.0, min(100.0, float(pct))) / 100.0))
    return max(lo, min(hi, value))


def _safe_score(value: float, *, lo: int = 35, hi: int = 95) -> int:
    return max(lo, min(hi, int(round(value))))


def build_player_card_inputs(
    *,
    trust_report: Dict[str, Any],
    eval_metrics: Dict[str, Any],
    coach_outputs: Dict[str, Any],
    activity_report: Dict[str, Any],
) -> Dict[str, Any]:
    quality = trust_report.get("quality_summary") or {}
    activity_summary = activity_report.get("activity_summary") or {}
    clip_candidates = trust_report.get("clip_candidates") or []
    player_report = coach_outputs.get("player_report") or {}
    coach_summary = coach_outputs.get("coach_summary") or {}

    trusted_pct = float(quality.get("trusted_frame_pct") or 0.0)
    usable_pct = float(quality.get("usable_plus_trusted_frame_pct") or 0.0)
    active_pct = float(activity_summary.get("active_move_pct") or 0.0)
    burst_pct = float(activity_summary.get("burst_move_pct") or 0.0)
    move_pct = float(activity_summary.get("move_pct") or 0.0)
    offscreen_pct = float(activity_summary.get("offscreen_pct") or 0.0)

    dangerous = int(eval_metrics.get("dangerous_scene_count") or 0)
    relock = int(eval_metrics.get("manual_relock_needed_count") or 0)
    longest_trusted = int(eval_metrics.get("longest_trusted_run") or 0)
    longest_usable = int(eval_metrics.get("longest_usable_run") or 0)
    clip_count = len(clip_candidates)

    reliability = _safe_score(40 + trusted_pct * 0.42 + usable_pct * 0.12 - dangerous * 1.5 - relock * 6.0)
    coverage = _scale_pct_to_rating(usable_pct)
    continuity = _safe_score(38 + min(longest_trusted, 120) * 0.28 + min(longest_usable, 160) * 0.08 - relock * 4.0)
    mobility = _safe_score(38 + move_pct * 0.18 + active_pct * 0.34 + burst_pct * 0.42 - offscreen_pct * 0.10)
    involvement = _safe_score(36 + min(clip_count, 8) * 5.5 + active_pct * 0.20 + burst_pct * 0.26)

    overall = _safe_score((reliability * 0.28) + (coverage * 0.18) + (continuity * 0.18) + (mobility * 0.18) + (involvement * 0.18), lo=40, hi=94)

    readiness = str(coach_summary.get("readiness_label") or "usable_with_caution")
    card_tier = "developmental"
    if overall >= 78 and readiness == "coach_ready":
        card_tier = "strong_match_review"
    elif overall >= 64:
        card_tier = "promising_match_review"

    strengths: List[str] = []
    cautions: List[str] = []
    if reliability >= 75:
        strengths.append("Reliable tracking coverage supports a stronger review packet.")
    if mobility >= 72:
        strengths.append("Player shows frequent movement activity in trusted windows.")
    if involvement >= 72:
        strengths.append("Enough useful clips were captured to support development review.")

    if reliability < 60:
        cautions.append("Tracking reliability is still limited; review outputs alongside raw video.")
    if continuity < 60:
        cautions.append("Continuous trusted runs are short, so long-form interpretations should stay conservative.")
    if offscreen_pct >= 10:
        cautions.append("Off-screen time is noticeable, which can hide some player actions from the model.")

    recommended_focus = list(player_report.get("development_focus") or [])[:3]
    if not recommended_focus:
        recommended_focus = [
            "Use trusted clips to review off-ball movement and involvement.",
            "Compare stronger and weaker tracking windows before making development decisions.",
        ]

    display_attributes = [
        {
            "code": "REL",
            "label": "Tracking Reliability",
            "rating": reliability,
            "explanation": "How safely the system held the player's identity across the reviewed video.",
        },
        {
            "code": "COV",
            "label": "Coverage",
            "rating": coverage,
            "explanation": "How much of the reviewed segment stayed usable for clips and summary outputs.",
        },
        {
            "code": "CON",
            "label": "Continuity",
            "rating": continuity,
            "explanation": "How well the model preserved long continuous runs before needing recovery.",
        },
        {
            "code": "MOB",
            "label": "Mobility",
            "rating": mobility,
            "explanation": "A conservative movement-intensity signal derived from trusted player motion windows.",
        },
        {
            "code": "INV",
            "label": "Involvement",
            "rating": involvement,
            "explanation": "A review-oriented involvement score based on trusted clip volume and activity windows.",
        },
    ]

    return {
        "schema_version": "1.0",
        "stage": "stage_5_player_card_inputs",
        "created_at_utc": current_utc_iso(),
        "card_profile": "youth_single_player_match_card",
        "card_tier": card_tier,
        "readiness_label": readiness,
        "overall_rating": overall,
        "display_attributes": display_attributes,
        "activity_counts": activity_summary.get("activity_counts") or {},
        "clip_count": clip_count,
        "trusted_frame_pct": round_float(trusted_pct, 2),
        "usable_plus_trusted_frame_pct": round_float(usable_pct, 2),
        "strengths": strengths,
        "cautions": cautions,
        "recommended_focus": recommended_focus,
        "display_notes": [
            "These card inputs are review-oriented and derived only from trusted/usable tracking windows.",
            "They are not direct measurements of pro-level football skills like passing accuracy or xG.",
        ],
    }



# ===== MODULE: coach_outputs.py =====

from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np



def build_coach_timeline(trust_spans: List[Dict[str, Any]], max_entries: int = 24) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for span in trust_spans:
        items.append({
            "start_time_sec": span.get("start_time_sec"),
            "end_time_sec": span.get("end_time_sec"),
            "duration_sec": _duration_sec(span),
            "trust_label": span.get("trust_label"),
            "state": span.get("state"),
            "frame_count": span.get("frame_count"),
            "avg_composite_score": span.get("avg_composite_score"),
            "coach_note": _coach_note_for_span(span),
        })
    items.sort(key=lambda x: ((0 if x.get("trust_label") == "trusted" else 1), -(x.get("duration_sec") or 0.0), -(x.get("avg_composite_score") or 0.0)))
    return items[:max_entries]


def build_coach_summary(
    quality_summary: Dict[str, Any],
    eval_metrics: Dict[str, Any],
    clip_candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    trusted_pct = quality_summary.get("trusted_frame_pct")
    usable_pct = quality_summary.get("usable_plus_trusted_frame_pct")
    dangerous = int(eval_metrics.get("dangerous_scene_count") or 0)
    offscreen = int(eval_metrics.get("offscreen_entry_count") or 0)
    relock = int(eval_metrics.get("manual_relock_needed_count") or 0)
    longest_trusted = int(eval_metrics.get("longest_trusted_run") or 0)

    readiness = "usable_with_caution"
    if (trusted_pct or 0) >= 55 and dangerous <= 6 and relock == 0:
        readiness = "coach_ready"
    elif (trusted_pct or 0) < 30 or relock > 1:
        readiness = "not_ready"

    strengths: List[str] = []
    concerns: List[str] = []

    if (trusted_pct or 0) >= 50:
        strengths.append("Tracking holds enough trusted coverage for coach-facing review.")
    if longest_trusted >= 24:
        strengths.append("Model can preserve the player identity for meaningful continuous runs.")
    if len(clip_candidates) >= 3:
        strengths.append("Enough trusted/usable clip candidates were found for a useful mini-report.")

    if dangerous > 0:
        concerns.append(f"Dangerous overlap scenes were detected {dangerous} time(s); these windows need cautious interpretation.")
    if offscreen > 0:
        concerns.append(f"Player left the broadcast frame {offscreen} time(s), so some continuity depends on recovery logic.")
    if relock > 0:
        concerns.append(f"Manual relock may be needed in {relock} segment(s).")
    if (usable_pct or 0) < 60:
        concerns.append("Usable coverage is still limited; coach decisions should rely on clips plus human review.")

    return {
        "created_at_utc": current_utc_iso(),
        "readiness_label": readiness,
        "trusted_frame_pct": trusted_pct,
        "usable_plus_trusted_frame_pct": usable_pct,
        "dangerous_scene_count": dangerous,
        "offscreen_entry_count": offscreen,
        "manual_relock_needed_count": relock,
        "suggested_clip_count": min(len(clip_candidates), 5),
        "strengths": strengths,
        "concerns": concerns,
    }


def build_player_report(
    quality_summary: Dict[str, Any],
    clip_candidates: List[Dict[str, Any]],
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    state_counts: Dict[str, Any] = quality_summary.get("state_counts") or {}
    visible_runs = int(state_counts.get("visible", 0)) + int(state_counts.get("relinked", 0))
    hold_frames = int(state_counts.get("weak_visible_hold", 0))

    development_focus: List[str] = []
    if hold_frames > 0:
        development_focus.append("Review clips where the player becomes harder to track; these often happen in dense pressure moments and may reveal positioning under stress.")
    if len(clip_candidates) >= 1:
        development_focus.append("Use the top trusted clips as teaching examples during post-match review.")
    if visible_runs > 0:
        development_focus.append("Compare long stable runs with shorter uncertain runs to identify where the player stays involved versus disappears from the game.")

    return {
        "created_at_utc": current_utc_iso(),
        "profile_label": "single_player_match_review",
        "visible_frame_count": visible_runs,
        "weak_visible_hold_frame_count": hold_frames,
        "clip_candidate_count": len(clip_candidates),
        "development_focus": development_focus,
        "note": "This report is based only on trusted/usable tracking windows and should support, not replace, coach judgment.",
    }


def build_coach_report_markdown(
    coach_summary: Dict[str, Any],
    compact_timeline: List[Dict[str, Any]],
    top_clips: List[Dict[str, Any]],
    player_report: Dict[str, Any],
) -> str:
    lines: List[str] = []
    lines.append("# Coach Review Report")
    lines.append("")
    lines.append(f"**Readiness:** {coach_summary.get('readiness_label')}")
    lines.append(f"**Trusted coverage:** {coach_summary.get('trusted_frame_pct')}%")
    lines.append(f"**Usable + trusted coverage:** {coach_summary.get('usable_plus_trusted_frame_pct')}%")
    lines.append("")
    lines.append("## Strengths")
    for item in coach_summary.get("strengths") or ["No major strengths captured yet."]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## Risks / Cautions")
    for item in coach_summary.get("concerns") or ["No major tracking risks recorded."]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## Recommended Clips")
    if not top_clips:
        lines.append("- No trusted clip candidates available yet.")
    else:
        for clip in top_clips:
            lines.append(
                f"- {clip.get('clip_id')}: {clip.get('start_time_sec')}s to {clip.get('end_time_sec')}s | trust={clip.get('trust_label')} | score={clip.get('priority_score')}"
            )
    lines.append("")
    lines.append("## Compact Timeline")
    if not compact_timeline:
        lines.append("- No timeline spans available.")
    else:
        for span in compact_timeline:
            lines.append(
                f"- {span.get('start_time_sec')}s to {span.get('end_time_sec')}s | {span.get('trust_label')} | {span.get('state')} | {span.get('coach_note')}"
            )
    lines.append("")
    lines.append("## Player Development Focus")
    for item in player_report.get("development_focus") or ["No development focus extracted yet."]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append(player_report.get("note") or "")
    lines.append("")
    return "\n".join(lines)


def export_clip_candidates(
    video_path: str | Path,
    clip_candidates: List[Dict[str, Any]],
    output_dir: str | Path,
    *,
    max_clips: int = 5,
    padding_sec: float = 0.35,
) -> List[Dict[str, Any]]:
    output_dir = Path(output_dir)
    ensure_dir(output_dir)
    video_path = Path(video_path)
    metadata = get_video_metadata(video_path)
    fps = float(metadata.get("fps") or 0.0)
    if fps <= 0:
        fps = 25.0
    frame_count = int(metadata.get("frame_count") or 0)

    exported: List[Dict[str, Any]] = []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return exported
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    try:
        for clip in clip_candidates[:max_clips]:
            start_frame = max(0, int(clip.get("start_frame_index") or 0) - int(round(padding_sec * fps)))
            end_frame = min(frame_count - 1, int(clip.get("end_frame_index") or 0) + int(round(padding_sec * fps))) if frame_count > 0 else int(clip.get("end_frame_index") or 0)
            if end_frame <= start_frame:
                continue
            out_path = output_dir / f"{clip.get('clip_id', 'clip')}.mp4"
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            frame_idx = start_frame
            while frame_idx <= end_frame:
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(frame)
                frame_idx += 1
            writer.release()
            exported.append({
                "clip_id": clip.get("clip_id"),
                "output_path": str(out_path),
                "start_frame_index": start_frame,
                "end_frame_index": end_frame,
                "trust_label": clip.get("trust_label"),
            })
    finally:
        cap.release()

    return exported


def build_coach_output_package(
    *,
    working_video_path: str | Path,
    records: List[Dict[str, Any]],
    trust_report: Dict[str, Any],
    eval_metrics: Dict[str, Any],
    output_json_path: str | Path,
    coach_report_md_path: Optional[str | Path] = None,
    export_clips_dir: Optional[str | Path] = None,
    max_clips: int = 5,
) -> Dict[str, Any]:
    quality_summary = trust_report.get("quality_summary") or {}
    trust_spans = trust_report.get("trust_spans") or []
    clip_candidates = trust_report.get("clip_candidates") or []

    compact_timeline = build_coach_timeline(trust_spans)
    coach_summary = build_coach_summary(quality_summary, eval_metrics, clip_candidates)
    player_report = build_player_report(quality_summary, clip_candidates, records)
    top_clips = clip_candidates[:max_clips]

    exported_clips: List[Dict[str, Any]] = []
    if export_clips_dir is not None:
        exported_clips = export_clip_candidates(working_video_path, top_clips, export_clips_dir, max_clips=max_clips)

    package = {
        "schema_version": "1.0",
        "stage": "stage_5_coach_outputs",
        "created_at_utc": current_utc_iso(),
        "coach_summary": coach_summary,
        "compact_timeline": compact_timeline,
        "top_clip_candidates": top_clips,
        "exported_clips": exported_clips,
        "player_report": player_report,
    }

    save_json(package, output_json_path)
    if coach_report_md_path is not None:
        Path(coach_report_md_path).write_text(
            build_coach_report_markdown(coach_summary, compact_timeline, top_clips, player_report),
            encoding="utf-8",
        )
    return package


def _duration_sec(span: Dict[str, Any]) -> Optional[float]:
    start = span.get("start_time_sec")
    end = span.get("end_time_sec")
    if start is None or end is None:
        return None
    return round_float(max(0.0, float(end) - float(start)), 2)


def _coach_note_for_span(span: Dict[str, Any]) -> str:
    label = str(span.get("trust_label") or "")
    state = str(span.get("state") or "")
    if label == "trusted":
        return "Good review window for coach feedback."
    if label == "usable":
        return "Useful clip, but coach should verify context."
    if state.startswith("offscreen_"):
        return "Player leaves the broadcast frame; continuity depends on recovery."
    if state == "weak_visible_hold":
        return "Identity is partially preserved, but the segment is not stable enough for strong conclusions."
    return "Low-confidence segment; avoid using it for player judgment."



# ===== MODULE: player_outputs.py =====

from typing import Any, Dict, List, Optional



def _confidence_badge(trusted_pct: float, usable_pct: float, relock: int) -> str:
    if trusted_pct >= 55 and usable_pct >= 70 and relock == 0:
        return 'high'
    if trusted_pct >= 35 and usable_pct >= 55 and relock <= 1:
        return 'medium'
    return 'low'


def _build_player_headline(card_inputs: Dict[str, Any], coach_outputs: Dict[str, Any], trust_report: Dict[str, Any]) -> str:
    overall = int(card_inputs.get('overall_rating') or 0)
    readiness = str((coach_outputs.get('coach_summary') or {}).get('readiness_label') or 'usable_with_caution')
    trusted_pct = float((trust_report.get('quality_summary') or {}).get('trusted_frame_pct') or 0.0)
    if readiness == 'coach_ready' and overall >= 76:
        return 'Strong match review with enough reliable tracking to study player movement and involvement.'
    if trusted_pct >= 35:
        return 'Useful match review with some reliable windows; focus on the best clips and treat uncertain spans carefully.'
    return 'Development-first review: use this match as a partial study aid, not as a final judgment on the player.'


def _build_player_strengths(card_inputs: Dict[str, Any], activity_report: Dict[str, Any], trust_report: Dict[str, Any]) -> List[str]:
    attrs = {item.get('code'): int(item.get('rating') or 0) for item in card_inputs.get('display_attributes') or []}
    activity = activity_report.get('activity_summary') or {}
    strengths: List[str] = []
    if attrs.get('REL', 0) >= 72:
        strengths.append('The system followed the player reliably enough for a meaningful review packet.')
    if attrs.get('MOB', 0) >= 70:
        strengths.append('Movement activity stayed strong across trusted windows of the match.')
    if attrs.get('INV', 0) >= 70:
        strengths.append('The player generated enough usable moments to support a focused post-match review.')
    if float(activity.get('burst_move_pct') or 0.0) >= 8.0:
        strengths.append('Several high-intensity movement windows were captured, which is useful for development review.')
    if not strengths:
        strengths.append('The clearest value from this match comes from reviewing the best trusted clips one by one.')
    return strengths[:3]


def _build_player_cautions(card_inputs: Dict[str, Any], eval_metrics: Dict[str, Any], activity_report: Dict[str, Any]) -> List[str]:
    cautions = list(card_inputs.get('cautions') or [])
    if int(eval_metrics.get('dangerous_scene_count') or 0) > 0:
        cautions.append('Some crowded scenes made tracking harder, so not every sequence should be interpreted with the same confidence.')
    if float((activity_report.get('activity_summary') or {}).get('offscreen_pct') or 0.0) >= 8.0:
        cautions.append('The player spent noticeable time outside the broadcast frame, so some actions may be missing from the review.')
    # Deduplicate while preserving order
    seen = set()
    result = []
    for item in cautions:
        if item not in seen:
            result.append(item)
            seen.add(item)
    return result[:4]


def _build_development_suggestions(card_inputs: Dict[str, Any], activity_report: Dict[str, Any], coach_outputs: Dict[str, Any], trust_report: Dict[str, Any]) -> List[Dict[str, str]]:
    attrs = {item.get('code'): int(item.get('rating') or 0) for item in card_inputs.get('display_attributes') or []}
    activity = activity_report.get('activity_summary') or {}
    coach_focus = list((coach_outputs.get('player_report') or {}).get('development_focus') or [])
    trusted_pct = float((trust_report.get('quality_summary') or {}).get('trusted_frame_pct') or 0.0)

    suggestions: List[Dict[str, str]] = []

    if attrs.get('INV', 0) < 65:
        suggestions.append({
            'area': 'Involvement',
            'why': 'The review captured fewer strong moments than we want for a confident match packet.',
            'exercise': 'Do small-sided support-play drills where the player must offer a passing angle every few seconds.',
        })
    if attrs.get('MOB', 0) < 65 or float(activity.get('stationary_scan_pct') or 0.0) > 22.0:
        suggestions.append({
            'area': 'Off-ball movement',
            'why': 'Movement intensity looks conservative in trusted windows.',
            'exercise': 'Add repeat scanning-and-reposition drills: check shoulder, move 2-4 meters, reset shape, repeat under coach command.',
        })
    if attrs.get('CON', 0) < 65:
        suggestions.append({
            'area': 'Continuity',
            'why': 'The strongest phases are short, so the match profile is not stable for long stretches yet.',
            'exercise': 'Review one strong clip and one weak clip side by side, then repeat the same game pattern in a constrained training game.',
        })
    if trusted_pct < 40:
        suggestions.append({
            'area': 'Video review discipline',
            'why': 'Reliable review windows are still limited, so decisions should come from the best clips instead of the full raw timeline.',
            'exercise': 'After each match, select 3 trusted clips and write one note on positioning, one on scanning, and one on involvement.',
        })

    for item in coach_focus:
        if len(suggestions) >= 4:
            break
        suggestions.append({
            'area': 'Coach review focus',
            'why': 'This focus came from the coach-facing review layer.',
            'exercise': item,
        })

    # Deduplicate by exercise text
    seen = set()
    deduped: List[Dict[str, str]] = []
    for item in suggestions:
        key = item.get('exercise')
        if key in seen:
            continue
        deduped.append(item)
        seen.add(key)
    return deduped[:4]


def _build_player_clip_feed(trust_report: Dict[str, Any], max_items: int = 5) -> List[Dict[str, Any]]:
    feed: List[Dict[str, Any]] = []
    for clip in (trust_report.get('clip_candidates') or [])[:max_items]:
        feed.append({
            'clip_id': clip.get('clip_id'),
            'start_time_sec': clip.get('start_time_sec'),
            'end_time_sec': clip.get('end_time_sec'),
            'trust_label': clip.get('trust_label'),
            'source_state': clip.get('source_state'),
            'priority_score': clip.get('priority_score'),
            'player_note': 'Watch this clip for movement, timing, and involvement rather than for advanced statistics.',
        })
    return feed


def build_player_output_package(
    *,
    trust_report: Dict[str, Any],
    eval_metrics: Dict[str, Any],
    coach_outputs: Dict[str, Any],
    activity_report: Dict[str, Any],
    player_card_inputs: Dict[str, Any],
    output_json_path: str,
) -> Dict[str, Any]:
    quality = trust_report.get('quality_summary') or {}
    coach_summary = coach_outputs.get('coach_summary') or {}
    trusted_pct = float(quality.get('trusted_frame_pct') or 0.0)
    usable_pct = float(quality.get('usable_plus_trusted_frame_pct') or 0.0)
    relock = int(eval_metrics.get('manual_relock_needed_count') or 0)

    confidence_badge = _confidence_badge(trusted_pct, usable_pct, relock)
    strengths = _build_player_strengths(player_card_inputs, activity_report, trust_report)
    cautions = _build_player_cautions(player_card_inputs, eval_metrics, activity_report)
    suggestions = _build_development_suggestions(player_card_inputs, activity_report, coach_outputs, trust_report)
    clip_feed = _build_player_clip_feed(trust_report)

    package = {
        'schema_version': '1.0',
        'stage': 'stage_5_player_outputs',
        'created_at_utc': current_utc_iso(),
        'player_view': {
            'headline': _build_player_headline(player_card_inputs, coach_outputs, trust_report),
            'confidence_badge': confidence_badge,
            'overall_rating': int(player_card_inputs.get('overall_rating') or 0),
            'card_tier': player_card_inputs.get('card_tier'),
            'readiness_label': coach_summary.get('readiness_label'),
            'trusted_frame_pct': round_float(trusted_pct, 2),
            'usable_plus_trusted_frame_pct': round_float(usable_pct, 2),
        },
        'player_card_inputs': player_card_inputs,
        'top_strengths': strengths,
        'watch_out_for': cautions,
        'development_suggestions': suggestions,
        'clip_feed': clip_feed,
        'app_schema': {
            'sections': [
                'hero_summary',
                'match_review_card',
                'top_strengths',
                'watch_out_for',
                'development_suggestions',
                'trusted_clip_feed',
            ],
            'notes': [
                'Outputs are derived only from trusted/usable tracking windows.',
                'This is a youth match review layer, not a substitute for coach judgment or professional scouting metrics.',
            ],
        },
    }
    save_json(package, output_json_path)
    return package



# ===== MODULE: app_bundle.py =====

from pathlib import Path
from typing import Any, Dict, List



def _hero_tone(readiness: str, confidence_badge: str) -> str:
    if readiness == 'coach_ready' and confidence_badge == 'high':
        return 'strong'
    if confidence_badge in {'high', 'medium'}:
        return 'balanced'
    return 'cautious'


def _metric_chip(label: str, value: Any, tone: str, helper: str) -> Dict[str, Any]:
    return {
        'label': label,
        'value': value,
        'tone': tone,
        'helper': helper,
    }


def _build_visual_tokens(player_outputs: Dict[str, Any], coach_outputs: Dict[str, Any]) -> Dict[str, Any]:
    readiness = str((coach_outputs.get('coach_summary') or {}).get('readiness_label') or 'usable_with_caution')
    confidence = str((player_outputs.get('player_view') or {}).get('confidence_badge') or 'low')
    tone = _hero_tone(readiness, confidence)
    palette_map = {
        'strong': {'accent': '#16A34A', 'surface': '#0B1220', 'muted': '#9CA3AF'},
        'balanced': {'accent': '#2563EB', 'surface': '#0B1220', 'muted': '#9CA3AF'},
        'cautious': {'accent': '#D97706', 'surface': '#0B1220', 'muted': '#9CA3AF'},
    }
    icon_map = {
        'strong': 'shield-check',
        'balanced': 'radar',
        'cautious': 'triangle-alert',
    }
    return {
        'hero_tone': tone,
        'palette': palette_map[tone],
        'hero_icon': icon_map[tone],
        'card_style': 'glass_dark_compact',
    }


def _build_metric_chips(trust_report: Dict[str, Any], eval_metrics: Dict[str, Any], player_card_inputs: Dict[str, Any]) -> List[Dict[str, Any]]:
    quality = trust_report.get('quality_summary') or {}
    attrs = {item.get('code'): int(item.get('rating') or 0) for item in player_card_inputs.get('display_attributes') or []}
    trusted = round_float(float(quality.get('trusted_frame_pct') or 0.0), 1)
    usable = round_float(float(quality.get('usable_plus_trusted_frame_pct') or 0.0), 1)
    relocks = int(eval_metrics.get('manual_relock_needed_count') or 0)
    dangerous = int(eval_metrics.get('dangerous_scene_count') or 0)
    continuity = int(attrs.get('CON') or 0)
    chips = [
        _metric_chip('Trusted', f'{trusted}%', 'good' if trusted >= 50 else 'warning', 'Share of frames safe enough for strong review.'),
        _metric_chip('Usable', f'{usable}%', 'good' if usable >= 65 else 'warning', 'Frames that can support clips or summary outputs.'),
        _metric_chip('Continuity', continuity, 'good' if continuity >= 70 else 'warning', 'How well the model maintained longer stable runs.'),
        _metric_chip('Relocks', relocks, 'good' if relocks == 0 else 'warning', 'Manual recovery pressure during the review.'),
        _metric_chip('Danger scenes', dangerous, 'good' if dangerous == 0 else 'warning', 'Crowded or ambiguous windows that deserve caution.'),
    ]
    return chips


def _build_coach_panel(coach_outputs: Dict[str, Any]) -> Dict[str, Any]:
    coach_summary = coach_outputs.get('coach_summary') or {}
    timeline = coach_outputs.get('compact_timeline') or []
    clips = coach_outputs.get('top_clips') or coach_outputs.get('exported_clips') or []
    return {
        'headline': 'Coach review',
        'readiness_label': coach_summary.get('readiness_label'),
        'strengths': list(coach_summary.get('strengths') or [])[:3],
        'concerns': list(coach_summary.get('concerns') or [])[:4],
        'timeline_preview': list(timeline)[:6],
        'clip_preview': list(clips)[:5],
    }


def _build_player_panel(player_outputs: Dict[str, Any], player_card_inputs: Dict[str, Any]) -> Dict[str, Any]:
    pv = player_outputs.get('player_view') or {}
    return {
        'headline': pv.get('headline'),
        'confidence_badge': pv.get('confidence_badge'),
        'overall_rating': pv.get('overall_rating'),
        'card_tier': pv.get('card_tier'),
        'top_strengths': list(player_outputs.get('top_strengths') or [])[:3],
        'watch_out_for': list(player_outputs.get('watch_out_for') or [])[:4],
        'development_suggestions': list(player_outputs.get('development_suggestions') or [])[:4],
        'clip_feed': list(player_outputs.get('clip_feed') or [])[:5],
        'display_attributes': list(player_card_inputs.get('display_attributes') or []),
    }


def _build_navigation() -> List[Dict[str, str]]:
    return [
        {'id': 'hero', 'label': 'Overview'},
        {'id': 'coach-review', 'label': 'Coach'},
        {'id': 'player-card', 'label': 'Player'},
        {'id': 'clips', 'label': 'Clips'},
        {'id': 'development', 'label': 'Development'},
    ]


def build_final_match_review_bundle(
    *,
    trust_report: Dict[str, Any],
    eval_metrics: Dict[str, Any],
    coach_outputs: Dict[str, Any],
    activity_report: Dict[str, Any],
    player_card_inputs: Dict[str, Any],
    player_outputs: Dict[str, Any],
    output_json_path: str,
    output_markdown_path: str | None = None,
) -> Dict[str, Any]:
    coach_summary = coach_outputs.get('coach_summary') or {}
    player_view = player_outputs.get('player_view') or {}
    visual_tokens = _build_visual_tokens(player_outputs, coach_outputs)
    metric_chips = _build_metric_chips(trust_report, eval_metrics, player_card_inputs)

    bundle = {
        'schema_version': '1.0',
        'stage': 'stage_5_final_match_review_bundle',
        'created_at_utc': current_utc_iso(),
        'bundle_kind': 'app_ready_match_review',
        'hero': {
            'title': 'Single-player match review',
            'subtitle': player_view.get('headline'),
            'readiness_label': coach_summary.get('readiness_label'),
            'confidence_badge': player_view.get('confidence_badge'),
            'overall_rating': player_view.get('overall_rating'),
            'card_tier': player_view.get('card_tier'),
            'visual_tokens': visual_tokens,
            'metric_chips': metric_chips,
        },
        'navigation': _build_navigation(),
        'coach_panel': _build_coach_panel(coach_outputs),
        'player_panel': _build_player_panel(player_outputs, player_card_inputs),
        'activity_panel': {
            'summary': activity_report.get('activity_summary') or {},
            'highlights': list(activity_report.get('activity_highlights') or [])[:6],
        },
        'raw_links': {
            'trust_report': 'stage5_trust_report.json',
            'eval_metrics': 'stage5_eval_metrics.json',
            'coach_outputs': 'stage5_coach_outputs.json',
            'activity_report': 'stage5_activity_report.json',
            'player_card_inputs': 'stage5_player_card_inputs.json',
            'player_outputs': 'stage5_player_outputs.json',
        },
        'frontend_contract': {
            'screen_id': 'match_review_v1',
            'primary_tabs': ['overview', 'coach', 'player', 'clips', 'development'],
            'supports_dark_mode': True,
            'component_density': 'compact',
        },
    }
    save_json(bundle, output_json_path)

    if output_markdown_path:
        lines: List[str] = []
        lines.append('# Match Review Bundle')
        lines.append('')
        lines.append(f"**Readiness:** {coach_summary.get('readiness_label')}")
        lines.append(f"**Player confidence:** {player_view.get('confidence_badge')}")
        lines.append(f"**Overall review rating:** {player_view.get('overall_rating')}")
        lines.append('')
        lines.append('## Hero metrics')
        for chip in metric_chips:
            lines.append(f"- **{chip['label']}**: {chip['value']} — {chip['helper']}")
        lines.append('')
        lines.append('## Coach view')
        for item in (bundle['coach_panel'].get('strengths') or []):
            lines.append(f'- Strength: {item}')
        for item in (bundle['coach_panel'].get('concerns') or []):
            lines.append(f'- Caution: {item}')
        lines.append('')
        lines.append('## Player view')
        for item in (bundle['player_panel'].get('top_strengths') or []):
            lines.append(f'- Strength: {item}')
        for item in (bundle['player_panel'].get('watch_out_for') or []):
            lines.append(f'- Watch-out: {item}')
        lines.append('')
        lines.append('## Development suggestions')
        for item in (bundle['player_panel'].get('development_suggestions') or []):
            lines.append(f"- **{item.get('area')}**: {item.get('exercise')}")
        lines.append('')
        Path(output_markdown_path).write_text('\n'.join(lines), encoding='utf-8')

    return bundle



# ===== MODULE: model_bundle.py =====

from pathlib import Path
from typing import Any, Dict, List, Optional



def _first_non_empty_str(*values: Any) -> Optional[str]:
    for value in values:
        text = normalize_optional_string(value)
        if text:
            return text
    return None


def _summarize_clip_candidates(coach_outputs: Dict[str, Any]) -> List[Dict[str, Any]]:
    clip_candidates = coach_outputs.get("clip_candidates") or []
    result: List[Dict[str, Any]] = []
    for item in clip_candidates:
        if not isinstance(item, dict):
            continue
        result.append(
            {
                "clip_id": item.get("clip_id"),
                "trust_label": item.get("trust_label"),
                "start_frame": item.get("start_frame"),
                "end_frame": item.get("end_frame"),
                "start_time_sec": round_float(item.get("start_time_sec"), 3),
                "end_time_sec": round_float(item.get("end_time_sec"), 3),
                "duration_sec": round_float(item.get("duration_sec"), 3),
                "export_path": item.get("export_path"),
            }
        )
    return result


def _summarize_activity(activity_report: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "activity_summary": activity_report.get("activity_summary", {}),
        "activity_highlights": activity_report.get("activity_highlights", []),
        "activity_spans_count": len(activity_report.get("activity_spans", []) or []),
    }


def build_model_result_bundle(
    *,
    trust_report: Dict[str, Any],
    eval_metrics: Dict[str, Any],
    coach_outputs: Dict[str, Any],
    activity_report: Dict[str, Any],
    player_card_inputs: Dict[str, Any],
    stress_report: Optional[Dict[str, Any]] = None,
    eval_pack: Optional[Dict[str, Any]] = None,
    output_json_path: Optional[str] = None,
    output_markdown_path: Optional[str] = None,
) -> Dict[str, Any]:
    quality_summary = trust_report.get("quality_summary", {})
    timeline = coach_outputs.get("timeline", {})
    trusted_clips = [
        clip
        for clip in (coach_outputs.get("clip_candidates") or [])
        if (clip or {}).get("trust_label") in {"trusted", "usable"}
    ]
    reliability_badge = (
        _first_non_empty_str(
            quality_summary.get("readiness_badge"),
            quality_summary.get("quality_band"),
        )
        or "unknown"
    )

    model_bundle: Dict[str, Any] = {
        "schema_version": "1.0",
        "bundle_kind": "model_result_bundle",
        "created_at_utc": current_utc_iso(),
        "primary_contract": {
            "purpose": "single_player_match_analysis_model_output",
            "scope": "model_only",
            "intended_consumers": ["backend", "pipeline", "future_app_integration"],
            "guarantees": [
                "trust-aware timeline",
                "clip candidates from trusted/usable spans only",
                "activity summary derived from tracking signals",
                "safe player-card inputs",
            ],
        },
        "reliability": {
            "badge": reliability_badge,
            "trusted_coverage_pct": quality_summary.get("trusted_coverage_pct"),
            "usable_coverage_pct": quality_summary.get("usable_coverage_pct"),
            "uncertain_coverage_pct": quality_summary.get("uncertain_coverage_pct"),
            "unusable_coverage_pct": quality_summary.get("unusable_coverage_pct"),
        },
        "tracking_outputs": {
            "timeline_summary": timeline.get("summary", {}),
            "quality_summary": quality_summary,
            "trust_spans": trust_report.get("trust_spans", []),
            "clip_candidates": _summarize_clip_candidates(coach_outputs),
            "trusted_clip_count": len(trusted_clips),
        },
        "activity_outputs": _summarize_activity(activity_report),
        "player_card_inputs": player_card_inputs,
        "evaluation": {
            "metrics": eval_metrics,
            "dangerous_scene_count": eval_metrics.get("dangerous_scene_count"),
            "manual_relock_needed_count": eval_metrics.get("manual_relock_needed_count"),
            "offscreen_entry_count": eval_metrics.get("offscreen_entry_count"),
        },
        "stress_testing": {
            "stress_summary": (stress_report or {}).get("stress_summary", {}),
            "stress_spans": (stress_report or {}).get("stress_spans", []),
            "eval_pack_spec": eval_pack or {},
        },
        "integration_notes": {
            "preferred_primary_artifact": "model_result_bundle.json",
            "secondary_artifacts": [
                "stage5_trust_report.json",
                "stage5_eval_metrics.json",
                "stage5_activity_report.json",
                "stage5_player_card_inputs.json",
            "stage5_stress_report.json",
            "stage5_eval_pack.json",
            ],
            "do_not_treat_as_ground_truth": [
                "uncertain_tracking windows",
                "offscreen spans",
            ],
        },
    }

    if output_json_path:
        save_json(model_bundle, output_json_path)
    if output_markdown_path:
        md = [
            "# Model Result Bundle",
            "",
            f"- Created: {model_bundle['created_at_utc']}",
            f"- Reliability badge: {reliability_badge}",
            f"- Trusted coverage %: {quality_summary.get('trusted_coverage_pct')}",
            f"- Usable coverage %: {quality_summary.get('usable_coverage_pct')}",
            f"- Trusted clip count: {len(trusted_clips)}",
            "",
            "## Activity summary",
            "",
            str(activity_report.get("activity_summary", {})),
            "",
            "## Player card inputs",
            "",
            str(player_card_inputs),
            "",
            "## Stress summary",
            "",
            str((stress_report or {}).get("stress_summary", {})),
        ]
        Path(output_markdown_path).write_text("\n".join(md), encoding="utf-8")
    return model_bundle



# ===== MODULE: readiness_audit.py =====

from pathlib import Path
from typing import Any, Dict, List, Optional



def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _as_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return int(default)
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _clamp_score(v: float) -> float:
    return max(0.0, min(100.0, float(v)))


def _make_blocker(blocker_id: str, severity: str, title: str, detail: str, metric_value: Any = None, target: Any = None) -> Dict[str, Any]:
    return {
        "blocker_id": blocker_id,
        "severity": severity,
        "title": title,
        "detail": detail,
        "metric_value": metric_value,
        "target": target,
    }


def _score_tracking_continuity(trusted: float, usable: float, longest_unusable: int) -> float:
    score = trusted * 0.6 + usable * 0.4
    if longest_unusable > 0:
        score -= min(25.0, longest_unusable * 0.8)
    return _clamp_score(score)


def _score_identity_stability(manual_relock: int, critical_count: int, dangerous_count: int, high_or_critical_count: int) -> float:
    score = 100.0
    score -= manual_relock * 18.0
    score -= critical_count * 14.0
    score -= min(20.0, dangerous_count * 0.9)
    score -= min(18.0, high_or_critical_count * 1.8)
    return _clamp_score(score)


def _score_recovery_resilience(recovery_rate: float, offscreen_entries: int, manual_relock: int) -> float:
    score = recovery_rate
    score -= min(18.0, offscreen_entries * 2.0)
    score -= min(30.0, manual_relock * 10.0)
    return _clamp_score(score)


def _score_output_reliability(trusted_clip_count: int, reliability_rel: float, trusted: float) -> float:
    clip_bonus = min(15.0, trusted_clip_count * 3.0)
    score = reliability_rel * 0.55 + trusted * 0.30 + clip_bonus
    return _clamp_score(score)


def _derive_verdict(*, trusted: float, usable: float, manual_relock: int, critical_count: int, recovery_rate: float, longest_unusable: int) -> str:
    if (
        trusted >= 50.0
        and usable >= 72.0
        and manual_relock <= 1
        and critical_count == 0
        and recovery_rate >= 60.0
        and longest_unusable <= 20
    ):
        return "usable_mvp_candidate"
    if (
        trusted >= 35.0
        and usable >= 60.0
        and manual_relock <= 3
        and critical_count <= 2
        and longest_unusable <= 45
    ):
        return "near_usable_mvp"
    return "not_ready"


def _verdict_explanation(verdict: str) -> str:
    if verdict == "usable_mvp_candidate":
        return "Model pipeline looks stable enough for controlled MVP usage on selected match clips, with remaining risks manageable by trust-aware outputs."
    if verdict == "near_usable_mvp":
        return "Model pipeline is close to usable MVP, but still needs targeted hardening around ambiguity, recovery, or coverage before relying on it broadly."
    return "Model pipeline still has blocking stability or trust gaps that make it unsafe to treat as a broadly usable MVP yet."


def build_model_readiness_audit(
    *,
    trust_report: Dict[str, Any],
    eval_metrics: Dict[str, Any],
    stress_report: Dict[str, Any],
    player_card_inputs: Dict[str, Any],
    model_result_bundle: Dict[str, Any],
    output_json_path: Optional[str] = None,
    output_markdown_path: Optional[str] = None,
) -> Dict[str, Any]:
    quality = trust_report.get("quality_summary", {})
    stress_summary = (stress_report or {}).get("stress_summary", {})
    trusted = _as_float(eval_metrics.get("trusted_coverage_pct"), _as_float(quality.get("trusted_frame_pct")))
    usable = _as_float(eval_metrics.get("usable_coverage_pct"), _as_float(quality.get("usable_plus_trusted_frame_pct")))
    uncertain = _as_float(eval_metrics.get("uncertain_coverage_pct"))
    unusable = _as_float(eval_metrics.get("unusable_coverage_pct"))
    manual_relock = _as_int(eval_metrics.get("manual_relock_needed_count"))
    dangerous_count = _as_int(eval_metrics.get("dangerous_scene_count"))
    offscreen_entries = _as_int(eval_metrics.get("offscreen_entry_count"))
    longest_unusable = _as_int(eval_metrics.get("longest_unusable_run"))
    trusted_clip_count = _as_int((model_result_bundle.get("tracking_outputs") or {}).get("trusted_clip_count"))
    reliability_rel = _as_float(((player_card_inputs.get("card_attributes") or {}).get("REL")), trusted)
    critical_count = _as_int(stress_summary.get("critical_count"))
    high_or_critical_count = _as_int(stress_summary.get("high_or_critical_count"))
    recovery_rate = _as_float(stress_summary.get("recovery_rate_pct"), 0.0)

    dimension_scores = {
        "tracking_continuity": round_float(_score_tracking_continuity(trusted, usable, longest_unusable), 2),
        "identity_stability": round_float(_score_identity_stability(manual_relock, critical_count, dangerous_count, high_or_critical_count), 2),
        "recovery_resilience": round_float(_score_recovery_resilience(recovery_rate, offscreen_entries, manual_relock), 2),
        "output_reliability": round_float(_score_output_reliability(trusted_clip_count, reliability_rel, trusted), 2),
    }
    overall_score = round_float(
        dimension_scores["tracking_continuity"] * 0.35
        + dimension_scores["identity_stability"] * 0.30
        + dimension_scores["recovery_resilience"] * 0.20
        + dimension_scores["output_reliability"] * 0.15,
        2,
    )

    verdict = _derive_verdict(
        trusted=trusted,
        usable=usable,
        manual_relock=manual_relock,
        critical_count=critical_count,
        recovery_rate=recovery_rate,
        longest_unusable=longest_unusable,
    )

    blockers: List[Dict[str, Any]] = []
    if trusted < 35.0:
        blockers.append(_make_blocker(
            "trusted_coverage_low",
            "critical" if trusted < 25.0 else "high",
            "Trusted coverage is too low",
            "Too much of the run remains outside trustworthy tracking windows, which makes downstream analysis fragile.",
            round_float(trusted, 2),
            ">= 35% for near-usable, >= 50% for usable",
        ))
    if usable < 60.0:
        blockers.append(_make_blocker(
            "usable_coverage_low",
            "high",
            "Usable coverage is still thin",
            "The model is not keeping the player in trusted/usable states for enough of the clip.",
            round_float(usable, 2),
            ">= 60% for near-usable, >= 72% for usable",
        ))
    if manual_relock > 3:
        blockers.append(_make_blocker(
            "manual_relock_pressure",
            "critical" if manual_relock > 5 else "high",
            "Manual relock pressure is too high",
            "The tracker still gives up too often instead of recovering automatically.",
            manual_relock,
            "<= 3 for near-usable, <= 1 for usable",
        ))
    if critical_count > 0:
        blockers.append(_make_blocker(
            "critical_stress_spans_present",
            "high",
            "Critical stress spans are still present",
            "The tracker still collapses in at least some severe overlap/off-screen/manual-relock scenarios.",
            critical_count,
            "0 for usable, <= 2 for near-usable",
        ))
    if longest_unusable > 45:
        blockers.append(_make_blocker(
            "long_unusable_runs",
            "medium" if longest_unusable <= 70 else "high",
            "Longest unusable run is too long",
            "There are still long stretches where the model cannot provide dependable tracking.",
            longest_unusable,
            "<= 45 for near-usable, <= 20 for usable",
        ))
    if recovery_rate < 45.0:
        blockers.append(_make_blocker(
            "recovery_rate_low",
            "medium",
            "Recovery rate after stress is weak",
            "The model is not yet recovering from overlap/off-screen pressure often enough.",
            round_float(recovery_rate, 2),
            ">= 45% for near-usable, >= 60% for usable",
        ))

    next_actions: List[str] = []
    blocker_ids = {b["blocker_id"] for b in blockers}
    if "trusted_coverage_low" in blocker_ids or "usable_coverage_low" in blocker_ids:
        next_actions.append("Tighten Stage 5 confirmation thresholds only after improving candidate proposal quality; do not fake coverage by relaxing trust labels.")
    if "manual_relock_pressure" in blocker_ids or "critical_stress_spans_present" in blocker_ids:
        next_actions.append("Focus on ambiguity hold and relink policy under overlap/crowding before adding new features.")
    if "recovery_rate_low" in blocker_ids:
        next_actions.append("Harden off-screen return and reacquire policy, especially after edge exits and crowd scenes.")
    if "long_unusable_runs" in blocker_ids:
        next_actions.append("Reduce long unusable windows by improving detector-backed rescue and safe identity updates.")
    if not next_actions:
        next_actions.append("Freeze policy thresholds for a pilot run and validate on a fixed stress-suite before changing the model again.")

    readiness_audit: Dict[str, Any] = {
        "schema_version": "1.0",
        "artifact_kind": "model_readiness_audit",
        "created_at_utc": current_utc_iso(),
        "overall_score_0_100": overall_score,
        "verdict": verdict,
        "verdict_explanation": _verdict_explanation(verdict),
        "dimension_scores": dimension_scores,
        "evidence_snapshot": {
            "trusted_coverage_pct": round_float(trusted, 2),
            "usable_coverage_pct": round_float(usable, 2),
            "uncertain_coverage_pct": round_float(uncertain, 2),
            "unusable_coverage_pct": round_float(unusable, 2),
            "manual_relock_needed_count": manual_relock,
            "dangerous_scene_count": dangerous_count,
            "offscreen_entry_count": offscreen_entries,
            "longest_unusable_run": longest_unusable,
            "critical_stress_count": critical_count,
            "high_or_critical_stress_count": high_or_critical_count,
            "stress_recovery_rate_pct": round_float(recovery_rate, 2),
            "trusted_clip_count": trusted_clip_count,
            "player_card_reliability_rel": round_float(reliability_rel, 2),
        },
        "blockers": blockers,
        "blocking_issue_count": len(blockers),
        "next_actions": next_actions,
        "model_scope_note": "This audit evaluates only the single-player model pipeline. It does not judge frontend, app UX, or deployment readiness.",
    }

    if output_json_path:
        save_json(readiness_audit, output_json_path)
    if output_markdown_path:
        md_lines = [
            "# Model Readiness Audit",
            "",
            f"- Created: {readiness_audit['created_at_utc']}",
            f"- Verdict: {verdict}",
            f"- Overall score: {overall_score}",
            "",
            "## Evidence snapshot",
            "",
        ]
        for key, value in readiness_audit["evidence_snapshot"].items():
            md_lines.append(f"- {key}: {value}")
        md_lines.extend(["", "## Blockers", ""])
        if blockers:
            for blocker in blockers:
                md_lines.append(f"- [{blocker['severity']}] {blocker['title']}: {blocker['detail']}")
        else:
            md_lines.append("- No blocking issues detected under the current audit thresholds.")
        md_lines.extend(["", "## Next actions", ""])
        for action in next_actions:
            md_lines.append(f"- {action}")
        Path(output_markdown_path).write_text("\n".join(md_lines), encoding="utf-8")
    return readiness_audit



# ===== MODULE: final_model_package.py =====

from pathlib import Path
from typing import Any, Dict, Optional



def build_final_model_package(
    *,
    model_result_bundle: Dict[str, Any],
    readiness_audit: Dict[str, Any],
    stage5_manifest: Optional[Dict[str, Any]] = None,
    output_json_path: Optional[str] = None,
    output_markdown_path: Optional[str] = None,
) -> Dict[str, Any]:
    reliability = model_result_bundle.get("reliability", {})
    evaluation = model_result_bundle.get("evaluation", {})
    stress_summary = (model_result_bundle.get("stress_testing") or {}).get("stress_summary", {})
    package: Dict[str, Any] = {
        "schema_version": "1.0",
        "artifact_kind": "final_model_package",
        "created_at_utc": current_utc_iso(),
        "package_scope": "model_only",
        "primary_entrypoint": "model_result_bundle.json",
        "verdict": readiness_audit.get("verdict"),
        "overall_score_0_100": readiness_audit.get("overall_score_0_100"),
        "readiness": {
            "reliability_badge": reliability.get("badge"),
            "trusted_coverage_pct": reliability.get("trusted_coverage_pct"),
            "usable_coverage_pct": reliability.get("usable_coverage_pct"),
            "manual_relock_needed_count": evaluation.get("manual_relock_needed_count"),
            "dangerous_scene_count": evaluation.get("dangerous_scene_count"),
            "stress_readiness": stress_summary.get("readiness"),
        },
        "artifacts": {
            "primary": "model_result_bundle.json",
            "supporting": [
                "stage5_trust_report.json",
                "stage5_eval_metrics.json",
                "stage5_activity_report.json",
                "stage5_player_card_inputs.json",
                "stage5_stress_report.json",
                "stage5_eval_pack.json",
                "model_readiness_audit.json",
            ],
        },
        "model_contract": {
            "purpose": "single-player youth-football match analysis",
            "guarantees": model_result_bundle.get("primary_contract", {}).get("guarantees", []),
            "intended_integration": ["backend pipeline", "future app", "batch evaluator"],
            "scope_note": "This package is intentionally model-only and excludes frontend concerns.",
        },
        "remaining_blockers": readiness_audit.get("blockers", []),
        "recommended_next_actions": readiness_audit.get("next_actions", []),
        "stage5_manifest_excerpt": {
            "bundle_kind": (stage5_manifest or {}).get("bundle_kind"),
            "primary_model_bundle_kind": (stage5_manifest or {}).get("primary_model_bundle_kind"),
            "policy_tuning_profile": (stage5_manifest or {}).get("policy_tuning_profile"),
            "player_card_tier": (stage5_manifest or {}).get("player_card_tier"),
        },
    }
    if output_json_path:
        save_json(package, output_json_path)
    if output_markdown_path:
        md = [
            "# Final Model Package",
            "",
            f"- Created: {package['created_at_utc']}",
            f"- Verdict: {package['verdict']}",
            f"- Overall score: {package['overall_score_0_100']}",
            "",
            "## Readiness",
            "",
        ]
        for key, value in package["readiness"].items():
            md.append(f"- {key}: {value}")
        md.extend(["", "## Remaining blockers", ""])
        blockers = package.get("remaining_blockers") or []
        if blockers:
            for blocker in blockers:
                md.append(f"- [{blocker.get('severity')}] {blocker.get('title')}: {blocker.get('detail')}")
        else:
            md.append("- No blockers listed by the readiness audit.")
        md.extend(["", "## Recommended next actions", ""])
        for action in package.get("recommended_next_actions") or []:
            md.append(f"- {action}")
        Path(output_markdown_path).write_text("\n".join(md), encoding="utf-8")
    return package



# ===== MODULE: stage1_proxy.py =====

# Auto-extracted from mvp-player-core-v1 (1).ipynb
# Starting refactor scaffold. Logic preserved as much as possible; TODOs remain.

from datetime import datetime


# ===== NOTEBOOK CELL 1 =====
# =========================================
# CONFIG
# Keep schema stable. Do not silently rename keys later.
# =========================================

@dataclass
class Stage1Config:
    # -----------------------------
    # Input
    # -----------------------------
    input_video_path: str = "/kaggle/input/datasets/erbosynshaimardan/video-for-test-1/WhatsApp Video 2026-02-24 at 22.10.13.mp4"

    # -----------------------------
    # Output structure
    # -----------------------------
    project_root: str = "/kaggle/working/player_centric_analysis"
    run_name: str = "run_001"

    # -----------------------------
    # Proxy generation
    # Variant B => proxy-first processing
    # -----------------------------
    proxy_enabled: bool = True
    proxy_max_width: int = 1280
    proxy_max_height: int = 720
    proxy_fps: int = 12
    proxy_video_name: str = "match_proxy.mp4"

    # -----------------------------
    # Preview frame
    # Use either preview_at_seconds or preview_at_ratio
    # If preview_at_seconds is None, preview_at_ratio is used
    # -----------------------------
    preview_at_seconds: Optional[float] = None
    preview_at_ratio: float = 0.15
    preview_image_name: str = "preview_frame.jpg"

    # -----------------------------
    # Debug / sampling
    # For quality + speed strategy, preview should default to original video.
    # Processing can still use proxy as working video.
    # -----------------------------
    save_preview_frame_from_original: bool = True
    overwrite_existing: bool = True

    # -----------------------------
    # JSON file names
    # -----------------------------
    metadata_json_name: str = "video_metadata.json"
    stage1_manifest_name: str = "stage1_manifest.json"
    target_selection_template_name: str = "target_selection_template.json"


CFG = Stage1Config()


# ===== NOTEBOOK CELL 2 =====
# =========================================
# PATH MANAGEMENT
# =========================================

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def build_run_paths(cfg: Stage1Config) -> Dict[str, Path]:
    project_root = Path(cfg.project_root)
    run_root = project_root / cfg.run_name

    paths = {
        "project_root": project_root,
        "run_root": run_root,
        "artifacts_root": run_root / "artifacts",
        "debug_root": run_root / "debug",
        "json_root": run_root / "json",
        "preview_root": run_root / "preview",
        "proxy_root": run_root / "proxy",
    }

    for p in paths.values():
        ensure_dir(p)

    paths["input_video"] = Path(cfg.input_video_path)
    paths["proxy_video"] = paths["proxy_root"] / cfg.proxy_video_name
    paths["preview_image"] = paths["preview_root"] / cfg.preview_image_name
    paths["metadata_json"] = paths["json_root"] / cfg.metadata_json_name
    paths["stage1_manifest_json"] = paths["json_root"] / cfg.stage1_manifest_name
    paths["target_selection_template_json"] = paths["json_root"] / cfg.target_selection_template_name

    return paths


PATHS = None  # avoid side effects at import time; use build_run_paths(cfg) in runner


# ===== NOTEBOOK CELL 3 =====
# =========================================
# CORE UTILITIES
# =========================================

def assert_input_video_exists(video_path: Path) -> None:
    if not video_path.exists():
        raise FileNotFoundError(
            f"Input video not found: {video_path}\n"
            "Please update CFG.input_video_path to the correct Kaggle input path."
        )


def _json_default(obj: Any):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return str(obj)


def safe_json_dump(data: Dict[str, Any], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=_json_default)


def current_utc_iso() -> str:
    return datetime.utcnow().isoformat() + "Z"


def round_float(x: Optional[float], digits: int = 4) -> Optional[float]:
    if x is None:
        return None
    return round(float(x), digits)


def resolve_frame_index_from_time_sec(
    time_sec: Optional[float],
    fps: Optional[float],
    frame_count: Optional[int]
) -> int:
    """
    Convert a time point to a frame index using the target video's FPS,
    with safe clamping into [0, frame_count - 1] when frame_count is known.
    """
    safe_time_sec = max(0.0, float(time_sec or 0.0))
    safe_fps = float(fps or 0.0)

    if safe_fps > 0:
        frame_index = int(round(safe_time_sec * safe_fps))
    else:
        frame_index = 0

    safe_frame_count = int(frame_count or 0)
    if safe_frame_count > 0:
        frame_index = min(max(frame_index, 0), safe_frame_count - 1)
    else:
        frame_index = max(frame_index, 0)

    return frame_index


def validate_generated_video(video_path: Path) -> Dict[str, Any]:
    """
    Strong post-write validation for generated video artifacts.
    This is intentionally generic so it can be reused later if needed.
    """
    result = {
        "file_exists": False,
        "file_size_bytes": 0,
        "opencv_reopen_ok": False,
        "metadata_read_ok": False,
        "validated_metadata": None,
    }

    if not video_path.exists():
        return result

    result["file_exists"] = True
    result["file_size_bytes"] = int(video_path.stat().st_size)

    if result["file_size_bytes"] <= 0:
        return result

    cap = cv2.VideoCapture(str(video_path))
    result["opencv_reopen_ok"] = bool(cap.isOpened())
    cap.release()

    if not result["opencv_reopen_ok"]:
        return result

    try:
        validated_metadata = read_video_metadata(video_path)
        result["metadata_read_ok"] = True
        result["validated_metadata"] = validated_metadata
    except Exception:
        result["metadata_read_ok"] = False
        result["validated_metadata"] = None

    return result


# ===== NOTEBOOK CELL 4 =====
# =========================================
# VIDEO METADATA READING
# =========================================

def read_video_metadata(video_path: Path) -> Dict[str, Any]:
    assert_input_video_exists(video_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    duration_sec = (frame_count / fps) if fps > 0 else None

    metadata = {
        "video_path": str(video_path),
        "video_name": video_path.name,
        "frame_count": frame_count,
        "fps": round_float(fps, 4),
        "width": width,
        "height": height,
        "duration_sec": round_float(duration_sec, 4),
        "aspect_ratio": round_float(width / height, 4) if height > 0 else None,
        "read_timestamp_utc": current_utc_iso(),
    }

    cap.release()
    return metadata


# ===== NOTEBOOK CELL 5 =====
# =========================================
# PROXY GENERATION
# Proxy-first pipeline for Variant B
# =========================================

def compute_proxy_size(
    src_width: int,
    src_height: int,
    max_width: int,
    max_height: int
) -> Tuple[int, int]:
    if src_width <= 0 or src_height <= 0:
        raise ValueError("Invalid source size for proxy generation.")

    scale = min(max_width / src_width, max_height / src_height, 1.0)
    new_w = max(2, int(round(src_width * scale)))
    new_h = max(2, int(round(src_height * scale)))

    # Ensure even dimensions for safer mp4 writing
    if new_w % 2 != 0:
        new_w -= 1
    if new_h % 2 != 0:
        new_h -= 1

    return new_w, new_h


def generate_proxy_video(
    input_video_path: Path,
    output_video_path: Path,
    src_metadata: Dict[str, Any],
    cfg: Stage1Config
) -> Dict[str, Any]:
    if not cfg.proxy_enabled:
        return {
            "proxy_enabled": False,
            "proxy_video_path": None,
            "proxy_generated": False,
            "source_width": None,
            "source_height": None,
            "proxy_width": None,
            "proxy_height": None,
            "proxy_fps": None,
            "proxy_target_fps": None,
            "scale_x": None,
            "scale_y": None,
            "frames_written": 0,
            "source_frame_stride_used": None,
            "sampling_policy": None,
            "proxy_validation": None,
        }

    if output_video_path.exists() and cfg.overwrite_existing:
        output_video_path.unlink()

    src_w = int(src_metadata["width"])
    src_h = int(src_metadata["height"])
    src_fps = float(src_metadata["fps"] or 0.0)

    proxy_w, proxy_h = compute_proxy_size(
        src_width=src_w,
        src_height=src_h,
        max_width=cfg.proxy_max_width,
        max_height=cfg.proxy_max_height,
    )

    target_fps = min(cfg.proxy_fps, int(src_fps)) if src_fps and src_fps >= 1 else cfg.proxy_fps
    target_fps = max(1, int(target_fps))

    cap = cv2.VideoCapture(str(input_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source video for proxy generation: {input_video_path}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video_path), fourcc, target_fps, (proxy_w, proxy_h))

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to create proxy writer: {output_video_path}")

    # Time-based sampling to reduce proxy timeline drift relative to the target FPS.
    sample_interval_sec = 1.0 / float(target_fps)
    next_sample_time_sec = 0.0
    epsilon_sec = (0.5 / src_fps) if src_fps > 0 else 1e-6

    src_frame_idx = 0
    written_count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        current_time_sec = (src_frame_idx / src_fps) if src_fps > 0 else (written_count * sample_interval_sec)

        if (src_fps <= 0) or (current_time_sec + epsilon_sec >= next_sample_time_sec):
            resized = cv2.resize(frame, (proxy_w, proxy_h), interpolation=cv2.INTER_AREA)
            writer.write(resized)
            written_count += 1

            next_sample_time_sec += sample_interval_sec
            while src_fps > 0 and next_sample_time_sec <= current_time_sec:
                next_sample_time_sec += sample_interval_sec

        src_frame_idx += 1

    cap.release()
    writer.release()

    validation = validate_generated_video(output_video_path)
    proxy_valid = (
        validation["file_exists"]
        and validation["file_size_bytes"] > 0
        and validation["opencv_reopen_ok"]
        and validation["metadata_read_ok"]
    )

    if not proxy_valid:
        raise RuntimeError(
            "Generated proxy video failed validation. "
            f"Validation result: {json.dumps({k: v for k, v in validation.items() if k != 'validated_metadata'}, ensure_ascii=False)}"
        )

    validated_metadata = validation["validated_metadata"] or {}

    return {
        "proxy_enabled": True,
        "proxy_video_path": str(output_video_path),
        "proxy_generated": True,

        "source_width": src_w,
        "source_height": src_h,

        "proxy_width": int(validated_metadata.get("width", proxy_w)),
        "proxy_height": int(validated_metadata.get("height", proxy_h)),
        "proxy_fps": validated_metadata.get("fps", round_float(target_fps, 4)),
        "proxy_target_fps": target_fps,

        "scale_x": round_float(proxy_w / src_w, 6) if src_w > 0 else None,
        "scale_y": round_float(proxy_h / src_h, 6) if src_h > 0 else None,

        "frames_written": written_count,
        "source_frame_stride_used": None,
        "sampling_policy": "time_based_sampling",
        "proxy_validation": {
            "file_exists": validation["file_exists"],
            "file_size_bytes": validation["file_size_bytes"],
            "opencv_reopen_ok": validation["opencv_reopen_ok"],
            "metadata_read_ok": validation["metadata_read_ok"],
        },
    }


# ===== NOTEBOOK CELL 6 =====
# =========================================
# PREVIEW FRAME EXTRACTION
# Used later for manual target selection
# =========================================

def resolve_preview_time_sec(
    duration_sec: Optional[float],
    cfg: Stage1Config
) -> float:
    if cfg.preview_at_seconds is not None:
        return max(0.0, float(cfg.preview_at_seconds))

    if duration_sec is None or duration_sec <= 0:
        return 0.0

    ratio = min(max(cfg.preview_at_ratio, 0.0), 1.0)
    return duration_sec * ratio


def extract_preview_frame(
    video_path: Path,
    output_image_path: Path,
    metadata: Dict[str, Any],
    cfg: Stage1Config
) -> Dict[str, Any]:
    if output_image_path.exists() and cfg.overwrite_existing:
        output_image_path.unlink()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for preview extraction: {video_path}")

    fps = float(metadata["fps"] or 0.0)
    frame_count = int(metadata["frame_count"] or 0)
    duration_sec = metadata["duration_sec"]

    preview_time_sec = resolve_preview_time_sec(duration_sec, cfg)

    if fps > 0:
        target_frame_idx = int(round(preview_time_sec * fps))
    else:
        target_frame_idx = 0

    if frame_count > 0:
        target_frame_idx = min(max(target_frame_idx, 0), frame_count - 1)
    else:
        target_frame_idx = max(target_frame_idx, 0)

    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_idx)
    ok, frame = cap.read()

    if not ok or frame is None:
        cap.release()
        raise RuntimeError(
            f"Failed to read preview frame at index {target_frame_idx} from {video_path}"
        )

    write_ok = cv2.imwrite(str(output_image_path), frame)
    cap.release()

    if not write_ok:
        raise RuntimeError(f"Failed to save preview image: {output_image_path}")

    actual_time_sec = (target_frame_idx / fps) if fps > 0 else None

    return {
        "preview_source_video_path": str(video_path),
        "preview_image_path": str(output_image_path),
        "preview_frame_index": target_frame_idx,
        "preview_time_sec": round_float(actual_time_sec, 4),
        "preview_width": int(frame.shape[1]),
        "preview_height": int(frame.shape[0]),
    }


# ===== NOTEBOOK CELL 7 =====
# =========================================
# MANUAL TARGET SELECTION PREPARATION
# We do NOT select target yet.
# We prepare stable schema and assets for the next stage.
# =========================================

def build_target_selection_template(
    cfg: Stage1Config,
    input_video_metadata: Dict[str, Any],
    working_video_metadata: Dict[str, Any],
    preview_info: Dict[str, Any],
    proxy_info: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Stable template for later stages.
    Do not silently change keys in future stages.
    """
    working_video_type = "proxy" if (proxy_info["proxy_enabled"] and proxy_info["proxy_generated"]) else "original"
    preview_source_video_type = preview_info["preview_source_video_type"]

    preview_w = int(preview_info["preview_width"])
    preview_h = int(preview_info["preview_height"])
    working_w = int(working_video_metadata["width"])
    working_h = int(working_video_metadata["height"])

    selection_requires_remap_to_working_video = (
        preview_source_video_type != working_video_type
        or preview_w != working_w
        or preview_h != working_h
    )

    working_video_selection_time_sec = round_float(preview_info["preview_time_sec"], 4)
    working_video_selection_frame_index = resolve_frame_index_from_time_sec(
        time_sec=working_video_selection_time_sec,
        fps=working_video_metadata.get("fps"),
        frame_count=working_video_metadata.get("frame_count"),
    )

    selection_to_working_video_remap = {
        "enabled": selection_requires_remap_to_working_video,
        "from_video_type": preview_source_video_type,
        "to_video_type": working_video_type,
        "from_width": preview_w,
        "from_height": preview_h,
        "to_width": working_w,
        "to_height": working_h,
        "scale_x": round_float(working_w / preview_w, 6) if preview_w > 0 else None,
        "scale_y": round_float(working_h / preview_h, 6) if preview_h > 0 else None,
    }

    template = {
        "schema_version": "1.0",
        "stage": "stage_1_manual_target_selection_preparation",
        "created_at_utc": current_utc_iso(),

        "video_context": {
            "original_video_path": input_video_metadata["video_path"],
            "working_video_path": working_video_metadata["video_path"],
            "working_video_type": working_video_type,
            "using_proxy_for_next_stage": bool(
                proxy_info["proxy_enabled"] and proxy_info["proxy_generated"]
            ),
            "preview_source_video_type": preview_source_video_type,
        },

        "preview_context": {
            "preview_image_path": preview_info["preview_image_path"],
            "preview_source_video_path": preview_info["preview_source_video_path"],
            "preview_source_video_type": preview_source_video_type,
            "preview_frame_index": preview_info["preview_frame_index"],
            "preview_time_sec": preview_info["preview_time_sec"],
            "preview_width": preview_w,
            "preview_height": preview_h,
        },

        "manual_target_selection": {
            "selection_ready": True,
            "selection_completed": False,
            "mode": "manual_only",

            "selection_coordinate_space": "preview_image_pixels",
            "selection_requires_remap_to_working_video": selection_requires_remap_to_working_video,
            "selection_to_working_video_remap": selection_to_working_video_remap,

            "working_video_selection_time_sec": working_video_selection_time_sec,
            "working_video_selection_frame_index": working_video_selection_frame_index,
            "selection_time_mapping_policy": "preview_time_sec_to_working_video_frame_index_via_working_fps_clamped",

            "selected_target_id": None,
            "selected_bbox_xyxy": None,
            "selected_point_xy": None,
            "selected_team_hint": None,
            "selected_role_hint": None,
            "coach_notes": None,
            "manual_relock_reference_needed": False,
        },

        "future_compatibility_placeholders": {
            "appearance_seed_ready": False,
            "initial_crop_paths": [],
            "initial_signature_ready": False,
            "selection_frame_video_index": None,
            "selection_frame_processed_index": None,
        }
    }
    return template


# ===== NOTEBOOK CELL 8 =====
# =========================================
# STAGE 1 RUNNER
# =========================================

def run_stage_1(cfg: Stage1Config, paths: Dict[str, Path]) -> Dict[str, Any]:
    assert_input_video_exists(paths["input_video"])

    # 1) Read original metadata
    original_metadata = read_video_metadata(paths["input_video"])

    # 2) Generate proxy if enabled
    proxy_info = generate_proxy_video(
        input_video_path=paths["input_video"],
        output_video_path=paths["proxy_video"],
        src_metadata=original_metadata,
        cfg=cfg
    )

    # 3) Decide working video
    if proxy_info["proxy_enabled"] and proxy_info["proxy_generated"]:
        working_video_path = paths["proxy_video"]
        working_video_type = "proxy"
    else:
        working_video_path = paths["input_video"]
        working_video_type = "original"

    # 4) Read working-video metadata
    working_metadata = read_video_metadata(working_video_path)

    # 5) Extract preview frame
    if cfg.save_preview_frame_from_original:
        preview_source_path = paths["input_video"]
        preview_source_metadata = original_metadata
        preview_source_video_type = "original"
    else:
        preview_source_path = working_video_path
        preview_source_metadata = working_metadata
        preview_source_video_type = working_video_type

    preview_info = extract_preview_frame(
        video_path=preview_source_path,
        output_image_path=paths["preview_image"],
        metadata=preview_source_metadata,
        cfg=cfg
    )
    preview_info["preview_source_video_type"] = preview_source_video_type

    # 6) Prepare target selection template
    target_selection_template = build_target_selection_template(
        cfg=cfg,
        input_video_metadata=original_metadata,
        working_video_metadata=working_metadata,
        preview_info=preview_info,
        proxy_info=proxy_info
    )

    manual_selection_info = target_selection_template["manual_target_selection"]

    # 7) Build manifest
    manifest = {
        "schema_version": "1.0",
        "stage": "stage_1",
        "created_at_utc": current_utc_iso(),
        "config": asdict(cfg),
        "paths": {k: str(v) for k, v in paths.items()},
        "original_video_metadata": original_metadata,
        "working_video_metadata": working_metadata,

        "working_video_descriptor": {
            "working_video_type": working_video_type,
            "working_video_path": working_metadata["video_path"],
        },

        "proxy_info": proxy_info,
        "preview_info": preview_info,

        "selection_mapping_summary": {
            "selection_coordinate_space": manual_selection_info["selection_coordinate_space"],
            "selection_requires_remap_to_working_video": manual_selection_info["selection_requires_remap_to_working_video"],
            "working_video_selection_time_sec": manual_selection_info["working_video_selection_time_sec"],
            "working_video_selection_frame_index": manual_selection_info["working_video_selection_frame_index"],
            "selection_time_mapping_policy": manual_selection_info["selection_time_mapping_policy"],
        },

        "next_step_readiness": {
            "manual_target_selection_ready": True,
            "tracking_ready": False,
            "memory_ready": False,
            "clip_builder_ready": False,
        }
    }

    # 8) Save JSON outputs
    safe_json_dump(original_metadata, paths["metadata_json"])
    safe_json_dump(manifest, paths["stage1_manifest_json"])
    safe_json_dump(target_selection_template, paths["target_selection_template_json"])

    return {
        "manifest": manifest,
        "original_video_metadata": original_metadata,
        "working_video_metadata": working_metadata,
        "proxy_info": proxy_info,
        "preview_info": preview_info,
        "target_selection_template": target_selection_template,
    }



# ===== MODULE: stage2_selection.py =====

# Auto-extracted from mvp-player-core-v1 (1).ipynb
# Starting refactor scaffold. Logic preserved as much as possible; TODOs remain.



# ===== NOTEBOOK CELL 11 =====
# =========================================
# STAGE 2 — MANUAL TARGET SELECTION
# Scope:
# - load Stage 1 artifacts
# - display preview image
# - manual target selection
# - validate selection
# - remap preview coords -> working-video coords
# - create initial target anchor
# - save stable JSON artifacts
# =========================================


import copy
import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import matplotlib.pyplot as plt


# ===== NOTEBOOK CELL 12 =====
# =========================================
# STAGE 2 CONFIG
# Edit only the stage1_manifest_path if your run folder is different.
# =========================================

@dataclass
class Stage2Config:
    stage1_manifest_path: str = "/kaggle/working/player_centric_analysis/run_001/json/stage1_manifest.json"

    # Output file names
    stage2_manifest_name: str = "stage2_manifest.json"
    target_selection_result_name: str = "target_selection_result.json"
    initial_target_anchor_name: str = "initial_target_anchor.json"

    # Debug artifacts
    preview_overlay_name: str = "preview_selection_overlay.jpg"
    working_frame_overlay_name: str = "working_frame_selection_overlay.jpg"

    # Input mode
    # "manual_dict"  -> edit USER_SELECTION in the notebook cell
    # "prompt"       -> type values via input()
    selection_input_mode: str = "manual_dict"


CFG2 = Stage2Config()


# ===== NOTEBOOK CELL 13 =====
# =========================================
# CORE HELPERS
# =========================================

def current_utc_iso() -> str:
    return datetime.utcnow().isoformat() + "Z"


def round_float(x: Optional[float], digits: int = 4) -> Optional[float]:
    if x is None:
        return None
    return round(float(x), digits)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(obj: Any):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return str(obj)


def save_json(data: Dict[str, Any], path: Path) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=_json_default)


def clamp_int(value: int, lo: int, hi: int) -> int:
    return max(lo, min(value, hi))


def to_int_or_none(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    return int(round(float(value)))


def normalize_optional_string(value: Any) -> Optional[str]:
    if value is None:
        return None
    value = str(value).strip()
    return value if value else None


# ===== NOTEBOOK CELL 14 =====
# =========================================
# STAGE 1 ARTIFACT LOADING
# =========================================

def load_stage1_artifacts(stage1_manifest_path: Path) -> Dict[str, Any]:
    if not stage1_manifest_path.exists():
        raise FileNotFoundError(f"Stage 1 manifest not found: {stage1_manifest_path}")

    stage1_manifest = load_json(stage1_manifest_path)

    paths = stage1_manifest["paths"]
    target_selection_template_path = Path(paths["target_selection_template_json"])
    preview_image_path = Path(stage1_manifest["preview_info"]["preview_image_path"])

    if not target_selection_template_path.exists():
        raise FileNotFoundError(f"Target selection template not found: {target_selection_template_path}")

    if not preview_image_path.exists():
        raise FileNotFoundError(f"Preview image not found: {preview_image_path}")

    target_selection_template = load_json(target_selection_template_path)

    json_root = Path(paths["json_root"])
    preview_root = Path(paths["preview_root"])
    working_video_path = Path(stage1_manifest["working_video_descriptor"]["working_video_path"])

    artifacts = {
        "stage1_manifest_path": stage1_manifest_path,
        "stage1_manifest": stage1_manifest,
        "target_selection_template_path": target_selection_template_path,
        "target_selection_template": target_selection_template,
        "preview_image_path": preview_image_path,
        "json_root": json_root,
        "preview_root": preview_root,
        "working_video_path": working_video_path,
    }
    return artifacts


def build_stage2_output_paths(stage1_artifacts: Dict[str, Any], cfg: Stage2Config) -> Dict[str, Path]:
    json_root = stage1_artifacts["json_root"]
    preview_root = stage1_artifacts["preview_root"]

    return {
        "stage2_manifest_json": json_root / cfg.stage2_manifest_name,
        "target_selection_result_json": json_root / cfg.target_selection_result_name,
        "initial_target_anchor_json": json_root / cfg.initial_target_anchor_name,
        "preview_overlay_image": preview_root / cfg.preview_overlay_name,
        "working_frame_overlay_image": preview_root / cfg.working_frame_overlay_name,
    }


# ===== NOTEBOOK CELL 16 =====
# =========================================
# REMAP + ANCHOR HELPERS
# =========================================

def infer_anchor_seed_type(selected_bbox_xyxy_working_video: Optional[Dict[str, int]]) -> str:
    return "bbox_seed" if selected_bbox_xyxy_working_video is not None else "point_only"


def make_valid_bbox_xyxy_or_none(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    image_w: int,
    image_h: int
) -> Optional[Dict[str, int]]:
    """
    Ensure bbox is valid after scaling/clamping.
    If it cannot be made valid safely, return None.
    """
    if image_w < 2 or image_h < 2:
        return None

    x1 = clamp_int(int(x1), 0, image_w - 1)
    y1 = clamp_int(int(y1), 0, image_h - 1)
    x2 = clamp_int(int(x2), 0, image_w - 1)
    y2 = clamp_int(int(y2), 0, image_h - 1)

    if x1 < x2 and y1 < y2:
        return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}

    # Recover horizontal validity
    if x1 >= x2:
        cx = clamp_int(int(round((x1 + x2) / 2.0)), 0, image_w - 1)
        if cx <= 0:
            x1, x2 = 0, 1
        elif cx >= image_w - 1:
            x1, x2 = image_w - 2, image_w - 1
        else:
            x1, x2 = cx - 1, cx + 1

    # Recover vertical validity
    if y1 >= y2:
        cy = clamp_int(int(round((y1 + y2) / 2.0)), 0, image_h - 1)
        if cy <= 0:
            y1, y2 = 0, 1
        elif cy >= image_h - 1:
            y1, y2 = image_h - 2, image_h - 1
        else:
            y1, y2 = cy - 1, cy + 1

    x1 = clamp_int(x1, 0, image_w - 1)
    y1 = clamp_int(y1, 0, image_h - 1)
    x2 = clamp_int(x2, 0, image_w - 1)
    y2 = clamp_int(y2, 0, image_h - 1)

    if x1 < x2 and y1 < y2:
        return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}

    return None


def remap_point_xy_to_working(
    point_xy: Dict[str, int],
    remap_info: Dict[str, Any],
    working_w: int,
    working_h: int
) -> Dict[str, int]:
    if not remap_info.get("enabled", False):
        x = clamp_int(int(point_xy["x"]), 0, working_w - 1)
        y = clamp_int(int(point_xy["y"]), 0, working_h - 1)
        return {"x": x, "y": y}

    scale_x = float(remap_info["scale_x"])
    scale_y = float(remap_info["scale_y"])

    x = int(round(point_xy["x"] * scale_x))
    y = int(round(point_xy["y"] * scale_y))

    x = clamp_int(x, 0, working_w - 1)
    y = clamp_int(y, 0, working_h - 1)

    return {"x": x, "y": y}


def remap_bbox_xyxy_to_working(
    bbox_xyxy: Optional[Dict[str, int]],
    remap_info: Dict[str, Any],
    working_w: int,
    working_h: int
) -> Optional[Dict[str, int]]:
    if bbox_xyxy is None:
        return None

    if not remap_info.get("enabled", False):
        x1 = int(bbox_xyxy["x1"])
        y1 = int(bbox_xyxy["y1"])
        x2 = int(bbox_xyxy["x2"])
        y2 = int(bbox_xyxy["y2"])
    else:
        scale_x = float(remap_info["scale_x"])
        scale_y = float(remap_info["scale_y"])

        x1 = int(round(bbox_xyxy["x1"] * scale_x))
        y1 = int(round(bbox_xyxy["y1"] * scale_y))
        x2 = int(round(bbox_xyxy["x2"] * scale_x))
        y2 = int(round(bbox_xyxy["y2"] * scale_y))

    return make_valid_bbox_xyxy_or_none(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        image_w=working_w,
        image_h=working_h,
    )


def build_initial_target_anchor(
    target_selection_result: Dict[str, Any],
    stage1_manifest: Dict[str, Any]
) -> Dict[str, Any]:
    video_context = target_selection_result["video_context"]
    preview_context = target_selection_result["preview_context"]
    manual = target_selection_result["manual_target_selection"]

    anchor_seed_type = infer_anchor_seed_type(manual["selected_bbox_xyxy_working_video"])

    anchor = {
        "schema_version": "1.0",
        "stage": "stage_2_initial_target_anchor",
        "created_at_utc": current_utc_iso(),

        "anchor_ready": True,
        "anchor_seed_type": anchor_seed_type,
        "selection_mode": manual["mode"],

        "selected_point_xy_preview": manual["selected_point_xy"],
        "selected_bbox_xyxy_preview": manual["selected_bbox_xyxy"],

        "selected_point_xy_working_video": manual["selected_point_xy_working_video"],
        "selected_bbox_xyxy_working_video": manual["selected_bbox_xyxy_working_video"],

        "selection_frame_time_sec": manual["working_video_selection_time_sec"],
        "selection_frame_index_preview_source": preview_context["preview_frame_index"],
        "working_video_selection_frame_index": manual["working_video_selection_frame_index"],

        "working_video_type": video_context["working_video_type"],
        "preview_source_video_type": preview_context["preview_source_video_type"],

        "team_hint": manual["selected_team_hint"],
        "role_hint": manual["selected_role_hint"],
        "coach_notes": manual["coach_notes"],

        "selection_coordinate_space": manual["selection_coordinate_space"],
        "selection_requires_remap_to_working_video": manual["selection_requires_remap_to_working_video"],
        "selection_time_mapping_policy": manual["selection_time_mapping_policy"],

        "source_artifacts": {
            "stage1_manifest_path": stage1_manifest["paths"]["stage1_manifest_json"] if "stage1_manifest_json" in stage1_manifest["paths"] else None,
            "preview_image_path": preview_context["preview_image_path"],
            "working_video_path": video_context["working_video_path"],
        }
    }
    return anchor


# ===== NOTEBOOK CELL 17 =====
# =========================================
# DISPLAY + MANUAL INPUT HELPERS
# =========================================

def load_image_bgr(image_path: Path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Failed to read image: {image_path}")
    return image


def show_preview_image(image_bgr, title: str = "Preview Image") -> None:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]

    plt.figure(figsize=(14, 8))
    plt.imshow(image_rgb)
    plt.title(f"{title}  |  size={w}x{h}")
    plt.xlabel("x (pixels)")
    plt.ylabel("y (pixels)")
    plt.grid(False)
    plt.show()


def validate_point_xy(point_xy: Dict[str, Any], image_w: int, image_h: int) -> Dict[str, int]:
    if point_xy is None:
        raise ValueError("selected_point_xy is required unless it can be derived from bbox.")

    x = to_int_or_none(point_xy.get("x"))
    y = to_int_or_none(point_xy.get("y"))

    if x is None or y is None:
        raise ValueError("selected_point_xy must contain numeric x and y.")

    if not (0 <= x < image_w):
        raise ValueError(f"Point x={x} is outside image width [0, {image_w - 1}]")
    if not (0 <= y < image_h):
        raise ValueError(f"Point y={y} is outside image height [0, {image_h - 1}]")

    return {"x": x, "y": y}


def validate_bbox_xyxy(bbox_xyxy: Optional[Dict[str, Any]], image_w: int, image_h: int) -> Optional[Dict[str, int]]:
    if bbox_xyxy is None:
        return None

    x1 = to_int_or_none(bbox_xyxy.get("x1"))
    y1 = to_int_or_none(bbox_xyxy.get("y1"))
    x2 = to_int_or_none(bbox_xyxy.get("x2"))
    y2 = to_int_or_none(bbox_xyxy.get("y2"))

    if None in (x1, y1, x2, y2):
        raise ValueError("selected_bbox_xyxy must contain x1, y1, x2, y2 if bbox is provided.")

    if not (0 <= x1 < image_w and 0 <= x2 < image_w and 0 <= y1 < image_h and 0 <= y2 < image_h):
        raise ValueError(
            f"BBox {(x1, y1, x2, y2)} must be fully inside preview image size {image_w}x{image_h}."
        )

    if not (x1 < x2 and y1 < y2):
        raise ValueError(f"BBox must satisfy x1 < x2 and y1 < y2. Got {(x1, y1, x2, y2)}")

    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


def derive_point_from_bbox(bbox_xyxy: Dict[str, int]) -> Dict[str, int]:
    cx = int(round((bbox_xyxy["x1"] + bbox_xyxy["x2"]) / 2.0))
    cy = int(round((bbox_xyxy["y1"] + bbox_xyxy["y2"]) / 2.0))
    return {"x": cx, "y": cy}


def collect_selection_via_prompt(image_w: int, image_h: int) -> Dict[str, Any]:
    print("Manual target selection via prompt mode")
    print(f"Preview image size: {image_w}x{image_h}")
    print("Enter x,y for the target point. BBox is optional.")

    px = input("Point x: ").strip()
    py = input("Point y: ").strip()

    use_bbox = input("Provide bbox? (y/n): ").strip().lower() == "y"
    bbox = None
    if use_bbox:
        x1 = input("BBox x1: ").strip()
        y1 = input("BBox y1: ").strip()
        x2 = input("BBox x2: ").strip()
        y2 = input("BBox y2: ").strip()
        bbox = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}

    team_hint = input("Team hint (optional): ").strip()
    role_hint = input("Role hint (optional): ").strip()
    coach_notes = input("Coach notes (optional): ").strip()

    selection = {
        "selection_mode": "manual_point_or_bbox",
        "selected_point_xy": {"x": px, "y": py},
        "selected_bbox_xyxy": bbox,
        "selected_team_hint": normalize_optional_string(team_hint),
        "selected_role_hint": normalize_optional_string(role_hint),
        "coach_notes": normalize_optional_string(coach_notes),
    }
    return selection


def normalize_user_selection(raw_selection: Dict[str, Any], image_w: int, image_h: int) -> Dict[str, Any]:
    raw_bbox = raw_selection.get("selected_bbox_xyxy")
    bbox_xyxy = validate_bbox_xyxy(raw_bbox, image_w, image_h) if raw_bbox is not None else None

    raw_point = raw_selection.get("selected_point_xy")
    if raw_point is None and bbox_xyxy is not None:
        point_xy = derive_point_from_bbox(bbox_xyxy)
    else:
        point_xy = validate_point_xy(raw_point, image_w, image_h)

    selection = {
        "selection_mode": normalize_optional_string(raw_selection.get("selection_mode")) or "manual_point_or_bbox",
        "selected_point_xy": point_xy,
        "selected_bbox_xyxy": bbox_xyxy,
        "selected_team_hint": normalize_optional_string(raw_selection.get("selected_team_hint")),
        "selected_role_hint": normalize_optional_string(raw_selection.get("selected_role_hint")),
        "coach_notes": normalize_optional_string(raw_selection.get("coach_notes")),
        "selected_target_id": raw_selection.get("selected_target_id"),
    }
    return selection


# ===== NOTEBOOK CELL 18 =====
# =========================================
# DEBUG OVERLAY HELPERS
# =========================================

def save_preview_overlay(
    preview_image_path: Path,
    output_overlay_path: Path,
    selected_point_xy: Dict[str, int],
    selected_bbox_xyxy: Optional[Dict[str, int]]
) -> None:
    image = load_image_bgr(preview_image_path).copy()

    if selected_bbox_xyxy is not None:
        cv2.rectangle(
            image,
            (selected_bbox_xyxy["x1"], selected_bbox_xyxy["y1"]),
            (selected_bbox_xyxy["x2"], selected_bbox_xyxy["y2"]),
            (0, 255, 0),
            2
        )

    cv2.circle(
        image,
        (selected_point_xy["x"], selected_point_xy["y"]),
        6,
        (0, 0, 255),
        -1
    )

    cv2.putText(
        image,
        f"Target ({selected_point_xy['x']}, {selected_point_xy['y']})",
        (max(5, selected_point_xy["x"] + 8), max(20, selected_point_xy["y"] - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    ensure_dir(output_overlay_path.parent)
    ok = cv2.imwrite(str(output_overlay_path), image)
    if not ok:
        raise RuntimeError(f"Failed to save preview overlay image: {output_overlay_path}")


def save_working_frame_overlay(
    working_video_path: Path,
    output_overlay_path: Path,
    working_video_selection_frame_index: int,
    selected_point_xy_working_video: Dict[str, int],
    selected_bbox_xyxy_working_video: Optional[Dict[str, int]]
) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(working_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open working video for verification: {working_video_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(working_video_selection_frame_index))
    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None:
        raise RuntimeError(
            f"Failed to read working video frame at index {working_video_selection_frame_index} "
            f"from {working_video_path}"
        )

    image = frame.copy()

    if selected_bbox_xyxy_working_video is not None:
        cv2.rectangle(
            image,
            (selected_bbox_xyxy_working_video["x1"], selected_bbox_xyxy_working_video["y1"]),
            (selected_bbox_xyxy_working_video["x2"], selected_bbox_xyxy_working_video["y2"]),
            (0, 255, 0),
            2
        )

    cv2.circle(
        image,
        (selected_point_xy_working_video["x"], selected_point_xy_working_video["y"]),
        6,
        (0, 0, 255),
        -1
    )

    cv2.putText(
        image,
        f"Working frame {working_video_selection_frame_index}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        image,
        f"Target ({selected_point_xy_working_video['x']}, {selected_point_xy_working_video['y']})",
        (max(5, selected_point_xy_working_video["x"] + 8), max(20, selected_point_xy_working_video["y"] - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    ensure_dir(output_overlay_path.parent)
    ok = cv2.imwrite(str(output_overlay_path), image)
    if not ok:
        raise RuntimeError(f"Failed to save working-frame overlay image: {output_overlay_path}")

    h, w = image.shape[:2]
    return {
        "working_frame_overlay_image_path": str(output_overlay_path),
        "working_frame_index_used": int(working_video_selection_frame_index),
        "working_frame_width": int(w),
        "working_frame_height": int(h),
    }


def show_overlay_image(overlay_path: Path, title: str = "Preview Selection Overlay") -> None:
    image = load_image_bgr(overlay_path)
    show_preview_image(image, title=title)


# ===== NOTEBOOK CELL 20 =====
# =========================================
# STAGE 2A — DETECTOR-ASSISTED PLAYER SELECTION
# Notebook-only visualization block removed from package imports.
# Use Stage 1 preview image + manual JSON selection in run_pipeline.py.
# =========================================

def notebook_detector_assisted_preview(*args, **kwargs):
    raise NotImplementedError(
        "Notebook detector-assisted preview is not executed in the package build. "
        "Use manual selection JSON with run_pipeline.py in Kaggle."
    )

# ===== NOTEBOOK CELL 22 =====
# =========================================
# EXECUTE STAGE 2
# =========================================

def run_stage_2(
    cfg: Stage2Config,
    stage1_artifacts: Dict[str, Any],
    stage2_paths: Dict[str, Path],
    user_selection: Dict[str, Any]
) -> Dict[str, Any]:
    stage1_manifest = stage1_artifacts["stage1_manifest"]
    template = copy.deepcopy(stage1_artifacts["target_selection_template"])

    preview_context = template["preview_context"]
    video_context = template["video_context"]
    manual = template["manual_target_selection"]

    preview_w = int(preview_context["preview_width"])
    preview_h = int(preview_context["preview_height"])

    working_metadata = stage1_manifest["working_video_metadata"]
    working_w = int(working_metadata["width"])
    working_h = int(working_metadata["height"])

    normalized_selection = normalize_user_selection(user_selection, preview_w, preview_h)

    remap_info = manual["selection_to_working_video_remap"]
    selected_point_xy_working = remap_point_xy_to_working(
        normalized_selection["selected_point_xy"],
        remap_info,
        working_w,
        working_h
    )
    selected_bbox_xyxy_working = remap_bbox_xyxy_to_working(
        normalized_selection["selected_bbox_xyxy"],
        remap_info,
        working_w,
        working_h
    )

    anchor_seed_type = infer_anchor_seed_type(selected_bbox_xyxy_working)

    # Fill stable Stage 1-derived structure
    manual["selection_completed"] = True
    manual["mode"] = normalized_selection["selection_mode"]
    manual["selected_target_id"] = normalized_selection["selected_target_id"]
    manual["selected_point_xy"] = normalized_selection["selected_point_xy"]
    manual["selected_bbox_xyxy"] = normalized_selection["selected_bbox_xyxy"]
    manual["selected_team_hint"] = normalized_selection["selected_team_hint"]
    manual["selected_role_hint"] = normalized_selection["selected_role_hint"]
    manual["coach_notes"] = normalized_selection["coach_notes"]

    # Safe Stage 2 extensions
    manual["selected_point_xy_working_video"] = selected_point_xy_working
    manual["selected_bbox_xyxy_working_video"] = selected_bbox_xyxy_working
    manual["selection_saved_at_utc"] = current_utc_iso()
    manual["selection_validation"] = {
        "preview_width": preview_w,
        "preview_height": preview_h,
        "working_width": working_w,
        "working_height": working_h,
        "point_inside_preview_bounds": True,
        "bbox_inside_preview_bounds": normalized_selection["selected_bbox_xyxy"] is not None,
        "remapped_bbox_valid": selected_bbox_xyxy_working is not None if normalized_selection["selected_bbox_xyxy"] is not None else None,
    }

    # Populate existing placeholders safely for downstream stages
    template["future_compatibility_placeholders"]["selection_frame_video_index"] = preview_context["preview_frame_index"]
    template["future_compatibility_placeholders"]["selection_frame_processed_index"] = manual["working_video_selection_frame_index"]

    preview_overlay_path = stage2_paths["preview_overlay_image"]
    working_frame_overlay_path = stage2_paths["working_frame_overlay_image"]

    # Save preview overlay
    save_preview_overlay(
        preview_image_path=stage1_artifacts["preview_image_path"],
        output_overlay_path=preview_overlay_path,
        selected_point_xy=manual["selected_point_xy"],
        selected_bbox_xyxy=manual["selected_bbox_xyxy"],
    )

    # Save working-video-frame visual verification
    working_frame_overlay_info = save_working_frame_overlay(
        working_video_path=stage1_artifacts["working_video_path"],
        output_overlay_path=working_frame_overlay_path,
        working_video_selection_frame_index=manual["working_video_selection_frame_index"],
        selected_point_xy_working_video=manual["selected_point_xy_working_video"],
        selected_bbox_xyxy_working_video=manual["selected_bbox_xyxy_working_video"],
    )

    # Add Stage 2 metadata block without breaking Stage 1 schema
    template["stage_2"] = {
        "completed": True,
        "completed_at_utc": current_utc_iso(),
        "selection_input_mode": cfg.selection_input_mode,
        "preview_overlay_image_path": str(preview_overlay_path),
        "working_frame_overlay_image_path": str(working_frame_overlay_path),
        "initial_target_anchor_path": str(stage2_paths["initial_target_anchor_json"]),
        "working_frame_visual_verification": {
            "completed": True,
            "working_frame_index_used": working_frame_overlay_info["working_frame_index_used"],
            "working_frame_width": working_frame_overlay_info["working_frame_width"],
            "working_frame_height": working_frame_overlay_info["working_frame_height"],
        }
    }

    initial_target_anchor = build_initial_target_anchor(template, stage1_manifest)

    stage2_manifest = {
        "schema_version": "1.0",
        "stage": "stage_2_manual_target_selection",
        "created_at_utc": current_utc_iso(),
        "config": asdict(cfg),

        "source_artifacts": {
            "stage1_manifest_path": str(stage1_artifacts["stage1_manifest_path"]),
            "target_selection_template_path": str(stage1_artifacts["target_selection_template_path"]),
            "preview_image_path": str(stage1_artifacts["preview_image_path"]),
        },

        "output_artifacts": {
            "target_selection_result_json": str(stage2_paths["target_selection_result_json"]),
            "initial_target_anchor_json": str(stage2_paths["initial_target_anchor_json"]),
            "preview_overlay_image": str(preview_overlay_path),
            "working_frame_overlay_image": str(working_frame_overlay_path),
            "stage2_manifest_json": str(stage2_paths["stage2_manifest_json"]),
        },

        "selection_summary": {
            "selection_mode": manual["mode"],
            "anchor_seed_type": anchor_seed_type,
            "selected_point_xy_preview": manual["selected_point_xy"],
            "selected_bbox_xyxy_preview": manual["selected_bbox_xyxy"],
            "selected_point_xy_working_video": manual["selected_point_xy_working_video"],
            "selected_bbox_xyxy_working_video": manual["selected_bbox_xyxy_working_video"],
            "working_video_selection_time_sec": manual["working_video_selection_time_sec"],
            "working_video_selection_frame_index": manual["working_video_selection_frame_index"],
            "working_video_type": video_context["working_video_type"],
            "preview_source_video_type": preview_context["preview_source_video_type"],
            "selection_requires_remap_to_working_video": manual["selection_requires_remap_to_working_video"],
            "working_frame_overlay_image_path": str(working_frame_overlay_path),
        },

        "readiness": {
            "stage_2_complete": True,
            "initial_target_anchor_ready": True,
            "working_frame_visual_verification_ready": True,
            "tracking_started": False,
            "memory_started": False,
        }
    }

    save_json(template, stage2_paths["target_selection_result_json"])
    save_json(initial_target_anchor, stage2_paths["initial_target_anchor_json"])
    save_json(stage2_manifest, stage2_paths["stage2_manifest_json"])

    return {
        "target_selection_result": template,
        "initial_target_anchor": initial_target_anchor,
        "stage2_manifest": stage2_manifest,
    }



# Notebook execution block removed in package version.



# ===== MODULE: stage3_seed.py =====

# Auto-extracted from mvp-player-core-v1 (1).ipynb
# Starting refactor scaffold. Logic preserved as much as possible; TODOs remain.

from datetime import datetime


# ===== NOTEBOOK CELL 24 =====
# =========================================
# STAGE 3 CONFIG
# Edit stage2_manifest_path if your run folder differs.
# =========================================

@dataclass
class Stage3Config:
    stage2_manifest_path: str = "/kaggle/working/player_centric_analysis/run_001/json/stage2_manifest.json"

    # Output file names
    initial_target_localization_name: str = "initial_target_localization.json"
    stage3_manifest_name: str = "stage3_manifest.json"

    # Debug artifact
    stage3_overlay_name: str = "stage3_initial_localization_overlay.jpg"

    # Crop artifacts
    initial_target_crop_name: str = "initial_target_crop.jpg"
    initial_search_crop_name: str = "initial_search_crop.jpg"
    seed_identity_name: str = "seed_identity.json"

    # Deterministic localization parameters
    point_seed_box_half_size: int = 18
    point_search_half_size: int = 56

    # For bbox seed: search region expands around the bbox
    bbox_search_expand_ratio: float = 0.75
    bbox_search_min_pad_px: int = 20


CFG3 = Stage3Config()


# ===== NOTEBOOK CELL 25 =====
# =========================================
# CORE HELPERS
# =========================================

def current_utc_iso() -> str:
    return datetime.utcnow().isoformat() + "Z"


def round_float(x: Optional[float], digits: int = 4) -> Optional[float]:
    if x is None:
        return None
    return round(float(x), digits)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(obj: Any):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return str(obj)


def save_json(data: Dict[str, Any], path: Path) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=_json_default)


def clamp_int(value: int, lo: int, hi: int) -> int:
    return max(lo, min(value, hi))


def make_valid_bbox_xyxy_or_none(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    image_w: int,
    image_h: int
) -> Optional[Dict[str, int]]:
    """
    Validate bbox inside image bounds.
    Return None if it cannot be made valid safely.
    """
    if image_w < 2 or image_h < 2:
        return None

    x1 = clamp_int(int(x1), 0, image_w - 1)
    y1 = clamp_int(int(y1), 0, image_h - 1)
    x2 = clamp_int(int(x2), 0, image_w - 1)
    y2 = clamp_int(int(y2), 0, image_h - 1)

    if x1 < x2 and y1 < y2:
        return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}

    return None


def build_box_from_point(
    point_xy: Dict[str, int],
    half_size: int,
    image_w: int,
    image_h: int
) -> Optional[Dict[str, int]]:
    x = clamp_int(int(point_xy["x"]), 0, image_w - 1)
    y = clamp_int(int(point_xy["y"]), 0, image_h - 1)

    x1 = x - int(half_size)
    y1 = y - int(half_size)
    x2 = x + int(half_size)
    y2 = y + int(half_size)

    return make_valid_bbox_xyxy_or_none(x1, y1, x2, y2, image_w, image_h)


def expand_bbox_xyxy(
    bbox_xyxy: Dict[str, int],
    image_w: int,
    image_h: int,
    expand_ratio: float,
    min_pad_px: int
) -> Optional[Dict[str, int]]:
    x1 = int(bbox_xyxy["x1"])
    y1 = int(bbox_xyxy["y1"])
    x2 = int(bbox_xyxy["x2"])
    y2 = int(bbox_xyxy["y2"])

    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)

    pad_x = max(int(round(box_w * expand_ratio)), int(min_pad_px))
    pad_y = max(int(round(box_h * expand_ratio)), int(min_pad_px))

    return make_valid_bbox_xyxy_or_none(
        x1=x1 - pad_x,
        y1=y1 - pad_y,
        x2=x2 + pad_x,
        y2=y2 + pad_y,
        image_w=image_w,
        image_h=image_h,
    )


def load_image_bgr(image_path: Path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Failed to read image: {image_path}")
    return image


def show_image_bgr(image_bgr, title: str = "Image") -> None:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]

    plt.figure(figsize=(14, 8))
    plt.imshow(image_rgb)
    plt.title(f"{title}  |  size={w}x{h}")
    plt.axis("off")
    plt.show()


# ===== NOTEBOOK CELL 26 =====
# =========================================
# ARTIFACT LOADING
# =========================================

def load_stage3_inputs(stage2_manifest_path: Path) -> Dict[str, Any]:
    if not stage2_manifest_path.exists():
        raise FileNotFoundError(f"Stage 2 manifest not found: {stage2_manifest_path}")

    stage2_manifest = load_json(stage2_manifest_path)

    stage2_output_artifacts = stage2_manifest["output_artifacts"]
    initial_target_anchor_path = Path(stage2_output_artifacts["initial_target_anchor_json"])
    target_selection_result_path = Path(stage2_output_artifacts["target_selection_result_json"])

    if not initial_target_anchor_path.exists():
        raise FileNotFoundError(f"Initial target anchor not found: {initial_target_anchor_path}")

    if not target_selection_result_path.exists():
        raise FileNotFoundError(f"Target selection result not found: {target_selection_result_path}")

    initial_target_anchor = load_json(initial_target_anchor_path)
    target_selection_result = load_json(target_selection_result_path)

    working_video_path = Path(initial_target_anchor["source_artifacts"]["working_video_path"])
    if not working_video_path.exists():
        raise FileNotFoundError(f"Working video not found: {working_video_path}")

    # Reuse Stage 2 json/preview roots
    stage2_manifest_json_path = Path(stage2_manifest_path)
    json_root = stage2_manifest_json_path.parent
    run_root = json_root.parent
    preview_root = run_root / "preview"

    return {
        "stage2_manifest_path": stage2_manifest_path,
        "stage2_manifest": stage2_manifest,
        "initial_target_anchor_path": initial_target_anchor_path,
        "initial_target_anchor": initial_target_anchor,
        "target_selection_result_path": target_selection_result_path,
        "target_selection_result": target_selection_result,
        "working_video_path": working_video_path,
        "json_root": json_root,
        "preview_root": preview_root,
    }


def build_stage3_output_paths(stage3_inputs: Dict[str, Any], cfg: Stage3Config) -> Dict[str, Path]:
    json_root = stage3_inputs["json_root"]
    preview_root = stage3_inputs["preview_root"]

    return {
        "initial_target_localization_json": json_root / cfg.initial_target_localization_name,
        "stage3_manifest_json": json_root / cfg.stage3_manifest_name,
        "stage3_overlay_image": preview_root / cfg.stage3_overlay_name,
        "initial_target_crop_image": preview_root / cfg.initial_target_crop_name,
        "initial_search_crop_image": preview_root / cfg.initial_search_crop_name,
        "seed_identity_json": json_root / cfg.seed_identity_name,
    }


# ===== NOTEBOOK CELL 27 =====
# =========================================
# WORKING FRAME READER
# =========================================

def read_video_frame_at_index(video_path: Path, frame_index: int) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

    if frame_count > 0:
        safe_frame_index = clamp_int(int(frame_index), 0, frame_count - 1)
    else:
        safe_frame_index = max(0, int(frame_index))

    cap.set(cv2.CAP_PROP_POS_FRAMES, safe_frame_index)
    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None:
        raise RuntimeError(
            f"Failed to read frame {safe_frame_index} from video: {video_path}"
        )

    h, w = frame.shape[:2]
    return {
        "frame_bgr": frame,
        "frame_index_used": safe_frame_index,
        "frame_width": int(w),
        "frame_height": int(h),
        "video_frame_count": frame_count,
        "video_fps": round_float(fps, 4),
    }


# ===== NOTEBOOK CELL 28 =====
# =========================================
# INITIAL LOCALIZATION BUILDER
# =========================================

def build_initial_target_localization(
    anchor: Dict[str, Any],
    working_frame_info: Dict[str, Any],
    cfg: Stage3Config
) -> Dict[str, Any]:
    frame_w = int(working_frame_info["frame_width"])
    frame_h = int(working_frame_info["frame_height"])

    anchor_seed_type = anchor["anchor_seed_type"]
    seed_point_xy = anchor["selected_point_xy_working_video"]
    seed_bbox_xyxy = anchor["selected_bbox_xyxy_working_video"]

    seed_point_xy = {
        "x": clamp_int(int(seed_point_xy["x"]), 0, frame_w - 1),
        "y": clamp_int(int(seed_point_xy["y"]), 0, frame_h - 1),
    }

    validated_seed_bbox = None
    if seed_bbox_xyxy is not None:
        validated_seed_bbox = make_valid_bbox_xyxy_or_none(
            x1=seed_bbox_xyxy["x1"],
            y1=seed_bbox_xyxy["y1"],
            x2=seed_bbox_xyxy["x2"],
            y2=seed_bbox_xyxy["y2"],
            image_w=frame_w,
            image_h=frame_h,
        )

    if anchor_seed_type == "bbox_seed":
        if validated_seed_bbox is None:
            raise RuntimeError(
                "Stage 3 expected a valid bbox seed, but seed_bbox_xyxy is missing or invalid."
            )

        initial_target_region_xyxy = validated_seed_bbox
        initial_search_region_xyxy = expand_bbox_xyxy(
            bbox_xyxy=validated_seed_bbox,
            image_w=frame_w,
            image_h=frame_h,
            expand_ratio=cfg.bbox_search_expand_ratio,
            min_pad_px=cfg.bbox_search_min_pad_px,
        )

        if initial_search_region_xyxy is None:
            raise RuntimeError("Failed to build valid search region from bbox seed.")

        localization_method = "bbox_seed_direct_region"
        localization_confidence_hint = "high"
        notes_for_stage_4 = (
            "Use bbox seed as primary localization on the selection frame. "
            "Stage 4 may refine appearance/template features inside the search region only."
        )

    elif anchor_seed_type == "point_only":
        initial_target_region_xyxy = build_box_from_point(
            point_xy=seed_point_xy,
            half_size=cfg.point_seed_box_half_size,
            image_w=frame_w,
            image_h=frame_h,
        )
        initial_search_region_xyxy = build_box_from_point(
            point_xy=seed_point_xy,
            half_size=cfg.point_search_half_size,
            image_w=frame_w,
            image_h=frame_h,
        )

        if initial_target_region_xyxy is None or initial_search_region_xyxy is None:
            raise RuntimeError("Failed to build valid point-based localization regions.")

        localization_method = "point_seed_local_window"
        localization_confidence_hint = "medium"
        notes_for_stage_4 = (
            "Point-only seed provides a bounded local initialization. "
            "Stage 4 should refine identity inside the search region before any propagation."
        )

    else:
        raise ValueError(f"Unsupported anchor_seed_type: {anchor_seed_type}")

    localization = {
        "schema_version": "1.0",
        "stage": "stage_3_initial_target_localization",
        "created_at_utc": current_utc_iso(),

        "localization_ready": True,
        "anchor_seed_type": anchor_seed_type,

        "working_video_path": anchor["source_artifacts"]["working_video_path"],
        "working_video_type": anchor["working_video_type"],
        "working_video_selection_frame_index": int(working_frame_info["frame_index_used"]),
        "selection_frame_time_sec": anchor["selection_frame_time_sec"],

        "seed_point_xy": seed_point_xy,
        "seed_bbox_xyxy": validated_seed_bbox,
        "selected_team_hint": anchor.get("team_hint"),
        "selected_role_hint": anchor.get("role_hint"),

        "initial_search_region_xyxy": initial_search_region_xyxy,
        "initial_target_region_xyxy": initial_target_region_xyxy,

        "localization_method": localization_method,
        "localization_confidence_hint": localization_confidence_hint,
        "notes_for_stage_4": notes_for_stage_4,

        "frame_context": {
            "frame_width": frame_w,
            "frame_height": frame_h,
            "video_frame_count": working_frame_info["video_frame_count"],
            "video_fps": working_frame_info["video_fps"],
        },
    }

    return localization


# ===== NOTEBOOK CELL 29 =====
# =========================================
# DEBUG VISUALIZATION
# =========================================

def draw_bbox(image, bbox_xyxy: Dict[str, int], color, thickness: int, label: Optional[str] = None):
    x1, y1, x2, y2 = bbox_xyxy["x1"], bbox_xyxy["y1"], bbox_xyxy["x2"], bbox_xyxy["y2"]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

    if label:
        cv2.putText(
            image,
            label,
            (max(5, x1), max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )


def save_stage3_localization_overlay(
    frame_bgr,
    localization: Dict[str, Any],
    output_path: Path
) -> None:
    image = frame_bgr.copy()

    seed_point_xy = localization["seed_point_xy"]
    seed_bbox_xyxy = localization["seed_bbox_xyxy"]
    initial_search_region_xyxy = localization["initial_search_region_xyxy"]
    initial_target_region_xyxy = localization["initial_target_region_xyxy"]

    # Search region
    draw_bbox(
        image,
        initial_search_region_xyxy,
        color=(0, 255, 255),  # yellow
        thickness=2,
        label="search_region"
    )

    # Initial target region
    draw_bbox(
        image,
        initial_target_region_xyxy,
        color=(0, 255, 0),  # green
        thickness=2,
        label="target_region"
    )

    # Seed bbox if available
    if seed_bbox_xyxy is not None:
        draw_bbox(
            image,
            seed_bbox_xyxy,
            color=(255, 0, 0),  # blue
            thickness=1,
            label="seed_bbox"
        )

    # Seed point
    cv2.circle(
        image,
        (seed_point_xy["x"], seed_point_xy["y"]),
        6,
        (0, 0, 255),  # red
        -1
    )

    cv2.putText(
        image,
        f"seed_point ({seed_point_xy['x']}, {seed_point_xy['y']})",
        (max(5, seed_point_xy["x"] + 8), max(20, seed_point_xy["y"] - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        image,
        f"Stage 3 | {localization['anchor_seed_type']} | frame {localization['working_video_selection_frame_index']}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    ensure_dir(output_path.parent)
    ok = cv2.imwrite(str(output_path), image)
    if not ok:
        raise RuntimeError(f"Failed to save Stage 3 overlay image: {output_path}")


def show_overlay_image(overlay_path: Path, title: str = "Stage 3 Localization Overlay") -> None:
    image = load_image_bgr(overlay_path)
    show_image_bgr(image, title=title)


# ===== NOTEBOOK CELL 31 =====
# =========================================
# CROP EXPORT HELPERS
# =========================================

def crop_region_from_frame(
    frame_bgr,
    region_xyxy: Dict[str, int],
    crop_name: str
):
    x1 = int(region_xyxy["x1"])
    y1 = int(region_xyxy["y1"])
    x2 = int(region_xyxy["x2"])
    y2 = int(region_xyxy["y2"])

    if not (x1 < x2 and y1 < y2):
        raise RuntimeError(
            f"{crop_name} crop failed: invalid region with non-positive extent: {region_xyxy}"
        )

    crop = frame_bgr[y1:y2, x1:x2]

    if crop is None or crop.size == 0:
        raise RuntimeError(
            f"{crop_name} crop failed: extracted crop is empty for region {region_xyxy}"
        )

    crop_h, crop_w = crop.shape[:2]
    if crop_w <= 0 or crop_h <= 0:
        raise RuntimeError(
            f"{crop_name} crop failed: non-positive crop size {crop_w}x{crop_h} for region {region_xyxy}"
        )

    return crop


def save_crop_image(crop_bgr, output_path: Path, crop_name: str) -> Dict[str, Any]:
    ensure_dir(output_path.parent)
    ok = cv2.imwrite(str(output_path), crop_bgr)
    if not ok:
        raise RuntimeError(f"Failed to save {crop_name} crop image: {output_path}")

    crop_h, crop_w = crop_bgr.shape[:2]
    return {
        "path": str(output_path),
        "width": int(crop_w),
        "height": int(crop_h),
    }


def export_stage3_crop_artifacts(
    frame_bgr,
    localization: Dict[str, Any],
    target_crop_path: Path,
    search_crop_path: Path
) -> Dict[str, Any]:
    target_crop = crop_region_from_frame(
        frame_bgr=frame_bgr,
        region_xyxy=localization["initial_target_region_xyxy"],
        crop_name="initial_target"
    )
    search_crop = crop_region_from_frame(
        frame_bgr=frame_bgr,
        region_xyxy=localization["initial_search_region_xyxy"],
        crop_name="initial_search"
    )

    target_crop_info = save_crop_image(
        crop_bgr=target_crop,
        output_path=target_crop_path,
        crop_name="initial_target"
    )
    search_crop_info = save_crop_image(
        crop_bgr=search_crop,
        output_path=search_crop_path,
        crop_name="initial_search"
    )

    return {
        "initial_target_crop": target_crop_info,
        "initial_search_crop": search_crop_info,
    }


# ===== NOTEBOOK CELL 32 =====
# =========================================
# EXECUTE STAGE 3
# =========================================

def run_stage_3(
    cfg: Stage3Config,
    stage3_inputs: Dict[str, Any],
    stage3_paths: Dict[str, Path]
) -> Dict[str, Any]:
    anchor = stage3_inputs["initial_target_anchor"]
    working_video_path = stage3_inputs["working_video_path"]

    working_frame_info = read_video_frame_at_index(
        video_path=working_video_path,
        frame_index=anchor["working_video_selection_frame_index"],
    )

    localization = build_initial_target_localization(
        anchor=anchor,
        working_frame_info=working_frame_info,
        cfg=cfg,
    )

    save_stage3_localization_overlay(
        frame_bgr=working_frame_info["frame_bgr"],
        localization=localization,
        output_path=stage3_paths["stage3_overlay_image"],
    )

    crop_artifacts = export_stage3_crop_artifacts(
        frame_bgr=working_frame_info["frame_bgr"],
        localization=localization,
        target_crop_path=stage3_paths["initial_target_crop_image"],
        search_crop_path=stage3_paths["initial_search_crop_image"],
    )

    # Safe schema extension
    localization["crop_artifacts"] = {
        "initial_target_crop_path": crop_artifacts["initial_target_crop"]["path"],
        "initial_search_crop_path": crop_artifacts["initial_search_crop"]["path"],
        "initial_target_crop_size": {
            "width": crop_artifacts["initial_target_crop"]["width"],
            "height": crop_artifacts["initial_target_crop"]["height"],
        },
        "initial_search_crop_size": {
            "width": crop_artifacts["initial_search_crop"]["width"],
            "height": crop_artifacts["initial_search_crop"]["height"],
        },
    }

    seed_identity = build_seed_identity_pack(
        localization=localization,
        working_video_path=working_video_path,
        preview_root=stage3_inputs["preview_root"],
    )
    localization["seed_identity"] = seed_identity

    stage3_manifest = {
        "schema_version": "1.0",
        "stage": "stage_3_initial_target_localization",
        "created_at_utc": current_utc_iso(),
        "config": asdict(cfg),

        "source_artifacts": {
            "stage2_manifest_path": str(stage3_inputs["stage2_manifest_path"]),
            "initial_target_anchor_path": str(stage3_inputs["initial_target_anchor_path"]),
            "target_selection_result_path": str(stage3_inputs["target_selection_result_path"]),
            "working_video_path": str(stage3_inputs["working_video_path"]),
        },

        "output_artifacts": {
            "initial_target_localization_json": str(stage3_paths["initial_target_localization_json"]),
            "stage3_manifest_json": str(stage3_paths["stage3_manifest_json"]),
            "stage3_overlay_image": str(stage3_paths["stage3_overlay_image"]),
            "initial_target_crop_image": str(stage3_paths["initial_target_crop_image"]),
            "initial_search_crop_image": str(stage3_paths["initial_search_crop_image"]),
            "seed_identity_json": str(stage3_paths["seed_identity_json"]),
        },

        "localization_summary": {
            "localization_ready": localization["localization_ready"],
            "anchor_seed_type": localization["anchor_seed_type"],
            "working_video_type": localization["working_video_type"],
            "working_video_selection_frame_index": localization["working_video_selection_frame_index"],
            "selection_frame_time_sec": localization["selection_frame_time_sec"],
            "seed_point_xy": localization["seed_point_xy"],
            "seed_bbox_xyxy": localization["seed_bbox_xyxy"],
            "initial_search_region_xyxy": localization["initial_search_region_xyxy"],
            "initial_target_region_xyxy": localization["initial_target_region_xyxy"],
            "localization_method": localization["localization_method"],
            "localization_confidence_hint": localization["localization_confidence_hint"],
            "stage3_overlay_image_path": str(stage3_paths["stage3_overlay_image"]),
            "initial_target_crop_path": crop_artifacts["initial_target_crop"]["path"],
            "initial_search_crop_path": crop_artifacts["initial_search_crop"]["path"],
            "seed_identity_ready": bool(seed_identity.get("seed_identity_ready", False)),
            "team_color_signature_ready": bool(seed_identity.get("team_color_signature_ready", False)),
        },

        "readiness": {
            "stage_3_complete": True,
            "initial_target_localization_ready": True,
            "crop_artifacts_ready": True,
            "single_frame_only": True,
            "tracking_started": False,
            "memory_started": False,
        }
    }

    save_json(localization, stage3_paths["initial_target_localization_json"])
    save_json(seed_identity, stage3_paths["seed_identity_json"])
    save_json(stage3_manifest, stage3_paths["stage3_manifest_json"])

    return {
        "initial_target_localization": localization,
        "stage3_manifest": stage3_manifest,
        "working_frame_info": working_frame_info,
        "crop_artifacts": crop_artifacts,
    }



# Notebook execution block removed in package version.



# ===== MODULE: stage4_local_lock.py =====

# Auto-extracted from mvp-player-core-v1 (1).ipynb
# Starting refactor scaffold. Logic preserved as much as possible; TODOs remain.

from datetime import datetime


# ===== NOTEBOOK CELL 35 =====
# =========================================
# STAGE 4 CONFIG
# Edit stage3_manifest_path if your run folder differs.
# =========================================

@dataclass
class Stage4Config:
    stage3_manifest_path: str = "/kaggle/working/player_centric_analysis/run_001/json/stage3_manifest.json"

    # Output file names
    stage4_local_target_timeline_name: str = "stage4_local_target_timeline.json"
    stage4_manifest_name: str = "stage4_manifest.json"
    stage4_debug_video_name: str = "stage4_local_lock_debug.mp4"

    # Short local temporal window
    process_backward: bool = True
    backward_window_frames: int = 6
    forward_window_frames: int = 24

    # Local search control
    search_expand_ratio: float = 1.10
    lost_search_expand_ratio: float = 1.50
    search_min_pad_px: int = 20

    # Confidence thresholds
    visible_score_threshold: float = 0.58
    weak_score_threshold: float = 0.45

    # Adaptive local template update
    enable_adaptive_template: bool = True

    # Debug video
    debug_video_use_source_fps: bool = True
    debug_video_fps_fallback: int = 12


CFG4 = Stage4Config()


# ===== NOTEBOOK CELL 36 =====
# =========================================
# CORE HELPERS
# =========================================

def current_utc_iso() -> str:
    return datetime.utcnow().isoformat() + "Z"


def round_float(x: Optional[float], digits: int = 4) -> Optional[float]:
    if x is None:
        return None
    return round(float(x), digits)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(obj: Any):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return str(obj)


def save_json(data: Dict[str, Any], path: Path) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=_json_default)


def clamp_int(value: int, lo: int, hi: int) -> int:
    return max(lo, min(value, hi))


def bbox_center_xy(bbox_xyxy: Dict[str, int]) -> Dict[str, int]:
    cx = int(round((bbox_xyxy["x1"] + bbox_xyxy["x2"]) / 2.0))
    cy = int(round((bbox_xyxy["y1"] + bbox_xyxy["y2"]) / 2.0))
    return {"x": cx, "y": cy}


def make_valid_bbox_xyxy_or_none(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    image_w: int,
    image_h: int
) -> Optional[Dict[str, int]]:
    if image_w < 2 or image_h < 2:
        return None

    x1 = clamp_int(int(x1), 0, image_w - 1)
    y1 = clamp_int(int(y1), 0, image_h - 1)
    x2 = clamp_int(int(x2), 0, image_w - 1)
    y2 = clamp_int(int(y2), 0, image_h - 1)

    if x1 < x2 and y1 < y2:
        return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
    return None


def expand_bbox_xyxy(
    bbox_xyxy: Dict[str, int],
    image_w: int,
    image_h: int,
    expand_ratio: float,
    min_pad_px: int
) -> Optional[Dict[str, int]]:
    x1 = int(bbox_xyxy["x1"])
    y1 = int(bbox_xyxy["y1"])
    x2 = int(bbox_xyxy["x2"])
    y2 = int(bbox_xyxy["y2"])

    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)

    pad_x = max(int(round(box_w * expand_ratio)), int(min_pad_px))
    pad_y = max(int(round(box_h * expand_ratio)), int(min_pad_px))

    return make_valid_bbox_xyxy_or_none(
        x1=x1 - pad_x,
        y1=y1 - pad_y,
        x2=x2 + pad_x,
        y2=y2 + pad_y,
        image_w=image_w,
        image_h=image_h,
    )


def load_image_bgr(image_path: Path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Failed to read image: {image_path}")
    return image


def show_image_bgr(image_bgr, title: str = "Image") -> None:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]
    plt.figure(figsize=(14, 8))
    plt.imshow(image_rgb)
    plt.title(f"{title} | size={w}x{h}")
    plt.axis("off")
    plt.show()


def prepare_match_gray(image_bgr) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return gray


# ===== NOTEBOOK CELL 37 =====
# =========================================
# ARTIFACT LOADING
# =========================================

def load_stage4_inputs(stage3_manifest_path: Path) -> Dict[str, Any]:
    if not stage3_manifest_path.exists():
        raise FileNotFoundError(f"Stage 3 manifest not found: {stage3_manifest_path}")

    stage3_manifest = load_json(stage3_manifest_path)
    stage3_output_artifacts = stage3_manifest["output_artifacts"]

    initial_target_localization_path = Path(stage3_output_artifacts["initial_target_localization_json"])
    if not initial_target_localization_path.exists():
        raise FileNotFoundError(f"Initial target localization not found: {initial_target_localization_path}")

    initial_target_localization = load_json(initial_target_localization_path)

    working_video_path = Path(initial_target_localization["working_video_path"])
    if not working_video_path.exists():
        raise FileNotFoundError(f"Working video not found: {working_video_path}")

    crop_artifacts = initial_target_localization.get("crop_artifacts", {})
    initial_target_crop_path = Path(crop_artifacts["initial_target_crop_path"])
    if not initial_target_crop_path.exists():
        raise FileNotFoundError(f"Initial target crop not found: {initial_target_crop_path}")

    stage3_manifest_json_path = Path(stage3_manifest_path)
    json_root = stage3_manifest_json_path.parent
    run_root = json_root.parent
    debug_root = run_root / "debug"

    return {
        "stage3_manifest_path": stage3_manifest_path,
        "stage3_manifest": stage3_manifest,
        "initial_target_localization_path": initial_target_localization_path,
        "initial_target_localization": initial_target_localization,
        "working_video_path": working_video_path,
        "initial_target_crop_path": initial_target_crop_path,
        "json_root": json_root,
        "debug_root": debug_root,
    }


def build_stage4_output_paths(stage4_inputs: Dict[str, Any], cfg: Stage4Config) -> Dict[str, Path]:
    json_root = stage4_inputs["json_root"]
    debug_root = stage4_inputs["debug_root"]

    return {
        "stage4_local_target_timeline_json": json_root / cfg.stage4_local_target_timeline_name,
        "stage4_manifest_json": json_root / cfg.stage4_manifest_name,
        "stage4_debug_video": debug_root / cfg.stage4_debug_video_name,
    }


# ===== NOTEBOOK CELL 38 =====
# =========================================
# VIDEO FRAME HELPERS
# =========================================

def get_video_metadata(video_path: Path) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()

    return {
        "frame_count": frame_count,
        "fps": round_float(fps, 4),
        "width": width,
        "height": height,
    }


def read_video_frame_at_index(video_path: Path, frame_index: int) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

    if frame_count > 0:
        safe_frame_index = clamp_int(int(frame_index), 0, frame_count - 1)
    else:
        safe_frame_index = max(0, int(frame_index))

    cap.set(cv2.CAP_PROP_POS_FRAMES, safe_frame_index)
    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None:
        raise RuntimeError(f"Failed to read frame {safe_frame_index} from video: {video_path}")

    h, w = frame.shape[:2]
    return {
        "frame_bgr": frame,
        "frame_index_used": safe_frame_index,
        "frame_width": int(w),
        "frame_height": int(h),
        "video_frame_count": frame_count,
        "video_fps": round_float(fps, 4),
    }


def build_processing_frame_indices(
    seed_frame_index: int,
    frame_count: int,
    cfg: Stage4Config
) -> Dict[str, List[int]]:
    if frame_count <= 0:
        raise RuntimeError("Video frame_count must be > 0 for Stage 4.")

    seed_frame_index = clamp_int(seed_frame_index, 0, frame_count - 1)

    backward_indices = []
    if cfg.process_backward and cfg.backward_window_frames > 0:
        start_idx = max(0, seed_frame_index - cfg.backward_window_frames)
        backward_indices = list(range(seed_frame_index - 1, start_idx - 1, -1))

    end_idx = min(frame_count - 1, seed_frame_index + cfg.forward_window_frames)
    forward_indices = list(range(seed_frame_index + 1, end_idx + 1))

    ordered_indices_for_video = sorted(set(backward_indices + [seed_frame_index] + forward_indices))

    return {
        "backward_indices_desc": backward_indices,
        "forward_indices_asc": forward_indices,
        "ordered_indices_for_video": ordered_indices_for_video,
    }


# ===== NOTEBOOK CELL 39 =====
# =========================================
# LOCAL TARGET LOCK LOGIC
# =========================================

def crop_bbox_from_frame(frame_bgr, bbox_xyxy: Dict[str, int]):
    x1, y1, x2, y2 = bbox_xyxy["x1"], bbox_xyxy["y1"], bbox_xyxy["x2"], bbox_xyxy["y2"]
    if not (x1 < x2 and y1 < y2):
        return None
    crop = frame_bgr[y1:y2, x1:x2]
    if crop is None or crop.size == 0:
        return None
    h, w = crop.shape[:2]
    if w <= 0 or h <= 0:
        return None
    return crop


def build_search_region_from_reference_bbox(
    reference_bbox_xyxy: Dict[str, int],
    frame_w: int,
    frame_h: int,
    expand_ratio: float,
    min_pad_px: int
) -> Dict[str, int]:
    region = expand_bbox_xyxy(
        bbox_xyxy=reference_bbox_xyxy,
        image_w=frame_w,
        image_h=frame_h,
        expand_ratio=expand_ratio,
        min_pad_px=min_pad_px,
    )
    if region is None:
        raise RuntimeError("Failed to build valid search region from reference bbox.")
    return region


def match_template_in_search_region(
    frame_bgr,
    search_region_xyxy: Dict[str, int],
    fixed_template_gray: np.ndarray,
    adaptive_template_gray: Optional[np.ndarray]
) -> Dict[str, Any]:
    sx1, sy1, sx2, sy2 = (
        search_region_xyxy["x1"],
        search_region_xyxy["y1"],
        search_region_xyxy["x2"],
        search_region_xyxy["y2"],
    )

    search_roi_bgr = frame_bgr[sy1:sy2, sx1:sx2]
    if search_roi_bgr is None or search_roi_bgr.size == 0:
        return {
            "found": False,
            "reason": "empty_search_region",
            "best_candidate": None,
        }

    roi_gray = prepare_match_gray(search_roi_bgr)
    roi_h, roi_w = roi_gray.shape[:2]

    candidates = []

    def try_template(template_gray: Optional[np.ndarray], template_name: str):
        if template_gray is None:
            return

        th, tw = template_gray.shape[:2]
        if tw <= 0 or th <= 0:
            return
        if tw > roi_w or th > roi_h:
            return

        result = cv2.matchTemplate(roi_gray, template_gray, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        local_x, local_y = max_loc
        x1 = sx1 + int(local_x)
        y1 = sy1 + int(local_y)
        x2 = x1 + int(tw)
        y2 = y1 + int(th)

        candidate_bbox = {
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
        }

        candidates.append({
            "template_source": template_name,
            "match_score": float(max_val),
            "candidate_bbox_xyxy": candidate_bbox,
            "candidate_center_xy": bbox_center_xy(candidate_bbox),
        })

    try_template(fixed_template_gray, "fixed_template")
    try_template(adaptive_template_gray, "adaptive_template")

    if not candidates:
        return {
            "found": False,
            "reason": "no_valid_template_fit",
            "best_candidate": None,
        }

    best_candidate = max(candidates, key=lambda x: x["match_score"])
    return {
        "found": True,
        "reason": "ok",
        "best_candidate": best_candidate,
        "all_candidates": candidates,
    }


def classify_match_score(
    match_score: Optional[float],
    cfg: Stage4Config
) -> Dict[str, Any]:
    if match_score is None:
        return {
            "target_visible": False,
            "tracking_confidence_hint": "none",
            "status": "not_found",
        }

    if match_score >= cfg.visible_score_threshold:
        confidence_hint = "high" if match_score >= (cfg.visible_score_threshold + 0.12) else "medium"
        return {
            "target_visible": True,
            "tracking_confidence_hint": confidence_hint,
            "status": "visible",
        }

    if match_score >= cfg.weak_score_threshold:
        return {
            "target_visible": False,
            "tracking_confidence_hint": "low",
            "status": "weak_candidate",
        }

    return {
        "target_visible": False,
        "tracking_confidence_hint": "none",
        "status": "not_visible",
    }


def build_seed_record(
    localization: Dict[str, Any]
) -> Dict[str, Any]:
    bbox_xyxy = localization["initial_target_region_xyxy"]
    center_xy = bbox_center_xy(bbox_xyxy)

    return {
        "frame_index": int(localization["working_video_selection_frame_index"]),
        "frame_time_sec": localization["selection_frame_time_sec"],
        "window_direction": "seed",

        "target_visible": True,
        "target_bbox_xyxy": bbox_xyxy,
        "target_center_xy": center_xy,
        "search_region_xyxy": localization["initial_search_region_xyxy"],

        "tracking_confidence_hint": localization["localization_confidence_hint"],
        "tracking_method": "stage3_seed_localization",

        # Safe debug extensions
        "candidate_bbox_xyxy": bbox_xyxy,
        "candidate_center_xy": center_xy,
        "match_score": 1.0,
        "match_template_source": "stage3_seed",
        "status": "visible",
    }


# ===== NOTEBOOK CELL 40 =====
# =========================================
# DIRECTIONAL LOCAL PROPAGATION
# =========================================

def track_local_window_direction(
    video_path: Path,
    frame_indices: List[int],
    seed_bbox_xyxy: Dict[str, int],
    fixed_template_gray: np.ndarray,
    seed_frame_bgr,
    cfg: Stage4Config,
    window_direction: str
) -> List[Dict[str, Any]]:
    if not frame_indices:
        return []

    seed_crop = crop_bbox_from_frame(seed_frame_bgr, seed_bbox_xyxy)
    adaptive_template_gray = prepare_match_gray(seed_crop) if (cfg.enable_adaptive_template and seed_crop is not None) else None

    last_confident_bbox_xyxy = seed_bbox_xyxy.copy()
    previous_frame_confident_visible = True
    records = []

    for frame_index in frame_indices:
        frame_info = read_video_frame_at_index(video_path, frame_index)
        frame_bgr = frame_info["frame_bgr"]
        frame_w = frame_info["frame_width"]
        frame_h = frame_info["frame_height"]
        frame_fps = float(frame_info["video_fps"] or 0.0)

        current_expand_ratio = (
            cfg.search_expand_ratio
            if previous_frame_confident_visible
            else cfg.lost_search_expand_ratio
        )

        search_region_xyxy = build_search_region_from_reference_bbox(
            reference_bbox_xyxy=last_confident_bbox_xyxy,
            frame_w=frame_w,
            frame_h=frame_h,
            expand_ratio=current_expand_ratio,
            min_pad_px=cfg.search_min_pad_px,
        )

        match_info = match_template_in_search_region(
            frame_bgr=frame_bgr,
            search_region_xyxy=search_region_xyxy,
            fixed_template_gray=fixed_template_gray,
            adaptive_template_gray=adaptive_template_gray,
        )

        best_candidate = match_info["best_candidate"] if match_info["found"] else None
        match_score = best_candidate["match_score"] if best_candidate is not None else None
        score_status = classify_match_score(match_score, cfg)

        target_bbox_xyxy = None
        target_center_xy = None
        tracking_method = "local_template_match_not_found"
        match_template_source = None
        candidate_bbox_xyxy = None
        candidate_center_xy = None

        if best_candidate is not None:
            candidate_bbox_xyxy = best_candidate["candidate_bbox_xyxy"]
            candidate_center_xy = best_candidate["candidate_center_xy"]
            match_template_source = best_candidate["template_source"]

        if score_status["target_visible"] and best_candidate is not None:
            target_bbox_xyxy = best_candidate["candidate_bbox_xyxy"]
            target_center_xy = best_candidate["candidate_center_xy"]
            tracking_method = f"local_template_match_{best_candidate['template_source']}"
            last_confident_bbox_xyxy = target_bbox_xyxy

            if cfg.enable_adaptive_template:
                current_crop = crop_bbox_from_frame(frame_bgr, target_bbox_xyxy)
                if current_crop is not None:
                    adaptive_template_gray = prepare_match_gray(current_crop)
        else:
            if best_candidate is not None and score_status["status"] == "weak_candidate":
                tracking_method = f"local_template_match_{best_candidate['template_source']}_weak_candidate"
            else:
                tracking_method = f"local_template_match_{match_info.get('reason', 'not_found')}"

        frame_time_sec = round_float((frame_index / frame_fps), 4) if frame_fps > 0 else None

        record = {
            "frame_index": int(frame_index),
            "frame_time_sec": frame_time_sec,
            "window_direction": window_direction,

            "target_visible": score_status["target_visible"],
            "target_bbox_xyxy": target_bbox_xyxy,
            "target_center_xy": target_center_xy,
            "search_region_xyxy": search_region_xyxy,

            "tracking_confidence_hint": score_status["tracking_confidence_hint"],
            "tracking_method": tracking_method,

            # Safe debug extensions
            "candidate_bbox_xyxy": candidate_bbox_xyxy,
            "candidate_center_xy": candidate_center_xy,
            "match_score": round_float(match_score, 4) if match_score is not None else None,
            "match_template_source": match_template_source,
            "status": score_status["status"],
        }
        records.append(record)

        previous_frame_confident_visible = bool(score_status["target_visible"])

    return records


# ===== NOTEBOOK CELL 41 =====
# =========================================
# DEBUG VIDEO
# =========================================

def draw_bbox(image, bbox_xyxy: Dict[str, int], color, thickness: int, label: Optional[str] = None):
    x1, y1, x2, y2 = bbox_xyxy["x1"], bbox_xyxy["y1"], bbox_xyxy["x2"], bbox_xyxy["y2"]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    if label:
        cv2.putText(
            image,
            label,
            (max(5, x1), max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )


def draw_center(image, center_xy: Dict[str, int], color, radius: int = 5):
    cv2.circle(image, (center_xy["x"], center_xy["y"]), radius, color, -1)


def build_record_lookup(records: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    return {int(r["frame_index"]): r for r in records}


def render_stage4_debug_video(
    video_path: Path,
    records: List[Dict[str, Any]],
    output_video_path: Path,
    debug_fps: float
) -> None:
    if not records:
        raise RuntimeError("Cannot render Stage 4 debug video: no records.")

    record_lookup = build_record_lookup(records)
    ordered_frame_indices = sorted(record_lookup.keys())

    first_frame_info = read_video_frame_at_index(video_path, ordered_frame_indices[0])
    frame_h = first_frame_info["frame_height"]
    frame_w = first_frame_info["frame_width"]

    ensure_dir(output_video_path.parent)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video_path), fourcc, float(debug_fps), (frame_w, frame_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create Stage 4 debug video writer: {output_video_path}")

    try:
        for frame_index in ordered_frame_indices:
            record = record_lookup[frame_index]
            frame_info = read_video_frame_at_index(video_path, frame_index)
            image = frame_info["frame_bgr"].copy()

            # Search region
            draw_bbox(
                image,
                record["search_region_xyxy"],
                color=(0, 255, 255),
                thickness=2,
                label="search_region"
            )

            # Accepted target bbox
            if record["target_bbox_xyxy"] is not None:
                draw_bbox(
                    image,
                    record["target_bbox_xyxy"],
                    color=(0, 255, 0),
                    thickness=2,
                    label="target_bbox"
                )
                draw_center(image, record["target_center_xy"], color=(0, 0, 255), radius=5)

            # Weak candidate bbox if not accepted
            if (not record["target_visible"]) and record["candidate_bbox_xyxy"] is not None:
                draw_bbox(
                    image,
                    record["candidate_bbox_xyxy"],
                    color=(255, 0, 0),
                    thickness=1,
                    label="candidate_bbox"
                )
                if record["candidate_center_xy"] is not None:
                    draw_center(image, record["candidate_center_xy"], color=(255, 0, 0), radius=4)

            header = (
                f"Stage 4 | frame={record['frame_index']} | "
                f"visible={record['target_visible']} | "
                f"conf={record['tracking_confidence_hint']}"
            )
            footer = (
                f"method={record['tracking_method']} | "
                f"score={record['match_score']} | "
                f"dir={record['window_direction']}"
            )

            cv2.putText(
                image,
                header,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                footer,
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            writer.write(image)
    finally:
        writer.release()

    if not output_video_path.exists() or output_video_path.stat().st_size <= 0:
        raise RuntimeError(f"Stage 4 debug video was not written correctly: {output_video_path}")


# ===== NOTEBOOK CELL 42 =====
# =========================================
# STAGE 4 RUNNER
# =========================================

def build_stage4_timeline_object(
    localization: Dict[str, Any],
    working_video_metadata: Dict[str, Any],
    processing_indices: Dict[str, List[int]],
    records: List[Dict[str, Any]],
    cfg: Stage4Config,
) -> Dict[str, Any]:
    visible_count = sum(1 for r in records if r["target_visible"])
    invisible_count = len(records) - visible_count

    return {
        "schema_version": "1.0",
        "stage": "stage_4_local_target_timeline",
        "created_at_utc": current_utc_iso(),

        "timeline_ready": True,
        "working_video_path": localization["working_video_path"],
        "working_video_type": localization["working_video_type"],
        "working_video_selection_frame_index": localization["working_video_selection_frame_index"],
        "selection_frame_time_sec": localization["selection_frame_time_sec"],

        "window_config": {
            "process_backward": cfg.process_backward,
            "backward_window_frames": cfg.backward_window_frames,
            "forward_window_frames": cfg.forward_window_frames,
            "processed_frame_indices": processing_indices["ordered_indices_for_video"],
        },

        "seed_context": {
            "anchor_seed_type": localization["anchor_seed_type"],
            "initial_target_region_xyxy": localization["initial_target_region_xyxy"],
            "initial_search_region_xyxy": localization["initial_search_region_xyxy"],
            "localization_method": localization["localization_method"],
            "localization_confidence_hint": localization["localization_confidence_hint"],
        },

        "video_metadata": working_video_metadata,

        "summary": {
            "processed_frame_count": len(records),
            "visible_frame_count": visible_count,
            "invisible_frame_count": invisible_count,
        },

        "records": records,
    }


def run_stage_4(
    cfg: Stage4Config,
    stage4_inputs: Dict[str, Any],
    stage4_paths: Dict[str, Path]
) -> Dict[str, Any]:
    localization = stage4_inputs["initial_target_localization"]
    working_video_path = stage4_inputs["working_video_path"]
    initial_target_crop_path = stage4_inputs["initial_target_crop_path"]

    video_metadata = get_video_metadata(working_video_path)
    frame_count = int(video_metadata["frame_count"])
    seed_frame_index = int(localization["working_video_selection_frame_index"])

    processing_indices = build_processing_frame_indices(
        seed_frame_index=seed_frame_index,
        frame_count=frame_count,
        cfg=cfg,
    )

    seed_frame_info = read_video_frame_at_index(working_video_path, seed_frame_index)
    seed_frame_bgr = seed_frame_info["frame_bgr"]

    fixed_template_bgr = load_image_bgr(initial_target_crop_path)
    fixed_template_gray = prepare_match_gray(fixed_template_bgr)

    seed_bbox_xyxy = localization["initial_target_region_xyxy"]
    seed_record = build_seed_record(localization)

    backward_records = track_local_window_direction(
        video_path=working_video_path,
        frame_indices=processing_indices["backward_indices_desc"],
        seed_bbox_xyxy=seed_bbox_xyxy,
        fixed_template_gray=fixed_template_gray,
        seed_frame_bgr=seed_frame_bgr,
        cfg=cfg,
        window_direction="backward",
    )

    forward_records = track_local_window_direction(
        video_path=working_video_path,
        frame_indices=processing_indices["forward_indices_asc"],
        seed_bbox_xyxy=seed_bbox_xyxy,
        fixed_template_gray=fixed_template_gray,
        seed_frame_bgr=seed_frame_bgr,
        cfg=cfg,
        window_direction="forward",
    )

    all_records = backward_records + [seed_record] + forward_records
    all_records = sorted(all_records, key=lambda r: int(r["frame_index"]))

    timeline = build_stage4_timeline_object(
        localization=localization,
        working_video_metadata=video_metadata,
        processing_indices=processing_indices,
        records=all_records,
        cfg=cfg,
    )

    source_fps = float(video_metadata["fps"] or 0.0)
    debug_video_fps = source_fps if (cfg.debug_video_use_source_fps and source_fps > 0) else float(cfg.debug_video_fps_fallback)

    render_stage4_debug_video(
        video_path=working_video_path,
        records=all_records,
        output_video_path=stage4_paths["stage4_debug_video"],
        debug_fps=debug_video_fps,
    )

    stage4_manifest = {
        "schema_version": "1.0",
        "stage": "stage_4_local_target_lock_initialization",
        "created_at_utc": current_utc_iso(),
        "config": asdict(cfg),

        "source_artifacts": {
            "stage3_manifest_path": str(stage4_inputs["stage3_manifest_path"]),
            "initial_target_localization_path": str(stage4_inputs["initial_target_localization_path"]),
            "initial_target_crop_path": str(stage4_inputs["initial_target_crop_path"]),
            "working_video_path": str(stage4_inputs["working_video_path"]),
        },

        "output_artifacts": {
            "stage4_local_target_timeline_json": str(stage4_paths["stage4_local_target_timeline_json"]),
            "stage4_manifest_json": str(stage4_paths["stage4_manifest_json"]),
            "stage4_debug_video": str(stage4_paths["stage4_debug_video"]),
        },

        "timeline_summary": {
            "working_video_selection_frame_index": timeline["working_video_selection_frame_index"],
            "selection_frame_time_sec": timeline["selection_frame_time_sec"],
            "processed_frame_count": timeline["summary"]["processed_frame_count"],
            "visible_frame_count": timeline["summary"]["visible_frame_count"],
            "invisible_frame_count": timeline["summary"]["invisible_frame_count"],
            "anchor_seed_type": timeline["seed_context"]["anchor_seed_type"],
            "debug_video_path": str(stage4_paths["stage4_debug_video"]),
        },

        "readiness": {
            "stage_4_complete": True,
            "local_target_timeline_ready": True,
            "short_window_only": True,
            "full_match_tracking_started": False,
            "memory_engine_started": False,
        }
    }

    save_json(timeline, stage4_paths["stage4_local_target_timeline_json"])
    save_json(stage4_manifest, stage4_paths["stage4_manifest_json"])

    return {
        "stage4_local_target_timeline": timeline,
        "stage4_manifest": stage4_manifest,
    }



# ===== MODULE: stage5_persistent.py =====

# Auto-extracted from mvp-player-core-v1 (1).ipynb
# Starting refactor scaffold. Logic preserved as much as possible; TODOs remain.



# ===== NOTEBOOK CELL 46 =====
# =========================================
# NOTEBOOK COMPATIBILITY VALIDATION
# =========================================

REQUIRED_STAGE5_UPSTREAM_HELPERS = [
    "load_json",
    "save_json",
    "ensure_dir",
    "round_float",
    "current_utc_iso",
    "clamp_int",
    "prepare_match_gray",
    "read_video_frame_at_index",
    "bbox_center_xy",
    "expand_bbox_xyxy",
    "make_valid_bbox_xyxy_or_none",
    "crop_bbox_from_frame",
    "get_video_metadata",
    "load_image_bgr",
    "draw_bbox",
    "draw_center",
]


def validate_stage5_notebook_compatibility() -> None:
    missing = []
    non_callable = []

    for helper_name in REQUIRED_STAGE5_UPSTREAM_HELPERS:
        helper_obj = globals().get(helper_name, None)
        if helper_obj is None:
            missing.append(helper_name)
        elif not callable(helper_obj):
            non_callable.append(helper_name)

    if missing or non_callable:
        details = []
        if missing:
            details.append("missing helpers: " + ", ".join(missing))
        if non_callable:
            details.append("non-callable helpers: " + ", ".join(non_callable))
        raise RuntimeError(
            "Stage 5 compatibility validation failed. "
            "Accepted Stage 1–4 helpers must already exist in the notebook. "
            + " | ".join(details)
        )

    print("✅ Stage 5 compatibility validation passed")
    print("Required upstream helpers found:", ", ".join(REQUIRED_STAGE5_UPSTREAM_HELPERS))


# ===== NOTEBOOK CELL 47 =====
# =========================================
# CONFIG
# =========================================

@dataclass
class Stage5Config:
    # Upstream inputs
    stage4_manifest_path: str = "/kaggle/working/player_centric_analysis/run_001/json/stage4_manifest.json"
    fallback_stage3_manifest_path: str = "/kaggle/working/player_centric_analysis/run_001/json/stage3_manifest.json"

    # Output names
    stage5_timeline_name: str = "stage5_persistent_target_timeline.json"
    stage5_manifest_name: str = "stage5_manifest.json"
    stage5_debug_video_name: str = "stage5_persistent_tracking_debug.mp4"
    stage5_trust_report_name: str = "stage5_trust_report.json"
    stage5_eval_metrics_name: str = "stage5_eval_metrics.json"
    stage5_coach_outputs_name: str = "stage5_coach_outputs.json"
    stage5_activity_report_name: str = "stage5_activity_report.json"
    stage5_player_card_inputs_name: str = "stage5_player_card_inputs.json"
    stage5_player_outputs_name: str = "stage5_player_outputs.json"
    stage5_final_bundle_name: str = "stage5_final_match_review_bundle.json"
    stage5_final_bundle_md_name: str = "stage5_final_match_review_bundle.md"
    stage5_model_bundle_name: str = "model_result_bundle.json"
    stage5_model_bundle_md_name: str = "model_result_bundle.md"
    stage5_readiness_audit_name: str = "model_readiness_audit.json"
    stage5_readiness_audit_md_name: str = "model_readiness_audit.md"
    stage5_final_model_package_name: str = "final_model_package.json"
    stage5_final_model_package_md_name: str = "final_model_package.md"
    stage5_stress_report_name: str = "stage5_stress_report.json"
    stage5_eval_pack_name: str = "stage5_eval_pack.json"
    stage5_coach_report_name: str = "stage5_coach_report.md"
    stage5_export_clips_dirname: str = "stage5_exported_clips"

    # Processing scope
    max_forward_frames: Optional[int] = None
    max_backward_frames: Optional[int] = None

    # Memory / bank sizes
    template_bank_size: int = 8
    identity_bank_size: int = 12
    adaptive_bank_match_limit: int = 4
    adaptive_identity_match_limit: int = 6
    trajectory_history_size: int = 8
    confidence_history_size: int = 12
    recent_confident_bbox_area_history_size: int = 6
    recent_confident_bbox_aspect_history_size: int = 6

    # Search region behavior
    use_roi_detector_rescue: bool = True
    roi_detector_weights: str = "yolov8n.pt"
    roi_detector_conf: float = 0.15
    roi_detector_iou: float = 0.50
    roi_detector_min_box_area: int = 350
    roi_detector_expand_px: int = 4
    roi_detector_max_candidates: int = 8
    roi_detector_run_in_visible: bool = False

    visible_search_expand_ratio: float = 1.90
    weak_search_expand_ratio: float = 2.35
    lost_search_expand_ratio: float = 3.10
    lost_search_expand_growth_per_frame: float = 0.18
    max_search_expand_ratio: float = 4.60
    search_scale_factors: Tuple[float, ...] = (0.92, 1.00, 1.08)
    template_scale_factors: Tuple[float, ...] = (0.92, 1.00, 1.08)

    # Score thresholds
    strong_visible_composite_min: float = 0.74
    weak_visible_composite_min: float = 0.56
    relink_composite_min: float = 0.74
    visible_min_fixed_confirmation: float = 0.28
    visible_min_identity_confirmation: float = 0.58
    relink_min_fixed_confirmation: float = 0.48
    relink_min_identity_confirmation: float = 0.64
    no_candidate_lost_after: int = 4
    manual_relock_after_lost_frames: int = 18
    ambiguity_hold_reacquire_after: int = 4
    hard_identity_reacquire_after: int = 2
    offscreen_reacquire_after: int = 2

    # Drift / disagreement protection
    drift_fixed_bad_threshold: float = 0.22
    drift_adaptive_strong_threshold: float = 0.80
    drift_gap_threshold: float = 0.35
    drift_area_ratio_bad_threshold: float = 0.70
    # Drift / disagreement protection
    drift_signal_lost_threshold: int = 8

    # Dense overlap / anti-switch protection
    dangerous_rank_gap_max: float = 0.045
    dangerous_nearby_center_dist_bbox_diag: float = 0.95
    dangerous_overlap_iou_threshold: float = 0.28
    dangerous_nearby_score_delta_max: float = 0.06
    dangerous_crowding_min_nearby: int = 2
    dangerous_goalmouth_crowding_min_nearby: int = 3

    # Danger search control
    danger_search_expand_ratio_small: float = 1.75
    danger_search_expand_ratio_large: float = 2.65
    danger_search_growth_per_lost_frame: float = 0.14

    # Motion relaxation after crowd / reacquire
    reacquire_motion_sigma_mult: float = 1.90
    danger_motion_sigma_mult: float = 2.20

    # Bbox collapse / posture-change guard
    bbox_collapse_area_ratio_min: float = 0.68
    bbox_collapse_scale_ratio_min: float = 0.84
    bbox_collapse_aspect_ratio_min: float = 0.72
    bbox_collapse_aspect_ratio_max: float = 1.38

    # Stronger visible rule inside dangerous scenes
    dangerous_visible_min_fixed_confirmation: float = 0.60
    dangerous_visible_min_identity_confirmation: float = 0.72
    dangerous_visible_min_composite: float = 0.78
    dangerous_visible_min_motion: float = 0.76
    dangerous_visible_min_rank_gap: float = 0.06

    # Safe adaptive update gate
    safe_update_scale_min: float = 0.82
    safe_update_scale_max: float = 1.18
    safe_update_motion_min: float = 0.87
    safe_update_fixed_min: float = 0.55
    safe_update_identity_min: float = 0.64
    safe_update_composite_min: float = 0.74
    safe_update_min_bbox_area_ratio: float = 0.75

    # Warm-start safety
    warm_start_min_score_for_template: float = 0.72
    warm_start_min_fixed_score_for_template: float = 0.55

    # Scoring weights
    fixed_gray_weight: float = 0.75
    fixed_hist_weight: float = 0.25
    adaptive_gray_weight: float = 0.75
    adaptive_hist_weight: float = 0.25
    composite_fixed_weight: float = 0.40
    composite_adaptive_weight: float = 0.16
    composite_identity_weight: float = 0.22
    composite_motion_weight: float = 0.14
    composite_scale_weight: float = 0.08
    composite_team_color_weight: float = 0.05
    composite_role_prior_weight: float = 0.03
    team_color_min_agreement: float = 0.36
    role_side_prior_enabled: bool = True

    # Motion scoring
    motion_sigma_bbox_diag: float = 1.00
    scale_sigma_ratio: float = 0.18

    # Time decay
    visible_certainty_decay: float = 0.98
    weak_certainty_decay: float = 0.94
    lost_certainty_decay: float = 0.88

    # Debug video
    render_debug_video: bool = True
    debug_video_use_source_fps: bool = True
    debug_video_fps_fallback: float = 12.0


STAGE5_IDENTITY_CFG = IdentityEmbeddingConfig()
DEFAULT_STAGE5_CFG = apply_stage5_tuning_profile(Stage5Config(), DEFAULT_STAGE5_TUNING_PROFILE)


# ===== NOTEBOOK CELL 48 =====
# =========================================
# SMALL GENERIC HELPERS
# =========================================

# Stage-5 state groups (refactor step 4)
STAGE5_VISIBLE_STATES = {"visible", "relinked"}
STAGE5_HOLD_STATES = {"weak_visible_hold"}
STAGE5_REACQUIRE_STATES = {
    "reacquire_pending",
    "lost",
    "manual_relock_needed",
    "offscreen_left",
    "offscreen_right",
    "offscreen_top",
    "offscreen_bottom",
}
STAGE5_LOCAL_MODE_STATES = STAGE5_HOLD_STATES | STAGE5_REACQUIRE_STATES
STAGE5_OFFSCREEN_STATES = {
    "offscreen_left",
    "offscreen_right",
    "offscreen_top",
    "offscreen_bottom",
}


def stage5_state_supports_detector_rescue(state: str) -> bool:
    return state in STAGE5_LOCAL_MODE_STATES


def stage5_infer_offscreen_edge(memory: Dict[str, Any], frame_w: int, frame_h: int, edge_margin_px: int = 10) -> Optional[str]:
    ref_bbox = memory.get("last_selected_bbox_xyxy") or memory.get("last_confident_bbox_xyxy")
    if ref_bbox is None:
        return None

    velocity = memory.get("velocity_xy") or {"dx": 0.0, "dy": 0.0}
    dx = float(velocity.get("dx", 0.0))
    dy = float(velocity.get("dy", 0.0))

    near_left = int(ref_bbox["x1"]) <= int(edge_margin_px)
    near_right = int(ref_bbox["x2"]) >= int(frame_w - 1 - edge_margin_px)
    near_top = int(ref_bbox["y1"]) <= int(edge_margin_px)
    near_bottom = int(ref_bbox["y2"]) >= int(frame_h - 1 - edge_margin_px)

    if near_left and dx <= 0:
        return "left"
    if near_right and dx >= 0:
        return "right"
    if near_top and dy <= 0:
        return "top"
    if near_bottom and dy >= 0:
        return "bottom"

    return None


def stage5_bias_center_for_offscreen_state(
    state: str,
    predicted_center_xy: Dict[str, int],
    ref_bbox: Dict[str, int],
    frame_w: int,
    frame_h: int,
) -> Dict[str, int]:
    center_xy = {"x": int(predicted_center_xy["x"]), "y": int(predicted_center_xy["y"])}
    ref_w, ref_h = stage5_bbox_size_xy(ref_bbox)
    half_w = max(6, int(round(ref_w / 2.0)))
    half_h = max(6, int(round(ref_h / 2.0)))

    if state == "offscreen_left":
        center_xy["x"] = half_w + 3
    elif state == "offscreen_right":
        center_xy["x"] = int(frame_w - half_w - 4)
    elif state == "offscreen_top":
        center_xy["y"] = half_h + 3
    elif state == "offscreen_bottom":
        center_xy["y"] = int(frame_h - half_h - 4)

    center_xy["x"] = max(0, min(int(frame_w - 1), int(center_xy["x"])))
    center_xy["y"] = max(0, min(int(frame_h - 1), int(center_xy["y"])))
    return center_xy


def stage5_nonempty_path_or_none(value: Any) -> Optional[Path]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return Path(text)


def stage5_pick_first_path_key(
    mapping: Dict[str, Any],
    candidate_keys: List[str]
) -> Tuple[Optional[str], Optional[Path]]:
    if not isinstance(mapping, dict):
        return None, None

    for key in candidate_keys:
        if key in mapping:
            candidate_path = stage5_nonempty_path_or_none(mapping.get(key))
            if candidate_path is not None:
                return key, candidate_path

    return None, None


def stage5_alias_lookup(payload: Dict[str, Any], candidate_keys: List[str]) -> Tuple[Any, Optional[str]]:
    if not isinstance(payload, dict):
        return None, None

    for key in candidate_keys:
        if key in payload:
            value = payload[key]
            if value is None:
                continue
            return value, key

    return None, None


def stage5_public_record_without_internal_fields(record: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in record.items() if not str(k).startswith("__")}


def stage5_normalize_corr_score(raw: Optional[float]) -> Optional[float]:
    if raw is None:
        return None
    raw = float(raw)
    raw = max(-1.0, min(1.0, raw))
    return 0.5 * (raw + 1.0)


def stage5_normalize_hist_similarity(raw: Optional[float]) -> Optional[float]:
    return stage5_normalize_corr_score(raw)


def stage5_safe_mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return float(np.mean(values))


def stage5_float_or_none(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def stage5_clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def stage5_bbox_area(bbox_xyxy: Optional[Dict[str, int]]) -> Optional[float]:
    if bbox_xyxy is None:
        return None

    w = max(0, int(bbox_xyxy["x2"]) - int(bbox_xyxy["x1"]))
    h = max(0, int(bbox_xyxy["y2"]) - int(bbox_xyxy["y1"]))
    if w <= 0 or h <= 0:
        return None
    return float(w * h)


def stage5_bbox_size_xy(bbox_xyxy: Optional[Dict[str, int]]) -> Tuple[float, float]:
    if bbox_xyxy is None:
        return 0.0, 0.0
    w = max(0, int(bbox_xyxy["x2"]) - int(bbox_xyxy["x1"]))
    h = max(0, int(bbox_xyxy["y2"]) - int(bbox_xyxy["y1"]))
    return float(w), float(h)


def stage5_bbox_diag(bbox_xyxy: Optional[Dict[str, int]]) -> float:
    w, h = stage5_bbox_size_xy(bbox_xyxy)
    return float(math.sqrt(w * w + h * h))


def stage5_bbox_center_distance(a: Optional[Dict[str, int]], b: Optional[Dict[str, int]]) -> Optional[float]:
    if a is None or b is None:
        return None
    ca = bbox_center_xy(a)
    cb = bbox_center_xy(b)
    dx = float(ca["x"] - cb["x"])
    dy = float(ca["y"] - cb["y"])
    return float(math.sqrt(dx * dx + dy * dy))


def stage5_make_bbox_from_center_and_size(
    center_xy: Dict[str, int],
    width: float,
    height: float,
    frame_width: int,
    frame_height: int,
) -> Optional[Dict[str, int]]:
    if width <= 0 or height <= 0:
        return None

    cx = float(center_xy["x"])
    cy = float(center_xy["y"])
    half_w = 0.5 * float(width)
    half_h = 0.5 * float(height)

    bbox = {
        "x1": int(round(cx - half_w)),
        "y1": int(round(cy - half_h)),
        "x2": int(round(cx + half_w)),
        "y2": int(round(cy + half_h)),
    }
    return make_valid_bbox_xyxy_or_none(
        x1=bbox["x1"],
        y1=bbox["y1"],
        x2=bbox["x2"],
        y2=bbox["y2"],
        image_w=frame_width,
        image_h=frame_height
    )


def stage5_iou_xyxy(a: Optional[Dict[str, int]], b: Optional[Dict[str, int]]) -> float:
    if a is None or b is None:
        return 0.0

    x1 = max(int(a["x1"]), int(b["x1"]))
    y1 = max(int(a["y1"]), int(b["y1"]))
    x2 = min(int(a["x2"]), int(b["x2"]))
    y2 = min(int(a["y2"]), int(b["y2"]))

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0

    area_a = stage5_bbox_area(a) or 0.0
    area_b = stage5_bbox_area(b) or 0.0
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0

    return float(inter / union)

def stage5_bbox_aspect_ratio(bbox_xyxy: Optional[Dict[str, int]]) -> Optional[float]:
    if bbox_xyxy is None:
        return None
    w, h = stage5_bbox_size_xy(bbox_xyxy)
    if w <= 0 or h <= 0:
        return None
    return float(w / h)

def stage5_recent_confident_bbox_area_reference(memory: Dict[str, Any]) -> Optional[float]:
    areas = list(memory.get("recent_confident_bbox_areas", []))
    if not areas:
        return None
    return float(np.median(areas))


def stage5_bbox_area_ratio_vs_recent_confident(
    memory: Dict[str, Any],
    bbox_xyxy: Optional[Dict[str, int]]
) -> Optional[float]:
    current_area = stage5_bbox_area(bbox_xyxy)
    ref_area = stage5_recent_confident_bbox_area_reference(memory)

    if current_area is None or ref_area is None or ref_area <= 0:
        return None

    return float(current_area / ref_area)


def stage5_recent_confident_bbox_aspect_reference(memory: Dict[str, Any]) -> Optional[float]:
    aspects = list(memory.get("recent_confident_bbox_aspects", []))
    if not aspects:
        return None
    return float(np.median(aspects))


def stage5_bbox_aspect_ratio_vs_recent_confident(
    memory: Dict[str, Any],
    bbox_xyxy: Optional[Dict[str, int]]
) -> Optional[float]:
    current_aspect = stage5_bbox_aspect_ratio(bbox_xyxy)
    ref_aspect = stage5_recent_confident_bbox_aspect_reference(memory)

    if current_aspect is None or ref_aspect is None or ref_aspect <= 0:
        return None

    return float(current_aspect / ref_aspect)

def stage5_center_distance_xy(
    a: Optional[Dict[str, int]],
    b: Optional[Dict[str, int]],
) -> Optional[float]:
    if a is None or b is None:
        return None

    dx = float(a["x"] - b["x"])
    dy = float(a["y"] - b["y"])
    return float(math.sqrt(dx * dx + dy * dy))

def stage5_compact_memory_snapshot(memory: Dict[str, Any]) -> Dict[str, Any]:
    velocity = memory.get("velocity_xy") or {"dx": 0.0, "dy": 0.0}
    return {
        "state": memory.get("state"),
        "time_decayed_certainty": round_float(memory.get("time_decayed_certainty"), 4),
        "last_seen_frame_index": memory.get("last_seen_frame_index"),
        "lost_frame_count": memory.get("lost_frame_count"),
        "weak_frame_count": memory.get("weak_frame_count"),
        "relink_attempt_count": memory.get("relink_attempt_count"),
        "relink_support_count": memory.get("relink_support_count"),
        "drift_signal_count": int(memory.get("drift_signal_count", 0)),
        "recent_confident_bbox_area_reference": round_float(
            stage5_recent_confident_bbox_area_reference(memory), 2
        ),
        "recent_confident_bbox_aspect_reference": round_float(
            stage5_recent_confident_bbox_aspect_reference(memory), 3
        ),
        "local_mode_active": bool(memory.get("local_mode_active", False)),
        "local_mode_reason": memory.get("local_mode_reason"),
        "velocity_xy": {
            "dx": round_float(velocity.get("dx", 0.0), 3),
            "dy": round_float(velocity.get("dy", 0.0), 3),
        },
        "last_confident_center_xy": memory.get("last_confident_center_xy"),
        "template_bank_count": len(memory.get("adaptive_template_bank", [])),
    }


# ===== NOTEBOOK CELL 49 =====
# =========================================
# ARTIFACT LOADING
# =========================================

def load_stage5_inputs(
    stage4_manifest_path: Path,
    fallback_stage3_manifest_path: Path
) -> Dict[str, Any]:
    stage4_manifest = None
    stage4_timeline = None
    stage4_timeline_path = None
    stage4_available = False

    diagnostics = {
        "stage4_manifest_found": False,
        "stage4_timeline_found": False,
        "stage4_timeline_key_used": None,
        "stage4_timeline_path_used": None,
        "stage4_source_stage3_key_used": None,
        "stage4_source_stage3_path_used": None,
        "stage3_resolution_mode": None,
        "stage4_mode_note": None,
    }

    resolved_stage3_manifest_path = fallback_stage3_manifest_path

    if stage4_manifest_path.exists():
        diagnostics["stage4_manifest_found"] = True
        stage4_manifest = load_json(stage4_manifest_path)

        stage4_output_artifacts = stage4_manifest.get("output_artifacts", {})
        stage4_source_artifacts = stage4_manifest.get("source_artifacts", {})

        stage4_timeline_key, stage4_timeline_candidate_path = stage5_pick_first_path_key(
            stage4_output_artifacts,
            candidate_keys=[
                "stage4_local_target_timeline_json",
                "stage4_timeline_json",
                "local_target_timeline_json",
            ],
        )

        if stage4_timeline_key is not None:
            diagnostics["stage4_timeline_key_used"] = stage4_timeline_key
            diagnostics["stage4_timeline_path_used"] = str(stage4_timeline_candidate_path)

            if stage4_timeline_candidate_path.exists():
                stage4_timeline_path = stage4_timeline_candidate_path
                stage4_timeline = load_json(stage4_timeline_path)
                stage4_available = True
                diagnostics["stage4_timeline_found"] = True
                diagnostics["stage4_mode_note"] = "stage4_manifest_and_timeline_found"
            else:
                diagnostics["stage4_mode_note"] = "stage4_manifest_found_but_timeline_path_missing_on_disk"
        else:
            diagnostics["stage4_mode_note"] = "stage4_manifest_found_but_no_known_timeline_key"

        stage3_source_key, stage3_source_candidate_path = stage5_pick_first_path_key(
            stage4_source_artifacts,
            candidate_keys=[
                "stage3_manifest_path",
                "source_stage3_manifest_path",
                "upstream_stage3_manifest_path",
            ],
        )

        if stage3_source_key is not None:
            diagnostics["stage4_source_stage3_key_used"] = stage3_source_key
            diagnostics["stage4_source_stage3_path_used"] = str(stage3_source_candidate_path)

            if stage3_source_candidate_path.exists():
                resolved_stage3_manifest_path = stage3_source_candidate_path
                diagnostics["stage3_resolution_mode"] = "resolved_from_stage4_source_artifacts"
            else:
                diagnostics["stage3_resolution_mode"] = "stage4_source_artifacts_path_missing_fallback_to_cfg"
        else:
            diagnostics["stage3_resolution_mode"] = "no_stage4_source_stage3_key_fallback_to_cfg"
    else:
        diagnostics["stage4_mode_note"] = "stage4_manifest_not_found"
        diagnostics["stage3_resolution_mode"] = "cfg_fallback_only"

    if not resolved_stage3_manifest_path.exists():
        raise FileNotFoundError(
            "Stage 5 could not resolve a valid Stage 3 manifest. "
            f"Checked resolved path: {resolved_stage3_manifest_path}"
        )

    stage3_manifest = load_json(resolved_stage3_manifest_path)
    stage3_output_artifacts = stage3_manifest["output_artifacts"]

    initial_target_localization_path = Path(stage3_output_artifacts["initial_target_localization_json"])
    if not initial_target_localization_path.exists():
        raise FileNotFoundError(f"Initial target localization not found: {initial_target_localization_path}")

    localization = load_json(initial_target_localization_path)
    # Backfill role/team hints conservatively
    localization.setdefault("selected_role_hint", None)
    localization.setdefault("selected_team_hint", None)

    working_video_path = Path(localization["working_video_path"])
    if not working_video_path.exists():
        raise FileNotFoundError(f"Working video not found: {working_video_path}")

    crop_artifacts = localization.get("crop_artifacts", {})
    initial_target_crop_path = Path(crop_artifacts["initial_target_crop_path"])
    if not initial_target_crop_path.exists():
        raise FileNotFoundError(f"Initial target crop not found: {initial_target_crop_path}")

    json_root = resolved_stage3_manifest_path.parent
    run_root = json_root.parent
    debug_root = run_root / "debug"

    return {
        "stage4_available": stage4_available,
        "stage4_manifest_path": stage4_manifest_path if stage4_manifest_path.exists() else None,
        "stage4_manifest": stage4_manifest,
        "stage4_timeline_path": stage4_timeline_path,
        "stage4_timeline": stage4_timeline,

        "stage3_manifest_path": resolved_stage3_manifest_path,
        "stage3_manifest": stage3_manifest,

        "initial_target_localization_path": initial_target_localization_path,
        "initial_target_localization": localization,

        "working_video_path": working_video_path,
        "initial_target_crop_path": initial_target_crop_path,

        "json_root": json_root,
        "debug_root": debug_root,

        "loader_diagnostics": diagnostics,
    }


def build_stage5_output_paths(
    stage5_inputs: Dict[str, Any],
    cfg: Stage5Config
) -> Dict[str, Path]:
    return {
        "stage5_timeline_json": stage5_inputs["json_root"] / cfg.stage5_timeline_name,
        "stage5_manifest_json": stage5_inputs["json_root"] / cfg.stage5_manifest_name,
        "stage5_trust_report_json": stage5_inputs["json_root"] / cfg.stage5_trust_report_name,
        "stage5_eval_metrics_json": stage5_inputs["json_root"] / cfg.stage5_eval_metrics_name,
        "stage5_coach_outputs_json": stage5_inputs["json_root"] / cfg.stage5_coach_outputs_name,
        "stage5_activity_report_json": stage5_inputs["json_root"] / cfg.stage5_activity_report_name,
        "stage5_player_card_inputs_json": stage5_inputs["json_root"] / cfg.stage5_player_card_inputs_name,
        "stage5_player_outputs_json": stage5_inputs["json_root"] / cfg.stage5_player_outputs_name,
        "stage5_final_bundle_json": stage5_inputs["json_root"] / cfg.stage5_final_bundle_name,
        "stage5_final_bundle_md": stage5_inputs["json_root"] / cfg.stage5_final_bundle_md_name,
        "stage5_model_bundle_json": stage5_inputs["json_root"] / cfg.stage5_model_bundle_name,
        "stage5_model_bundle_md": stage5_inputs["json_root"] / cfg.stage5_model_bundle_md_name,
        "stage5_readiness_audit_json": stage5_inputs["json_root"] / cfg.stage5_readiness_audit_name,
        "stage5_readiness_audit_md": stage5_inputs["json_root"] / cfg.stage5_readiness_audit_md_name,
        "stage5_final_model_package_json": stage5_inputs["json_root"] / cfg.stage5_final_model_package_name,
        "stage5_final_model_package_md": stage5_inputs["json_root"] / cfg.stage5_final_model_package_md_name,
        "stage5_stress_report_json": stage5_inputs["json_root"] / cfg.stage5_stress_report_name,
        "stage5_eval_pack_json": stage5_inputs["json_root"] / cfg.stage5_eval_pack_name,
        "stage5_coach_report_md": stage5_inputs["json_root"] / cfg.stage5_coach_report_name,
        "stage5_export_clips_dir": stage5_inputs["debug_root"] / cfg.stage5_export_clips_dirname,
        "stage5_debug_video": stage5_inputs["debug_root"] / cfg.stage5_debug_video_name,
    }


# ===== NOTEBOOK CELL 50 =====
# =========================================
# TEMPLATE / MEMORY HELPERS
# =========================================

def stage5_make_hsv_hist(image_bgr) -> Optional[np.ndarray]:
    if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
        return None
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist


def stage5_compare_hists(
    hist_a: Optional[np.ndarray],
    hist_b: Optional[np.ndarray]
) -> Optional[float]:
    if hist_a is None or hist_b is None:
        return None
    raw = cv2.compareHist(
        hist_a.astype(np.float32),
        hist_b.astype(np.float32),
        cv2.HISTCMP_CORREL,
    )
    return stage5_normalize_hist_similarity(raw)


def stage5_gray_similarity(gray_a: Optional[np.ndarray], gray_b: Optional[np.ndarray]) -> Optional[float]:
    if gray_a is None or gray_b is None:
        return None
    if gray_a.size == 0 or gray_b.size == 0:
        return None

    h = max(12, min(gray_a.shape[0], gray_b.shape[0]))
    w = max(12, min(gray_a.shape[1], gray_b.shape[1]))

    a = cv2.resize(gray_a, (w, h), interpolation=cv2.INTER_AREA)
    b = cv2.resize(gray_b, (w, h), interpolation=cv2.INTER_AREA)

    raw = cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0]
    return stage5_normalize_corr_score(raw)


def stage5_make_template_entry(
    crop_bgr,
    score_hint: Optional[float],
    source_label: str
) -> Optional[Dict[str, Any]]:
    if crop_bgr is None or getattr(crop_bgr, "size", 0) == 0:
        return None

    gray = prepare_match_gray(crop_bgr)
    hist = stage5_make_hsv_hist(crop_bgr)
    h, w = gray.shape[:2]

    if w <= 0 or h <= 0:
        return None

    return {
        "source_label": source_label,
        "gray": gray,
        "hist": hist,
        "width": int(w),
        "height": int(h),
        "score_hint": round_float(score_hint, 4) if score_hint is not None else None,
    }


def stage5_push_template(
    memory: Dict[str, Any],
    template_entry: Optional[Dict[str, Any]],
    cfg: Stage5Config
) -> None:
    if template_entry is None:
        return

    bank: deque = memory["adaptive_template_bank"]
    bank.appendleft(template_entry)

    while len(bank) > int(cfg.template_bank_size):
        bank.pop()


def stage5_push_identity_entry(
    memory: Dict[str, Any],
    identity_entry: Optional[Dict[str, Any]],
    cfg: Stage5Config,
) -> None:
    if identity_entry is None:
        return

    bank: deque = memory["adaptive_identity_bank"]
    bank.appendleft(identity_entry)

    while len(bank) > int(cfg.identity_bank_size):
        bank.pop()


def stage5_update_velocity(memory: Dict[str, Any]) -> None:
    history = list(memory["trajectory_history"])
    if len(history) < 2:
        memory["velocity_xy"] = {"dx": 0.0, "dy": 0.0}
        return

    dx_values = []
    dy_values = []

    for prev, cur in zip(history[:-1], history[1:]):
        dx_values.append(float(cur["center_xy"]["x"]) - float(prev["center_xy"]["x"]))
        dy_values.append(float(cur["center_xy"]["y"]) - float(prev["center_xy"]["y"]))

    memory["velocity_xy"] = {
        "dx": float(np.mean(dx_values)) if dx_values else 0.0,
        "dy": float(np.mean(dy_values)) if dy_values else 0.0,
    }


def stage5_register_confident_observation(
    memory: Dict[str, Any],
    frame_index: int,
    bbox_xyxy: Dict[str, int],
    confidence_score: float
) -> None:
    center_xy = bbox_center_xy(bbox_xyxy)

    memory["last_selected_bbox_xyxy"] = bbox_xyxy.copy()
    memory["last_selected_center_xy"] = center_xy

    memory["last_confident_bbox_xyxy"] = bbox_xyxy.copy()
    memory["last_confident_center_xy"] = center_xy

    memory["last_seen_frame_index"] = int(frame_index)

    memory["trajectory_history"].append({
        "frame_index": int(frame_index),
        "center_xy": center_xy,
    })
    memory["confidence_history"].append(float(confidence_score))

    bbox_area = stage5_bbox_area(bbox_xyxy)
    if bbox_area is not None:
        memory["recent_confident_bbox_areas"].append(float(bbox_area))

    bbox_aspect = stage5_bbox_aspect_ratio(bbox_xyxy)
    if bbox_aspect is not None:
        memory["recent_confident_bbox_aspects"].append(float(bbox_aspect))

    memory["drift_signal_count"] = 0
    memory["offscreen_expected_edge"] = None
    stage5_update_velocity(memory)


def stage5_register_weak_observation(
    memory: Dict[str, Any],
    frame_index: int,
    bbox_xyxy: Dict[str, int],
    confidence_score: float,
    allow_spatial_update: bool = False,
) -> None:
    center_xy = bbox_center_xy(bbox_xyxy)

    if allow_spatial_update:
        memory["last_selected_bbox_xyxy"] = bbox_xyxy.copy()
        memory["last_selected_center_xy"] = center_xy

    memory["confidence_history"].append(float(confidence_score))
    memory["drift_signal_count"] = int(memory.get("drift_signal_count", 0)) + 1


def stage5_initialize_memory(
    localization: Dict[str, Any],
    fixed_template_bgr,
    cfg: Stage5Config
) -> Dict[str, Any]:
    fixed_template_gray = prepare_match_gray(fixed_template_bgr)
    fixed_template_hist = stage5_make_hsv_hist(fixed_template_bgr)
    fixed_identity_entry = make_identity_entry(
        crop_bgr=fixed_template_bgr,
        source_label="fixed_seed_identity",
        score_hint=1.0,
        cfg=STAGE5_IDENTITY_CFG,
    )

    seed_bbox_xyxy = localization["initial_target_region_xyxy"]
    seed_center_xy = bbox_center_xy(seed_bbox_xyxy)

    memory = {
        "fixed_template_gray": fixed_template_gray,
        "fixed_template_hist": fixed_template_hist,
        "fixed_identity_entry": fixed_identity_entry,
        "team_color_signature": (localization.get("seed_identity") or {}).get("team_color_signature"),
        "role_hint": (localization.get("anchor_seed_metadata") or {}).get("selected_role_hint") or localization.get("selected_role_hint"),
        "fixed_template_width": int(fixed_template_gray.shape[1]),
        "fixed_template_height": int(fixed_template_gray.shape[0]),

        "adaptive_template_bank": deque(maxlen=int(cfg.template_bank_size)),
        "adaptive_identity_bank": deque(maxlen=int(cfg.identity_bank_size)),

        "last_confident_bbox_xyxy": seed_bbox_xyxy.copy(),
        "last_confident_center_xy": seed_center_xy,

        "last_selected_bbox_xyxy": seed_bbox_xyxy.copy(),
        "last_selected_center_xy": seed_center_xy,

        "trajectory_history": deque(maxlen=int(cfg.trajectory_history_size)),
        "velocity_xy": {"dx": 0.0, "dy": 0.0},

        "confidence_history": deque(maxlen=int(cfg.confidence_history_size)),
        "recent_confident_bbox_areas": deque(maxlen=int(cfg.recent_confident_bbox_area_history_size)),
        "recent_confident_bbox_aspects": deque(maxlen=int(cfg.recent_confident_bbox_aspect_history_size)),
        "drift_signal_count": 0,

        "last_seen_frame_index": int(localization["working_video_selection_frame_index"]),
        "lost_frame_count": 0,
        "weak_frame_count": 0,
        "relink_attempt_count": 0,
        "relink_support_count": 0,
        
        "recent_danger_count": 0,
        "policy_tuning_profile": DEFAULT_STAGE5_TUNING_PROFILE.name,

        "time_decayed_certainty": 1.0,
        "state": "visible",

        "local_mode_active": False,
        "local_mode_reason": None,
        "offscreen_expected_edge": None,
        "ambiguity_hold_count": 0,
        "hard_identity_risk_count": 0,
        "offscreen_edge_consistency_count": 0,

        "optional_context": {
            "anchor_seed_type": localization.get("anchor_seed_type"),
            "working_video_type": localization.get("working_video_type"),
        },
    }

    seed_entry = stage5_make_template_entry(
        fixed_template_bgr,
        score_hint=1.0,
        source_label="stage3_seed_crop",
    )
    stage5_push_template(memory, seed_entry, cfg)
    stage5_push_identity_entry(
        memory,
        make_identity_entry(
            crop_bgr=fixed_template_bgr,
            source_label="seed_identity_bootstrap",
            score_hint=1.0,
            cfg=STAGE5_IDENTITY_CFG,
        ),
        cfg,
    )

    stage5_register_confident_observation(
        memory=memory,
        frame_index=int(localization["working_video_selection_frame_index"]),
        bbox_xyxy=seed_bbox_xyxy,
        confidence_score=1.0,
    )

    return memory


# ===== NOTEBOOK CELL 51 =====
# =========================================
# WARM START RECORDS
# =========================================

def build_stage5_seed_record(localization: Dict[str, Any]) -> Dict[str, Any]:
    bbox_xyxy = localization["initial_target_region_xyxy"]
    center_xy = bbox_center_xy(bbox_xyxy)

    return {
        "frame_index": int(localization["working_video_selection_frame_index"]),
        "frame_time_sec": localization["selection_frame_time_sec"],
        "state": "visible",
        "target_visible": True,
        "tracking_confidence_hint": localization["localization_confidence_hint"],
        "tracking_method": "stage3_seed_localization",
        "match_score_fixed": 1.0,
        "match_score_adaptive": 1.0,
        "composite_score": 1.0,
        "candidate_bbox_xyxy": bbox_xyxy,
        "selected_target_bbox_xyxy": bbox_xyxy,
        "search_region_xyxy": localization["initial_search_region_xyxy"],
        "predicted_center_xy": center_xy,
        "selected_center_xy": center_xy,
        "scale_ratio_hint": 1.0,
        "motion_consistency_hint": 1.0,
        "appearance_similarity_hint": 1.0,
        "fixed_adaptive_gap": 0.0,
        "drift_signal": False,
        "adaptive_update_allowed": False,
        "adaptive_update_block_reason": "seed_record",
        "bbox_area_ratio_vs_recent_confident": 1.0,
        "relink_triggered": False,
        "relink_confirmed": False,
        "memory_snapshot_compact": {
            "state": "visible",
            "seed_source": localization["anchor_seed_type"],
        },
        "notes_or_reason": "seed_from_stage3_localization",
    }


def stage5_convert_stage4_record(stage4_record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    frame_index, _ = stage5_alias_lookup(stage4_record, ["frame_index"])
    if frame_index is None:
        return None

    frame_time_sec, _ = stage5_alias_lookup(stage4_record, ["frame_time_sec", "time_sec"])

    status_raw, _ = stage5_alias_lookup(stage4_record, ["status", "state", "tracking_status"])
    tracking_method, _ = stage5_alias_lookup(stage4_record, ["tracking_method", "method"])
    target_visible_raw, _ = stage5_alias_lookup(stage4_record, ["target_visible", "visible", "is_visible"])

    selected_bbox, _ = stage5_alias_lookup(
        stage4_record,
        ["target_bbox_xyxy", "selected_target_bbox_xyxy", "bbox_xyxy"],
    )
    candidate_bbox, _ = stage5_alias_lookup(
        stage4_record,
        ["candidate_bbox_xyxy", "matched_bbox_xyxy"],
    )
    search_region_xyxy, _ = stage5_alias_lookup(
        stage4_record,
        ["search_region_xyxy", "search_bbox_xyxy"],
    )
    candidate_center_xy, _ = stage5_alias_lookup(
        stage4_record,
        ["candidate_center_xy", "selected_center_xy"],
    )
    match_template_source, _ = stage5_alias_lookup(
        stage4_record,
        ["match_template_source", "template_source", "template_name"],
    )
    match_score, _ = stage5_alias_lookup(
        stage4_record,
        ["match_score", "composite_score", "score"],
    )
    tracking_confidence_hint, _ = stage5_alias_lookup(
        stage4_record,
        ["tracking_confidence_hint", "confidence_hint"],
    )

    status_norm = str(status_raw).strip().lower() if status_raw is not None else None
    target_visible = bool(target_visible_raw) if target_visible_raw is not None else False

    state = "lost"
    notes = "warm_start_defaulted_to_caution"
    relink_triggered = False
    relink_confirmed = False
    selected_target_bbox_xyxy = None
    selected_center_xy = None

    if status_norm in {"visible"} and selected_bbox is not None:
        state = "visible"
        target_visible = True
        selected_target_bbox_xyxy = selected_bbox
        notes = "warm_start_visible_from_stage4"
    elif status_norm in {"weak_candidate", "weak_visible"} and candidate_bbox is not None:
        state = "weak_visible_hold"
        target_visible = True
        selected_target_bbox_xyxy = candidate_bbox
        notes = "warm_start_weak_candidate_hold_from_stage4"
    elif status_norm in {"relinked"} and selected_bbox is not None:
        state = "relinked"
        target_visible = True
        selected_target_bbox_xyxy = selected_bbox
        relink_confirmed = True
        notes = "warm_start_relinked_from_stage4"
    elif status_norm in {"not_visible", "not_found", "lost"}:
        state = "lost"
        target_visible = False
        notes = "warm_start_lost_from_stage4"
    elif status_norm in {"reacquiring"}:
        state = "reacquire_pending"
        target_visible = False
        relink_triggered = True
        notes = "warm_start_reacquire_pending_from_stage4"
    elif status_norm in {"manual_relock_needed"}:
        state = "manual_relock_needed"
        target_visible = False
        notes = "warm_start_manual_relock_needed_from_stage4"
    elif target_visible is True and selected_bbox is not None:
        state = "visible"
        target_visible = True
        selected_target_bbox_xyxy = selected_bbox
        notes = "warm_start_visible_from_target_visible_flag"
    elif target_visible is True and candidate_bbox is not None:
        state = "weak_visible_hold"
        target_visible = True
        selected_target_bbox_xyxy = candidate_bbox
        notes = "warm_start_weak_visible_hold_from_target_visible_flag_only"
    else:
        state = "lost"
        target_visible = False
        notes = "warm_start_record_not_safely_interpretable"

    if selected_target_bbox_xyxy is not None:
        selected_center_xy = bbox_center_xy(selected_target_bbox_xyxy)

    fixed_score = match_score if str(match_template_source) == "fixed_template" else None
    adaptive_score = match_score if str(match_template_source) == "adaptive_template" else None

    fixed_adaptive_gap = None
    if fixed_score is not None and adaptive_score is not None:
        fixed_adaptive_gap = float(adaptive_score) - float(fixed_score)

    safely_interpretable = state in {
        "visible",
        "weak_visible_hold",
        "lost",
        "reacquire_pending",
        "relinked",
        "manual_relock_needed",
        "offscreen_left",
        "offscreen_right",
        "offscreen_top",
        "offscreen_bottom",
    }
    safe_for_memory_bootstrap = state in {"visible", "relinked"} and selected_target_bbox_xyxy is not None

    return {
        "frame_index": int(frame_index),
        "frame_time_sec": frame_time_sec,
        "state": state,
        "target_visible": bool(target_visible),
        "tracking_confidence_hint": tracking_confidence_hint,
        "tracking_method": f"warm_start::{tracking_method}" if tracking_method is not None else "warm_start::stage4_record",
        "match_score_fixed": round_float(fixed_score, 4) if fixed_score is not None else None,
        "match_score_adaptive": round_float(adaptive_score, 4) if adaptive_score is not None else None,
        "composite_score": round_float(match_score, 4) if match_score is not None else None,
        "candidate_bbox_xyxy": candidate_bbox,
        "selected_target_bbox_xyxy": selected_target_bbox_xyxy,
        "search_region_xyxy": search_region_xyxy,
        "predicted_center_xy": selected_center_xy if selected_center_xy is not None else candidate_center_xy,
        "selected_center_xy": selected_center_xy,
        "scale_ratio_hint": 1.0 if selected_target_bbox_xyxy is not None else None,
        "motion_consistency_hint": None,
        "appearance_similarity_hint": None,
        "fixed_adaptive_gap": round_float(fixed_adaptive_gap, 4) if fixed_adaptive_gap is not None else None,
        "drift_signal": False,
        "adaptive_update_allowed": False,
        "adaptive_update_block_reason": "warm_start_record",
        "bbox_area_ratio_vs_recent_confident": 1.0 if selected_target_bbox_xyxy is not None else None,
        "relink_triggered": relink_triggered,
        "relink_confirmed": relink_confirmed,
        "memory_snapshot_compact": {
            "state": state,
            "warm_start_source": "stage4_local_timeline",
        },
        "notes_or_reason": notes,

        "__warm_start_interpretable": safely_interpretable,
        "__warm_start_safe_for_memory_bootstrap": safe_for_memory_bootstrap,
    }


def stage5_bootstrap_memory_from_records(
    memory: Dict[str, Any],
    video_path: Path,
    warm_records: List[Dict[str, Any]],
    cfg: Stage5Config
) -> Dict[str, Any]:
    for record in warm_records:
        bbox_xyxy = record.get("selected_target_bbox_xyxy") or record.get("target_bbox_xyxy")
        if bbox_xyxy is None:
            continue

        if record.get("state") not in {"visible", "relinked"} and (not record.get("target_visible")):
            continue

        frame_info = read_video_frame_at_index(video_path, int(record["frame_index"]))
        crop_bgr = crop_bbox_from_frame(frame_info["frame_bgr"], bbox_xyxy)

        score_hint = record.get("composite_score")
        if score_hint is None:
            score_hint = record.get("match_score")
        if score_hint is None:
            score_hint = 0.7

        if record.get("state") == "weak_visible_hold":
            stage5_register_weak_observation(
                memory=memory,
                frame_index=int(record["frame_index"]),
                bbox_xyxy=bbox_xyxy,
                confidence_score=float(score_hint),
            )
        else:
            stage5_register_confident_observation(
                memory=memory,
                frame_index=int(record["frame_index"]),
                bbox_xyxy=bbox_xyxy,
                confidence_score=float(score_hint),
            )

        template_entry = stage5_make_template_entry(
            crop_bgr,
            score_hint=score_hint,
            source_label="warm_start_record",
        )

        warm_state_ok = record.get("state") in {"visible", "relinked"}
        warm_score_ok = score_hint is not None and float(score_hint) >= float(cfg.warm_start_min_score_for_template)

        warm_fixed_score = record.get("match_score_fixed")
        warm_fixed_ok = (
            warm_fixed_score is None
            or float(warm_fixed_score) >= float(cfg.warm_start_min_fixed_score_for_template)
        )

        if warm_state_ok and warm_score_ok and warm_fixed_ok:
            stage5_push_template(memory, template_entry, cfg)

        memory["time_decayed_certainty"] = min(
            1.0,
            0.85 * float(memory["time_decayed_certainty"]) + 0.15 * float(score_hint),
        )
        memory["state"] = record.get("state", memory["state"])

    return memory


def stage5_pick_warm_start_records(
    stage5_inputs: Dict[str, Any],
    selection_frame_index: int
) -> Dict[str, Any]:
    seed_record = build_stage5_seed_record(stage5_inputs["initial_target_localization"])

    if not stage5_inputs["stage4_available"]:
        return {
            "forward_records": [seed_record],
            "backward_records": [seed_record],
            "forward_extension_start": selection_frame_index + 1,
            "backward_extension_start": selection_frame_index - 1,
            "embedded_records": {selection_frame_index: seed_record},
            "diagnostics": {
                "mode": "stage3_only_fallback",
                "stage4_records_total": 0,
                "stage4_records_accepted_for_embedding": 0,
                "stage4_records_accepted_for_memory_bootstrap": 0,
                "stage4_records_skipped": 0,
                "selection_record_injected_from_stage3_seed": True,
                "reason": "stage4_timeline_unavailable",
            },
        }

    stage4_records = stage5_inputs["stage4_timeline"].get("records", [])

    converted_records = []
    accepted_for_memory_bootstrap = 0
    skipped_records = 0

    for raw_record in stage4_records:
        converted = stage5_convert_stage4_record(raw_record)

        if converted is None or (not converted.get("__warm_start_interpretable", False)):
            skipped_records += 1
            continue

        if converted.get("__warm_start_safe_for_memory_bootstrap", False):
            accepted_for_memory_bootstrap += 1

        converted_records.append(stage5_public_record_without_internal_fields(converted))

    if not converted_records:
        return {
            "forward_records": [seed_record],
            "backward_records": [seed_record],
            "forward_extension_start": selection_frame_index + 1,
            "backward_extension_start": selection_frame_index - 1,
            "embedded_records": {selection_frame_index: seed_record},
            "diagnostics": {
                "mode": "stage3_only_fallback",
                "stage4_records_total": len(stage4_records),
                "stage4_records_accepted_for_embedding": 0,
                "stage4_records_accepted_for_memory_bootstrap": 0,
                "stage4_records_skipped": skipped_records,
                "selection_record_injected_from_stage3_seed": True,
                "reason": "stage4_records_not_safely_usable",
            },
        }

    converted_by_index = {int(r["frame_index"]): r for r in converted_records}

    selection_record_injected = False
    if selection_frame_index not in converted_by_index:
        converted_by_index[selection_frame_index] = seed_record
        selection_record_injected = True

    ordered_indices = sorted(converted_by_index.keys())

    forward_records = [
        converted_by_index[i]
        for i in ordered_indices
        if i >= selection_frame_index
    ]

    backward_records = [
        converted_by_index[i]
        for i in sorted([i for i in ordered_indices if i <= selection_frame_index], reverse=True)
    ]

    forward_extension_start = (max(ordered_indices) + 1) if ordered_indices else (selection_frame_index + 1)
    backward_extension_start = (min(ordered_indices) - 1) if ordered_indices else (selection_frame_index - 1)

    return {
        "forward_records": forward_records,
        "backward_records": backward_records,
        "forward_extension_start": forward_extension_start,
        "backward_extension_start": backward_extension_start,
        "embedded_records": converted_by_index,
        "diagnostics": {
            "mode": "stage4_warm_start",
            "stage4_records_total": len(stage4_records),
            "stage4_records_accepted_for_embedding": len(converted_records),
            "stage4_records_accepted_for_memory_bootstrap": accepted_for_memory_bootstrap,
            "stage4_records_skipped": skipped_records,
            "selection_record_injected_from_stage3_seed": selection_record_injected,
            "reason": "stage4_records_loaded_and_interpreted",
        },
    }


# ===== NOTEBOOK CELL 52 =====
# =========================================
# PROCESSING RANGE HELPERS
# =========================================

def build_stage5_processing_ranges(
    selection_frame_index: int,
    frame_count: int,
    warm_start_info: Dict[str, Any],
    cfg: Stage5Config,
) -> Dict[str, Any]:
    forward_start = int(warm_start_info["forward_extension_start"])
    backward_start = int(warm_start_info["backward_extension_start"])

    max_forward_end = frame_count - 1
    if cfg.max_forward_frames is not None:
        max_forward_end = min(max_forward_end, selection_frame_index + int(cfg.max_forward_frames))

    min_backward_end = 0
    if cfg.max_backward_frames is not None:
        min_backward_end = max(min_backward_end, selection_frame_index - int(cfg.max_backward_frames))

    forward_indices = [i for i in range(forward_start, max_forward_end + 1) if 0 <= i < frame_count]
    backward_indices = [i for i in range(backward_start, min_backward_end - 1, -1) if 0 <= i < frame_count]

    processing_start_frame_index = min(
        [selection_frame_index] + ([min(backward_indices)] if backward_indices else [])
    )
    processing_end_frame_index = max(
        [selection_frame_index] + ([max(forward_indices)] if forward_indices else [])
    )

    return {
        "forward_indices": forward_indices,
        "backward_indices": backward_indices,
        "processing_start_frame_index": int(processing_start_frame_index),
        "processing_end_frame_index": int(processing_end_frame_index),
    }


def stage5_longest_run(records: List[Dict[str, Any]], states: set) -> int:
    best = 0
    cur = 0
    for record in records:
        if record.get("state") in states:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return int(best)


# ===== NOTEBOOK CELL 53 =====
def stage5_safe_expand_bbox_xyxy(
    bbox_xyxy: Dict[str, int],
    expand_ratio: float,
    image_w: int,
    image_h: int,
    min_pad_px: int = 12,
):
    if bbox_xyxy is None:
        return None

    # Preferred Stage 3/4 helper signature:
    # expand_bbox_xyxy(bbox_xyxy, image_w, image_h, expand_ratio, min_pad_px)
    try:
        return expand_bbox_xyxy(
            bbox_xyxy=bbox_xyxy,
            image_w=image_w,
            image_h=image_h,
            expand_ratio=expand_ratio,
            min_pad_px=min_pad_px,
        )
    except TypeError:
        pass

    # Fallback for older helper signature:
    # expand_bbox_xyxy(bbox, img_w, img_h, pad_px=4)
    box_w = max(1, int(bbox_xyxy["x2"]) - int(bbox_xyxy["x1"]))
    box_h = max(1, int(bbox_xyxy["y2"]) - int(bbox_xyxy["y1"]))
    pad_px = max(int(round(max(box_w, box_h) * float(expand_ratio))), int(min_pad_px))

    try:
        return expand_bbox_xyxy(
            bbox_xyxy,
            image_w,
            image_h,
            pad_px,
        )
    except TypeError:
        return expand_bbox_xyxy(
            bbox_xyxy,
            image_w,
            image_h,
        )


# ===== NOTEBOOK CELL 54 =====
# =========================================
# SEARCH / MATCHING HELPERS
# =========================================

def stage5_predict_center(memory: Dict[str, Any]) -> Dict[str, int]:
    base_center = memory.get("last_selected_center_xy") or memory.get("last_confident_center_xy")
    if base_center is None:
        base_center = {"x": 0, "y": 0}

    velocity = memory.get("velocity_xy") or {"dx": 0.0, "dy": 0.0}
    return {
        "x": int(round(float(base_center["x"]) + float(velocity.get("dx", 0.0)))),
        "y": int(round(float(base_center["y"]) + float(velocity.get("dy", 0.0)))),
    }


def stage5_build_search_region(
    frame_bgr,
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> Tuple[Dict[str, int], Dict[str, int]]:
    frame_h, frame_w = frame_bgr.shape[:2]

    local_mode_active = bool(memory.get("local_mode_active", False))
    state = str(memory.get("state", "visible"))
    lost_frame_count = int(memory.get("lost_frame_count", 0))

    if local_mode_active:
        ref_bbox = memory.get("last_confident_bbox_xyxy") or memory.get("last_selected_bbox_xyxy")
    else:
        ref_bbox = memory.get("last_selected_bbox_xyxy") or memory.get("last_confident_bbox_xyxy")

    if ref_bbox is None:
        raise RuntimeError("Stage 5 search region cannot be built without a reference bbox")

    predicted_center = stage5_predict_center(memory)

    if local_mode_active:
        predicted_center = memory.get("last_confident_center_xy") or predicted_center

    ref_w, ref_h = stage5_bbox_size_xy(ref_bbox)
    ref_w = max(12.0, ref_w)
    ref_h = max(12.0, ref_h)

    predicted_bbox = stage5_make_bbox_from_center_and_size(
        center_xy=predicted_center,
        width=ref_w,
        height=ref_h,
        frame_width=frame_w,
        frame_height=frame_h,
    )
    if predicted_bbox is None:
        predicted_bbox = ref_bbox.copy()

    if state in STAGE5_VISIBLE_STATES:
        expand_ratio = float(cfg.visible_search_expand_ratio)
    elif state in STAGE5_HOLD_STATES or state == "reacquire_pending":
        expand_ratio = float(cfg.weak_search_expand_ratio)
    else:
        expand_ratio = float(cfg.lost_search_expand_ratio)

    if state in STAGE5_OFFSCREEN_STATES:
        predicted_center = stage5_bias_center_for_offscreen_state(
            state=state,
            predicted_center_xy=predicted_center,
            ref_bbox=ref_bbox,
            frame_w=frame_w,
            frame_h=frame_h,
        )

    if local_mode_active:
        if state in (STAGE5_VISIBLE_STATES | STAGE5_HOLD_STATES | {"reacquire_pending"}):
            expand_ratio = min(expand_ratio, float(cfg.danger_search_expand_ratio_small))
        else:
            expand_ratio = min(
                expand_ratio,
                float(cfg.danger_search_expand_ratio_large)
                + lost_frame_count * float(cfg.danger_search_growth_per_lost_frame)
            )
    else:
        expand_ratio += lost_frame_count * float(cfg.lost_search_expand_growth_per_frame)

    expand_ratio = min(float(cfg.max_search_expand_ratio), float(expand_ratio))

    search_region_xyxy = stage5_safe_expand_bbox_xyxy(
        bbox_xyxy=predicted_bbox,
        expand_ratio=expand_ratio,
        image_w=frame_w,
        image_h=frame_h,
        min_pad_px=12,
    )

    if search_region_xyxy is None:
        search_region_xyxy = predicted_bbox.copy()

    search_region_xyxy = make_valid_bbox_xyxy_or_none(
        x1=search_region_xyxy["x1"],
        y1=search_region_xyxy["y1"],
        x2=search_region_xyxy["x2"],
        y2=search_region_xyxy["y2"],
        image_w=frame_w,
        image_h=frame_h,
    )

    if search_region_xyxy is None:
        search_region_xyxy = {
            "x1": 0,
            "y1": 0,
            "x2": int(frame_w - 1),
            "y2": int(frame_h - 1),
        }

    return search_region_xyxy, predicted_center


def stage5_resize_gray(gray: np.ndarray, width: int, height: int) -> Optional[np.ndarray]:
    if gray is None or gray.size == 0:
        return None
    if width < 8 or height < 8:
        return None
    return cv2.resize(gray, (int(width), int(height)), interpolation=cv2.INTER_AREA)


def stage5_best_template_match(
    search_gray: np.ndarray,
    search_origin_xy: Tuple[int, int],
    template_gray: np.ndarray,
) -> Optional[Dict[str, Any]]:
    if search_gray is None or template_gray is None:
        return None

    sh, sw = search_gray.shape[:2]
    th, tw = template_gray.shape[:2]
    if tw < 8 or th < 8:
        return None
    if tw > sw or th > sh:
        return None

    raw_map = cv2.matchTemplate(search_gray, template_gray, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(raw_map)

    x0 = int(search_origin_xy[0] + max_loc[0])
    y0 = int(search_origin_xy[1] + max_loc[1])

    bbox_xyxy = {
        "x1": x0,
        "y1": y0,
        "x2": x0 + int(tw),
        "y2": y0 + int(th),
    }

    return {
        "bbox_xyxy": bbox_xyxy,
        "raw_match_score": float(max_val),
    }


def stage5_generate_candidate_proposals(
    frame_bgr,
    search_region_xyxy: Dict[str, int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> List[Dict[str, Any]]:
    search_bgr = crop_bbox_from_frame(frame_bgr, search_region_xyxy)
    search_gray = prepare_match_gray(search_bgr)
    search_origin_xy = (int(search_region_xyxy["x1"]), int(search_region_xyxy["y1"]))

    proposals: List[Dict[str, Any]] = []
    state = str(memory.get("state", "visible"))
    local_mode_active = bool(memory.get("local_mode_active", False))
    should_run_roi_detector = bool(
        cfg.use_roi_detector_rescue and (
            cfg.roi_detector_run_in_visible
            or local_mode_active
            or stage5_state_supports_detector_rescue(state)
        )
    )

    if should_run_roi_detector:
        detector_cfg = RescueDetectorConfig(
            weights=str(cfg.roi_detector_weights),
            conf=float(cfg.roi_detector_conf),
            iou=float(cfg.roi_detector_iou),
            min_box_area=int(cfg.roi_detector_min_box_area),
            expand_px=int(cfg.roi_detector_expand_px),
            max_candidates=int(cfg.roi_detector_max_candidates),
        )
        try:
            proposals.extend(
                detect_player_candidates_in_roi(
                    frame_bgr=frame_bgr,
                    roi_xyxy=search_region_xyxy,
                    cfg=detector_cfg,
                )
            )
        except Exception as e:
            proposals.append({
                "proposal_source": "roi_detector_error",
                "proposal_template_scale": None,
                "proposal_raw_match_score": None,
                "candidate_bbox_xyxy": dict(search_region_xyxy),
                "proposal_error": str(e),
            })

    fixed_entry = {
        "source_label": "fixed_template",
        "gray": memory["fixed_template_gray"],
        "hist": memory["fixed_template_hist"],
        "width": int(memory["fixed_template_width"]),
        "height": int(memory["fixed_template_height"]),
        "score_hint": 1.0,
    }

    adaptive_entries = list(memory.get("adaptive_template_bank", []))[: int(cfg.adaptive_bank_match_limit)]
    template_entries = [fixed_entry] + adaptive_entries

    for template_entry in template_entries:
        base_w = int(template_entry["width"])
        base_h = int(template_entry["height"])
        base_gray = template_entry["gray"]
        source_label = str(template_entry.get("source_label", "adaptive_template"))

        for scale in cfg.template_scale_factors:
            scaled_w = max(8, int(round(base_w * float(scale))))
            scaled_h = max(8, int(round(base_h * float(scale))))
            scaled_gray = stage5_resize_gray(base_gray, scaled_w, scaled_h)
            if scaled_gray is None:
                continue

            match = stage5_best_template_match(
                search_gray=search_gray,
                search_origin_xy=search_origin_xy,
                template_gray=scaled_gray,
            )
            if match is None:
                continue

            proposals.append({
                "proposal_source": source_label,
                "proposal_template_scale": float(scale),
                "proposal_raw_match_score": stage5_normalize_corr_score(match["raw_match_score"]),
                "candidate_bbox_xyxy": match["bbox_xyxy"],
            })

    source_priority = {
        "roi_detector": 3.0,
        "fixed_template": 2.0,
        "adaptive_template": 1.0,
    }
    proposals.sort(
        key=lambda p: (
            float(p.get("proposal_raw_match_score") or 0.0),
            float(source_priority.get(str(p.get("proposal_source")), 0.0)),
        ),
        reverse=True,
    )

    deduped = []
    for proposal in proposals:
        keep = True
        for kept in deduped:
            if stage5_iou_xyxy(proposal["candidate_bbox_xyxy"], kept["candidate_bbox_xyxy"]) >= 0.78:
                keep = False
                break
        if keep:
            deduped.append(proposal)
        if len(deduped) >= max(8, int(cfg.roi_detector_max_candidates)):
            break

    return deduped


def stage5_score_against_entry(
    candidate_gray: Optional[np.ndarray],
    candidate_hist: Optional[np.ndarray],
    entry: Dict[str, Any],
    gray_weight: float,
    hist_weight: float,
) -> Optional[float]:
    gray_sim = stage5_gray_similarity(candidate_gray, entry.get("gray"))
    hist_sim = stage5_compare_hists(candidate_hist, entry.get("hist"))

    parts = []
    weights = []
    if gray_sim is not None:
        parts.append(float(gray_sim))
        weights.append(float(gray_weight))
    if hist_sim is not None:
        parts.append(float(hist_sim))
        weights.append(float(hist_weight))

    if not parts:
        return None

    total_w = float(sum(weights))
    score = float(sum(v * w for v, w in zip(parts, weights)) / total_w)
    return stage5_clamp01(score)


def stage5_motion_consistency_score(
    candidate_bbox_xyxy: Optional[Dict[str, int]],
    predicted_center_xy: Optional[Dict[str, int]],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> Optional[float]:
    if candidate_bbox_xyxy is None or predicted_center_xy is None:
        return None

    candidate_center = bbox_center_xy(candidate_bbox_xyxy)
    dx = float(candidate_center["x"] - predicted_center_xy["x"])
    dy = float(candidate_center["y"] - predicted_center_xy["y"])
    dist = math.sqrt(dx * dx + dy * dy)

    ref_bbox = memory.get("last_confident_bbox_xyxy") or memory.get("last_selected_bbox_xyxy")
    sigma = max(8.0, stage5_bbox_diag(ref_bbox) * float(cfg.motion_sigma_bbox_diag))

    prev_state = str(memory.get("state", "visible"))
    recent_danger_count = int(memory.get("recent_danger_count", 0))

    sigma_mult = 1.0
    if prev_state in STAGE5_REACQUIRE_STATES or prev_state == "reacquire_pending":
        sigma_mult = max(sigma_mult, float(cfg.reacquire_motion_sigma_mult))
    if recent_danger_count > 0:
        sigma_mult = max(sigma_mult, float(cfg.danger_motion_sigma_mult))

    sigma *= sigma_mult

    score = math.exp(-0.5 * (dist / sigma) ** 2)
    return stage5_clamp01(score)


def stage5_scale_ratio_hint(
    candidate_bbox_xyxy: Optional[Dict[str, int]],
    memory: Dict[str, Any],
) -> Optional[float]:
    if candidate_bbox_xyxy is None:
        return None

    ref_bbox = memory.get("last_confident_bbox_xyxy") or memory.get("last_selected_bbox_xyxy")
    ref_area = stage5_bbox_area(ref_bbox)
    cand_area = stage5_bbox_area(candidate_bbox_xyxy)
    if ref_area is None or cand_area is None or ref_area <= 0 or cand_area <= 0:
        return None

    return float(math.sqrt(cand_area / ref_area))


def stage5_scale_consistency_score(scale_ratio_hint: Optional[float], cfg: Stage5Config) -> Optional[float]:
    if scale_ratio_hint is None or scale_ratio_hint <= 0:
        return None
    sigma = max(0.05, float(cfg.scale_sigma_ratio))
    score = math.exp(-0.5 * ((float(scale_ratio_hint) - 1.0) / sigma) ** 2)
    return stage5_clamp01(score)


def stage5_score_candidate(
    frame_bgr,
    candidate_bbox_xyxy: Dict[str, int],
    predicted_center_xy: Dict[str, int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> Dict[str, Any]:
    candidate_crop_bgr = crop_bbox_from_frame(frame_bgr, candidate_bbox_xyxy)
    candidate_gray = prepare_match_gray(candidate_crop_bgr)
    candidate_hist = stage5_make_hsv_hist(candidate_crop_bgr)

    fixed_entry = {
        "gray": memory["fixed_template_gray"],
        "hist": memory["fixed_template_hist"],
    }
    fixed_score = stage5_score_against_entry(
        candidate_gray=candidate_gray,
        candidate_hist=candidate_hist,
        entry=fixed_entry,
        gray_weight=float(cfg.fixed_gray_weight),
        hist_weight=float(cfg.fixed_hist_weight),
    )

    adaptive_scores = []
    adaptive_best_source = None
    for entry in list(memory.get("adaptive_template_bank", []))[: int(cfg.adaptive_bank_match_limit)]:
        score = stage5_score_against_entry(
            candidate_gray=candidate_gray,
            candidate_hist=candidate_hist,
            entry=entry,
            gray_weight=float(cfg.adaptive_gray_weight),
            hist_weight=float(cfg.adaptive_hist_weight),
        )
        if score is not None:
            adaptive_scores.append((float(score), str(entry.get("source_label", "adaptive_template"))))

    adaptive_score = None
    if adaptive_scores:
        adaptive_scores.sort(key=lambda x: x[0], reverse=True)
        adaptive_score = float(adaptive_scores[0][0])
        adaptive_best_source = adaptive_scores[0][1]

    fixed_identity_report = score_identity_bank(
        candidate_crop_bgr,
        [memory.get("fixed_identity_entry")],
        cfg=STAGE5_IDENTITY_CFG,
    )
    adaptive_identity_entries = list(memory.get("adaptive_identity_bank", []))[: int(cfg.adaptive_identity_match_limit)]
    adaptive_identity_report = score_identity_bank(
        candidate_crop_bgr,
        adaptive_identity_entries,
        cfg=STAGE5_IDENTITY_CFG,
    )
    fixed_identity_score = fixed_identity_report.get("best_score")
    adaptive_identity_score = adaptive_identity_report.get("avg_topk_score") or adaptive_identity_report.get("best_score")

    motion_consistency_hint = stage5_motion_consistency_score(
        candidate_bbox_xyxy=candidate_bbox_xyxy,
        predicted_center_xy=predicted_center_xy,
        memory=memory,
        cfg=cfg,
    )
    scale_ratio_hint = stage5_scale_ratio_hint(candidate_bbox_xyxy, memory)
    scale_consistency_hint = stage5_scale_consistency_score(scale_ratio_hint, cfg)
    team_color_agreement = score_team_color_signature(candidate_crop_bgr, memory.get("team_color_signature"), DEFAULT_TEAM_COLOR_CFG)
    role_side_prior = None
    if getattr(cfg, "role_side_prior_enabled", False):
        role_side_prior = score_role_side_prior(candidate_bbox_xyxy, int(frame_bgr.shape[1]), memory.get("role_hint"))

    appearance_candidates = []
    if fixed_score is not None:
        appearance_candidates.append(float(fixed_score))
    if adaptive_score is not None:
        appearance_candidates.append(float(adaptive_score))
    if fixed_identity_score is not None:
        appearance_candidates.append(float(fixed_identity_score))
    if adaptive_identity_score is not None:
        appearance_candidates.append(float(adaptive_identity_score))
    appearance_similarity_hint = max(appearance_candidates) if appearance_candidates else None
    identity_similarity_hint = None
    identity_candidates = []
    if fixed_identity_score is not None:
        identity_candidates.append(float(fixed_identity_score))
    if adaptive_identity_score is not None:
        identity_candidates.append(float(adaptive_identity_score))
    if identity_candidates:
        identity_similarity_hint = max(identity_candidates)

    weighted_terms = []
    weighted_weights = []
    if fixed_score is not None:
        weighted_terms.append(float(fixed_score))
        weighted_weights.append(float(cfg.composite_fixed_weight))
    if adaptive_score is not None:
        weighted_terms.append(float(adaptive_score))
        weighted_weights.append(float(cfg.composite_adaptive_weight))
    if identity_similarity_hint is not None:
        weighted_terms.append(float(identity_similarity_hint))
        weighted_weights.append(float(cfg.composite_identity_weight))
    if motion_consistency_hint is not None:
        weighted_terms.append(float(motion_consistency_hint))
        weighted_weights.append(float(cfg.composite_motion_weight))
    if scale_consistency_hint is not None:
        weighted_terms.append(float(scale_consistency_hint))
        weighted_weights.append(float(cfg.composite_scale_weight))
    if team_color_agreement is not None:
        weighted_terms.append(float(team_color_agreement))
        weighted_weights.append(float(cfg.composite_team_color_weight))
    if role_side_prior is not None:
        weighted_terms.append(float(role_side_prior))
        weighted_weights.append(float(cfg.composite_role_prior_weight))

    composite_score = None
    if weighted_terms:
        total_w = float(sum(weighted_weights))
        composite_score = float(sum(v * w for v, w in zip(weighted_terms, weighted_weights)) / total_w)
        composite_score = stage5_clamp01(composite_score)

    return {
        "candidate_crop_bgr": candidate_crop_bgr,
        "candidate_gray": candidate_gray,
        "candidate_hist": candidate_hist,
        "match_score_fixed": round_float(fixed_score, 4) if fixed_score is not None else None,
        "match_score_adaptive": round_float(adaptive_score, 4) if adaptive_score is not None else None,
        "match_score_identity_fixed": round_float(fixed_identity_score, 4) if fixed_identity_score is not None else None,
        "match_score_identity_adaptive": round_float(adaptive_identity_score, 4) if adaptive_identity_score is not None else None,
        "composite_score": round_float(composite_score, 4) if composite_score is not None else None,
        "scale_ratio_hint": round_float(scale_ratio_hint, 4) if scale_ratio_hint is not None else None,
        "motion_consistency_hint": round_float(motion_consistency_hint, 4) if motion_consistency_hint is not None else None,
        "appearance_similarity_hint": round_float(appearance_similarity_hint, 4) if appearance_similarity_hint is not None else None,
        "identity_similarity_hint": round_float(identity_similarity_hint, 4) if identity_similarity_hint is not None else None,
        "team_color_agreement": round_float(team_color_agreement, 4) if team_color_agreement is not None else None,
        "role_side_prior": round_float(role_side_prior, 4) if role_side_prior is not None else None,
        "adaptive_best_source": adaptive_best_source,
        "identity_best_source": adaptive_identity_report.get("best_source") or fixed_identity_report.get("best_source"),
    }


def stage5_build_drift_diagnostics(
    memory: Dict[str, Any],
    cfg: Stage5Config,
    bbox_xyxy: Optional[Dict[str, int]],
    match_score_fixed: Optional[float],
    match_score_adaptive: Optional[float],
    identity_similarity_hint: Optional[float],
    composite_score: Optional[float],
    scale_ratio_hint: Optional[float],
    motion_consistency_hint: Optional[float],
    nearby_candidate_count: int = 0,
    nearby_high_score_candidate_count: int = 0,
    close_overlap_candidate_count: int = 0,
    best_rank_gap: Optional[float] = None,
) -> Dict[str, Any]:
    bbox_area_ratio_vs_recent_confident = stage5_bbox_area_ratio_vs_recent_confident(
        memory=memory,
        bbox_xyxy=bbox_xyxy,
    )
    bbox_aspect_ratio_vs_recent_confident = stage5_bbox_aspect_ratio_vs_recent_confident(
        memory=memory,
        bbox_xyxy=bbox_xyxy,
    )

    fixed_bad = (
        match_score_fixed is None
        or float(match_score_fixed) < float(cfg.drift_fixed_bad_threshold)
    )

    adaptive_only_strong = (
        match_score_adaptive is not None
        and float(match_score_adaptive) >= float(cfg.drift_adaptive_strong_threshold)
    )

    strong_disagreement = (
        match_score_fixed is not None
        and match_score_adaptive is not None
        and (float(match_score_adaptive) - float(match_score_fixed)) >= float(cfg.drift_gap_threshold)
    )

    area_collapse = (
        bbox_area_ratio_vs_recent_confident is not None
        and float(bbox_area_ratio_vs_recent_confident) < float(cfg.drift_area_ratio_bad_threshold)
    )

    aspect_suspicious = (
        bbox_aspect_ratio_vs_recent_confident is not None
        and (
            float(bbox_aspect_ratio_vs_recent_confident) < float(cfg.bbox_collapse_aspect_ratio_min)
            or float(bbox_aspect_ratio_vs_recent_confident) > float(cfg.bbox_collapse_aspect_ratio_max)
        )
    )

    bbox_collapse = bool(
        (bbox_area_ratio_vs_recent_confident is not None and
         float(bbox_area_ratio_vs_recent_confident) < float(cfg.bbox_collapse_area_ratio_min))
        or (scale_ratio_hint is not None and
            float(scale_ratio_hint) < float(cfg.bbox_collapse_scale_ratio_min))
        or aspect_suspicious
    )

    identity_ambiguity = bool(
        nearby_high_score_candidate_count >= 1
        and best_rank_gap is not None
        and float(best_rank_gap) <= float(cfg.dangerous_rank_gap_max)
    )

    dangerous_overlap = bool(
        close_overlap_candidate_count >= 1
        or nearby_candidate_count >= int(cfg.dangerous_crowding_min_nearby)
    )

    goalmouth_crowding = bool(
        nearby_candidate_count >= int(cfg.dangerous_goalmouth_crowding_min_nearby)
        and (identity_ambiguity or close_overlap_candidate_count >= 1)
    )

    # Important rollback:
    # weak_fixed_anchor should stay relatively permissive for STATE decisions.
    weak_fixed_anchor = bool(
        match_score_fixed is None
        or float(match_score_fixed) < float(cfg.visible_min_fixed_confirmation)
    )
    weak_identity_anchor = bool(
        identity_similarity_hint is None
        or float(identity_similarity_hint) < float(cfg.visible_min_identity_confirmation)
    )
    weak_anchor = bool(weak_fixed_anchor and weak_identity_anchor)

    motion_suspicious = bool(
        motion_consistency_hint is not None
        and float(motion_consistency_hint) < float(cfg.dangerous_visible_min_motion)
    )

    soft_ambiguity = bool(
        dangerous_overlap
        or identity_ambiguity
        or goalmouth_crowding
    )

    # Hard risk only when ambiguity is supported by weak anchor / collapse,
    # not from crowding alone.
    hard_identity_risk = bool(
        bbox_collapse
        or (soft_ambiguity and weak_anchor and (motion_suspicious or identity_ambiguity))
        or (strong_disagreement and weak_anchor)
    )

    dangerous_scene = bool(
        soft_ambiguity
        or bbox_collapse
        or hard_identity_risk
    )   

    # Important rollback:
    # ambiguity alone should NOT become drift.
    drift_signal = bool(
        strong_disagreement
        or (fixed_bad and adaptive_only_strong)
        or area_collapse
        or bbox_collapse
    )

    safe_scale = (
        scale_ratio_hint is not None
        and float(cfg.safe_update_scale_min) <= float(scale_ratio_hint) <= float(cfg.safe_update_scale_max)
    )

    safe_motion = (
        motion_consistency_hint is not None
        and float(motion_consistency_hint) >= float(cfg.safe_update_motion_min)
    )

    safe_fixed = (
        match_score_fixed is not None
        and float(match_score_fixed) >= float(cfg.safe_update_fixed_min)
    )

    safe_identity = (
        identity_similarity_hint is None
        or float(identity_similarity_hint) >= float(cfg.safe_update_identity_min)
    )

    safe_score = (
        composite_score is not None
        and float(composite_score) >= float(cfg.safe_update_composite_min)
    )

    safe_area = (
        bbox_area_ratio_vs_recent_confident is not None
        and float(bbox_area_ratio_vs_recent_confident) >= float(cfg.safe_update_min_bbox_area_ratio)
    )

    safe_aspect = not aspect_suspicious

    ambiguity_update_override = bool(
        (
            (match_score_fixed is not None and float(match_score_fixed) >= float(cfg.dangerous_visible_min_fixed_confirmation))
            or (identity_similarity_hint is not None and float(identity_similarity_hint) >= float(cfg.dangerous_visible_min_identity_confirmation))
        )
        and composite_score is not None
        and float(composite_score) >= float(cfg.strong_visible_composite_min)
        and motion_consistency_hint is not None
        and float(motion_consistency_hint) >= float(cfg.safe_update_motion_min)
        and (best_rank_gap is None or float(best_rank_gap) >= float(cfg.dangerous_visible_min_rank_gap))
        and (not bbox_collapse)
    )

    adaptive_update_allowed = bool(
        safe_scale
        and safe_motion
        and (safe_fixed or not weak_identity_anchor)
        and safe_identity
        and safe_score
        and safe_area
        and safe_aspect
        and (not drift_signal)
        and (not hard_identity_risk)
        and ((not soft_ambiguity) or ambiguity_update_override)
    )

    block_reasons = []
    if dangerous_overlap:
        block_reasons.append("dangerous_overlap")
    if bbox_collapse:
        block_reasons.append("bbox_collapse")
    if identity_ambiguity:
        block_reasons.append("identity_ambiguity")
    if goalmouth_crowding:
        block_reasons.append("goalmouth_crowding")
    if weak_anchor:
        block_reasons.append("weak_anchor")
    if not safe_scale:
        block_reasons.append("unsafe_scale")
    if not safe_motion:
        block_reasons.append("unsafe_motion")
    if not safe_fixed and weak_identity_anchor:
        block_reasons.append("unsafe_anchor")
    if not safe_identity:
        block_reasons.append("unsafe_identity")
    if not safe_score:
        block_reasons.append("unsafe_composite_score")
    if not safe_area:
        block_reasons.append("bbox_area_not_safe")
    if not safe_aspect:
        block_reasons.append("bbox_shape_not_safe")
    if drift_signal:
        block_reasons.append("drift_signal")
    if soft_ambiguity and not ambiguity_update_override:
        block_reasons.append("ambiguous_scene_freeze")

    fixed_adaptive_gap = None
    if match_score_fixed is not None and match_score_adaptive is not None:
        fixed_adaptive_gap = float(match_score_adaptive) - float(match_score_fixed)

    return {
        "fixed_bad": fixed_bad,
        "adaptive_only_strong": adaptive_only_strong,
        "strong_disagreement": strong_disagreement,
        "area_collapse": area_collapse,
        "bbox_collapse": bbox_collapse,
        "aspect_suspicious": aspect_suspicious,
        "identity_ambiguity": identity_ambiguity,
        "dangerous_overlap": dangerous_overlap,
        "goalmouth_crowding": goalmouth_crowding,
        "weak_fixed_anchor": weak_fixed_anchor,
        "weak_identity_anchor": weak_identity_anchor,
        "weak_anchor": weak_anchor,
        "hard_identity_risk": hard_identity_risk,
        "dangerous_scene": dangerous_scene,
        "drift_signal": drift_signal,
        "fixed_adaptive_gap": round_float(fixed_adaptive_gap, 4) if fixed_adaptive_gap is not None else None,
        "best_rank_gap": round_float(best_rank_gap, 4) if best_rank_gap is not None else None,
        "bbox_area_ratio_vs_recent_confident": round_float(bbox_area_ratio_vs_recent_confident, 4)
        if bbox_area_ratio_vs_recent_confident is not None else None,
        "bbox_aspect_ratio_vs_recent_confident": round_float(bbox_aspect_ratio_vs_recent_confident, 4)
        if bbox_aspect_ratio_vs_recent_confident is not None else None,
        "nearby_candidate_count": int(nearby_candidate_count),
        "nearby_high_score_candidate_count": int(nearby_high_score_candidate_count),
        "close_overlap_candidate_count": int(close_overlap_candidate_count),
        "adaptive_update_allowed": adaptive_update_allowed,
        "adaptive_update_block_reason": "ok" if adaptive_update_allowed else "|".join(block_reasons) if block_reasons else "blocked",
    }


def stage5_select_best_candidate(
    frame_bgr,
    search_region_xyxy: Dict[str, int],
    predicted_center_xy: Dict[str, int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> Optional[Dict[str, Any]]:
    proposals = stage5_generate_candidate_proposals(
        frame_bgr=frame_bgr,
        search_region_xyxy=search_region_xyxy,
        memory=memory,
        cfg=cfg,
    )

    ranked_candidates = []
    state = str(memory.get("state", "visible"))
    local_mode_active = bool(memory.get("local_mode_active", False))

    prefer_anchor_stability = bool(
        local_mode_active
        or stage5_state_supports_detector_rescue(state)
    )

    for proposal in proposals:
        candidate_bbox_xyxy = proposal["candidate_bbox_xyxy"]

        scored = stage5_score_candidate(
            frame_bgr=frame_bgr,
            candidate_bbox_xyxy=candidate_bbox_xyxy,
            predicted_center_xy=predicted_center_xy,
            memory=memory,
            cfg=cfg,
        )

        composite_score = stage5_float_or_none(scored.get("composite_score"))
        fixed_score = stage5_float_or_none(scored.get("match_score_fixed"))
        identity_score = stage5_float_or_none(scored.get("identity_similarity_hint"))
        motion_score = stage5_float_or_none(scored.get("motion_consistency_hint"))

        if prefer_anchor_stability:
            rank_tuple = (
                identity_score if identity_score is not None else -1.0,
                fixed_score if fixed_score is not None else -1.0,
                composite_score if composite_score is not None else -1.0,
                motion_score if motion_score is not None else -1.0,
                1.0 if proposal.get("proposal_source") == "fixed_template" else 0.0,
            )
        else:
            rank_tuple = (
                composite_score if composite_score is not None else -1.0,
                identity_score if identity_score is not None else -1.0,
                fixed_score if fixed_score is not None else -1.0,
                motion_score if motion_score is not None else -1.0,
                1.0 if proposal.get("proposal_source") == "fixed_template" else 0.0,
            )

        candidate_result = {
            "candidate_bbox_xyxy": candidate_bbox_xyxy,
            "proposal_source": proposal.get("proposal_source"),
            "proposal_template_scale": proposal.get("proposal_template_scale"),
            "proposal_raw_match_score": proposal.get("proposal_raw_match_score"),
            **scored,
            "_rank_tuple": rank_tuple,
        }
        ranked_candidates.append(candidate_result)

    if not ranked_candidates:
        return None

    ranked_candidates.sort(key=lambda x: x["_rank_tuple"], reverse=True)
    best = ranked_candidates[0]

    best_bbox = best["candidate_bbox_xyxy"]
    best_center = bbox_center_xy(best_bbox)
    best_composite = stage5_float_or_none(best.get("composite_score"))

    ref_bbox = memory.get("last_confident_bbox_xyxy") or memory.get("last_selected_bbox_xyxy")
    ref_diag = max(24.0, stage5_bbox_diag(ref_bbox))
    nearby_dist_threshold = ref_diag * float(cfg.dangerous_nearby_center_dist_bbox_diag)

    nearby_candidate_count = 0
    nearby_high_score_candidate_count = 0
    close_overlap_candidate_count = 0

    second_best_composite_score = None
    if len(ranked_candidates) >= 2:
        second_best_composite_score = stage5_float_or_none(ranked_candidates[1].get("composite_score"))

    best_rank_gap = None
    if best_composite is not None and second_best_composite_score is not None:
        best_rank_gap = float(best_composite - second_best_composite_score)

    for other in ranked_candidates[1:]:
        other_bbox = other["candidate_bbox_xyxy"]
        other_center = bbox_center_xy(other_bbox)

        center_dist = stage5_center_distance_xy(best_center, other_center)
        iou_with_best = stage5_iou_xyxy(best_bbox, other_bbox)

        is_nearby = bool(
            (center_dist is not None and center_dist <= nearby_dist_threshold)
            or iou_with_best >= float(cfg.dangerous_overlap_iou_threshold)
        )

        if not is_nearby:
            continue

        nearby_candidate_count += 1

        if iou_with_best >= float(cfg.dangerous_overlap_iou_threshold):
            close_overlap_candidate_count += 1

        other_composite = stage5_float_or_none(other.get("composite_score"))
        if (
            best_composite is not None
            and other_composite is not None
            and (best_composite - other_composite) <= float(cfg.dangerous_nearby_score_delta_max)
        ):
            nearby_high_score_candidate_count += 1

    best.update({
        "proposal_count": len(ranked_candidates),
        "second_best_composite_score": round_float(second_best_composite_score, 4)
        if second_best_composite_score is not None else None,
        "best_rank_gap": round_float(best_rank_gap, 4) if best_rank_gap is not None else None,
        "nearby_candidate_count": int(nearby_candidate_count),
        "nearby_high_score_candidate_count": int(nearby_high_score_candidate_count),
        "close_overlap_candidate_count": int(close_overlap_candidate_count),
    })

    best.pop("_rank_tuple", None)
    return best


# ===== NOTEBOOK CELL 55 =====
# =========================================
# STATE MACHINE / DIRECTION TRACKING
# =========================================

def track_stage5_direction(
    video_path: Path,
    frame_indices: List[int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []

    for frame_index in frame_indices:
        frame_info = read_video_frame_at_index(video_path, int(frame_index))
        frame_bgr = frame_info["frame_bgr"]
        frame_time_sec = round_float(frame_info.get("frame_time_sec"), 4)

        search_region_xyxy, predicted_center_xy = stage5_build_search_region(
            frame_bgr=frame_bgr,
            memory=memory,
            cfg=cfg,
        )

        candidate_result = stage5_select_best_candidate(
            frame_bgr=frame_bgr,
            search_region_xyxy=search_region_xyxy,
            predicted_center_xy=predicted_center_xy,
            memory=memory,
            cfg=cfg,
        )

        candidate_bbox_xyxy = candidate_result["candidate_bbox_xyxy"] if candidate_result is not None else None
        match_score_fixed = stage5_float_or_none(candidate_result.get("match_score_fixed")) if candidate_result is not None else None
        match_score_adaptive = stage5_float_or_none(candidate_result.get("match_score_adaptive")) if candidate_result is not None else None
        raw_composite_score = stage5_float_or_none(candidate_result.get("composite_score")) if candidate_result is not None else None
        scale_ratio_hint = stage5_float_or_none(candidate_result.get("scale_ratio_hint")) if candidate_result is not None else None
        motion_consistency_hint = stage5_float_or_none(candidate_result.get("motion_consistency_hint")) if candidate_result is not None else None
        appearance_similarity_hint = stage5_float_or_none(candidate_result.get("appearance_similarity_hint")) if candidate_result is not None else None
        identity_similarity_hint = stage5_float_or_none(candidate_result.get("identity_similarity_hint")) if candidate_result is not None else None
        team_color_agreement = stage5_float_or_none(candidate_result.get("team_color_agreement")) if candidate_result is not None else None
        role_side_prior = stage5_float_or_none(candidate_result.get("role_side_prior")) if candidate_result is not None else None

        best_rank_gap = stage5_float_or_none(candidate_result.get("best_rank_gap")) if candidate_result is not None else None
        nearby_candidate_count = int(candidate_result.get("nearby_candidate_count", 0)) if candidate_result is not None else 0
        nearby_high_score_candidate_count = int(candidate_result.get("nearby_high_score_candidate_count", 0)) if candidate_result is not None else 0
        close_overlap_candidate_count = int(candidate_result.get("close_overlap_candidate_count", 0)) if candidate_result is not None else 0

        drift_diag = stage5_build_drift_diagnostics(
            memory=memory,
            cfg=cfg,
            bbox_xyxy=candidate_bbox_xyxy,
            match_score_fixed=match_score_fixed,
            match_score_adaptive=match_score_adaptive,
            identity_similarity_hint=identity_similarity_hint,
            composite_score=fused_composite_score,
            scale_ratio_hint=scale_ratio_hint,
            motion_consistency_hint=motion_consistency_hint,
            nearby_candidate_count=nearby_candidate_count,
            nearby_high_score_candidate_count=nearby_high_score_candidate_count,
            close_overlap_candidate_count=close_overlap_candidate_count,
            best_rank_gap=best_rank_gap,
        )

        fixed_adaptive_gap = drift_diag["fixed_adaptive_gap"]
        bbox_area_ratio_vs_recent_confident = drift_diag["bbox_area_ratio_vs_recent_confident"]
        bbox_aspect_ratio_vs_recent_confident = drift_diag["bbox_aspect_ratio_vs_recent_confident"]

        drift_signal = bool(drift_diag["drift_signal"])
        dangerous_scene = bool(drift_diag["dangerous_scene"])
        dangerous_overlap = bool(drift_diag["dangerous_overlap"])
        identity_ambiguity = bool(drift_diag["identity_ambiguity"])
        goalmouth_crowding = bool(drift_diag["goalmouth_crowding"])
        bbox_collapse = bool(drift_diag["bbox_collapse"])
        hard_identity_risk = bool(drift_diag["hard_identity_risk"])

        adaptive_update_allowed = bool(drift_diag["adaptive_update_allowed"])
        adaptive_update_block_reason = drift_diag["adaptive_update_block_reason"]

        danger_penalty = 0.0
        composite_score = raw_composite_score

        safe_fixed_confirmation = (
            match_score_fixed is not None
            and float(match_score_fixed) >= float(cfg.visible_min_fixed_confirmation)
        )
        safe_identity_confirmation = (
            identity_similarity_hint is not None
            and float(identity_similarity_hint) >= float(cfg.visible_min_identity_confirmation)
        )
        safe_anchor_confirmation = bool(safe_fixed_confirmation or safe_identity_confirmation)
        strong_fixed_confirmation = (
            match_score_fixed is not None
            and float(match_score_fixed) >= float(cfg.relink_min_fixed_confirmation)
        )
        strong_identity_confirmation = (
            identity_similarity_hint is not None
            and float(identity_similarity_hint) >= float(cfg.relink_min_identity_confirmation)
        )
        strong_anchor_confirmation = bool(strong_fixed_confirmation or strong_identity_confirmation)

        danger_rank_gap_ok = (
            best_rank_gap is None
            or float(best_rank_gap) >= float(cfg.dangerous_visible_min_rank_gap)
        )

        very_strong_danger_confirmation = bool(
            (
                (match_score_fixed is not None and float(match_score_fixed) >= float(cfg.dangerous_visible_min_fixed_confirmation))
                or (identity_similarity_hint is not None and float(identity_similarity_hint) >= float(cfg.dangerous_visible_min_identity_confirmation))
            )
            and composite_score is not None
            and float(composite_score) >= float(cfg.dangerous_visible_min_composite)
            and motion_consistency_hint is not None
            and float(motion_consistency_hint) >= float(cfg.dangerous_visible_min_motion)
            and danger_rank_gap_ok
            and (not bbox_collapse)
        )

        prev_state = str(memory.get("state", "visible"))
        projected_drift_signal_count = int(memory.get("drift_signal_count", 0)) + (1 if drift_signal else 0)

        relink_triggered = False
        relink_confirmed = False
        tracking_method = "template_match_local_search"
        notes_or_reason = ""

        state = "lost"
        target_visible = False

        frame_h, frame_w = frame_bgr.shape[:2]
        offscreen_edge = stage5_infer_offscreen_edge(memory, frame_w=frame_w, frame_h=frame_h)
        update_policy_counters(
            memory,
            dangerous_scene=dangerous_scene,
            hard_identity_risk=hard_identity_risk,
            offscreen_edge=offscreen_edge,
        )

        if candidate_bbox_xyxy is None:
            target_visible = False

            if int(memory.get("lost_frame_count", 0)) + 1 >= int(cfg.manual_relock_after_lost_frames):
                state = "manual_relock_needed"
                notes_or_reason = "no_candidate_manual_relock_threshold"
            elif offscreen_edge is not None and should_escalate_hold_to_reacquire(
                memory,
                cfg,
                hard_identity_risk=hard_identity_risk,
                dangerous_scene=dangerous_scene,
                offscreen_edge=offscreen_edge,
            ):
                state = f"offscreen_{offscreen_edge}"
                relink_triggered = True
                notes_or_reason = f"offscreen_exit_{offscreen_edge}"
            elif int(memory.get("lost_frame_count", 0)) + 1 >= int(cfg.no_candidate_lost_after):
                state = "lost"
                notes_or_reason = "no_candidate_lost"
            else:
                state = "reacquire_pending"
                relink_triggered = True
                notes_or_reason = "no_candidate_reacquire_pending"

        else:
            target_visible = True

            if (
                composite_score is not None
                and composite_score >= float(cfg.strong_visible_composite_min)
                and safe_anchor_confirmation
            ):
                if prev_state in STAGE5_REACQUIRE_STATES or prev_state == "reacquire_pending":
                    if strong_anchor_confirmation and composite_score >= float(cfg.relink_composite_min):
                        state = "relinked"
                        relink_confirmed = True
                        notes_or_reason = "strong_relink"
                    else:
                        state = "weak_visible_hold"
                        notes_or_reason = "candidate_good_but_relink_not_strong_enough"
                else:
                    state = "visible"
                    notes_or_reason = "strong_visible_confirmation"

            elif composite_score is not None and composite_score >= float(cfg.weak_visible_composite_min):
                state = "weak_visible_hold"
                notes_or_reason = "weak_visible_hold_by_score"

            else:
                state = "reacquire_pending"
                relink_triggered = True
                target_visible = False
                notes_or_reason = "candidate_below_weak_threshold"

            if state in STAGE5_VISIBLE_STATES and (drift_signal or (not safe_anchor_confirmation)):
                state = "weak_visible_hold"
                relink_confirmed = False
                if drift_signal:
                    notes_or_reason = "downgraded_due_to_drift_signal"
                else:
                    notes_or_reason = "downgraded_due_to_weak_anchor_confirmation"

            if state in STAGE5_VISIBLE_STATES and dangerous_scene:
                if hard_identity_risk:
                    relink_confirmed = False
                    escalate_hard_risk = should_escalate_hold_to_reacquire(
                        memory,
                        cfg,
                        hard_identity_risk=True,
                        dangerous_scene=dangerous_scene,
                        offscreen_edge=offscreen_edge,
                    )
                    if prev_state in STAGE5_REACQUIRE_STATES or prev_state == "reacquire_pending" or escalate_hard_risk:
                        state = "reacquire_pending"
                        relink_triggered = True
                        target_visible = False
                        notes_or_reason = "hard_identity_risk_reacquire_pending"
                    else:
                        state = "weak_visible_hold"
                        notes_or_reason = "hard_identity_risk_hold"
                elif not very_strong_danger_confirmation:
                    if should_escalate_hold_to_reacquire(
                        memory,
                        cfg,
                        hard_identity_risk=False,
                        dangerous_scene=True,
                        offscreen_edge=offscreen_edge,
                    ):
                        state = "reacquire_pending"
                        relink_triggered = True
                        target_visible = False
                        relink_confirmed = False
                        notes_or_reason = "ambiguous_scene_reacquire_pending"
                    else:
                        state = "weak_visible_hold"
                        relink_confirmed = False
                        notes_or_reason = "ambiguous_scene_hold"

            if (
                state == "weak_visible_hold"
                and projected_drift_signal_count >= int(cfg.drift_signal_lost_threshold)
                and (
                    (match_score_fixed is None or float(match_score_fixed) < float(cfg.relink_min_fixed_confirmation))
                    and (identity_similarity_hint is None or float(identity_similarity_hint) < float(cfg.relink_min_identity_confirmation))
                )
            ):
                if offscreen_edge is not None:
                    state = f"offscreen_{offscreen_edge}"
                    notes_or_reason = f"drift_hold_escalated_to_offscreen_{offscreen_edge}"
                else:
                    state = "reacquire_pending"
                    target_visible = False
                    notes_or_reason = "escalated_to_reacquire_pending_due_to_repeated_drift_and_weak_fixed"

        allow_weak_spatial_update = bool(
            candidate_bbox_xyxy is not None
            and (not dangerous_scene)
            and (not identity_ambiguity)
            and (not hard_identity_risk)
            and safe_anchor_confirmation
            and motion_consistency_hint is not None
            and float(motion_consistency_hint) >= float(cfg.dangerous_visible_min_motion)
        )

        template_entry = None
        identity_entry = None
        if candidate_bbox_xyxy is not None and candidate_result is not None:
            template_entry = stage5_make_template_entry(
                candidate_result.get("candidate_crop_bgr"),
                score_hint=composite_score,
                source_label="stage5_tracking_update",
            )
            identity_entry = make_identity_entry(
                crop_bgr=candidate_result.get("candidate_crop_bgr"),
                score_hint=composite_score,
                source_label="stage5_identity_update",
                cfg=STAGE5_IDENTITY_CFG,
            )

        if state in STAGE5_VISIBLE_STATES and candidate_bbox_xyxy is not None:
            clear_policy_counters(memory)
            stage5_register_confident_observation(
                memory=memory,
                frame_index=int(frame_index),
                bbox_xyxy=candidate_bbox_xyxy,
                confidence_score=float(composite_score) if composite_score is not None else 0.0,
            )
            memory["weak_frame_count"] = 0
            memory["lost_frame_count"] = 0
            memory["relink_support_count"] = int(memory.get("relink_support_count", 0)) + (1 if state == "relinked" else 0)
            decay = float(cfg.visible_certainty_decay)

        elif state == "weak_visible_hold" and candidate_bbox_xyxy is not None:
            stage5_register_weak_observation(
                memory=memory,
                frame_index=int(frame_index),
                bbox_xyxy=candidate_bbox_xyxy,
                confidence_score=float(composite_score) if composite_score is not None else 0.0,
                allow_spatial_update=allow_weak_spatial_update,
            )
            memory["weak_frame_count"] = int(memory.get("weak_frame_count", 0)) + 1
            memory["lost_frame_count"] = 0
            decay = float(cfg.weak_certainty_decay)

        else:
            if drift_signal:
                memory["drift_signal_count"] = int(memory.get("drift_signal_count", 0)) + 1
            memory["weak_frame_count"] = 0
            memory["lost_frame_count"] = int(memory.get("lost_frame_count", 0)) + 1
            if state in {"reacquire_pending", "manual_relock_needed"} or state in STAGE5_OFFSCREEN_STATES:
                memory["relink_attempt_count"] = int(memory.get("relink_attempt_count", 0)) + 1
            decay = float(cfg.lost_certainty_decay)

        if state in STAGE5_VISIBLE_STATES and adaptive_update_allowed:
            stage5_push_template(memory, template_entry, cfg)
            stage5_push_identity_entry(memory, identity_entry, cfg)

        if dangerous_scene:
            memory["recent_danger_count"] = min(6, int(memory.get("recent_danger_count", 0)) + 1)
        else:
            memory["recent_danger_count"] = max(0, int(memory.get("recent_danger_count", 0)) - 1)

        local_mode_active = bool(
            dangerous_scene
            or stage5_state_supports_detector_rescue(state)
        )
        memory["local_mode_active"] = local_mode_active

        if dangerous_scene:
            memory["local_mode_reason"] = adaptive_update_block_reason
        elif stage5_state_supports_detector_rescue(state):
            memory["local_mode_reason"] = f"state_{state}"
        else:
            memory["local_mode_reason"] = None

        memory["state"] = state
        if state in STAGE5_OFFSCREEN_STATES:
            memory["offscreen_expected_edge"] = state.split("offscreen_", 1)[1]
        elif state in STAGE5_VISIBLE_STATES:
            memory["offscreen_expected_edge"] = None

        if composite_score is not None:
            memory["time_decayed_certainty"] = min(
                1.0,
                max(
                    0.0,
                    float(memory.get("time_decayed_certainty", 1.0)) * decay
                    + (1.0 - decay) * float(composite_score)
                )
            )
        else:
            memory["time_decayed_certainty"] = max(
                0.0,
                float(memory.get("time_decayed_certainty", 1.0)) * decay
            )

        selected_center_xy = bbox_center_xy(candidate_bbox_xyxy) if candidate_bbox_xyxy is not None else None

        record = {
            "frame_index": int(frame_index),
            "frame_time_sec": frame_time_sec,
            "state": state,
            "target_visible": bool(target_visible),
            "tracking_confidence_hint": round_float(memory.get("time_decayed_certainty"), 4),
            "tracking_method": tracking_method,
            "match_score_fixed": round_float(match_score_fixed, 4) if match_score_fixed is not None else None,
            "match_score_adaptive": round_float(match_score_adaptive, 4) if match_score_adaptive is not None else None,
            "raw_composite_score": round_float(raw_composite_score, 4) if raw_composite_score is not None else None,
            "danger_penalty": round_float(danger_penalty, 4),
            "composite_score": round_float(composite_score, 4) if composite_score is not None else None,
            "candidate_bbox_xyxy": candidate_bbox_xyxy,
            "selected_target_bbox_xyxy": candidate_bbox_xyxy if state in STAGE5_VISIBLE_STATES else None,
            "search_region_xyxy": search_region_xyxy,
            "predicted_center_xy": predicted_center_xy,
            "selected_center_xy": selected_center_xy,
            "scale_ratio_hint": round_float(scale_ratio_hint, 4) if scale_ratio_hint is not None else None,
            "motion_consistency_hint": round_float(motion_consistency_hint, 4) if motion_consistency_hint is not None else None,
            "appearance_similarity_hint": round_float(appearance_similarity_hint, 4) if appearance_similarity_hint is not None else None,
            "fixed_adaptive_gap": fixed_adaptive_gap,
            "best_rank_gap": drift_diag["best_rank_gap"],
            "drift_signal": drift_signal,
            "dangerous_scene": dangerous_scene,
            "dangerous_overlap": dangerous_overlap,
            "identity_ambiguity": identity_ambiguity,
            "goalmouth_crowding": goalmouth_crowding,
            "bbox_collapse": bbox_collapse,
            "hard_identity_risk": hard_identity_risk,
            "adaptive_update_allowed": adaptive_update_allowed,
            "adaptive_update_block_reason": adaptive_update_block_reason,
            "ambiguity_hold_count": int(memory.get("ambiguity_hold_count", 0)),
            "hard_identity_risk_count": int(memory.get("hard_identity_risk_count", 0)),
            "offscreen_edge_consistency_count": int(memory.get("offscreen_edge_consistency_count", 0)),
            "bbox_area_ratio_vs_recent_confident": bbox_area_ratio_vs_recent_confident,
            "bbox_aspect_ratio_vs_recent_confident": bbox_aspect_ratio_vs_recent_confident,
            "nearby_candidate_count": nearby_candidate_count,
            "nearby_high_score_candidate_count": nearby_high_score_candidate_count,
            "close_overlap_candidate_count": close_overlap_candidate_count,
            "relink_triggered": relink_triggered,
            "relink_confirmed": relink_confirmed,
            "local_mode_active": bool(memory.get("local_mode_active", False)),
            "offscreen_expected_edge": memory.get("offscreen_expected_edge"),
            "memory_snapshot_compact": stage5_compact_memory_snapshot(memory),
            "notes_or_reason": notes_or_reason,
        }
        records.append(record)

    return records


# ===== NOTEBOOK CELL 56 =====
# =========================================
# TIMELINE / MANIFEST / DEBUG VIDEO
# =========================================

def build_stage5_timeline_object(
    stage5_inputs: Dict[str, Any],
    video_metadata: Dict[str, Any],
    processing_plan: Dict[str, Any],
    records: List[Dict[str, Any]],
    warm_start_info: Dict[str, Any],
    cfg: Stage5Config
) -> Dict[str, Any]:
    records = annotate_records_with_trust(records)
    trust_report = build_stage5_trust_report(records)
    eval_metrics = evaluate_stage5_records(records)

    visible_scores = [
        float(r["composite_score"])
        for r in records
        if r["state"] in STAGE5_VISIBLE_STATES and r.get("composite_score") is not None
    ]

    summary = {
        "processed_frame_count": len(records),
        "visible_frame_count": sum(1 for r in records if r["state"] == "visible"),
        "weak_visible_hold_frame_count": sum(1 for r in records if r["state"] == "weak_visible_hold"),
        "lost_frame_count": sum(1 for r in records if r["state"] == "lost"),
        "reacquire_pending_frame_count": sum(1 for r in records if r["state"] == "reacquire_pending"),
        "offscreen_frame_count": sum(1 for r in records if r["state"] in STAGE5_OFFSCREEN_STATES),
        "relinked_frame_count": sum(1 for r in records if r["state"] == "relinked"),
        "manual_relock_needed_frame_count": sum(1 for r in records if r["state"] == "manual_relock_needed"),
        "drift_signal_frame_count": sum(1 for r in records if bool(r.get("drift_signal"))),
        "adaptive_update_allowed_frame_count": sum(1 for r in records if bool(r.get("adaptive_update_allowed"))),
        "longest_visible_run": stage5_longest_run(records, STAGE5_VISIBLE_STATES),
        "longest_lost_run": stage5_longest_run(records, {"lost", "reacquire_pending", "manual_relock_needed"} | STAGE5_OFFSCREEN_STATES),
        "average_visible_score": round_float(float(np.mean(visible_scores)), 4) if visible_scores else None,
        "selection_frame_index": int(stage5_inputs["initial_target_localization"]["working_video_selection_frame_index"]),
        "processing_start_frame_index": processing_plan["processing_start_frame_index"],
        "processing_end_frame_index": processing_plan["processing_end_frame_index"],
    }

    localization = stage5_inputs["initial_target_localization"]

    return {
        "schema_version": "1.1",
        "stage": "stage_5_persistent_target_timeline",
        "stage_version": "1.1",
        "created_at_utc": current_utc_iso(),
        "timeline_ready": True,

        "source_context": {
            "working_video_path": localization["working_video_path"],
            "working_video_type": localization["working_video_type"],
            "stage3_manifest_path": str(stage5_inputs["stage3_manifest_path"]),
            "stage4_manifest_path": str(stage5_inputs["stage4_manifest_path"]) if stage5_inputs["stage4_manifest_path"] is not None else None,
            "stage4_warm_start_available": bool(stage5_inputs["stage4_available"]),
            "warm_start_mode": warm_start_info["diagnostics"]["mode"],
        },

        "seed_context": {
            "anchor_seed_type": localization["anchor_seed_type"],
            "selection_frame_index": int(localization["working_video_selection_frame_index"]),
            "selection_frame_time_sec": localization["selection_frame_time_sec"],
            "initial_target_region_xyxy": localization["initial_target_region_xyxy"],
            "initial_search_region_xyxy": localization["initial_search_region_xyxy"],
            "localization_method": localization["localization_method"],
            "localization_confidence_hint": localization["localization_confidence_hint"],
        },

        "config_snapshot": asdict(cfg),
        "video_metadata": video_metadata,
        "warm_start_diagnostics": warm_start_info["diagnostics"],
        "summary": summary,
        "quality_summary": trust_report["quality_summary"],
        "trust_spans": trust_report["trust_spans"],
        "clip_candidates": trust_report["clip_candidates"],
        "eval_metrics": eval_metrics,
        "records": records,
    }


def render_stage5_debug_video(
    video_path: Path,
    records: List[Dict[str, Any]],
    output_video_path: Path,
    debug_fps: float,
) -> None:
    if not records:
        return

    ensure_dir(output_video_path.parent)

    first_frame_info = read_video_frame_at_index(video_path, int(records[0]["frame_index"]))
    h, w = first_frame_info["frame_bgr"].shape[:2]

    writer = cv2.VideoWriter(
        str(output_video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(debug_fps),
        (int(w), int(h)),
    )

    for record in records:
        frame_info = read_video_frame_at_index(video_path, int(record["frame_index"]))
        frame_bgr = frame_info["frame_bgr"].copy()

        search_region = record.get("search_region_xyxy")
        selected_bbox = record.get("selected_target_bbox_xyxy")
        candidate_bbox = record.get("candidate_bbox_xyxy")
        predicted_center = record.get("predicted_center_xy")
        selected_center = record.get("selected_center_xy")

        if search_region is not None:
            draw_bbox(frame_bgr, search_region, color=(255, 180, 60), thickness=1)

        if candidate_bbox is not None:
            draw_bbox(frame_bgr, candidate_bbox, color=(80, 180, 255), thickness=2)

        if selected_bbox is not None:
            draw_bbox(frame_bgr, selected_bbox, color=(50, 255, 80), thickness=3)

        if predicted_center is not None:
            draw_center(frame_bgr, predicted_center, color=(0, 255, 255), radius=4)

        if selected_center is not None:
            draw_center(frame_bgr, selected_center, color=(0, 255, 0), radius=4)

        text_lines = [
    f"frame={record.get('frame_index')} time={round_float(record.get('frame_time_sec'), 2)}",
    f"state={record.get('state')} conf={record.get('tracking_confidence_hint')} local={record.get('local_mode_active')}",
    f"fixed={record.get('match_score_fixed')} adaptive={record.get('match_score_adaptive')} raw={record.get('raw_composite_score')} comp={record.get('composite_score')}",
    f"danger={record.get('dangerous_scene')} hard_risk={record.get('hard_identity_risk')} overlap={record.get('dangerous_overlap')}",
    f"amb={record.get('identity_ambiguity')} crowd={record.get('goalmouth_crowding')} collapse={record.get('bbox_collapse')}",
    f"nearby={record.get('nearby_candidate_count')} rank_gap={record.get('best_rank_gap')} drift={record.get('drift_signal')}",
    f"upd={record.get('adaptive_update_allowed')} reason={record.get('adaptive_update_block_reason')}",
]

        y = 24
        for line in text_lines:
            cv2.putText(
                frame_bgr,
                str(line),
                (12, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame_bgr,
                str(line),
                (12, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (20, 20, 20),
                1,
                cv2.LINE_AA,
            )
            y += 22

        writer.write(frame_bgr)

    writer.release()


# ===== NOTEBOOK CELL 57 =====
# =========================================
# RUNNER
# =========================================

def run_stage_5(
    cfg: Stage5Config,
    stage5_inputs: Dict[str, Any],
    stage5_paths: Dict[str, Path]
) -> Dict[str, Any]:
    cfg = apply_stage5_tuning_profile(cfg, DEFAULT_STAGE5_TUNING_PROFILE)
    localization = stage5_inputs["initial_target_localization"]
    working_video_path = stage5_inputs["working_video_path"]

    fixed_template_bgr = load_image_bgr(stage5_inputs["initial_target_crop_path"])

    video_metadata = get_video_metadata(working_video_path)
    frame_count = int(video_metadata["frame_count"])
    selection_frame_index = int(localization["working_video_selection_frame_index"])

    warm_start_info = stage5_pick_warm_start_records(stage5_inputs, selection_frame_index)

    processing_plan = build_stage5_processing_ranges(
        selection_frame_index=selection_frame_index,
        frame_count=frame_count,
        warm_start_info=warm_start_info,
        cfg=cfg,
    )

    embedded_records = dict(warm_start_info["embedded_records"])

    forward_memory = stage5_initialize_memory(localization, fixed_template_bgr, cfg)
    stage5_bootstrap_memory_from_records(
        memory=forward_memory,
        video_path=working_video_path,
        warm_records=warm_start_info["forward_records"],
        cfg=cfg,
    )
    forward_records = track_stage5_direction(
        video_path=working_video_path,
        frame_indices=processing_plan["forward_indices"],
        memory=forward_memory,
        cfg=cfg,
    )

    backward_memory = stage5_initialize_memory(localization, fixed_template_bgr, cfg)
    stage5_bootstrap_memory_from_records(
        memory=backward_memory,
        video_path=working_video_path,
        warm_records=warm_start_info["backward_records"],
        cfg=cfg,
    )
    backward_records = track_stage5_direction(
        video_path=working_video_path,
        frame_indices=processing_plan["backward_indices"],
        memory=backward_memory,
        cfg=cfg,
    )

    for record in forward_records + backward_records:
        embedded_records[int(record["frame_index"])] = record

    ordered_records = [
        embedded_records[idx]
        for idx in sorted(embedded_records.keys())
        if processing_plan["processing_start_frame_index"] <= idx <= processing_plan["processing_end_frame_index"]
    ]

    timeline = build_stage5_timeline_object(
        stage5_inputs=stage5_inputs,
        video_metadata=video_metadata,
        processing_plan=processing_plan,
        records=ordered_records,
        warm_start_info=warm_start_info,
        cfg=cfg,
    )

    trust_report = {
        "schema_version": "1.0",
        "stage": "stage_5_trust_outputs",
        "created_at_utc": current_utc_iso(),
        "quality_summary": timeline.get("quality_summary", {}),
        "trust_spans": timeline.get("trust_spans", []),
        "clip_candidates": timeline.get("clip_candidates", []),
    }
    eval_metrics = {
        "schema_version": "1.0",
        "stage": "stage_5_eval_metrics",
        "created_at_utc": current_utc_iso(),
        **timeline.get("eval_metrics", {}),
    }
    stress_report = build_stage5_stress_report(ordered_records, eval_metrics=eval_metrics)
    eval_pack = build_eval_pack_spec()

    coach_outputs = build_coach_output_package(
        working_video_path=working_video_path,
        records=ordered_records,
        trust_report=trust_report,
        eval_metrics=eval_metrics,
        output_json_path=stage5_paths["stage5_coach_outputs_json"],
        coach_report_md_path=stage5_paths["stage5_coach_report_md"],
        export_clips_dir=stage5_paths["stage5_export_clips_dir"],
        max_clips=5,
    )

    activity_report = build_stage5_activity_report(ordered_records)
    player_card_inputs = build_player_card_inputs(
        trust_report=trust_report,
        eval_metrics=eval_metrics,
        coach_outputs=coach_outputs,
        activity_report=activity_report,
    )
    player_outputs = build_player_output_package(
        trust_report=trust_report,
        eval_metrics=eval_metrics,
        coach_outputs=coach_outputs,
        activity_report=activity_report,
        player_card_inputs=player_card_inputs,
        output_json_path=stage5_paths["stage5_player_outputs_json"],
    )
    final_match_review_bundle = build_final_match_review_bundle(
        trust_report=trust_report,
        eval_metrics=eval_metrics,
        coach_outputs=coach_outputs,
        activity_report=activity_report,
        player_card_inputs=player_card_inputs,
        player_outputs=player_outputs,
        output_json_path=stage5_paths["stage5_final_bundle_json"],
        output_markdown_path=stage5_paths["stage5_final_bundle_md"],
    )
    model_result_bundle = build_model_result_bundle(
        trust_report=trust_report,
        eval_metrics=eval_metrics,
        coach_outputs=coach_outputs,
        activity_report=activity_report,
        player_card_inputs=player_card_inputs,
        stress_report=stress_report,
        eval_pack=eval_pack,
        output_json_path=stage5_paths["stage5_model_bundle_json"],
        output_markdown_path=stage5_paths["stage5_model_bundle_md"],
    )
    readiness_audit = build_model_readiness_audit(
        trust_report=trust_report,
        eval_metrics=eval_metrics,
        stress_report=stress_report,
        player_card_inputs=player_card_inputs,
        model_result_bundle=model_result_bundle,
        output_json_path=stage5_paths["stage5_readiness_audit_json"],
        output_markdown_path=stage5_paths["stage5_readiness_audit_md"],
    )

    source_fps = float(video_metadata["fps"] or 0.0)
    debug_video_fps = (
        source_fps
        if (cfg.debug_video_use_source_fps and source_fps > 0)
        else float(cfg.debug_video_fps_fallback)
    )

    if cfg.render_debug_video:
        render_stage5_debug_video(
            video_path=working_video_path,
            records=ordered_records,
            output_video_path=stage5_paths["stage5_debug_video"],
            debug_fps=debug_video_fps,
        )

    stage5_manifest = {
        "schema_version": "1.1",
        "stage": "stage_5_persistent_single_target_tracking",
        "created_at_utc": current_utc_iso(),
        "config": asdict(cfg),
        "policy_tuning_profile": DEFAULT_STAGE5_TUNING_PROFILE.name,
        "source_artifacts": {
            "stage3_manifest_path": str(stage5_inputs["stage3_manifest_path"]),
            "initial_target_localization_path": str(stage5_inputs["initial_target_localization_path"]),
            "initial_target_crop_path": str(stage5_inputs["initial_target_crop_path"]),
            "working_video_path": str(stage5_inputs["working_video_path"]),
            "stage4_manifest_path": str(stage5_inputs["stage4_manifest_path"]) if stage5_inputs["stage4_manifest_path"] is not None else None,
            "stage4_timeline_path": str(stage5_inputs["stage4_timeline_path"]) if stage5_inputs["stage4_timeline_path"] is not None else None,
        },
        "output_artifacts": {
            "stage5_persistent_target_timeline_json": str(stage5_paths["stage5_timeline_json"]),
            "stage5_manifest_json": str(stage5_paths["stage5_manifest_json"]),
            "stage5_trust_report_json": str(stage5_paths["stage5_trust_report_json"]),
            "stage5_eval_metrics_json": str(stage5_paths["stage5_eval_metrics_json"]),
            "stage5_coach_outputs_json": str(stage5_paths["stage5_coach_outputs_json"]),
            "stage5_activity_report_json": str(stage5_paths["stage5_activity_report_json"]),
            "stage5_player_card_inputs_json": str(stage5_paths["stage5_player_card_inputs_json"]),
            "stage5_player_outputs_json": str(stage5_paths["stage5_player_outputs_json"]),
            "stage5_final_bundle_json": str(stage5_paths["stage5_final_bundle_json"]),
            "stage5_final_bundle_md": str(stage5_paths["stage5_final_bundle_md"]),
            "stage5_model_bundle_json": str(stage5_paths["stage5_model_bundle_json"]),
            "stage5_model_bundle_md": str(stage5_paths["stage5_model_bundle_md"]),
            "stage5_readiness_audit_json": str(stage5_paths["stage5_readiness_audit_json"]),
            "stage5_readiness_audit_md": str(stage5_paths["stage5_readiness_audit_md"]),
            "stage5_final_model_package_json": str(stage5_paths["stage5_final_model_package_json"]),
            "stage5_final_model_package_md": str(stage5_paths["stage5_final_model_package_md"]),
            "stage5_stress_report_json": str(stage5_paths["stage5_stress_report_json"]),
            "stage5_eval_pack_json": str(stage5_paths["stage5_eval_pack_json"]),
            "stage5_coach_report_md": str(stage5_paths["stage5_coach_report_md"]),
            "stage5_export_clips_dir": str(stage5_paths["stage5_export_clips_dir"]),
            "stage5_persistent_tracking_debug_mp4": str(stage5_paths["stage5_debug_video"]),
        },
        "warm_start_diagnostics": warm_start_info["diagnostics"],
        "loader_diagnostics": stage5_inputs.get("loader_diagnostics", {}),
        "timeline_summary": timeline["summary"],
        "quality_summary": trust_report["quality_summary"],
        "eval_metrics": eval_metrics,
        "stress_summary": stress_report.get("stress_summary", {}),
        "activity_summary": activity_report.get("activity_summary", {}),
        "player_card_tier": player_card_inputs.get("card_tier"),
        "player_confidence_badge": (player_outputs.get("player_view") or {}).get("confidence_badge"),
        "bundle_kind": final_match_review_bundle.get("bundle_kind"),
        "primary_model_bundle_kind": model_result_bundle.get("bundle_kind"),
        "model_readiness_verdict": readiness_audit.get("verdict"),
        "model_readiness_score_0_100": readiness_audit.get("overall_score_0_100"),
        "readiness": {
            "stage_5_complete": True,
            "persistent_single_target_tracking_ready": True,
            "phase_detection_started": False,
            "clip_builder_started": True,
            "report_generation_started": True,
        },
    }

    final_model_package = build_final_model_package(
        model_result_bundle=model_result_bundle,
        readiness_audit=readiness_audit,
        stage5_manifest=stage5_manifest,
        output_json_path=stage5_paths["stage5_final_model_package_json"],
        output_markdown_path=stage5_paths["stage5_final_model_package_md"],
    )
    stage5_manifest["final_model_package_kind"] = final_model_package.get("artifact_kind")

    save_json(timeline, stage5_paths["stage5_timeline_json"])
    save_json(trust_report, stage5_paths["stage5_trust_report_json"])
    save_json(eval_metrics, stage5_paths["stage5_eval_metrics_json"])
    save_json(activity_report, stage5_paths["stage5_activity_report_json"])
    save_json(player_card_inputs, stage5_paths["stage5_player_card_inputs_json"])
    save_json(player_outputs, stage5_paths["stage5_player_outputs_json"])
    save_json(stress_report, stage5_paths["stage5_stress_report_json"])
    save_json(eval_pack, stage5_paths["stage5_eval_pack_json"])
    save_json(final_match_review_bundle, stage5_paths["stage5_final_bundle_json"])
    save_json(model_result_bundle, stage5_paths["stage5_model_bundle_json"])
    save_json(readiness_audit, stage5_paths["stage5_readiness_audit_json"])
    save_json(final_model_package, stage5_paths["stage5_final_model_package_json"])
    save_json(stage5_manifest, stage5_paths["stage5_manifest_json"])

    return {
        "stage5_timeline": timeline,
        "stage5_trust_report": trust_report,
        "stage5_eval_metrics": eval_metrics,
        "stage5_coach_outputs": coach_outputs,
        "stage5_activity_report": activity_report,
        "stage5_player_card_inputs": player_card_inputs,
        "stage5_player_outputs": player_outputs,
        "stage5_stress_report": stress_report,
        "stage5_eval_pack": eval_pack,
        "stage5_final_match_review_bundle": final_match_review_bundle,
        "stage5_model_result_bundle": model_result_bundle,
        "stage5_readiness_audit": readiness_audit,
        "stage5_final_model_package": final_model_package,
        "stage5_manifest": stage5_manifest,
        "warm_start_info": warm_start_info,
    }



# ===== MODULE: eval_runner.py =====

from typing import Any, Dict, List, Optional



def evaluate_stage5_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    records = annotate_records_with_trust(records)
    total = len(records)
    if total == 0:
        return {
            "processed_frame_count": 0,
            "visible_coverage_pct": None,
            "trusted_coverage_pct": None,
            "usable_coverage_pct": None,
            "uncertain_coverage_pct": None,
            "unusable_coverage_pct": None,
            "longest_trusted_run": 0,
            "longest_unusable_run": 0,
            "dangerous_scene_count": 0,
            "offscreen_entry_count": 0,
            "manual_relock_needed_count": 0,
        }

    visible_states = {"visible", "relinked", "weak_visible_hold"}
    visible_count = sum(1 for r in records if str(r.get("state") or "") in visible_states)
    trusted_count = sum(1 for r in records if r.get("trust_label") == "trusted")
    usable_count = sum(1 for r in records if r.get("trust_label") in {"trusted", "usable"})
    uncertain_count = sum(1 for r in records if r.get("trust_label") == "uncertain")
    unusable_count = sum(1 for r in records if r.get("trust_label") == "unusable")

    return {
        "processed_frame_count": total,
        "visible_coverage_pct": _pct(visible_count, total),
        "trusted_coverage_pct": _pct(trusted_count, total),
        "usable_coverage_pct": _pct(usable_count, total),
        "uncertain_coverage_pct": _pct(uncertain_count, total),
        "unusable_coverage_pct": _pct(unusable_count, total),
        "longest_trusted_run": _longest_label_run(records, "trusted"),
        "longest_unusable_run": _longest_label_run(records, "unusable"),
        "dangerous_scene_count": sum(1 for r in records if bool(r.get("dangerous_scene"))),
        "offscreen_entry_count": _count_state_entries(records, prefix="offscreen_"),
        "manual_relock_needed_count": _count_state_entries(records, exact="manual_relock_needed"),
    }


def _pct(n: int, total: int) -> Optional[float]:
    if total <= 0:
        return None
    return round_float(100.0 * float(n) / float(total), 2)


def _longest_label_run(records: List[Dict[str, Any]], label: str) -> int:
    best = 0
    cur = 0
    for r in records:
        if r.get("trust_label") == label:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return int(best)


def _count_state_entries(records: List[Dict[str, Any]], prefix: Optional[str] = None, exact: Optional[str] = None) -> int:
    count = 0
    prev_state = None
    for r in records:
        state = str(r.get("state") or "")
        hit = False
        if prefix is not None and state.startswith(prefix):
            hit = True
        if exact is not None and state == exact:
            hit = True
        if hit and state != prev_state:
            count += 1
        prev_state = state
    return int(count)



# ===== MODULE: config.py =====

__all__ = [
    "Stage1Config", "Stage2Config", "Stage3Config", "Stage4Config", "Stage5Config", "DEFAULT_STAGE5_CFG"
]



# ===== MODULE: state_machine.py =====

__all__ = [
    "STAGE5_VISIBLE_STATES", "STAGE5_HOLD_STATES", "STAGE5_REACQUIRE_STATES",
    "STAGE5_OFFSCREEN_STATES", "stage5_state_supports_detector_rescue", "stage5_infer_offscreen_edge"
]


# ===== RUNNER / CLI =====

def _load_selection_json(path: Path | str):
    path = Path(path)
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def do_stage1(args):
    cfg = Stage1Config(input_video_path=args.input_video, project_root=args.project_root, run_name=args.run_name)
    paths = build_run_paths(cfg)
    outputs = run_stage_1(cfg, paths)
    print(paths['stage1_manifest_json'])
    return outputs


def do_stage2(args):
    cfg = Stage2Config(stage1_manifest_path=args.stage1_manifest)
    artifacts = load_stage1_artifacts(Path(cfg.stage1_manifest_path))
    paths = build_stage2_output_paths(artifacts, cfg)
    selection = _load_selection_json(args.selection_json)
    outputs = run_stage_2(cfg, artifacts, paths, selection)
    print(paths['stage2_manifest_json'])
    return outputs


def do_stage3(args):
    cfg = Stage3Config(stage2_manifest_path=args.stage2_manifest)
    inputs = load_stage3_inputs(Path(cfg.stage2_manifest_path))
    paths = build_stage3_output_paths(inputs, cfg)
    outputs = run_stage_3(cfg, inputs, paths)
    print(paths['stage3_manifest_json'])
    return outputs


def do_stage4(args):
    cfg = Stage4Config(stage3_manifest_path=args.stage3_manifest)
    inputs = load_stage4_inputs(Path(cfg.stage3_manifest_path))
    paths = build_stage4_output_paths(inputs, cfg)
    outputs = run_stage_4(cfg, inputs, paths)
    print(paths['stage4_manifest_json'])
    return outputs


def do_stage5(args):
    cfg = Stage5Config(stage4_manifest_path=args.stage4_manifest, fallback_stage3_manifest_path=args.stage3_manifest)
    inputs = load_stage5_inputs(Path(cfg.stage4_manifest_path), Path(cfg.fallback_stage3_manifest_path))
    paths = build_stage5_output_paths(inputs, cfg)
    outputs = run_stage_5(cfg, inputs, paths)
    print(paths['stage5_manifest_json'])
    print(paths['stage5_final_model_package_json'])
    return outputs


def do_full(args):
    do_stage1(args)
    stage1_manifest = str(Path(args.project_root) / args.run_name / 'json' / 'stage1_manifest.json')
    args2 = argparse.Namespace(stage1_manifest=stage1_manifest, selection_json=args.selection_json)
    do_stage2(args2)
    stage2_manifest = str(Path(args.project_root) / args.run_name / 'json' / 'stage2_manifest.json')
    args3 = argparse.Namespace(stage2_manifest=stage2_manifest)
    do_stage3(args3)
    stage3_manifest = str(Path(args.project_root) / args.run_name / 'json' / 'stage3_manifest.json')
    args4 = argparse.Namespace(stage3_manifest=stage3_manifest)
    do_stage4(args4)
    stage4_manifest = str(Path(args.project_root) / args.run_name / 'json' / 'stage4_manifest.json')
    args5 = argparse.Namespace(stage4_manifest=stage4_manifest, stage3_manifest=stage3_manifest)
    do_stage5(args5)


def build_parser():
    import argparse

    p = argparse.ArgumentParser(description='Single-player football model pipeline runner')
    sub = p.add_subparsers(dest='command', required=True)

    p1 = sub.add_parser('stage1')
    p1.add_argument('--input_video', required=True)
    p1.add_argument('--project_root', default='./player_centric_analysis')
    p1.add_argument('--run_name', default='run_001')
    p1.set_defaults(func=do_stage1)

    p2 = sub.add_parser('stage2')
    p2.add_argument('--stage1_manifest', required=True)
    p2.add_argument('--selection_json', required=True)
    p2.set_defaults(func=do_stage2)

    p3 = sub.add_parser('stage3')
    p3.add_argument('--stage2_manifest', required=True)
    p3.set_defaults(func=do_stage3)

    p4 = sub.add_parser('stage4')
    p4.add_argument('--stage3_manifest', required=True)
    p4.set_defaults(func=do_stage4)

    p5 = sub.add_parser('stage5')
    p5.add_argument('--stage4_manifest', required=True)
    p5.add_argument('--stage3_manifest', required=True)
    p5.set_defaults(func=do_stage5)

    pf = sub.add_parser('full')
    pf.add_argument('--input_video', required=True)
    pf.add_argument('--selection_json', required=True)
    pf.add_argument('--project_root', default='./player_centric_analysis')
    pf.add_argument('--run_name', default='run_001')
    pf.set_defaults(func=do_full)

    return p


def main():
    import argparse

    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__' and globals().get('_DEFER_CLI_ENTRYPOINT_UNTIL_EOF', False):
    import argparse
    main()


# ===== PATCH: CANDIDATE_ID_AND_LAYERED_STAGE5_V2 =====
# Adds:
# 1) candidate-id driven selection on Stage 1 preview frame
# 2) Layer A memory-flow continuity proposals
# 3) Layer B detector-backed rescue via existing ROI detector
# 4) Layer C lightweight verifier / reranker
# 5) bbox-first selection flow (x,y no longer required from user)


@dataclass
class Stage1CandidateCatalogConfig:
    weights: str = "yolov8m.pt"
    conf: float = 0.20
    iou: float = 0.50
    max_candidates: int = 24
    min_box_area: int = 400
    overlay_name: str = "stage1_candidate_catalog_overlay.jpg"
    json_name: str = "stage1_candidate_catalog.json"


DEFAULT_STAGE1_CANDIDATE_CATALOG_CFG = Stage1CandidateCatalogConfig()


@dataclass
class Stage5LayeredPatchConfig:
    layer_a_max_corners: int = 32
    layer_a_quality_level: float = 0.01
    layer_a_min_distance: int = 5
    layer_a_min_points: int = 5
    layer_a_win_size: int = 21
    layer_a_max_level: int = 3
    layer_a_max_fb_error: float = 2.5
    layer_a_max_residual_px: float = 18.0
    layer_a_min_track_score: float = 0.18
    verifier_accept_threshold: float = 0.68
    verifier_uncertain_threshold: float = 0.48
    layered_raw_weight: float = 0.58
    layered_verifier_weight: float = 0.30
    layered_layer_a_weight: float = 0.12
    boots_weight_in_score: float = 0.10


DEFAULT_STAGE5_LAYERED_PATCH_CFG = Stage5LayeredPatchConfig()


_ORIG_collect_selection_via_prompt = collect_selection_via_prompt
_ORIG_normalize_user_selection = normalize_user_selection
_ORIG_run_stage_2 = run_stage_2
_ORIG_do_stage1 = do_stage1
_ORIG_do_full = do_full
_ORIG_build_parser = build_parser
_ORIG_stage5_initialize_memory = stage5_initialize_memory
_ORIG_stage5_bootstrap_memory_from_records = stage5_bootstrap_memory_from_records
_ORIG_stage5_generate_candidate_proposals = stage5_generate_candidate_proposals
_ORIG_stage5_score_candidate = stage5_score_candidate


def _stage2_json_root_from_stage1_artifacts(stage1_artifacts: Dict[str, Any]) -> Path:
    json_root = stage1_artifacts.get("json_root")
    if json_root is None:
        raise RuntimeError("stage1_artifacts missing json_root")
    return Path(json_root)


def _candidate_id_to_int(candidate_id: Any) -> Optional[int]:
    if candidate_id is None:
        return None
    s = str(candidate_id).strip()
    if not s:
        return None
    s = s.replace("candidate_", "")
    s = s.replace("candidate-", "")
    s = s.replace("ID", "")
    s = s.replace("id", "")
    s = s.replace(":", " ").replace("#", " ").strip()
    if s.isdigit():
        return int(s)
    digits = "".join(ch for ch in s if ch.isdigit())
    if digits:
        return int(digits)
    return None


def _candidate_catalog_paths(stage1_artifacts: Dict[str, Any], cfg: Stage1CandidateCatalogConfig = DEFAULT_STAGE1_CANDIDATE_CATALOG_CFG) -> Dict[str, Path]:
    json_root = _stage2_json_root_from_stage1_artifacts(stage1_artifacts)
    preview_root = Path(stage1_artifacts["preview_root"])
    return {
        "catalog_json": json_root / cfg.json_name,
        "overlay_image": preview_root / cfg.overlay_name,
    }


def _preview_candidate_source_image(stage1_artifacts: Dict[str, Any]) -> Path:
    return Path(stage1_artifacts["preview_image_path"])


def _detect_candidates_on_preview_image(
    preview_image_path: Path,
    cfg: Stage1CandidateCatalogConfig = DEFAULT_STAGE1_CANDIDATE_CATALOG_CFG,
) -> Dict[str, Any]:
    image_bgr = load_image_bgr(preview_image_path)
    model = _lazy_load_yolo(str(cfg.weights))
    if model is None:
        raise RuntimeError(
            f"Could not load detector weights '{cfg.weights}'. Install ultralytics or provide valid weights."
        )

    results = model.predict(
        source=image_bgr,
        conf=float(cfg.conf),
        iou=float(cfg.iou),
        verbose=False,
    )
    if not results:
        return {
            "preview_image_path": str(preview_image_path),
            "preview_width": int(image_bgr.shape[1]),
            "preview_height": int(image_bgr.shape[0]),
            "candidate_count": 0,
            "candidates": [],
        }

    raw_boxes = getattr(results[0], "boxes", None)
    candidates = []
    if raw_boxes is not None:
        cid = 1
        for box in raw_boxes:
            try:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()
            except Exception:
                continue

            if cls_id != 0:
                continue

            bbox = make_valid_bbox_xyxy_or_none(
                x1=int(round(x1)),
                y1=int(round(y1)),
                x2=int(round(x2)),
                y2=int(round(y2)),
                image_w=int(image_bgr.shape[1]),
                image_h=int(image_bgr.shape[0]),
            )
            if bbox is None:
                continue

            area = stage5_bbox_area(bbox)
            if area is None or float(area) < float(cfg.min_box_area):
                continue

            center_xy = bbox_center_xy(bbox)
            candidates.append({
                "candidate_id": int(cid),
                "candidate_key": f"candidate_{cid}",
                "bbox_xyxy": bbox,
                "center_xy": center_xy,
                "confidence": round_float(conf, 4),
                "area": int(area),
            })
            cid += 1

    candidates.sort(key=lambda x: (float(x.get("confidence") or 0.0), float(x.get("area") or 0.0)), reverse=True)
    if len(candidates) > int(cfg.max_candidates):
        candidates = candidates[: int(cfg.max_candidates)]

    # rewrite ids after sorting to keep overlay simple
    normalized = []
    for idx, c in enumerate(candidates, start=1):
        cc = dict(c)
        cc["candidate_id"] = int(idx)
        cc["candidate_key"] = f"candidate_{idx}"
        normalized.append(cc)

    return {
        "preview_image_path": str(preview_image_path),
        "preview_width": int(image_bgr.shape[1]),
        "preview_height": int(image_bgr.shape[0]),
        "candidate_count": len(normalized),
        "candidates": normalized,
    }


def _render_candidate_catalog_overlay(preview_image_path: Path, output_overlay_path: Path, catalog: Dict[str, Any]) -> None:
    image_bgr = load_image_bgr(preview_image_path).copy()
    for candidate in catalog.get("candidates", []):
        bbox = candidate.get("bbox_xyxy")
        if bbox is None:
            continue
        cid = candidate.get("candidate_id")
        conf = candidate.get("confidence")
        cv2.rectangle(
            image_bgr,
            (bbox["x1"], bbox["y1"]),
            (bbox["x2"], bbox["y2"]),
            (0, 255, 255),
            2,
        )
        label = f"ID {cid}"
        if conf is not None:
            label += f" | {float(conf):.2f}"
        cv2.putText(
            image_bgr,
            label,
            (bbox["x1"], max(18, bbox["y1"] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    ensure_dir(output_overlay_path.parent)
    ok = cv2.imwrite(str(output_overlay_path), image_bgr)
    if not ok:
        raise RuntimeError(f"Failed to save candidate overlay image: {output_overlay_path}")


def generate_stage1_candidate_catalog(
    stage1_manifest_path: Path,
    cfg: Stage1CandidateCatalogConfig = DEFAULT_STAGE1_CANDIDATE_CATALOG_CFG,
) -> Dict[str, Any]:
    stage1_artifacts = load_stage1_artifacts(Path(stage1_manifest_path))
    preview_image_path = _preview_candidate_source_image(stage1_artifacts)
    catalog = _detect_candidates_on_preview_image(preview_image_path, cfg=cfg)
    out_paths = _candidate_catalog_paths(stage1_artifacts, cfg=cfg)
    overlay_path = out_paths["overlay_image"]
    catalog_path = out_paths["catalog_json"]

    _render_candidate_catalog_overlay(preview_image_path, overlay_path, catalog)

    payload = {
        "schema_version": "2.0",
        "artifact_kind": "stage1_candidate_catalog",
        "created_at_utc": current_utc_iso(),
        "stage1_manifest_path": str(stage1_manifest_path),
        "preview_image_path": str(preview_image_path),
        "overlay_image_path": str(overlay_path),
        **catalog,
    }
    save_json(payload, catalog_path)
    return payload


def load_stage1_candidate_catalog_from_artifacts(stage1_artifacts: Dict[str, Any]) -> Dict[str, Any]:
    paths = _candidate_catalog_paths(stage1_artifacts)
    catalog_path = paths["catalog_json"]
    if not catalog_path.exists():
        raise FileNotFoundError(
            f"Stage 1 candidate catalog not found: {catalog_path}. Run stage1_candidates first or rerun stage1 with auto-catalog enabled."
        )
    return load_json(catalog_path)


def write_selection_json_from_candidate(
    stage1_manifest_path: Path,
    candidate_id: Any,
    output_json_path: Path,
    selected_team_hint: Optional[str] = None,
    selected_role_hint: Optional[str] = None,
    coach_notes: Optional[str] = None,
) -> Dict[str, Any]:
    stage1_artifacts = load_stage1_artifacts(Path(stage1_manifest_path))
    catalog = load_stage1_candidate_catalog_from_artifacts(stage1_artifacts)
    resolved = resolve_candidate_from_catalog(catalog, candidate_id)
    selection = {
        "schema_version": "2.1",
        "selection_mode": "candidate_id_or_bbox",
        "selected_candidate_id": int(resolved["candidate_id"]),
        "selected_target_id": str(resolved.get("candidate_key") or f"candidate_{resolved['candidate_id']}"),
        "selected_bbox_xyxy": resolved["bbox_xyxy"],
        "selected_point_xy": derive_point_from_bbox(resolved["bbox_xyxy"]),
        "selection_resolved_from_candidate_catalog": True,
        "selected_team_hint": normalize_optional_string(selected_team_hint),
        "selected_role_hint": normalize_optional_string(selected_role_hint),
        "coach_notes": normalize_optional_string(coach_notes) or "Selected by candidate id",
    }
    save_json(selection, Path(output_json_path))
    return selection


def resolve_candidate_from_catalog(catalog: Dict[str, Any], candidate_id: Any) -> Dict[str, Any]:
    cid_int = _candidate_id_to_int(candidate_id)
    candidates = catalog.get("candidates") or []
    for candidate in candidates:
        if cid_int is not None and int(candidate.get("candidate_id")) == int(cid_int):
            return candidate
        key = str(candidate.get("candidate_key") or "")
        if str(candidate_id).strip() == key:
            return candidate
    raise KeyError(f"Candidate id '{candidate_id}' not found in stage1 candidate catalog")


def _stage2_resolve_candidate_selection(user_selection: Dict[str, Any], stage1_artifacts: Dict[str, Any]) -> Dict[str, Any]:
    resolved = copy.deepcopy(user_selection or {})
    if resolved.get("selected_bbox_xyxy") is not None:
        return resolved

    selected_candidate_id = resolved.get("selected_candidate_id")
    if selected_candidate_id is None:
        selected_candidate_id = resolved.get("selected_target_id")
    if selected_candidate_id is None:
        return resolved

    catalog = load_stage1_candidate_catalog_from_artifacts(stage1_artifacts)
    candidate = resolve_candidate_from_catalog(catalog, selected_candidate_id)
    resolved["selected_candidate_id"] = int(candidate["candidate_id"])
    resolved["selected_target_id"] = str(candidate.get("candidate_key") or f"candidate_{candidate['candidate_id']}")
    resolved["selected_bbox_xyxy"] = candidate["bbox_xyxy"]
    if resolved.get("selected_point_xy") is None:
        resolved["selected_point_xy"] = derive_point_from_bbox(candidate["bbox_xyxy"])
    resolved.setdefault("coach_notes", "Resolved from stage1 candidate catalog")
    return resolved


def collect_selection_via_prompt(image_w: int, image_h: int) -> Dict[str, Any]:
    print("Manual target selection via prompt mode")
    print(f"Preview image size: {image_w}x{image_h}")
    print("x,y removed from user flow. Use candidate ID or bbox.")

    candidate_id = input("Candidate id (optional, press Enter to skip): ").strip()
    use_bbox = input("Provide bbox? (y/n): ").strip().lower() == "y"

    bbox = None
    if use_bbox:
        x1 = input("BBox x1: ").strip()
        y1 = input("BBox y1: ").strip()
        x2 = input("BBox x2: ").strip()
        y2 = input("BBox y2: ").strip()
        bbox = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}

    if not candidate_id and bbox is None:
        raise ValueError("Provide either selected_candidate_id or selected_bbox_xyxy.")

    team_hint = input("Team hint (optional): ").strip()
    role_hint = input("Role hint (optional): ").strip()
    coach_notes = input("Coach notes (optional): ").strip()

    return {
        "selection_mode": "candidate_id_or_bbox",
        "selected_candidate_id": normalize_optional_string(candidate_id),
        "selected_target_id": normalize_optional_string(candidate_id),
        "selected_bbox_xyxy": bbox,
        "selected_team_hint": normalize_optional_string(team_hint),
        "selected_role_hint": normalize_optional_string(role_hint),
        "coach_notes": normalize_optional_string(coach_notes),
    }


def normalize_user_selection(raw_selection: Dict[str, Any], image_w: int, image_h: int) -> Dict[str, Any]:
    raw_bbox = raw_selection.get("selected_bbox_xyxy")
    bbox_xyxy = validate_bbox_xyxy(raw_bbox, image_w, image_h) if raw_bbox is not None else None

    raw_point = raw_selection.get("selected_point_xy")
    if bbox_xyxy is not None:
        point_xy = derive_point_from_bbox(bbox_xyxy)
    elif raw_point is not None:
        point_xy = validate_point_xy(raw_point, image_w, image_h)
    else:
        raise ValueError("selection requires a bbox or a point. For recommended flow use selected_candidate_id + candidate catalog or selected_bbox_xyxy.")

    selection = {
        "selection_mode": normalize_optional_string(raw_selection.get("selection_mode")) or "candidate_id_or_bbox",
        "selected_point_xy": point_xy,
        "selected_bbox_xyxy": bbox_xyxy,
        "selected_team_hint": normalize_optional_string(raw_selection.get("selected_team_hint")),
        "selected_role_hint": normalize_optional_string(raw_selection.get("selected_role_hint")),
        "coach_notes": normalize_optional_string(raw_selection.get("coach_notes")),
        "selected_target_id": normalize_optional_string(raw_selection.get("selected_target_id")),
    }
    selected_candidate_id = raw_selection.get("selected_candidate_id")
    if selected_candidate_id is not None:
        selection["selected_candidate_id"] = _candidate_id_to_int(selected_candidate_id) or normalize_optional_string(selected_candidate_id)
    return selection


def save_preview_overlay(
    preview_image_path: Path,
    output_overlay_path: Path,
    selected_point_xy: Dict[str, int],
    selected_bbox_xyxy: Optional[Dict[str, int]]
) -> None:
    image = load_image_bgr(preview_image_path).copy()

    if selected_bbox_xyxy is not None:
        cv2.rectangle(
            image,
            (selected_bbox_xyxy["x1"], selected_bbox_xyxy["y1"]),
            (selected_bbox_xyxy["x2"], selected_bbox_xyxy["y2"]),
            (0, 255, 0),
            3
        )
        cv2.putText(
            image,
            "TARGET",
            (selected_bbox_xyxy["x1"], max(20, selected_bbox_xyxy["y1"] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    else:
        cv2.circle(image, (selected_point_xy["x"], selected_point_xy["y"]), 6, (0, 0, 255), -1)

    ensure_dir(output_overlay_path.parent)
    ok = cv2.imwrite(str(output_overlay_path), image)
    if not ok:
        raise RuntimeError(f"Failed to save preview overlay image: {output_overlay_path}")


def save_working_frame_overlay(
    working_video_path: Path,
    output_overlay_path: Path,
    working_video_selection_frame_index: int,
    selected_point_xy_working_video: Dict[str, int],
    selected_bbox_xyxy_working_video: Optional[Dict[str, int]]
) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(working_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open working video for verification: {working_video_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(working_video_selection_frame_index))
    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None:
        raise RuntimeError(
            f"Failed to read working video frame at index {working_video_selection_frame_index} from {working_video_path}"
        )

    image = frame.copy()
    if selected_bbox_xyxy_working_video is not None:
        cv2.rectangle(
            image,
            (selected_bbox_xyxy_working_video["x1"], selected_bbox_xyxy_working_video["y1"]),
            (selected_bbox_xyxy_working_video["x2"], selected_bbox_xyxy_working_video["y2"]),
            (0, 255, 0),
            3
        )
        cv2.putText(
            image,
            "TARGET",
            (selected_bbox_xyxy_working_video["x1"], max(20, selected_bbox_xyxy_working_video["y1"] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    else:
        cv2.circle(image, (selected_point_xy_working_video["x"], selected_point_xy_working_video["y"]), 6, (0, 0, 255), -1)

    cv2.putText(
        image,
        f"Working frame {working_video_selection_frame_index}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    ensure_dir(output_overlay_path.parent)
    ok = cv2.imwrite(str(output_overlay_path), image)
    if not ok:
        raise RuntimeError(f"Failed to save working-frame overlay image: {output_overlay_path}")

    h, w = image.shape[:2]
    return {
        "working_frame_overlay_image_path": str(output_overlay_path),
        "working_frame_index_used": int(working_video_selection_frame_index),
        "working_frame_width": int(w),
        "working_frame_height": int(h),
    }


def run_stage_2(
    cfg: Stage2Config,
    stage1_artifacts: Dict[str, Any],
    stage2_paths: Dict[str, Path],
    user_selection: Dict[str, Any]
) -> Dict[str, Any]:
    resolved_selection = _stage2_resolve_candidate_selection(user_selection, stage1_artifacts)
    return _ORIG_run_stage_2(cfg, stage1_artifacts, stage2_paths, resolved_selection)


# ---------- Stage 5 layered tracking helpers ----------

def stage5_extract_boots_crop(candidate_crop_bgr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if candidate_crop_bgr is None or getattr(candidate_crop_bgr, "size", 0) == 0:
        return None
    h, w = candidate_crop_bgr.shape[:2]
    if h < 12 or w < 8:
        return None
    y1 = int(round(h * 0.70))
    x_margin = int(round(w * 0.10))
    x1 = max(0, x_margin)
    x2 = max(x1 + 1, min(w, w - x_margin))
    crop = candidate_crop_bgr[y1:h, x1:x2]
    if crop is None or crop.size == 0:
        return None
    return crop


def stage5_build_boots_signature(candidate_crop_bgr: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
    boots_bgr = stage5_extract_boots_crop(candidate_crop_bgr)
    if boots_bgr is None:
        return None
    hsv = cv2.cvtColor(boots_bgr, cv2.COLOR_BGR2HSV)
    mask = _mask_non_grass_hsv(hsv, DEFAULT_TEAM_COLOR_CFG)
    if int(mask.sum()) < 8:
        mask = None
    hist = cv2.calcHist([hsv], [0, 1], mask, [16, 8], [0, 180, 0, 256])
    if hist is None:
        return None
    hist = cv2.normalize(hist, None).flatten().astype(np.float32)
    norm = float(np.linalg.norm(hist))
    if norm <= 1e-9:
        return None
    hist = (hist / norm).astype(np.float32)
    return {
        "hist": hist,
        "pixel_count": int(mask.sum()) if mask is not None else int(hsv.shape[0] * hsv.shape[1]),
    }


def stage5_compare_boots_signature(a: Optional[Dict[str, Any]], b: Optional[Dict[str, Any]]) -> Optional[float]:
    if a is None or b is None:
        return None
    ah = a.get("hist")
    bh = b.get("hist")
    if ah is None or bh is None:
        return None
    ah = np.asarray(ah, dtype=np.float32).reshape(-1)
    bh = np.asarray(bh, dtype=np.float32).reshape(-1)
    if ah.shape != bh.shape:
        return None
    sim = float(np.dot(ah, bh))
    sim = max(-1.0, min(1.0, sim))
    return (sim + 1.0) / 2.0


def stage5_boots_similarity_from_memory(candidate_crop_bgr: Optional[np.ndarray], memory: Dict[str, Any]) -> Optional[float]:
    cand = stage5_build_boots_signature(candidate_crop_bgr)
    if cand is None:
        return None
    scores: List[float] = []
    fixed = memory.get("fixed_boots_signature")
    s = stage5_compare_boots_signature(cand, fixed)
    if s is not None:
        scores.append(float(s))
    for entry in list(memory.get("adaptive_boots_bank", []))[:8]:
        s = stage5_compare_boots_signature(cand, entry)
        if s is not None:
            scores.append(float(s))
    if not scores:
        return None
    scores.sort(reverse=True)
    topk = scores[:3]
    return stage5_clamp01(float(np.mean(topk)))


def stage5_push_boots_signature(memory: Dict[str, Any], signature: Optional[Dict[str, Any]], cfg: Stage5Config) -> None:
    if signature is None:
        return
    bank: deque = memory.get("adaptive_boots_bank")
    if bank is None:
        bank = deque(maxlen=int(getattr(cfg, "identity_bank_size", 20)))
        memory["adaptive_boots_bank"] = bank
    bank.appendleft(signature)


def stage5_layer_a_memory_proposal(
    frame_bgr,
    memory: Dict[str, Any],
    cfg: Stage5Config,
    patch_cfg: Stage5LayeredPatchConfig = DEFAULT_STAGE5_LAYERED_PATCH_CFG,
) -> Optional[Dict[str, Any]]:
    prev_gray = memory.get("layer_a_prev_gray")
    ref_bbox = memory.get("last_selected_bbox_xyxy") or memory.get("last_confident_bbox_xyxy")
    if prev_gray is None or ref_bbox is None:
        return None

    curr_gray = prepare_match_gray(frame_bgr)
    if curr_gray is None:
        return None

    mask = np.zeros_like(prev_gray)
    x1, y1, x2, y2 = ref_bbox["x1"], ref_bbox["y1"], ref_bbox["x2"], ref_bbox["y2"]
    if x2 <= x1 or y2 <= y1:
        return None
    cv2.rectangle(mask, (x1, y1), (x2, y2), 255, thickness=-1)

    pts0 = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=int(patch_cfg.layer_a_max_corners),
        qualityLevel=float(patch_cfg.layer_a_quality_level),
        minDistance=float(patch_cfg.layer_a_min_distance),
        mask=mask,
    )
    if pts0 is None or len(pts0) < int(patch_cfg.layer_a_min_points):
        return None

    lk_params = dict(
        winSize=(int(patch_cfg.layer_a_win_size), int(patch_cfg.layer_a_win_size)),
        maxLevel=int(patch_cfg.layer_a_max_level),
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )

    pts1, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts0, None, **lk_params)
    if pts1 is None or st is None:
        return None

    pts0_back, st_back, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, pts1, None, **lk_params)
    if pts0_back is None or st_back is None:
        return None

    good_old = []
    good_new = []
    fb_errors = []
    residuals = []

    for p0, p1, ok1, p0b, okb in zip(pts0.reshape(-1, 2), pts1.reshape(-1, 2), st.reshape(-1), pts0_back.reshape(-1, 2), st_back.reshape(-1)):
        if int(ok1) != 1 or int(okb) != 1:
            continue
        fb = float(np.linalg.norm(p0 - p0b))
        if fb > float(patch_cfg.layer_a_max_fb_error):
            continue
        good_old.append(p0)
        good_new.append(p1)
        fb_errors.append(fb)
        residuals.append(float(np.linalg.norm(p1 - p0)))

    if len(good_old) < int(patch_cfg.layer_a_min_points):
        return None

    good_old = np.asarray(good_old, dtype=np.float32)
    good_new = np.asarray(good_new, dtype=np.float32)
    delta = good_new - good_old
    dx = float(np.median(delta[:, 0]))
    dy = float(np.median(delta[:, 1]))

    median_residual = float(np.median(np.linalg.norm(delta - np.array([[dx, dy]], dtype=np.float32), axis=1)))
    if median_residual > float(patch_cfg.layer_a_max_residual_px):
        return None

    candidate_bbox = make_valid_bbox_xyxy_or_none(
        x1=int(round(ref_bbox["x1"] + dx)),
        y1=int(round(ref_bbox["y1"] + dy)),
        x2=int(round(ref_bbox["x2"] + dx)),
        y2=int(round(ref_bbox["y2"] + dy)),
        image_w=int(frame_bgr.shape[1]),
        image_h=int(frame_bgr.shape[0]),
    )
    if candidate_bbox is None:
        return None

    point_ratio = float(len(good_old)) / max(1.0, float(len(pts0)))
    residual_score = stage5_clamp01(1.0 - median_residual / max(8.0, float(stage5_bbox_diag(ref_bbox) * 0.25)))
    fb_score = stage5_clamp01(1.0 - (float(np.median(fb_errors)) / max(1e-6, float(patch_cfg.layer_a_max_fb_error))))
    track_score = stage5_clamp01(0.45 * point_ratio + 0.30 * residual_score + 0.25 * fb_score)
    if track_score < float(patch_cfg.layer_a_min_track_score):
        return None

    return {
        "proposal_source": "layer_a_memory_flow",
        "proposal_layer": "A",
        "proposal_template_scale": None,
        "proposal_raw_match_score": round_float(track_score, 4),
        "layer_a_track_score": round_float(track_score, 4),
        "layer_a_point_count": int(len(good_old)),
        "candidate_bbox_xyxy": candidate_bbox,
        "candidate_center_xy": bbox_center_xy(candidate_bbox),
    }


def stage5_initialize_memory(
    localization: Dict[str, Any],
    fixed_template_bgr,
    cfg: Stage5Config
) -> Dict[str, Any]:
    memory = _ORIG_stage5_initialize_memory(localization, fixed_template_bgr, cfg)
    memory.setdefault("layer_a_prev_gray", None)
    memory.setdefault("layer_a_last_bbox_xyxy", copy.deepcopy(memory.get("last_selected_bbox_xyxy")))
    memory.setdefault("layer_a_last_quality", None)
    memory.setdefault("layer_a_flow_fail_count", 0)
    memory.setdefault("adaptive_boots_bank", deque(maxlen=int(getattr(cfg, "identity_bank_size", 20))))
    memory.setdefault("fixed_boots_signature", stage5_build_boots_signature(fixed_template_bgr))
    memory.setdefault("candidate_id_memory", localization.get("selected_target_id"))
    return memory


def stage5_bootstrap_memory_from_records(
    memory: Dict[str, Any],
    video_path: Path,
    warm_records: List[Dict[str, Any]],
    cfg: Stage5Config
) -> Dict[str, Any]:
    out = _ORIG_stage5_bootstrap_memory_from_records(memory, video_path, warm_records, cfg)

    safe_records: List[Dict[str, Any]] = []
    for record in warm_records or []:
        bbox_xyxy = record.get("selected_target_bbox_xyxy") or record.get("target_bbox_xyxy")
        state = str(record.get("state") or "")
        if bbox_xyxy is None:
            continue
        if state not in {"visible", "relinked"}:
            continue
        score_hint = record.get("composite_score")
        if score_hint is None:
            score_hint = record.get("match_score")
        try:
            score_ok = score_hint is not None and float(score_hint) >= float(getattr(cfg, "warm_start_min_score_for_template", 0.55))
        except Exception:
            score_ok = False
        if not score_ok:
            continue
        safe_records.append(record)

    safe_records = safe_records[-max(1, int(min(len(safe_records), 6))):]
    last_safe_bbox = None
    last_safe_gray = None

    for record in safe_records:
        try:
            frame_index = int(record["frame_index"])
            frame_info = read_video_frame_at_index(video_path, frame_index)
            frame_bgr = frame_info["frame_bgr"]
            bbox_xyxy = record.get("selected_target_bbox_xyxy") or record.get("target_bbox_xyxy")
            if bbox_xyxy is None:
                continue
            crop_bgr = crop_bbox_from_frame(frame_bgr, bbox_xyxy)
            if crop_bgr is None or getattr(crop_bgr, "size", 0) == 0:
                continue

            score_hint = record.get("composite_score")
            if score_hint is None:
                score_hint = record.get("match_score")
            if score_hint is None:
                score_hint = 0.7

            stage5_push_identity_entry(
                memory,
                make_identity_entry(
                    crop_bgr=crop_bgr,
                    source_label="warm_start_identity",
                    score_hint=score_hint,
                    cfg=STAGE5_IDENTITY_CFG,
                ),
                cfg,
            )
            stage5_push_boots_signature(memory, stage5_build_boots_signature(crop_bgr), cfg)
            last_safe_bbox = copy.deepcopy(bbox_xyxy)
            last_safe_gray = prepare_match_gray(frame_bgr)
        except Exception:
            continue

    if last_safe_bbox is not None:
        memory["layer_a_last_bbox_xyxy"] = last_safe_bbox
    if last_safe_gray is not None:
        memory["layer_a_prev_gray"] = last_safe_gray
    return out


def stage5_generate_candidate_proposals(
    frame_bgr,
    search_region_xyxy: Dict[str, int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> List[Dict[str, Any]]:
    proposals: List[Dict[str, Any]] = []
    layer_a_prop = stage5_layer_a_memory_proposal(frame_bgr=frame_bgr, memory=memory, cfg=cfg)
    if layer_a_prop is not None:
        proposals.append(layer_a_prop)

    base_proposals = _ORIG_stage5_generate_candidate_proposals(
        frame_bgr=frame_bgr,
        search_region_xyxy=search_region_xyxy,
        memory=memory,
        cfg=cfg,
    )
    proposals.extend(base_proposals)

    source_priority = {
        "layer_a_memory_flow": 4.0,
        "roi_detector": 3.0,
        "fixed_template": 2.0,
        "adaptive_template": 1.0,
    }
    proposals.sort(
        key=lambda p: (
            float(p.get("proposal_raw_match_score") or 0.0),
            float(source_priority.get(str(p.get("proposal_source")), 0.0)),
        ),
        reverse=True,
    )

    deduped: List[Dict[str, Any]] = []
    for proposal in proposals:
        bbox = proposal.get("candidate_bbox_xyxy")
        if bbox is None:
            continue
        keep = True
        for kept in deduped:
            if stage5_iou_xyxy(bbox, kept["candidate_bbox_xyxy"]) >= 0.80:
                keep = False
                break
        if keep:
            deduped.append(proposal)
        if len(deduped) >= max(10, int(getattr(cfg, "roi_detector_max_candidates", 8)) + 2):
            break

    return deduped


def stage5_score_candidate(
    frame_bgr,
    candidate_bbox_xyxy: Dict[str, int],
    predicted_center_xy: Dict[str, int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> Dict[str, Any]:
    scored = _ORIG_stage5_score_candidate(
        frame_bgr=frame_bgr,
        candidate_bbox_xyxy=candidate_bbox_xyxy,
        predicted_center_xy=predicted_center_xy,
        memory=memory,
        cfg=cfg,
    )
    candidate_crop_bgr = scored.get("candidate_crop_bgr")
    boots_similarity = stage5_boots_similarity_from_memory(candidate_crop_bgr, memory)
    raw_composite = stage5_float_or_none(scored.get("composite_score"))

    composite_terms = []
    composite_weights = []
    if raw_composite is not None:
        composite_terms.append(float(raw_composite))
        composite_weights.append(1.0 - float(DEFAULT_STAGE5_LAYERED_PATCH_CFG.boots_weight_in_score))
    if boots_similarity is not None:
        composite_terms.append(float(boots_similarity))
        composite_weights.append(float(DEFAULT_STAGE5_LAYERED_PATCH_CFG.boots_weight_in_score))

    composite_score = raw_composite
    if composite_terms:
        total_w = float(sum(composite_weights))
        composite_score = stage5_clamp01(float(sum(v * w for v, w in zip(composite_terms, composite_weights)) / total_w))

    scored["raw_composite_score_before_boots"] = round_float(raw_composite, 4) if raw_composite is not None else None
    scored["boots_similarity_hint"] = round_float(boots_similarity, 4) if boots_similarity is not None else None
    scored["composite_score"] = round_float(composite_score, 4) if composite_score is not None else None
    return scored


def stage5_lightweight_yesno_verifier(
    scored: Dict[str, Any],
    proposal: Dict[str, Any],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> Dict[str, Any]:
    identity = stage5_float_or_none(scored.get("identity_similarity_hint"))
    fixed = stage5_float_or_none(scored.get("match_score_fixed"))
    adaptive = stage5_float_or_none(scored.get("match_score_adaptive"))
    motion = stage5_float_or_none(scored.get("motion_consistency_hint"))
    team = stage5_float_or_none(scored.get("team_color_agreement"))
    boots = stage5_float_or_none(scored.get("boots_similarity_hint"))
    composite = stage5_float_or_none(scored.get("composite_score"))
    raw_match = stage5_float_or_none(proposal.get("proposal_raw_match_score"))
    layer_a_track_score = stage5_float_or_none(proposal.get("layer_a_track_score"))
    proposal_source = str(proposal.get("proposal_source") or "")

    logit = -1.30
    if identity is not None:
        logit += 3.40 * (float(identity) - 0.50)
    if fixed is not None:
        logit += 1.90 * (float(fixed) - 0.45)
    if adaptive is not None:
        logit += 1.10 * (float(adaptive) - 0.45)
    if motion is not None:
        logit += 1.70 * (float(motion) - 0.50)
    if team is not None:
        logit += 1.00 * (float(team) - 0.50)
    if boots is not None:
        logit += 0.90 * (float(boots) - 0.50)
    if composite is not None:
        logit += 1.40 * (float(composite) - 0.50)
    if raw_match is not None:
        logit += 0.70 * (float(raw_match) - 0.45)
    if layer_a_track_score is not None:
        logit += 0.80 * (float(layer_a_track_score) - 0.40)

    if proposal_source == "layer_a_memory_flow":
        logit += 0.18
    elif proposal_source == "roi_detector":
        logit += 0.08

    if team is not None and float(team) < 0.20:
        logit -= 1.10
    if boots is not None and identity is not None and float(boots) < 0.25 and float(identity) < 0.50:
        logit -= 0.60
    if motion is not None and float(motion) < 0.18:
        logit -= 0.75

    yes_prob = 1.0 / (1.0 + math.exp(-float(logit)))
    yes_prob = stage5_clamp01(yes_prob)

    if yes_prob >= float(DEFAULT_STAGE5_LAYERED_PATCH_CFG.verifier_accept_threshold):
        label = "accept"
    elif yes_prob >= float(DEFAULT_STAGE5_LAYERED_PATCH_CFG.verifier_uncertain_threshold):
        label = "uncertain"
    else:
        label = "reject"

    return {
        "yes_prob": round_float(yes_prob, 4),
        "label": label,
    }


def stage5_select_best_candidate(
    frame_bgr,
    search_region_xyxy: Dict[str, int],
    predicted_center_xy: Dict[str, int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> Optional[Dict[str, Any]]:
    proposals = stage5_generate_candidate_proposals(
        frame_bgr=frame_bgr,
        search_region_xyxy=search_region_xyxy,
        memory=memory,
        cfg=cfg,
    )

    ranked_candidates = []
    state = str(memory.get("state", "visible"))
    local_mode_active = bool(memory.get("local_mode_active", False))
    prefer_anchor_stability = bool(local_mode_active or stage5_state_supports_detector_rescue(state))

    for proposal in proposals:
        candidate_bbox_xyxy = proposal["candidate_bbox_xyxy"]
        scored = stage5_score_candidate(
            frame_bgr=frame_bgr,
            candidate_bbox_xyxy=candidate_bbox_xyxy,
            predicted_center_xy=predicted_center_xy,
            memory=memory,
            cfg=cfg,
        )

        raw_composite = stage5_float_or_none(scored.get("composite_score"))
        verifier = stage5_lightweight_yesno_verifier(scored=scored, proposal=proposal, memory=memory, cfg=cfg)
        verifier_score = stage5_float_or_none(verifier.get("yes_prob"))
        layer_a_track_score = stage5_float_or_none(proposal.get("layer_a_track_score"))

        final_terms = []
        final_weights = []
        if raw_composite is not None:
            final_terms.append(float(raw_composite))
            final_weights.append(float(DEFAULT_STAGE5_LAYERED_PATCH_CFG.layered_raw_weight))
        if verifier_score is not None:
            final_terms.append(float(verifier_score))
            final_weights.append(float(DEFAULT_STAGE5_LAYERED_PATCH_CFG.layered_verifier_weight))
        if layer_a_track_score is not None:
            final_terms.append(float(layer_a_track_score))
            final_weights.append(float(DEFAULT_STAGE5_LAYERED_PATCH_CFG.layered_layer_a_weight))

        composite_score = None
        if final_terms:
            total_w = float(sum(final_weights))
            composite_score = stage5_clamp01(float(sum(v * w for v, w in zip(final_terms, final_weights)) / total_w))

        if verifier.get("label") == "reject" and composite_score is not None:
            composite_score = min(composite_score, 0.42)
        if verifier.get("label") == "accept" and composite_score is not None:
            identity_score_tmp = stage5_float_or_none(scored.get("identity_similarity_hint"))
            if identity_score_tmp is not None and float(identity_score_tmp) >= 0.68:
                composite_score = stage5_clamp01(float(composite_score) + 0.03)

        fixed_score = stage5_float_or_none(scored.get("match_score_fixed"))
        identity_score = stage5_float_or_none(scored.get("identity_similarity_hint"))
        motion_score = stage5_float_or_none(scored.get("motion_consistency_hint"))

        if prefer_anchor_stability:
            rank_tuple = (
                verifier_score if verifier_score is not None else -1.0,
                identity_score if identity_score is not None else -1.0,
                composite_score if composite_score is not None else -1.0,
                fixed_score if fixed_score is not None else -1.0,
                motion_score if motion_score is not None else -1.0,
                1.0 if proposal.get("proposal_source") == "layer_a_memory_flow" else 0.0,
            )
        else:
            rank_tuple = (
                composite_score if composite_score is not None else -1.0,
                verifier_score if verifier_score is not None else -1.0,
                identity_score if identity_score is not None else -1.0,
                fixed_score if fixed_score is not None else -1.0,
                motion_score if motion_score is not None else -1.0,
                1.0 if proposal.get("proposal_source") == "layer_a_memory_flow" else 0.0,
            )

        candidate_result = {
            "candidate_bbox_xyxy": candidate_bbox_xyxy,
            "proposal_source": proposal.get("proposal_source"),
            "proposal_layer": proposal.get("proposal_layer") or ("B" if proposal.get("proposal_source") == "roi_detector" else "legacy"),
            "proposal_template_scale": proposal.get("proposal_template_scale"),
            "proposal_raw_match_score": proposal.get("proposal_raw_match_score"),
            "layer_a_track_score": proposal.get("layer_a_track_score"),
            "layer_a_point_count": proposal.get("layer_a_point_count"),
            **scored,
            "raw_composite_score_after_scoring": scored.get("composite_score"),
            "verifier_score": verifier.get("yes_prob"),
            "verifier_label": verifier.get("label"),
            "composite_score": round_float(composite_score, 4) if composite_score is not None else None,
            "_rank_tuple": rank_tuple,
        }
        ranked_candidates.append(candidate_result)

    if not ranked_candidates:
        return None

    ranked_candidates.sort(key=lambda x: x["_rank_tuple"], reverse=True)
    best = ranked_candidates[0]

    best_bbox = best["candidate_bbox_xyxy"]
    best_center = bbox_center_xy(best_bbox)
    best_composite = stage5_float_or_none(best.get("composite_score"))

    ref_bbox = memory.get("last_confident_bbox_xyxy") or memory.get("last_selected_bbox_xyxy")
    ref_diag = max(24.0, stage5_bbox_diag(ref_bbox))
    nearby_dist_threshold = ref_diag * float(cfg.dangerous_nearby_center_dist_bbox_diag)

    nearby_candidate_count = 0
    nearby_high_score_candidate_count = 0
    close_overlap_candidate_count = 0

    second_best_composite_score = None
    if len(ranked_candidates) >= 2:
        second_best_composite_score = stage5_float_or_none(ranked_candidates[1].get("composite_score"))

    best_rank_gap = None
    if best_composite is not None and second_best_composite_score is not None:
        best_rank_gap = float(best_composite - second_best_composite_score)

    for other in ranked_candidates[1:]:
        other_bbox = other["candidate_bbox_xyxy"]
        other_center = bbox_center_xy(other_bbox)
        center_dist = stage5_center_distance_xy(best_center, other_center)
        iou_with_best = stage5_iou_xyxy(best_bbox, other_bbox)
        is_nearby = bool(
            (center_dist is not None and center_dist <= nearby_dist_threshold)
            or iou_with_best >= float(cfg.dangerous_overlap_iou_threshold)
        )
        if not is_nearby:
            continue
        nearby_candidate_count += 1
        if iou_with_best >= float(cfg.dangerous_overlap_iou_threshold):
            close_overlap_candidate_count += 1

        other_composite = stage5_float_or_none(other.get("composite_score"))
        if best_composite is not None and other_composite is not None and (best_composite - other_composite) <= float(cfg.dangerous_nearby_score_delta_max):
            nearby_high_score_candidate_count += 1

    best.update({
        "proposal_count": len(ranked_candidates),
        "second_best_composite_score": round_float(second_best_composite_score, 4) if second_best_composite_score is not None else None,
        "best_rank_gap": round_float(best_rank_gap, 4) if best_rank_gap is not None else None,
        "nearby_candidate_count": int(nearby_candidate_count),
        "nearby_high_score_candidate_count": int(nearby_high_score_candidate_count),
        "close_overlap_candidate_count": int(close_overlap_candidate_count),
    })
    best.pop("_rank_tuple", None)
    return best


def track_stage5_direction(
    video_path: Path,
    frame_indices: List[int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []

    for frame_index in frame_indices:
        frame_info = read_video_frame_at_index(video_path, int(frame_index))
        frame_bgr = frame_info["frame_bgr"]
        frame_gray = prepare_match_gray(frame_bgr)
        frame_time_sec = round_float(frame_info.get("frame_time_sec"), 4)

        search_region_xyxy, predicted_center_xy = stage5_build_search_region(
            frame_bgr=frame_bgr,
            memory=memory,
            cfg=cfg,
        )

        candidate_result = stage5_select_best_candidate(
            frame_bgr=frame_bgr,
            search_region_xyxy=search_region_xyxy,
            predicted_center_xy=predicted_center_xy,
            memory=memory,
            cfg=cfg,
        )

        candidate_bbox_xyxy = candidate_result["candidate_bbox_xyxy"] if candidate_result is not None else None
        match_score_fixed = stage5_float_or_none(candidate_result.get("match_score_fixed")) if candidate_result is not None else None
        match_score_adaptive = stage5_float_or_none(candidate_result.get("match_score_adaptive")) if candidate_result is not None else None
        raw_composite_score = stage5_float_or_none(candidate_result.get("composite_score")) if candidate_result is not None else None
        scale_ratio_hint = stage5_float_or_none(candidate_result.get("scale_ratio_hint")) if candidate_result is not None else None
        motion_consistency_hint = stage5_float_or_none(candidate_result.get("motion_consistency_hint")) if candidate_result is not None else None
        appearance_similarity_hint = stage5_float_or_none(candidate_result.get("appearance_similarity_hint")) if candidate_result is not None else None
        identity_similarity_hint = stage5_float_or_none(candidate_result.get("identity_similarity_hint")) if candidate_result is not None else None
        team_color_agreement = stage5_float_or_none(candidate_result.get("team_color_agreement")) if candidate_result is not None else None
        role_side_prior = stage5_float_or_none(candidate_result.get("role_side_prior")) if candidate_result is not None else None
        boots_similarity_hint = stage5_float_or_none(candidate_result.get("boots_similarity_hint")) if candidate_result is not None else None
        verifier_score = stage5_float_or_none(candidate_result.get("verifier_score")) if candidate_result is not None else None
        verifier_label = candidate_result.get("verifier_label") if candidate_result is not None else None
        proposal_source = candidate_result.get("proposal_source") if candidate_result is not None else None
        proposal_layer = candidate_result.get("proposal_layer") if candidate_result is not None else None
        layer_a_track_score = stage5_float_or_none(candidate_result.get("layer_a_track_score")) if candidate_result is not None else None
        layer_a_point_count = int(candidate_result.get("layer_a_point_count", 0)) if candidate_result is not None and candidate_result.get("layer_a_point_count") is not None else 0

        best_rank_gap = stage5_float_or_none(candidate_result.get("best_rank_gap")) if candidate_result is not None else None
        nearby_candidate_count = int(candidate_result.get("nearby_candidate_count", 0)) if candidate_result is not None else 0
        nearby_high_score_candidate_count = int(candidate_result.get("nearby_high_score_candidate_count", 0)) if candidate_result is not None else 0
        close_overlap_candidate_count = int(candidate_result.get("close_overlap_candidate_count", 0)) if candidate_result is not None else 0

        drift_diag = stage5_build_drift_diagnostics(
            memory=memory,
            cfg=cfg,
            bbox_xyxy=candidate_bbox_xyxy,
            match_score_fixed=match_score_fixed,
            match_score_adaptive=match_score_adaptive,
            identity_similarity_hint=identity_similarity_hint,
            composite_score=fused_composite_score,
            scale_ratio_hint=scale_ratio_hint,
            motion_consistency_hint=motion_consistency_hint,
            nearby_candidate_count=nearby_candidate_count,
            nearby_high_score_candidate_count=nearby_high_score_candidate_count,
            close_overlap_candidate_count=close_overlap_candidate_count,
            best_rank_gap=best_rank_gap,
        )

        fixed_adaptive_gap = drift_diag["fixed_adaptive_gap"]
        bbox_area_ratio_vs_recent_confident = drift_diag["bbox_area_ratio_vs_recent_confident"]
        bbox_aspect_ratio_vs_recent_confident = drift_diag["bbox_aspect_ratio_vs_recent_confident"]

        drift_signal = bool(drift_diag["drift_signal"])
        dangerous_scene = bool(drift_diag["dangerous_scene"])
        dangerous_overlap = bool(drift_diag["dangerous_overlap"])
        identity_ambiguity = bool(drift_diag["identity_ambiguity"])
        goalmouth_crowding = bool(drift_diag["goalmouth_crowding"])
        bbox_collapse = bool(drift_diag["bbox_collapse"])
        hard_identity_risk = bool(drift_diag["hard_identity_risk"])

        adaptive_update_allowed = bool(drift_diag["adaptive_update_allowed"])
        adaptive_update_block_reason = drift_diag["adaptive_update_block_reason"]

        danger_penalty = 0.0
        composite_score = raw_composite_score

        safe_fixed_confirmation = (
            match_score_fixed is not None and float(match_score_fixed) >= float(cfg.visible_min_fixed_confirmation)
        )
        safe_identity_confirmation = (
            identity_similarity_hint is not None and float(identity_similarity_hint) >= float(cfg.visible_min_identity_confirmation)
        )
        safe_anchor_confirmation = bool(safe_fixed_confirmation or safe_identity_confirmation)
        strong_fixed_confirmation = (
            match_score_fixed is not None and float(match_score_fixed) >= float(cfg.relink_min_fixed_confirmation)
        )
        strong_identity_confirmation = (
            identity_similarity_hint is not None and float(identity_similarity_hint) >= float(cfg.relink_min_identity_confirmation)
        )
        strong_anchor_confirmation = bool(strong_fixed_confirmation or strong_identity_confirmation)

        danger_rank_gap_ok = (
            best_rank_gap is None or float(best_rank_gap) >= float(cfg.dangerous_visible_min_rank_gap)
        )

        very_strong_danger_confirmation = bool(
            (
                (match_score_fixed is not None and float(match_score_fixed) >= float(cfg.dangerous_visible_min_fixed_confirmation))
                or (identity_similarity_hint is not None and float(identity_similarity_hint) >= float(cfg.dangerous_visible_min_identity_confirmation))
            )
            and composite_score is not None
            and float(composite_score) >= float(cfg.dangerous_visible_min_composite)
            and motion_consistency_hint is not None
            and float(motion_consistency_hint) >= float(cfg.dangerous_visible_min_motion)
            and danger_rank_gap_ok
            and (not bbox_collapse)
        )

        prev_state = str(memory.get("state", "visible"))
        projected_drift_signal_count = int(memory.get("drift_signal_count", 0)) + (1 if drift_signal else 0)

        relink_triggered = False
        relink_confirmed = False
        tracking_method = str(proposal_source or "template_match_local_search")
        notes_or_reason = ""

        state = "lost"
        target_visible = False

        frame_h, frame_w = frame_bgr.shape[:2]
        offscreen_edge = stage5_infer_offscreen_edge(memory, frame_w=frame_w, frame_h=frame_h)
        update_policy_counters(
            memory,
            dangerous_scene=dangerous_scene,
            hard_identity_risk=hard_identity_risk,
            offscreen_edge=offscreen_edge,
        )

        if candidate_bbox_xyxy is None:
            target_visible = False

            if int(memory.get("lost_frame_count", 0)) + 1 >= int(cfg.manual_relock_after_lost_frames):
                state = "manual_relock_needed"
                notes_or_reason = "no_candidate_manual_relock_threshold"
            elif offscreen_edge is not None and should_escalate_hold_to_reacquire(
                memory,
                cfg,
                hard_identity_risk=hard_identity_risk,
                dangerous_scene=dangerous_scene,
                offscreen_edge=offscreen_edge,
            ):
                state = f"offscreen_{offscreen_edge}"
                relink_triggered = True
                notes_or_reason = f"offscreen_exit_{offscreen_edge}"
            elif int(memory.get("lost_frame_count", 0)) + 1 >= int(cfg.no_candidate_lost_after):
                state = "lost"
                notes_or_reason = "no_candidate_lost"
            else:
                state = "reacquire_pending"
                relink_triggered = True
                notes_or_reason = "no_candidate_reacquire_pending"

        else:
            target_visible = True

            if (
                composite_score is not None
                and composite_score >= float(cfg.strong_visible_composite_min)
                and safe_anchor_confirmation
            ):
                if prev_state in STAGE5_REACQUIRE_STATES or prev_state == "reacquire_pending":
                    if strong_anchor_confirmation and composite_score >= float(cfg.relink_composite_min):
                        state = "relinked"
                        relink_confirmed = True
                        notes_or_reason = "strong_relink"
                    else:
                        state = "weak_visible_hold"
                        notes_or_reason = "candidate_good_but_relink_not_strong_enough"
                else:
                    state = "visible"
                    notes_or_reason = "strong_visible_confirmation"

            elif composite_score is not None and composite_score >= float(cfg.weak_visible_composite_min):
                state = "weak_visible_hold"
                notes_or_reason = "weak_visible_hold_by_score"

            else:
                state = "reacquire_pending"
                relink_triggered = True
                target_visible = False
                notes_or_reason = "candidate_below_weak_threshold"

            if state in STAGE5_VISIBLE_STATES and (drift_signal or (not safe_anchor_confirmation)):
                state = "weak_visible_hold"
                relink_confirmed = False
                if drift_signal:
                    notes_or_reason = "downgraded_due_to_drift_signal"
                else:
                    notes_or_reason = "downgraded_due_to_weak_anchor_confirmation"

            if state in STAGE5_VISIBLE_STATES and dangerous_scene:
                if hard_identity_risk:
                    relink_confirmed = False
                    escalate_hard_risk = should_escalate_hold_to_reacquire(
                        memory,
                        cfg,
                        hard_identity_risk=True,
                        dangerous_scene=dangerous_scene,
                        offscreen_edge=offscreen_edge,
                    )
                    if prev_state in STAGE5_REACQUIRE_STATES or prev_state == "reacquire_pending" or escalate_hard_risk:
                        state = "reacquire_pending"
                        relink_triggered = True
                        target_visible = False
                        notes_or_reason = "hard_identity_risk_reacquire_pending"
                    else:
                        state = "weak_visible_hold"
                        notes_or_reason = "hard_identity_risk_hold"
                elif not very_strong_danger_confirmation:
                    if should_escalate_hold_to_reacquire(
                        memory,
                        cfg,
                        hard_identity_risk=False,
                        dangerous_scene=True,
                        offscreen_edge=offscreen_edge,
                    ):
                        state = "reacquire_pending"
                        relink_triggered = True
                        target_visible = False
                        relink_confirmed = False
                        notes_or_reason = "ambiguous_scene_reacquire_pending"
                    else:
                        state = "weak_visible_hold"
                        relink_confirmed = False
                        notes_or_reason = "ambiguous_scene_hold"

            if (
                state == "weak_visible_hold"
                and projected_drift_signal_count >= int(cfg.drift_signal_lost_threshold)
                and (
                    (match_score_fixed is None or float(match_score_fixed) < float(cfg.relink_min_fixed_confirmation))
                    and (identity_similarity_hint is None or float(identity_similarity_hint) < float(cfg.relink_min_identity_confirmation))
                )
            ):
                if offscreen_edge is not None:
                    state = f"offscreen_{offscreen_edge}"
                    notes_or_reason = f"drift_hold_escalated_to_offscreen_{offscreen_edge}"
                else:
                    state = "reacquire_pending"
                    target_visible = False
                    notes_or_reason = "escalated_to_reacquire_pending_due_to_repeated_drift_and_weak_fixed"

        allow_weak_spatial_update = bool(
            candidate_bbox_xyxy is not None
            and (not dangerous_scene)
            and (not identity_ambiguity)
            and (not hard_identity_risk)
            and safe_anchor_confirmation
            and motion_consistency_hint is not None
            and float(motion_consistency_hint) >= float(cfg.dangerous_visible_min_motion)
        )

        template_entry = None
        identity_entry = None
        boots_signature_entry = None
        if candidate_bbox_xyxy is not None and candidate_result is not None:
            template_entry = stage5_make_template_entry(
                candidate_result.get("candidate_crop_bgr"),
                score_hint=composite_score,
                source_label="stage5_tracking_update",
            )
            identity_entry = make_identity_entry(
                crop_bgr=candidate_result.get("candidate_crop_bgr"),
                score_hint=composite_score,
                source_label="stage5_identity_update",
                cfg=STAGE5_IDENTITY_CFG,
            )
            boots_signature_entry = stage5_build_boots_signature(candidate_result.get("candidate_crop_bgr"))

        if state in STAGE5_VISIBLE_STATES and candidate_bbox_xyxy is not None:
            clear_policy_counters(memory)
            stage5_register_confident_observation(
                memory=memory,
                frame_index=int(frame_index),
                bbox_xyxy=candidate_bbox_xyxy,
                confidence_score=float(composite_score) if composite_score is not None else 0.0,
            )
            memory["weak_frame_count"] = 0
            memory["lost_frame_count"] = 0
            memory["relink_support_count"] = int(memory.get("relink_support_count", 0)) + (1 if state == "relinked" else 0)
            decay = float(cfg.visible_certainty_decay)
            memory["layer_a_last_bbox_xyxy"] = copy.deepcopy(candidate_bbox_xyxy)

        elif state == "weak_visible_hold" and candidate_bbox_xyxy is not None:
            stage5_register_weak_observation(
                memory=memory,
                frame_index=int(frame_index),
                bbox_xyxy=candidate_bbox_xyxy,
                confidence_score=float(composite_score) if composite_score is not None else 0.0,
                allow_spatial_update=allow_weak_spatial_update,
            )
            memory["weak_frame_count"] = int(memory.get("weak_frame_count", 0)) + 1
            memory["lost_frame_count"] = 0
            decay = float(cfg.weak_certainty_decay)

        else:
            if drift_signal:
                memory["drift_signal_count"] = int(memory.get("drift_signal_count", 0)) + 1
            memory["weak_frame_count"] = 0
            memory["lost_frame_count"] = int(memory.get("lost_frame_count", 0)) + 1
            if state in {"reacquire_pending", "manual_relock_needed"} or state in STAGE5_OFFSCREEN_STATES:
                memory["relink_attempt_count"] = int(memory.get("relink_attempt_count", 0)) + 1
            decay = float(cfg.lost_certainty_decay)

        if state in STAGE5_VISIBLE_STATES and adaptive_update_allowed:
            stage5_push_template(memory, template_entry, cfg)
            stage5_push_identity_entry(memory, identity_entry, cfg)
            stage5_push_boots_signature(memory, boots_signature_entry, cfg)

        if dangerous_scene:
            memory["recent_danger_count"] = min(6, int(memory.get("recent_danger_count", 0)) + 1)
        else:
            memory["recent_danger_count"] = max(0, int(memory.get("recent_danger_count", 0)) - 1)

        local_mode_active = bool(dangerous_scene or stage5_state_supports_detector_rescue(state))
        memory["local_mode_active"] = local_mode_active

        if dangerous_scene:
            memory["local_mode_reason"] = adaptive_update_block_reason
        elif stage5_state_supports_detector_rescue(state):
            memory["local_mode_reason"] = f"state_{state}"
        else:
            memory["local_mode_reason"] = None

        memory["state"] = state
        if state in STAGE5_OFFSCREEN_STATES:
            memory["offscreen_expected_edge"] = state.split("offscreen_", 1)[1]
        elif state in STAGE5_VISIBLE_STATES:
            memory["offscreen_expected_edge"] = None

        if composite_score is not None:
            memory["time_decayed_certainty"] = min(
                1.0,
                max(0.0, float(memory.get("time_decayed_certainty", 1.0)) * decay + (1.0 - decay) * float(composite_score))
            )
        else:
            memory["time_decayed_certainty"] = max(0.0, float(memory.get("time_decayed_certainty", 1.0)) * decay)

        selected_center_xy = bbox_center_xy(candidate_bbox_xyxy) if candidate_bbox_xyxy is not None else None

        record = {
            "frame_index": int(frame_index),
            "frame_time_sec": frame_time_sec,
            "state": state,
            "target_visible": bool(target_visible),
            "tracking_confidence_hint": round_float(memory.get("time_decayed_certainty"), 4),
            "tracking_method": tracking_method,
            "proposal_source": proposal_source,
            "proposal_layer": proposal_layer,
            "verifier_score": round_float(verifier_score, 4) if verifier_score is not None else None,
            "verifier_label": verifier_label,
            "layer_a_track_score": round_float(layer_a_track_score, 4) if layer_a_track_score is not None else None,
            "layer_a_point_count": int(layer_a_point_count),
            "boots_similarity_hint": round_float(boots_similarity_hint, 4) if boots_similarity_hint is not None else None,
            "match_score_fixed": round_float(match_score_fixed, 4) if match_score_fixed is not None else None,
            "match_score_adaptive": round_float(match_score_adaptive, 4) if match_score_adaptive is not None else None,
            "raw_composite_score": round_float(raw_composite_score, 4) if raw_composite_score is not None else None,
            "danger_penalty": round_float(danger_penalty, 4),
            "composite_score": round_float(composite_score, 4) if composite_score is not None else None,
            "candidate_bbox_xyxy": candidate_bbox_xyxy,
            "selected_target_bbox_xyxy": candidate_bbox_xyxy if state in STAGE5_VISIBLE_STATES else None,
            "search_region_xyxy": search_region_xyxy,
            "predicted_center_xy": predicted_center_xy,
            "selected_center_xy": selected_center_xy,
            "scale_ratio_hint": round_float(scale_ratio_hint, 4) if scale_ratio_hint is not None else None,
            "motion_consistency_hint": round_float(motion_consistency_hint, 4) if motion_consistency_hint is not None else None,
            "appearance_similarity_hint": round_float(appearance_similarity_hint, 4) if appearance_similarity_hint is not None else None,
            "identity_similarity_hint": round_float(identity_similarity_hint, 4) if identity_similarity_hint is not None else None,
            "team_color_agreement": round_float(team_color_agreement, 4) if team_color_agreement is not None else None,
            "role_side_prior": round_float(role_side_prior, 4) if role_side_prior is not None else None,
            "fixed_adaptive_gap": fixed_adaptive_gap,
            "best_rank_gap": drift_diag["best_rank_gap"],
            "drift_signal": drift_signal,
            "dangerous_scene": dangerous_scene,
            "dangerous_overlap": dangerous_overlap,
            "identity_ambiguity": identity_ambiguity,
            "goalmouth_crowding": goalmouth_crowding,
            "bbox_collapse": bbox_collapse,
            "hard_identity_risk": hard_identity_risk,
            "adaptive_update_allowed": adaptive_update_allowed,
            "adaptive_update_block_reason": adaptive_update_block_reason,
            "ambiguity_hold_count": int(memory.get("ambiguity_hold_count", 0)),
            "hard_identity_risk_count": int(memory.get("hard_identity_risk_count", 0)),
            "offscreen_edge_consistency_count": int(memory.get("offscreen_edge_consistency_count", 0)),
            "bbox_area_ratio_vs_recent_confident": bbox_area_ratio_vs_recent_confident,
            "bbox_aspect_ratio_vs_recent_confident": bbox_aspect_ratio_vs_recent_confident,
            "nearby_candidate_count": nearby_candidate_count,
            "nearby_high_score_candidate_count": nearby_high_score_candidate_count,
            "close_overlap_candidate_count": close_overlap_candidate_count,
            "relink_triggered": relink_triggered,
            "relink_confirmed": relink_confirmed,
            "local_mode_active": bool(memory.get("local_mode_active", False)),
            "offscreen_expected_edge": memory.get("offscreen_expected_edge"),
            "memory_snapshot_compact": stage5_compact_memory_snapshot(memory),
            "notes_or_reason": notes_or_reason,
        }
        records.append(record)

        memory["layer_a_prev_gray"] = frame_gray
        if layer_a_track_score is not None:
            memory["layer_a_last_quality"] = float(layer_a_track_score)
        elif candidate_bbox_xyxy is None:
            memory["layer_a_flow_fail_count"] = int(memory.get("layer_a_flow_fail_count", 0)) + 1

    return records


# ---------- CLI helpers ----------

def do_stage1_candidates(args):
    cfg = Stage1CandidateCatalogConfig(
        weights=str(getattr(args, "weights", DEFAULT_STAGE1_CANDIDATE_CATALOG_CFG.weights)),
        conf=float(getattr(args, "conf", DEFAULT_STAGE1_CANDIDATE_CATALOG_CFG.conf)),
        iou=float(getattr(args, "iou", DEFAULT_STAGE1_CANDIDATE_CATALOG_CFG.iou)),
        max_candidates=int(getattr(args, "max_candidates", DEFAULT_STAGE1_CANDIDATE_CATALOG_CFG.max_candidates)),
        min_box_area=int(getattr(args, "min_box_area", DEFAULT_STAGE1_CANDIDATE_CATALOG_CFG.min_box_area)),
    )
    payload = generate_stage1_candidate_catalog(Path(args.stage1_manifest), cfg=cfg)
    print(payload["overlay_image_path"])
    print(_candidate_catalog_paths(load_stage1_artifacts(Path(args.stage1_manifest)), cfg)["catalog_json"])
    return payload


def do_make_selection_json(args):
    payload = write_selection_json_from_candidate(
        stage1_manifest_path=Path(args.stage1_manifest),
        candidate_id=args.candidate_id,
        output_json_path=Path(args.output_json),
        selected_team_hint=getattr(args, "team_hint", None),
        selected_role_hint=getattr(args, "role_hint", None),
        coach_notes=getattr(args, "coach_notes", None),
    )
    print(args.output_json)
    return payload


def _try_auto_generate_candidate_catalog(stage1_manifest_path: Path) -> None:
    try:
        generate_stage1_candidate_catalog(stage1_manifest_path, cfg=DEFAULT_STAGE1_CANDIDATE_CATALOG_CFG)
    except Exception as e:
        print(f"[stage1 auto-candidate-catalog skipped] {e}")


def do_stage1(args):
    out = _ORIG_do_stage1(args)
    stage1_manifest = Path(args.project_root) / args.run_name / 'json' / 'stage1_manifest.json'
    if stage1_manifest.exists():
        _try_auto_generate_candidate_catalog(stage1_manifest)
    return out


def do_full(args):
    do_stage1(args)
    stage1_manifest = Path(args.project_root) / args.run_name / 'json' / 'stage1_manifest.json'
    if stage1_manifest.exists():
        _try_auto_generate_candidate_catalog(stage1_manifest)
    args2 = type('Args', (), {"stage1_manifest": str(stage1_manifest), "selection_json": args.selection_json})
    do_stage2(args2)
    stage2_manifest = str(Path(args.project_root) / args.run_name / 'json' / 'stage2_manifest.json')
    args3 = type('Args', (), {"stage2_manifest": stage2_manifest})
    do_stage3(args3)
    stage3_manifest = str(Path(args.project_root) / args.run_name / 'json' / 'stage3_manifest.json')
    args4 = type('Args', (), {"stage3_manifest": stage3_manifest})
    do_stage4(args4)
    stage4_manifest = str(Path(args.project_root) / args.run_name / 'json' / 'stage4_manifest.json')
    args5 = type('Args', (), {"stage4_manifest": stage4_manifest, "stage3_manifest": stage3_manifest})
    return do_stage5(args5)


def build_parser():
    import argparse

    p = argparse.ArgumentParser(description='Single-player football model pipeline runner (candidate-id + layered Stage 5 v2)')
    sub = p.add_subparsers(dest='command', required=True)

    p1 = sub.add_parser('stage1')
    p1.add_argument('--input_video', required=True)
    p1.add_argument('--project_root', default='./player_centric_analysis')
    p1.add_argument('--run_name', default='run_001')
    p1.set_defaults(func=do_stage1)

    pc = sub.add_parser('stage1_candidates')
    pc.add_argument('--stage1_manifest', required=True)
    pc.add_argument('--weights', default=DEFAULT_STAGE1_CANDIDATE_CATALOG_CFG.weights)
    pc.add_argument('--conf', type=float, default=DEFAULT_STAGE1_CANDIDATE_CATALOG_CFG.conf)
    pc.add_argument('--iou', type=float, default=DEFAULT_STAGE1_CANDIDATE_CATALOG_CFG.iou)
    pc.add_argument('--max_candidates', type=int, default=DEFAULT_STAGE1_CANDIDATE_CATALOG_CFG.max_candidates)
    pc.add_argument('--min_box_area', type=int, default=DEFAULT_STAGE1_CANDIDATE_CATALOG_CFG.min_box_area)
    pc.set_defaults(func=do_stage1_candidates)

    ps = sub.add_parser('make_selection_json')
    ps.add_argument('--stage1_manifest', required=True)
    ps.add_argument('--candidate_id', required=True)
    ps.add_argument('--output_json', required=True)
    ps.add_argument('--team_hint', default=None)
    ps.add_argument('--role_hint', default=None)
    ps.add_argument('--coach_notes', default=None)
    ps.set_defaults(func=do_make_selection_json)

    p2 = sub.add_parser('stage2')
    p2.add_argument('--stage1_manifest', required=True)
    p2.add_argument('--selection_json', required=True)
    p2.set_defaults(func=do_stage2)

    p3 = sub.add_parser('stage3')
    p3.add_argument('--stage2_manifest', required=True)
    p3.set_defaults(func=do_stage3)

    p4 = sub.add_parser('stage4')
    p4.add_argument('--stage3_manifest', required=True)
    p4.set_defaults(func=do_stage4)

    p5 = sub.add_parser('stage5')
    p5.add_argument('--stage4_manifest', required=True)
    p5.add_argument('--stage3_manifest', required=True)
    p5.set_defaults(func=do_stage5)

    pf = sub.add_parser('full')
    pf.add_argument('--input_video', required=True)
    pf.add_argument('--selection_json', required=True)
    pf.add_argument('--project_root', default='./player_centric_analysis')
    pf.add_argument('--run_name', default='run_001')
    pf.set_defaults(func=do_full)

    return p



# ===== STAGE 5 V3 SCAFFOLD / LEGACY ISOLATION =====
# This block does NOT replace the legacy Stage 5 runtime.
# It creates a clean, typed foundation for a future Stage 5 v3 rewrite,
# while keeping the current layered Stage 5 v2 available for comparison
# and explicit invocation.

from dataclasses import field

STAGE5_LEGACY_IMPLEMENTATION_NAME = "stage5_layered_v2_legacy"
STAGE5_V3_SCAFFOLD_VERSION = "0.1.0"

# Explicit aliases so future work does not need to guess which Stage 5 is active.
run_stage_5_legacy_v2 = run_stage_5
do_stage5_legacy_v2 = do_stage5
build_parser_layered_v2 = build_parser

def do_stage5_legacy(args):
    return do_stage5_legacy_v2(args)


STAGE5_V2_PATCHED_OVER_LEGACY_SYMBOLS = {
    "selection_flow": [
        "collect_selection_via_prompt",
        "normalize_user_selection",
        "run_stage_2",
    ],
    "stage5_runtime": [
        "stage5_initialize_memory",
        "stage5_bootstrap_memory_from_records",
        "stage5_generate_candidate_proposals",
        "stage5_score_candidate",
    ],
    "cli_and_pipeline": [
        "do_stage1",
        "do_full",
        "build_parser",
    ],
}

STAGE5_V2_EFFECTIVE_BEHAVIOR_NOTES = [
    "Legacy Stage 5 runtime is still controlled by run_stage_5 and its frame loop.",
    "The layered patch modifies selection UX and several Stage 5 helper functions, but does not replace the legacy Stage 5 core entrypoint.",
    "Future v3 work should avoid adding more patch-over-legacy helper overrides and instead route through typed state, memory, and decision objects.",
]


@dataclass
class Stage5V3SelectionSchema:
    schema_version: str = "stage5_v3_selection/v1"
    selection_mode: str = "candidate_id_or_bbox"
    selected_target_id: Optional[str] = None
    selected_candidate_id: Optional[int] = None
    selected_bbox_xyxy: Optional[Dict[str, int]] = None
    selected_point_xy: Optional[Dict[str, int]] = None
    selected_team_hint: Optional[str] = None
    selected_role_hint: Optional[str] = None
    coach_notes: Optional[str] = None
    source_stage3_manifest_path: Optional[str] = None
    source_localization_path: Optional[str] = None


@dataclass
class Stage5V3CandidateSchema:
    schema_version: str = "stage5_v3_candidate/v1"
    candidate_id: Optional[int] = None
    frame_index: Optional[int] = None
    bbox_xyxy: Optional[Dict[str, int]] = None
    center_xy: Optional[Dict[str, int]] = None
    proposal_source: Optional[str] = None
    layer_source: Optional[str] = None
    detector_confidence: Optional[float] = None
    raw_match_score: Optional[float] = None
    motion_score: Optional[float] = None
    appearance_score: Optional[float] = None
    identity_score: Optional[float] = None
    verifier_score: Optional[float] = None
    composite_score: Optional[float] = None
    accepted: Optional[bool] = None
    rejection_reason: Optional[str] = None
    notes: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Stage5V3MemoryCueSchema:
    schema_version: str = "stage5_v3_memory_cue/v1"
    cue_key: str = ""
    cue_type: str = "unknown"
    source_label: str = "bootstrap"
    frame_index: Optional[int] = None
    bbox_xyxy: Optional[Dict[str, int]] = None
    confidence_hint: Optional[float] = None
    safe_to_update: bool = True
    asset_path: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Stage5V3MemoryBankSchema:
    schema_version: str = "stage5_v3_memory_bank/v1"
    target_key: Optional[str] = None
    seed_frame_index: Optional[int] = None
    contamination_guard_active: bool = True
    template_cues: List[Stage5V3MemoryCueSchema] = field(default_factory=list)
    identity_cues: List[Stage5V3MemoryCueSchema] = field(default_factory=list)
    auxiliary_cues: List[Stage5V3MemoryCueSchema] = field(default_factory=list)
    blocked_update_reasons: List[str] = field(default_factory=list)
    recent_safe_update_count: int = 0
    recent_blocked_update_count: int = 0
    last_confident_bbox_xyxy: Optional[Dict[str, int]] = None
    last_confident_frame_index: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Stage5V3StateSchema:
    schema_version: str = "stage5_v3_state/v1"
    frame_index: Optional[int] = None
    frame_time_sec: Optional[float] = None
    state_name: str = "bootstrap_seeded"
    track_mode: str = "bootstrap"
    certainty: float = 1.0
    lock_strength: float = 1.0
    lost_frame_count: int = 0
    weak_frame_count: int = 0
    ambiguity_hold_count: int = 0
    relink_attempt_count: int = 0
    hard_identity_risk_count: int = 0
    local_mode_active: bool = False
    offscreen_expected_edge: Optional[str] = None
    last_selected_bbox_xyxy: Optional[Dict[str, int]] = None
    predicted_center_xy: Optional[Dict[str, int]] = None
    velocity_xy: Dict[str, float] = field(default_factory=lambda: {"dx": 0.0, "dy": 0.0})
    state_enter_reason: str = "selection_bootstrap"
    flags: Dict[str, Any] = field(default_factory=dict)
    counters: Dict[str, int] = field(default_factory=dict)


@dataclass
class Stage5V3DecisionResultSchema:
    schema_version: str = "stage5_v3_decision_result/v1"
    frame_index: Optional[int] = None
    state_before: Optional[str] = None
    state_after: Optional[str] = None
    selected_candidate_id: Optional[int] = None
    selected_bbox_xyxy: Optional[Dict[str, int]] = None
    decision_type: str = "bootstrap_seed"
    accepted: bool = True
    confidence: Optional[float] = None
    relink_triggered: bool = False
    relink_confirmed: bool = False
    rejection_reason: Optional[str] = None
    guardrail_reason: Optional[str] = None
    verifier_outcome: Optional[str] = None
    scorer_breakdown: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


@dataclass
class Stage5V3FrameDiagnosticsSchema:
    schema_version: str = "stage5_v3_frame_diagnostics/v1"
    frame_index: Optional[int] = None
    frame_time_sec: Optional[float] = None
    state_before: Optional[str] = None
    state_after: Optional[str] = None
    search_region_xyxy: Optional[Dict[str, int]] = None
    predicted_center_xy: Optional[Dict[str, int]] = None
    nearby_candidate_count: Optional[int] = None
    dangerous_scene: bool = False
    identity_ambiguity: bool = False
    hard_identity_risk: bool = False
    offscreen_edge: Optional[str] = None
    proposals: List[Stage5V3CandidateSchema] = field(default_factory=list)
    decision: Optional[Stage5V3DecisionResultSchema] = None
    notes: List[str] = field(default_factory=list)
    legacy_trace: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Stage5V3ScaffoldBundleSchema:
    schema_version: str = "stage5_v3_scaffold_bundle/v1"
    scaffold_version: str = STAGE5_V3_SCAFFOLD_VERSION
    generated_at_utc: str = field(default_factory=current_utc_iso)
    legacy_runtime_name: str = STAGE5_LEGACY_IMPLEMENTATION_NAME
    stage5_inputs_summary: Dict[str, Any] = field(default_factory=dict)
    patched_over_legacy: Dict[str, List[str]] = field(default_factory=lambda: copy.deepcopy(STAGE5_V2_PATCHED_OVER_LEGACY_SYMBOLS))
    effective_behavior_notes: List[str] = field(default_factory=lambda: list(STAGE5_V2_EFFECTIVE_BEHAVIOR_NOTES))
    selection: Optional[Stage5V3SelectionSchema] = None
    memory_bank: Optional[Stage5V3MemoryBankSchema] = None
    initial_state: Optional[Stage5V3StateSchema] = None
    initial_decision: Optional[Stage5V3DecisionResultSchema] = None
    initial_frame_diagnostics: Optional[Stage5V3FrameDiagnosticsSchema] = None
    migration_risks: List[str] = field(default_factory=list)
    next_phase_requirements: List[str] = field(default_factory=list)



def _stage5_v3_safe_bbox(value: Any) -> Optional[Dict[str, int]]:
    if not isinstance(value, dict):
        return None
    keys = {"x1", "y1", "x2", "y2"}
    if not keys.issubset(set(value.keys())):
        return None
    try:
        return {
            "x1": int(value["x1"]),
            "y1": int(value["y1"]),
            "x2": int(value["x2"]),
            "y2": int(value["y2"]),
        }
    except Exception:
        return None



def _stage5_v3_safe_point(value: Any) -> Optional[Dict[str, int]]:
    if not isinstance(value, dict):
        return None
    keys = {"x", "y"}
    if not keys.issubset(set(value.keys())):
        return None
    try:
        return {"x": int(value["x"]), "y": int(value["y"])}
    except Exception:
        return None



def _stage5_v3_selection_from_inputs(stage5_inputs: Dict[str, Any]) -> Stage5V3SelectionSchema:
    localization = stage5_inputs["initial_target_localization"]
    bbox = _stage5_v3_safe_bbox(
        localization.get("initial_target_region_xyxy")
        or localization.get("selected_bbox_xyxy")
    )
    point = _stage5_v3_safe_point(localization.get("selected_point_xy"))
    if point is None and bbox is not None:
        point = bbox_center_xy(bbox)

    candidate_id = _candidate_id_to_int(localization.get("selected_candidate_id"))
    target_id = normalize_optional_string(localization.get("selected_target_id"))
    if target_id is None and candidate_id is not None:
        target_id = f"candidate_{candidate_id}"

    selection_mode = normalize_optional_string(localization.get("selection_mode")) or "candidate_id_or_bbox"
    coach_notes = normalize_optional_string(localization.get("coach_notes"))

    return Stage5V3SelectionSchema(
        selection_mode=selection_mode,
        selected_target_id=target_id,
        selected_candidate_id=candidate_id,
        selected_bbox_xyxy=bbox,
        selected_point_xy=point,
        selected_team_hint=normalize_optional_string(localization.get("selected_team_hint")),
        selected_role_hint=normalize_optional_string(localization.get("selected_role_hint")),
        coach_notes=coach_notes,
        source_stage3_manifest_path=str(stage5_inputs.get("stage3_manifest_path")) if stage5_inputs.get("stage3_manifest_path") else None,
        source_localization_path=str(stage5_inputs.get("initial_target_localization_path")) if stage5_inputs.get("initial_target_localization_path") else None,
    )



def _stage5_v3_collect_seed_cues(stage5_inputs: Dict[str, Any], selection: Stage5V3SelectionSchema) -> Stage5V3MemoryBankSchema:
    localization = stage5_inputs["initial_target_localization"]
    crop_artifacts = localization.get("crop_artifacts") or {}
    seed_frame_index = to_int_or_none(
        localization.get("working_video_selection_frame_index")
        if localization.get("working_video_selection_frame_index") is not None
        else localization.get("selection_frame_index")
    )
    target_key = selection.selected_target_id or (f"candidate_{selection.selected_candidate_id}" if selection.selected_candidate_id is not None else "selected_player")

    template_cues: List[Stage5V3MemoryCueSchema] = []
    identity_cues: List[Stage5V3MemoryCueSchema] = []
    auxiliary_cues: List[Stage5V3MemoryCueSchema] = []

    def _append_cue(target_list: List[Stage5V3MemoryCueSchema], cue_key: str, cue_type: str, asset_path: Optional[str], tags: List[str], metadata: Optional[Dict[str, Any]] = None) -> None:
        if asset_path is None:
            return
        target_list.append(
            Stage5V3MemoryCueSchema(
                cue_key=cue_key,
                cue_type=cue_type,
                source_label="stage5_v3_bootstrap",
                frame_index=seed_frame_index,
                bbox_xyxy=copy.deepcopy(selection.selected_bbox_xyxy),
                confidence_hint=1.0,
                safe_to_update=False,
                asset_path=str(asset_path),
                tags=list(tags),
                metadata=metadata or {},
            )
        )

    initial_target_crop_path = stage5_inputs.get("initial_target_crop_path")
    if initial_target_crop_path is not None:
        _append_cue(
            template_cues,
            cue_key="seed_template_full",
            cue_type="template_full_crop",
            asset_path=str(initial_target_crop_path),
            tags=["seed", "full_body"],
            metadata={"origin": "stage5_inputs.initial_target_crop_path"},
        )
        _append_cue(
            identity_cues,
            cue_key="seed_identity_full",
            cue_type="identity_full_crop",
            asset_path=str(initial_target_crop_path),
            tags=["seed", "identity", "full_body"],
            metadata={"origin": "stage5_inputs.initial_target_crop_path"},
        )

    for key, value in crop_artifacts.items():
        if not key.endswith("_path"):
            continue
        asset_path = normalize_optional_string(value)
        if asset_path is None:
            continue
        lowered = key.lower()
        if "torso" in lowered:
            target_list = identity_cues
            cue_type = "identity_torso_crop"
            tags = ["seed", "identity", "torso"]
        elif "boot" in lowered:
            target_list = auxiliary_cues
            cue_type = "boots_crop"
            tags = ["seed", "auxiliary", "boots"]
        elif "mask" in lowered:
            target_list = auxiliary_cues
            cue_type = "mask_artifact"
            tags = ["seed", "mask"]
        elif "expanded" in lowered:
            target_list = template_cues
            cue_type = "template_expanded_crop"
            tags = ["seed", "expanded"]
        else:
            target_list = template_cues
            cue_type = "template_support_crop"
            tags = ["seed", "support"]
        _append_cue(
            target_list,
            cue_key=f"artifact::{key}",
            cue_type=cue_type,
            asset_path=asset_path,
            tags=tags,
            metadata={"origin": f"localization.crop_artifacts.{key}"},
        )

    if localization.get("selected_team_hint") is not None:
        auxiliary_cues.append(
            Stage5V3MemoryCueSchema(
                cue_key="team_hint",
                cue_type="team_hint",
                source_label="stage5_v3_bootstrap",
                frame_index=seed_frame_index,
                bbox_xyxy=copy.deepcopy(selection.selected_bbox_xyxy),
                confidence_hint=1.0,
                safe_to_update=False,
                asset_path=None,
                tags=["seed", "team_hint"],
                metadata={"selected_team_hint": localization.get("selected_team_hint")},
            )
        )

    if localization.get("selected_role_hint") is not None:
        auxiliary_cues.append(
            Stage5V3MemoryCueSchema(
                cue_key="role_hint",
                cue_type="role_hint",
                source_label="stage5_v3_bootstrap",
                frame_index=seed_frame_index,
                bbox_xyxy=copy.deepcopy(selection.selected_bbox_xyxy),
                confidence_hint=1.0,
                safe_to_update=False,
                asset_path=None,
                tags=["seed", "role_hint"],
                metadata={"selected_role_hint": localization.get("selected_role_hint")},
            )
        )

    return Stage5V3MemoryBankSchema(
        target_key=target_key,
        seed_frame_index=seed_frame_index,
        contamination_guard_active=True,
        template_cues=template_cues,
        identity_cues=identity_cues,
        auxiliary_cues=auxiliary_cues,
        blocked_update_reasons=[
            "v3_scaffold_only_no_runtime_updates",
            "do_not_import_legacy_memory_mutation_rules_directly_into_v3",
        ],
        recent_safe_update_count=0,
        recent_blocked_update_count=0,
        last_confident_bbox_xyxy=copy.deepcopy(selection.selected_bbox_xyxy),
        last_confident_frame_index=seed_frame_index,
        metadata={
            "working_video_path": str(stage5_inputs.get("working_video_path")) if stage5_inputs.get("working_video_path") else None,
            "stage4_available": bool(stage5_inputs.get("stage4_available", False)),
        },
    )



def _stage5_v3_initial_state(stage5_inputs: Dict[str, Any], selection: Stage5V3SelectionSchema) -> Stage5V3StateSchema:
    localization = stage5_inputs["initial_target_localization"]
    frame_index = to_int_or_none(
        localization.get("working_video_selection_frame_index")
        if localization.get("working_video_selection_frame_index") is not None
        else localization.get("selection_frame_index")
    )
    frame_time_sec = localization.get("selection_frame_time_sec")
    return Stage5V3StateSchema(
        frame_index=frame_index,
        frame_time_sec=float(frame_time_sec) if frame_time_sec is not None else None,
        state_name="bootstrap_seeded",
        track_mode="bootstrap",
        certainty=1.0,
        lock_strength=1.0,
        lost_frame_count=0,
        weak_frame_count=0,
        ambiguity_hold_count=0,
        relink_attempt_count=0,
        hard_identity_risk_count=0,
        local_mode_active=False,
        offscreen_expected_edge=None,
        last_selected_bbox_xyxy=copy.deepcopy(selection.selected_bbox_xyxy),
        predicted_center_xy=copy.deepcopy(selection.selected_point_xy),
        velocity_xy={"dx": 0.0, "dy": 0.0},
        state_enter_reason="selection_bootstrap",
        flags={
            "legacy_runtime_still_default": True,
            "v3_logic_implemented": False,
        },
        counters={
            "seed_identity_cue_count": 0,
            "seed_template_cue_count": 0,
        },
    )



def _stage5_v3_seed_candidate(selection: Stage5V3SelectionSchema, state: Stage5V3StateSchema) -> Stage5V3CandidateSchema:
    return Stage5V3CandidateSchema(
        candidate_id=selection.selected_candidate_id,
        frame_index=state.frame_index,
        bbox_xyxy=copy.deepcopy(selection.selected_bbox_xyxy),
        center_xy=copy.deepcopy(selection.selected_point_xy),
        proposal_source="selection_seed",
        layer_source="bootstrap",
        detector_confidence=None,
        raw_match_score=1.0,
        motion_score=1.0,
        appearance_score=1.0,
        identity_score=1.0,
        verifier_score=1.0,
        composite_score=1.0,
        accepted=True,
        rejection_reason=None,
        notes=["seed candidate created from Stage 1-3 localization"],
        metadata={"selected_target_id": selection.selected_target_id},
    )



def _stage5_v3_initial_decision(selection: Stage5V3SelectionSchema, state: Stage5V3StateSchema) -> Stage5V3DecisionResultSchema:
    return Stage5V3DecisionResultSchema(
        frame_index=state.frame_index,
        state_before="bootstrap_pending",
        state_after=state.state_name,
        selected_candidate_id=selection.selected_candidate_id,
        selected_bbox_xyxy=copy.deepcopy(selection.selected_bbox_xyxy),
        decision_type="bootstrap_seed",
        accepted=True,
        confidence=1.0,
        relink_triggered=False,
        relink_confirmed=False,
        rejection_reason=None,
        guardrail_reason="seed_selection_only",
        verifier_outcome="not_run",
        scorer_breakdown={
            "selection_seed": 1.0,
        },
        notes=["Stage 5 v3 scaffold only: no runtime tracking logic executed."],
    )



def _stage5_v3_initial_diagnostics(
    stage5_inputs: Dict[str, Any],
    selection: Stage5V3SelectionSchema,
    state: Stage5V3StateSchema,
    decision: Stage5V3DecisionResultSchema,
) -> Stage5V3FrameDiagnosticsSchema:
    seed_candidate = _stage5_v3_seed_candidate(selection, state)
    return Stage5V3FrameDiagnosticsSchema(
        frame_index=state.frame_index,
        frame_time_sec=state.frame_time_sec,
        state_before="bootstrap_pending",
        state_after=state.state_name,
        search_region_xyxy=copy.deepcopy(selection.selected_bbox_xyxy),
        predicted_center_xy=copy.deepcopy(selection.selected_point_xy),
        nearby_candidate_count=1 if selection.selected_bbox_xyxy is not None else 0,
        dangerous_scene=False,
        identity_ambiguity=False,
        hard_identity_risk=False,
        offscreen_edge=None,
        proposals=[seed_candidate],
        decision=decision,
        notes=[
            "Scaffold diagnostics created from seed selection only.",
            "No Stage 5 v3 tracking/reacquire policy has been executed yet.",
        ],
        legacy_trace={
            "stage4_available": bool(stage5_inputs.get("stage4_available", False)),
            "loader_diagnostics": copy.deepcopy(stage5_inputs.get("loader_diagnostics") or {}),
            "legacy_runtime_name": STAGE5_LEGACY_IMPLEMENTATION_NAME,
        },
    )



def stage5_v3_scaffold_output_path(stage5_inputs: Dict[str, Any], output_json: Optional[str] = None) -> Path:
    if output_json is not None:
        return Path(output_json)
    return Path(stage5_inputs["json_root"]) / "stage5_v3_scaffold.json"



def build_stage5_v3_scaffold_bundle(stage5_inputs: Dict[str, Any]) -> Stage5V3ScaffoldBundleSchema:
    selection = _stage5_v3_selection_from_inputs(stage5_inputs)
    memory_bank = _stage5_v3_collect_seed_cues(stage5_inputs, selection)
    initial_state = _stage5_v3_initial_state(stage5_inputs, selection)
    initial_state.counters["seed_identity_cue_count"] = len(memory_bank.identity_cues)
    initial_state.counters["seed_template_cue_count"] = len(memory_bank.template_cues)
    initial_decision = _stage5_v3_initial_decision(selection, initial_state)
    initial_frame_diagnostics = _stage5_v3_initial_diagnostics(stage5_inputs, selection, initial_state, initial_decision)

    return Stage5V3ScaffoldBundleSchema(
        stage5_inputs_summary={
            "stage4_manifest_path": str(stage5_inputs.get("stage4_manifest_path")) if stage5_inputs.get("stage4_manifest_path") else None,
            "stage3_manifest_path": str(stage5_inputs.get("stage3_manifest_path")) if stage5_inputs.get("stage3_manifest_path") else None,
            "initial_target_localization_path": str(stage5_inputs.get("initial_target_localization_path")) if stage5_inputs.get("initial_target_localization_path") else None,
            "working_video_path": str(stage5_inputs.get("working_video_path")) if stage5_inputs.get("working_video_path") else None,
            "stage4_available": bool(stage5_inputs.get("stage4_available", False)),
            "loader_diagnostics": copy.deepcopy(stage5_inputs.get("loader_diagnostics") or {}),
        },
        selection=selection,
        memory_bank=memory_bank,
        initial_state=initial_state,
        initial_decision=initial_decision,
        initial_frame_diagnostics=initial_frame_diagnostics,
        migration_risks=[
            "Legacy Stage 5 still mutates dict-based memory in-place; v3 rewrite must replace this with typed state transitions.",
            "Patched helper overrides currently sit on top of legacy runtime; further patching will deepen coupling unless v3 owns the frame loop.",
            "Selection UX is candidate-first, but downstream runtime still ultimately operates on bbox/point-derived state.",
        ],
        next_phase_requirements=[
            "Implement typed v3 candidate proposal pipeline with explicit Layer A / B / C contracts.",
            "Move state transitions into pure functions over Stage5V3StateSchema and Stage5V3DecisionResultSchema.",
            "Replace silent dict mutation with explicit memory-bank update API and contamination guards.",
            "Add side-by-side legacy-vs-v3 diagnostics before switching default runtime.",
        ],
    )



def stage5_v3_bundle_to_dict(bundle: Stage5V3ScaffoldBundleSchema) -> Dict[str, Any]:
    return asdict(bundle)



class Stage5V3Namespace:
    Selection = Stage5V3SelectionSchema
    Candidate = Stage5V3CandidateSchema
    MemoryCue = Stage5V3MemoryCueSchema
    MemoryBank = Stage5V3MemoryBankSchema
    State = Stage5V3StateSchema
    DecisionResult = Stage5V3DecisionResultSchema
    FrameDiagnostics = Stage5V3FrameDiagnosticsSchema
    ScaffoldBundle = Stage5V3ScaffoldBundleSchema

    @staticmethod
    def build_scaffold_bundle(stage5_inputs: Dict[str, Any]) -> Stage5V3ScaffoldBundleSchema:
        return build_stage5_v3_scaffold_bundle(stage5_inputs)

    @staticmethod
    def save_scaffold_bundle(bundle: Stage5V3ScaffoldBundleSchema, output_json_path: Path) -> Path:
        save_json(stage5_v3_bundle_to_dict(bundle), output_json_path)
        return output_json_path


STAGE5_V3 = Stage5V3Namespace()



def do_stage5_v3_scaffold(args):
    cfg = Stage5Config(stage4_manifest_path=args.stage4_manifest, fallback_stage3_manifest_path=args.stage3_manifest)
    stage5_inputs = load_stage5_inputs(Path(cfg.stage4_manifest_path), Path(cfg.fallback_stage3_manifest_path))
    bundle = STAGE5_V3.build_scaffold_bundle(stage5_inputs)
    output_path = stage5_v3_scaffold_output_path(stage5_inputs, getattr(args, "output_json", None))
    STAGE5_V3.save_scaffold_bundle(bundle, output_path)
    print(output_path)
    return bundle



def _find_subparsers_action(parser):
    import argparse
    for action in getattr(parser, "_actions", []):
        if isinstance(action, argparse._SubParsersAction):
            return action
    raise RuntimeError("Parser does not contain a subparsers action")



def _maybe_add_stage5_alias_parser(subparsers_action) -> None:
    if "stage5_legacy" in subparsers_action.choices:
        return
    p = subparsers_action.add_parser(
        "stage5_legacy",
        help="Explicit alias for the current layered Stage 5 v2 legacy runtime",
    )
    p.add_argument("--stage4_manifest", required=True)
    p.add_argument("--stage3_manifest", required=True)
    p.set_defaults(func=do_stage5_legacy)



def _maybe_add_stage5_v3_scaffold_parser(subparsers_action) -> None:
    if "stage5_v3_scaffold" in subparsers_action.choices:
        return
    p = subparsers_action.add_parser(
        "stage5_v3_scaffold",
        help="Build and save the typed Stage 5 v3 scaffold bundle without changing runtime behavior",
    )
    p.add_argument("--stage4_manifest", required=True)
    p.add_argument("--stage3_manifest", required=True)
    p.add_argument("--output_json", default=None)
    p.set_defaults(func=do_stage5_v3_scaffold)



def build_parser():
    parser = build_parser_layered_v2()
    sub = _find_subparsers_action(parser)
    _maybe_add_stage5_alias_parser(sub)
    _maybe_add_stage5_v3_scaffold_parser(sub)
    return parser

# ===== FINAL CLI ENTRYPOINT FIXES =====
_DEFER_CLI_ENTRYPOINT_UNTIL_EOF = True


def _finalized_main_entrypoint() -> None:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)



# ===== STAGE5 V3 STATE MACHINE RUNTIME =====
# Real runtime replacement for Stage 5 transitions. This block intentionally keeps
# legacy proposal/scoring helpers available, but removes legacy state transitions
# from being the default runtime path.

STAGE5_V3_RUNTIME_NAME = "stage5_v3_state_machine"

STAGE5_V3_VISIBLE_STATES = {"visible", "relinked"}
STAGE5_V3_HOLD_STATES = {"weak_visible_hold"}
STAGE5_V3_OFFSCREEN_STATES = {
    "offscreen_left",
    "offscreen_right",
    "offscreen_top",
    "offscreen_bottom",
}
STAGE5_V3_REACQUIRE_STATES = {
    "reacquire_local",
    "reacquire_detector",
    "reacquire_edge_return",
    "lost",
    "manual_relock_needed",
} | STAGE5_V3_OFFSCREEN_STATES
STAGE5_V3_LOCAL_MODE_STATES = STAGE5_V3_HOLD_STATES | STAGE5_V3_REACQUIRE_STATES
STAGE5_V3_ALL_STATES = STAGE5_V3_VISIBLE_STATES | STAGE5_V3_HOLD_STATES | STAGE5_V3_REACQUIRE_STATES

# Rebind the public state groups so downstream timeline/eval/debug helpers see the v3 states.
STAGE5_VISIBLE_STATES = STAGE5_V3_VISIBLE_STATES
STAGE5_HOLD_STATES = STAGE5_V3_HOLD_STATES
STAGE5_REACQUIRE_STATES = STAGE5_V3_REACQUIRE_STATES
STAGE5_OFFSCREEN_STATES = STAGE5_V3_OFFSCREEN_STATES
STAGE5_LOCAL_MODE_STATES = STAGE5_V3_LOCAL_MODE_STATES


def stage5_state_supports_detector_rescue(state: str) -> bool:
    return str(state or "") in STAGE5_V3_LOCAL_MODE_STATES


@dataclass(frozen=True)
class Stage5V3StatePolicy:
    state_name: str
    allowed_candidate_families: Tuple[str, ...]
    min_composite: float
    min_fixed: float
    min_identity: float
    min_verifier: float
    require_anchor: bool = True
    prefer_detector: bool = False
    edge_return_bias: bool = False
    local_mode_active: bool = False
    memory_update_mode: str = "never"  # never | spatial_only | safe_adaptive


@dataclass
class Stage5V3FrameDecision:
    previous_state: str
    current_state: str
    state_reason: str
    target_visible: bool
    accepted_candidate: Optional[Dict[str, Any]] = None
    top_candidate: Optional[Dict[str, Any]] = None
    dangerous_flag: bool = False
    ambiguity_flag: bool = False
    offscreen_flag: bool = False
    offscreen_edge: Optional[str] = None
    update_allowed: bool = False
    relink_triggered: bool = False
    relink_confirmed: bool = False
    memory_update_mode: str = "never"


def stage5_v3_normalize_state(state: Any) -> str:
    state_text = str(state or "visible")
    mapping = {
        "reacquire_pending": "reacquire_local",
        "bootstrap_seeded": "visible",
    }
    state_text = mapping.get(state_text, state_text)
    if state_text not in STAGE5_V3_ALL_STATES:
        return "visible"
    return state_text



def stage5_v3_candidate_family(proposal_source: Optional[str]) -> str:
    src = str(proposal_source or "").strip().lower()
    if src == "roi_detector" or src.startswith("roi_detector"):
        return "detector"
    if src == "layer_a_memory_flow":
        return "layer_a"
    if "template" in src:
        return "local_template"
    return "local_template"



def stage5_v3_expected_edge_for_state(state: str) -> Optional[str]:
    state = str(state or "")
    if state.startswith("offscreen_"):
        return state.split("offscreen_", 1)[1]
    return None



def stage5_v3_candidate_touches_edge(
    bbox_xyxy: Optional[Dict[str, int]],
    edge: Optional[str],
    frame_w: int,
    frame_h: int,
    margin_px: int = 24,
) -> bool:
    if bbox_xyxy is None or edge is None:
        return False
    x1 = int(bbox_xyxy["x1"])
    y1 = int(bbox_xyxy["y1"])
    x2 = int(bbox_xyxy["x2"])
    y2 = int(bbox_xyxy["y2"])
    if edge == "left":
        return x1 <= int(margin_px)
    if edge == "right":
        return x2 >= int(frame_w - 1 - margin_px)
    if edge == "top":
        return y1 <= int(margin_px)
    if edge == "bottom":
        return y2 >= int(frame_h - 1 - margin_px)
    return False



def stage5_v3_build_state_policies(cfg: Stage5Config) -> Dict[str, Stage5V3StatePolicy]:
    relink_verifier_min = max(0.58, float(cfg.relink_min_identity_confirmation) - 0.05)
    return {
        "visible": Stage5V3StatePolicy(
            state_name="visible",
            allowed_candidate_families=("layer_a", "local_template", "detector"),
            min_composite=float(cfg.strong_visible_composite_min),
            min_fixed=float(cfg.visible_min_fixed_confirmation),
            min_identity=float(cfg.visible_min_identity_confirmation),
            min_verifier=0.52,
            require_anchor=True,
            prefer_detector=False,
            edge_return_bias=False,
            local_mode_active=False,
            memory_update_mode="safe_adaptive",
        ),
        "weak_visible_hold": Stage5V3StatePolicy(
            state_name="weak_visible_hold",
            allowed_candidate_families=("layer_a", "local_template", "detector"),
            min_composite=float(cfg.weak_visible_composite_min),
            min_fixed=float(cfg.visible_min_fixed_confirmation),
            min_identity=float(cfg.visible_min_identity_confirmation),
            min_verifier=0.48,
            require_anchor=False,
            prefer_detector=False,
            edge_return_bias=False,
            local_mode_active=True,
            memory_update_mode="spatial_only",
        ),
        "reacquire_local": Stage5V3StatePolicy(
            state_name="reacquire_local",
            allowed_candidate_families=("layer_a", "local_template", "detector"),
            min_composite=float(cfg.relink_composite_min),
            min_fixed=float(cfg.relink_min_fixed_confirmation),
            min_identity=float(cfg.relink_min_identity_confirmation),
            min_verifier=relink_verifier_min,
            require_anchor=True,
            prefer_detector=False,
            edge_return_bias=False,
            local_mode_active=True,
            memory_update_mode="safe_adaptive",
        ),
        "reacquire_detector": Stage5V3StatePolicy(
            state_name="reacquire_detector",
            allowed_candidate_families=("detector", "layer_a", "local_template"),
            min_composite=max(float(cfg.relink_composite_min), 0.76),
            min_fixed=float(cfg.relink_min_fixed_confirmation),
            min_identity=float(cfg.relink_min_identity_confirmation),
            min_verifier=max(0.60, relink_verifier_min),
            require_anchor=True,
            prefer_detector=True,
            edge_return_bias=False,
            local_mode_active=True,
            memory_update_mode="safe_adaptive",
        ),
        "reacquire_edge_return": Stage5V3StatePolicy(
            state_name="reacquire_edge_return",
            allowed_candidate_families=("detector", "layer_a", "local_template"),
            min_composite=max(float(cfg.relink_composite_min), 0.76),
            min_fixed=float(cfg.relink_min_fixed_confirmation),
            min_identity=float(cfg.relink_min_identity_confirmation),
            min_verifier=max(0.60, relink_verifier_min),
            require_anchor=True,
            prefer_detector=True,
            edge_return_bias=True,
            local_mode_active=True,
            memory_update_mode="safe_adaptive",
        ),
        "offscreen_left": Stage5V3StatePolicy(
            state_name="offscreen_left",
            allowed_candidate_families=("detector", "layer_a", "local_template"),
            min_composite=max(float(cfg.relink_composite_min), 0.76),
            min_fixed=float(cfg.relink_min_fixed_confirmation),
            min_identity=float(cfg.relink_min_identity_confirmation),
            min_verifier=max(0.60, relink_verifier_min),
            require_anchor=True,
            prefer_detector=True,
            edge_return_bias=True,
            local_mode_active=True,
            memory_update_mode="never",
        ),
        "offscreen_right": Stage5V3StatePolicy(
            state_name="offscreen_right",
            allowed_candidate_families=("detector", "layer_a", "local_template"),
            min_composite=max(float(cfg.relink_composite_min), 0.76),
            min_fixed=float(cfg.relink_min_fixed_confirmation),
            min_identity=float(cfg.relink_min_identity_confirmation),
            min_verifier=max(0.60, relink_verifier_min),
            require_anchor=True,
            prefer_detector=True,
            edge_return_bias=True,
            local_mode_active=True,
            memory_update_mode="never",
        ),
        "offscreen_top": Stage5V3StatePolicy(
            state_name="offscreen_top",
            allowed_candidate_families=("detector", "layer_a", "local_template"),
            min_composite=max(float(cfg.relink_composite_min), 0.76),
            min_fixed=float(cfg.relink_min_fixed_confirmation),
            min_identity=float(cfg.relink_min_identity_confirmation),
            min_verifier=max(0.60, relink_verifier_min),
            require_anchor=True,
            prefer_detector=True,
            edge_return_bias=True,
            local_mode_active=True,
            memory_update_mode="never",
        ),
        "offscreen_bottom": Stage5V3StatePolicy(
            state_name="offscreen_bottom",
            allowed_candidate_families=("detector", "layer_a", "local_template"),
            min_composite=max(float(cfg.relink_composite_min), 0.76),
            min_fixed=float(cfg.relink_min_fixed_confirmation),
            min_identity=float(cfg.relink_min_identity_confirmation),
            min_verifier=max(0.60, relink_verifier_min),
            require_anchor=True,
            prefer_detector=True,
            edge_return_bias=True,
            local_mode_active=True,
            memory_update_mode="never",
        ),
        "relinked": Stage5V3StatePolicy(
            state_name="relinked",
            allowed_candidate_families=("layer_a", "local_template", "detector"),
            min_composite=float(cfg.relink_composite_min),
            min_fixed=float(cfg.relink_min_fixed_confirmation),
            min_identity=float(cfg.relink_min_identity_confirmation),
            min_verifier=relink_verifier_min,
            require_anchor=True,
            prefer_detector=False,
            edge_return_bias=False,
            local_mode_active=False,
            memory_update_mode="safe_adaptive",
        ),
        "lost": Stage5V3StatePolicy(
            state_name="lost",
            allowed_candidate_families=("detector", "layer_a", "local_template"),
            min_composite=max(float(cfg.relink_composite_min), 0.80),
            min_fixed=float(cfg.relink_min_fixed_confirmation),
            min_identity=max(float(cfg.relink_min_identity_confirmation), 0.68),
            min_verifier=max(0.64, relink_verifier_min),
            require_anchor=True,
            prefer_detector=True,
            edge_return_bias=False,
            local_mode_active=True,
            memory_update_mode="safe_adaptive",
        ),
        "manual_relock_needed": Stage5V3StatePolicy(
            state_name="manual_relock_needed",
            allowed_candidate_families=("detector",),
            min_composite=0.86,
            min_fixed=max(float(cfg.relink_min_fixed_confirmation), 0.56),
            min_identity=max(float(cfg.relink_min_identity_confirmation), 0.72),
            min_verifier=0.74,
            require_anchor=True,
            prefer_detector=True,
            edge_return_bias=False,
            local_mode_active=True,
            memory_update_mode="never",
        ),
    }



def stage5_v3_build_search_region(
    frame_bgr,
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> Tuple[Dict[str, int], Dict[str, int]]:
    frame_h, frame_w = frame_bgr.shape[:2]
    state = stage5_v3_normalize_state(memory.get("state", "visible"))
    policy = stage5_v3_build_state_policies(cfg).get(state, stage5_v3_build_state_policies(cfg)["visible"])
    memory["local_mode_active"] = bool(policy.local_mode_active)

    if policy.local_mode_active:
        ref_bbox = memory.get("last_confident_bbox_xyxy") or memory.get("last_selected_bbox_xyxy")
    else:
        ref_bbox = memory.get("last_selected_bbox_xyxy") or memory.get("last_confident_bbox_xyxy")
    if ref_bbox is None:
        raise RuntimeError("Stage 5 v3 search region cannot be built without a reference bbox")

    predicted_center = stage5_predict_center(memory)
    if policy.local_mode_active:
        predicted_center = memory.get("last_confident_center_xy") or predicted_center

    ref_w, ref_h = stage5_bbox_size_xy(ref_bbox)
    ref_w = max(12.0, ref_w)
    ref_h = max(12.0, ref_h)

    predicted_bbox = stage5_make_bbox_from_center_and_size(
        center_xy=predicted_center,
        width=ref_w,
        height=ref_h,
        frame_width=frame_w,
        frame_height=frame_h,
    )
    if predicted_bbox is None:
        predicted_bbox = ref_bbox.copy()

    lost_frame_count = int(memory.get("lost_frame_count", 0))
    if state in STAGE5_V3_VISIBLE_STATES:
        expand_ratio = float(cfg.visible_search_expand_ratio)
    elif state == "weak_visible_hold":
        expand_ratio = float(cfg.weak_search_expand_ratio)
    elif state == "reacquire_local":
        expand_ratio = min(float(cfg.max_search_expand_ratio), float(cfg.weak_search_expand_ratio) + 0.30 + lost_frame_count * 0.08)
    elif state == "reacquire_detector":
        expand_ratio = min(float(cfg.max_search_expand_ratio), float(cfg.lost_search_expand_ratio) + lost_frame_count * 0.12)
    elif state == "reacquire_edge_return" or state in STAGE5_V3_OFFSCREEN_STATES:
        expand_ratio = min(
            float(cfg.max_search_expand_ratio),
            float(cfg.danger_search_expand_ratio_large) + lost_frame_count * float(cfg.danger_search_growth_per_lost_frame),
        )
    else:
        expand_ratio = min(
            float(cfg.max_search_expand_ratio),
            float(cfg.lost_search_expand_ratio) + lost_frame_count * float(cfg.lost_search_expand_growth_per_frame),
        )

    expected_edge = memory.get("offscreen_expected_edge") or stage5_v3_expected_edge_for_state(state)
    if policy.edge_return_bias and expected_edge is not None:
        predicted_center = stage5_bias_center_for_offscreen_state(
            state=f"offscreen_{expected_edge}",
            predicted_center_xy=predicted_center,
            ref_bbox=ref_bbox,
            frame_w=frame_w,
            frame_h=frame_h,
        )
        predicted_bbox = stage5_make_bbox_from_center_and_size(
            center_xy=predicted_center,
            width=ref_w,
            height=ref_h,
            frame_width=frame_w,
            frame_height=frame_h,
        ) or predicted_bbox

    search_region_xyxy = stage5_safe_expand_bbox_xyxy(
        bbox_xyxy=predicted_bbox,
        expand_ratio=expand_ratio,
        image_w=frame_w,
        image_h=frame_h,
        min_pad_px=12,
    )
    if search_region_xyxy is None:
        search_region_xyxy = predicted_bbox.copy()

    search_region_xyxy = make_valid_bbox_xyxy_or_none(
        x1=search_region_xyxy["x1"],
        y1=search_region_xyxy["y1"],
        x2=search_region_xyxy["x2"],
        y2=search_region_xyxy["y2"],
        image_w=frame_w,
        image_h=frame_h,
    )
    if search_region_xyxy is None:
        search_region_xyxy = {"x1": 0, "y1": 0, "x2": int(frame_w - 1), "y2": int(frame_h - 1)}

    return search_region_xyxy, predicted_center



def stage5_v3_fuse_candidate_scores(
    scored: Dict[str, Any],
    proposal: Dict[str, Any],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    raw_composite = stage5_float_or_none(scored.get("composite_score"))
    verifier = stage5_lightweight_yesno_verifier(scored=scored, proposal=proposal, memory=memory, cfg=cfg)
    verifier_score = stage5_float_or_none(verifier.get("yes_prob"))
    layer_a_track_score = stage5_float_or_none(proposal.get("layer_a_track_score"))

    terms = []
    weights = []
    if raw_composite is not None:
        terms.append(float(raw_composite))
        weights.append(float(DEFAULT_STAGE5_LAYERED_PATCH_CFG.layered_raw_weight))
    if verifier_score is not None:
        terms.append(float(verifier_score))
        weights.append(float(DEFAULT_STAGE5_LAYERED_PATCH_CFG.layered_verifier_weight))
    if layer_a_track_score is not None:
        terms.append(float(layer_a_track_score))
        weights.append(float(DEFAULT_STAGE5_LAYERED_PATCH_CFG.layered_layer_a_weight))

    fused = None
    if terms:
        total_w = float(sum(weights))
        fused = stage5_clamp01(float(sum(v * w for v, w in zip(terms, weights)) / total_w))

    label = verifier.get("label")
    if label == "reject" and fused is not None:
        fused = min(fused, 0.42)
    if label == "accept" and fused is not None:
        identity_tmp = stage5_float_or_none(scored.get("identity_similarity_hint"))
        if identity_tmp is not None and float(identity_tmp) >= 0.68:
            fused = stage5_clamp01(float(fused) + 0.03)

    return fused, verifier_score, label



def stage5_v3_rank_candidates(
    frame_bgr,
    search_region_xyxy: Dict[str, int],
    predicted_center_xy: Dict[str, int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> List[Dict[str, Any]]:
    proposals = stage5_generate_candidate_proposals(
        frame_bgr=frame_bgr,
        search_region_xyxy=search_region_xyxy,
        memory=memory,
        cfg=cfg,
    )
    state = stage5_v3_normalize_state(memory.get("state", "visible"))
    policies = stage5_v3_build_state_policies(cfg)
    policy = policies.get(state, policies["visible"])

    ranked_candidates: List[Dict[str, Any]] = []
    for proposal in proposals:
        candidate_bbox_xyxy = proposal.get("candidate_bbox_xyxy")
        if candidate_bbox_xyxy is None:
            continue
        scored = stage5_score_candidate(
            frame_bgr=frame_bgr,
            candidate_bbox_xyxy=candidate_bbox_xyxy,
            predicted_center_xy=predicted_center_xy,
            memory=memory,
            cfg=cfg,
        )
        fused_composite, verifier_score, verifier_label = stage5_v3_fuse_candidate_scores(scored, proposal, memory, cfg)
        proposal_source = proposal.get("proposal_source")
        family = stage5_v3_candidate_family(proposal_source)
        fixed_score = stage5_float_or_none(scored.get("match_score_fixed"))
        identity_score = stage5_float_or_none(scored.get("identity_similarity_hint"))
        motion_score = stage5_float_or_none(scored.get("motion_consistency_hint"))
        layer_a_bonus = 1.0 if family == "layer_a" else 0.0
        detector_bonus = 1.0 if family == "detector" else 0.0

        if policy.prefer_detector:
            rank_tuple = (
                detector_bonus,
                verifier_score if verifier_score is not None else -1.0,
                identity_score if identity_score is not None else -1.0,
                fused_composite if fused_composite is not None else -1.0,
                fixed_score if fixed_score is not None else -1.0,
                motion_score if motion_score is not None else -1.0,
                layer_a_bonus,
            )
        elif policy.local_mode_active:
            rank_tuple = (
                verifier_score if verifier_score is not None else -1.0,
                identity_score if identity_score is not None else -1.0,
                fixed_score if fixed_score is not None else -1.0,
                fused_composite if fused_composite is not None else -1.0,
                motion_score if motion_score is not None else -1.0,
                layer_a_bonus,
                detector_bonus,
            )
        else:
            rank_tuple = (
                fused_composite if fused_composite is not None else -1.0,
                verifier_score if verifier_score is not None else -1.0,
                identity_score if identity_score is not None else -1.0,
                fixed_score if fixed_score is not None else -1.0,
                motion_score if motion_score is not None else -1.0,
                layer_a_bonus,
                detector_bonus,
            )

        ranked_candidates.append({
            "candidate_bbox_xyxy": candidate_bbox_xyxy,
            "proposal_source": proposal_source,
            "proposal_family": family,
            "proposal_layer": proposal.get("proposal_layer") or ("B" if family == "detector" else ("A" if family == "layer_a" else "local")),
            "proposal_template_scale": proposal.get("proposal_template_scale"),
            "proposal_raw_match_score": proposal.get("proposal_raw_match_score"),
            "layer_a_track_score": stage5_float_or_none(proposal.get("layer_a_track_score")),
            "layer_a_point_count": int(proposal.get("layer_a_point_count", 0)) if proposal.get("layer_a_point_count") is not None else 0,
            **scored,
            "verifier_score": round_float(verifier_score, 4) if verifier_score is not None else None,
            "verifier_label": verifier_label,
            "raw_composite_score_after_scoring": scored.get("composite_score"),
            "composite_score": round_float(fused_composite, 4) if fused_composite is not None else None,
            "_rank_tuple": rank_tuple,
        })

    ranked_candidates.sort(key=lambda x: x["_rank_tuple"], reverse=True)

    if not ranked_candidates:
        return ranked_candidates

    best = ranked_candidates[0]
    best_bbox = best["candidate_bbox_xyxy"]
    best_center = bbox_center_xy(best_bbox)
    best_composite = stage5_float_or_none(best.get("composite_score"))

    ref_bbox = memory.get("last_confident_bbox_xyxy") or memory.get("last_selected_bbox_xyxy")
    ref_diag = max(24.0, stage5_bbox_diag(ref_bbox))
    nearby_dist_threshold = ref_diag * float(cfg.dangerous_nearby_center_dist_bbox_diag)

    nearby_candidate_count = 0
    nearby_high_score_candidate_count = 0
    close_overlap_candidate_count = 0
    second_best = stage5_float_or_none(ranked_candidates[1].get("composite_score")) if len(ranked_candidates) >= 2 else None
    best_rank_gap = None
    if best_composite is not None and second_best is not None:
        best_rank_gap = float(best_composite - second_best)

    for other in ranked_candidates[1:]:
        other_bbox = other["candidate_bbox_xyxy"]
        other_center = bbox_center_xy(other_bbox)
        center_dist = stage5_center_distance_xy(best_center, other_center)
        iou_with_best = stage5_iou_xyxy(best_bbox, other_bbox)
        is_nearby = bool(
            (center_dist is not None and center_dist <= nearby_dist_threshold)
            or iou_with_best >= float(cfg.dangerous_overlap_iou_threshold)
        )
        if not is_nearby:
            continue
        nearby_candidate_count += 1
        if iou_with_best >= float(cfg.dangerous_overlap_iou_threshold):
            close_overlap_candidate_count += 1
        other_composite = stage5_float_or_none(other.get("composite_score"))
        if best_composite is not None and other_composite is not None and (best_composite - other_composite) <= float(cfg.dangerous_nearby_score_delta_max):
            nearby_high_score_candidate_count += 1

    best.update({
        "proposal_count": len(ranked_candidates),
        "second_best_composite_score": round_float(second_best, 4) if second_best is not None else None,
        "best_rank_gap": round_float(best_rank_gap, 4) if best_rank_gap is not None else None,
        "nearby_candidate_count": int(nearby_candidate_count),
        "nearby_high_score_candidate_count": int(nearby_high_score_candidate_count),
        "close_overlap_candidate_count": int(close_overlap_candidate_count),
    })
    for cand in ranked_candidates:
        cand.setdefault("best_rank_gap", best.get("best_rank_gap"))
        cand.setdefault("nearby_candidate_count", best.get("nearby_candidate_count", 0))
        cand.setdefault("nearby_high_score_candidate_count", best.get("nearby_high_score_candidate_count", 0))
        cand.setdefault("close_overlap_candidate_count", best.get("close_overlap_candidate_count", 0))
        cand.pop("_rank_tuple", None)
    return ranked_candidates



def stage5_v3_safe_anchor_confirmation(candidate: Dict[str, Any], cfg: Stage5Config) -> bool:
    fixed = stage5_float_or_none(candidate.get("match_score_fixed"))
    identity = stage5_float_or_none(candidate.get("identity_similarity_hint"))
    return bool(
        (fixed is not None and float(fixed) >= float(cfg.visible_min_fixed_confirmation))
        or (identity is not None and float(identity) >= float(cfg.visible_min_identity_confirmation))
    )



def stage5_v3_strong_anchor_confirmation(candidate: Dict[str, Any], cfg: Stage5Config) -> bool:
    fixed = stage5_float_or_none(candidate.get("match_score_fixed"))
    identity = stage5_float_or_none(candidate.get("identity_similarity_hint"))
    return bool(
        (fixed is not None and float(fixed) >= float(cfg.relink_min_fixed_confirmation))
        or (identity is not None and float(identity) >= float(cfg.relink_min_identity_confirmation))
    )



def stage5_v3_danger_confirmation(candidate: Dict[str, Any], cfg: Stage5Config) -> bool:
    composite = stage5_float_or_none(candidate.get("composite_score"))
    motion = stage5_float_or_none(candidate.get("motion_consistency_hint"))
    fixed = stage5_float_or_none(candidate.get("match_score_fixed"))
    identity = stage5_float_or_none(candidate.get("identity_similarity_hint"))
    rank_gap = stage5_float_or_none(candidate.get("best_rank_gap"))
    if composite is None or motion is None:
        return False
    anchor_ok = bool(
        (fixed is not None and float(fixed) >= float(cfg.dangerous_visible_min_fixed_confirmation))
        or (identity is not None and float(identity) >= float(cfg.dangerous_visible_min_identity_confirmation))
    )
    rank_ok = rank_gap is None or float(rank_gap) >= float(cfg.dangerous_visible_min_rank_gap)
    return bool(
        anchor_ok
        and float(composite) >= float(cfg.dangerous_visible_min_composite)
        and float(motion) >= float(cfg.dangerous_visible_min_motion)
        and rank_ok
        and (not bool(candidate.get("bbox_collapse")))
    )



def stage5_v3_candidate_passes_policy(
    candidate: Dict[str, Any],
    policy: Stage5V3StatePolicy,
    cfg: Stage5Config,
    *,
    dangerous_flag: bool,
    ambiguity_flag: bool,
    expected_edge: Optional[str],
    frame_w: int,
    frame_h: int,
) -> Tuple[bool, str]:
    family = str(candidate.get("proposal_family") or "")
    if family not in set(policy.allowed_candidate_families):
        return False, f"family_blocked:{family}"

    composite = stage5_float_or_none(candidate.get("composite_score"))
    verifier = stage5_float_or_none(candidate.get("verifier_score"))
    fixed = stage5_float_or_none(candidate.get("match_score_fixed"))
    identity = stage5_float_or_none(candidate.get("identity_similarity_hint"))
    if composite is None or float(composite) < float(policy.min_composite):
        return False, "composite_below_state_min"
    if verifier is not None and float(verifier) < float(policy.min_verifier):
        return False, "verifier_below_state_min"
    if policy.require_anchor:
        anchor_ok = bool(
            (fixed is not None and float(fixed) >= float(policy.min_fixed))
            or (identity is not None and float(identity) >= float(policy.min_identity))
        )
        if not anchor_ok:
            return False, "anchor_below_state_min"

    if policy.prefer_detector and family != "detector":
        # do not block exceptionally strong local candidates, but prevent weak local rescues.
        if composite is None or float(composite) < max(float(policy.min_composite), 0.84):
            return False, f"detector_priority_block:{family}"

    if policy.edge_return_bias and expected_edge is not None:
        if not stage5_v3_candidate_touches_edge(candidate.get("candidate_bbox_xyxy"), expected_edge, frame_w, frame_h):
            if composite is None or float(composite) < 0.84:
                return False, f"edge_return_block:{expected_edge}"

    if dangerous_flag or ambiguity_flag:
        if not stage5_v3_danger_confirmation(candidate, cfg):
            return False, "danger_guard_failed"

    if candidate.get("verifier_label") == "reject" and (composite is None or float(composite) < 0.82):
        return False, "verifier_reject"

    return True, "accepted_by_state_policy"



def stage5_v3_choose_candidate_for_state(
    ranked_candidates: List[Dict[str, Any]],
    state: str,
    memory: Dict[str, Any],
    cfg: Stage5Config,
    *,
    dangerous_flag: bool,
    ambiguity_flag: bool,
    frame_w: int,
    frame_h: int,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], str]:
    policies = stage5_v3_build_state_policies(cfg)
    policy = policies.get(state, policies["visible"])
    expected_edge = memory.get("offscreen_expected_edge") or stage5_v3_expected_edge_for_state(state)
    top_candidate = ranked_candidates[0] if ranked_candidates else None
    if not ranked_candidates:
        return None, None, "no_ranked_candidates"

    for candidate in ranked_candidates:
        ok, reason = stage5_v3_candidate_passes_policy(
            candidate,
            policy,
            cfg,
            dangerous_flag=dangerous_flag,
            ambiguity_flag=ambiguity_flag,
            expected_edge=expected_edge,
            frame_w=frame_w,
            frame_h=frame_h,
        )
        candidate["state_policy_reason"] = reason
        if ok:
            return candidate, top_candidate, reason

    return None, top_candidate, str(top_candidate.get("state_policy_reason") or "no_candidate_passed_state_policy")



def stage5_v3_should_allow_memory_update(
    next_state: str,
    candidate: Optional[Dict[str, Any]],
    cfg: Stage5Config,
    *,
    dangerous_flag: bool,
    ambiguity_flag: bool,
    hard_identity_risk: bool,
) -> Tuple[bool, str]:
    if candidate is None:
        return False, "no_candidate"
    if next_state not in STAGE5_V3_VISIBLE_STATES:
        return False, f"state_block:{next_state}"
    if dangerous_flag:
        return False, "dangerous_state_block"
    if ambiguity_flag:
        return False, "ambiguity_state_block"
    if hard_identity_risk:
        return False, "hard_identity_risk_block"

    composite = stage5_float_or_none(candidate.get("composite_score"))
    motion = stage5_float_or_none(candidate.get("motion_consistency_hint"))
    fixed = stage5_float_or_none(candidate.get("match_score_fixed"))
    identity = stage5_float_or_none(candidate.get("identity_similarity_hint"))
    scale = stage5_float_or_none(candidate.get("scale_ratio_hint"))

    if composite is None or float(composite) < float(cfg.safe_update_composite_min):
        return False, "composite_below_safe_update_min"
    if motion is None or float(motion) < float(cfg.safe_update_motion_min):
        return False, "motion_below_safe_update_min"
    if scale is None or not (float(cfg.safe_update_scale_min) <= float(scale) <= float(cfg.safe_update_scale_max)):
        return False, "scale_outside_safe_update_band"
    anchor_ok = bool(
        (fixed is not None and float(fixed) >= float(cfg.safe_update_fixed_min))
        or (identity is not None and float(identity) >= float(cfg.safe_update_identity_min))
    )
    if not anchor_ok:
        return False, "anchor_below_safe_update_min"
    return True, "safe_adaptive_update_allowed"



def stage5_v3_should_allow_spatial_hold_update(
    candidate: Optional[Dict[str, Any]],
    cfg: Stage5Config,
    *,
    dangerous_flag: bool,
    ambiguity_flag: bool,
    hard_identity_risk: bool,
) -> Tuple[bool, str]:
    if candidate is None:
        return False, "no_candidate"
    if dangerous_flag or ambiguity_flag or hard_identity_risk:
        return False, "danger_or_ambiguity_blocks_spatial_update"
    motion = stage5_float_or_none(candidate.get("motion_consistency_hint"))
    if motion is None or float(motion) < float(cfg.dangerous_visible_min_motion):
        return False, "motion_too_weak_for_spatial_hold"
    if not stage5_v3_safe_anchor_confirmation(candidate, cfg):
        return False, "anchor_too_weak_for_spatial_hold"
    return True, "weak_hold_spatial_update_allowed"



def stage5_v3_next_state_without_accepted_candidate(
    current_state: str,
    memory: Dict[str, Any],
    cfg: Stage5Config,
    *,
    offscreen_edge: Optional[str],
    top_candidate_exists: bool,
    ambiguity_flag: bool,
) -> Tuple[str, str]:
    projected_lost = int(memory.get("lost_frame_count", 0)) + 1
    ambiguity_hold_count = int(memory.get("ambiguity_hold_count", 0))

    if projected_lost >= int(cfg.manual_relock_after_lost_frames):
        return "manual_relock_needed", "manual_relock_threshold_reached"

    if offscreen_edge is not None:
        return f"offscreen_{offscreen_edge}", f"offscreen_edge_detected:{offscreen_edge}"

    if current_state in STAGE5_V3_VISIBLE_STATES:
        if top_candidate_exists and ambiguity_flag and ambiguity_hold_count < int(cfg.ambiguity_hold_reacquire_after):
            return "weak_visible_hold", "ambiguous_candidate_hold"
        return "reacquire_local", "visible_to_reacquire_local"

    if current_state == "weak_visible_hold":
        if top_candidate_exists and ambiguity_flag and ambiguity_hold_count < int(cfg.ambiguity_hold_reacquire_after):
            return "weak_visible_hold", "hold_due_to_ambiguity"
        if projected_lost >= max(2, int(cfg.offscreen_reacquire_after)):
            return "reacquire_detector", "weak_hold_escalated_to_detector"
        return "reacquire_local", "weak_hold_to_local_reacquire"

    if current_state in STAGE5_V3_OFFSCREEN_STATES:
        return "reacquire_edge_return", "offscreen_to_edge_return"

    if current_state == "reacquire_local":
        if projected_lost >= 2:
            return "reacquire_detector", "local_reacquire_escalated_to_detector"
        return "reacquire_local", "stay_local_reacquire"

    if current_state == "reacquire_edge_return":
        if projected_lost >= int(cfg.no_candidate_lost_after):
            return "lost", "edge_return_escalated_to_lost"
        return "reacquire_edge_return", "stay_edge_return"

    if current_state == "reacquire_detector":
        if projected_lost >= int(cfg.no_candidate_lost_after):
            return "lost", "detector_reacquire_escalated_to_lost"
        return "reacquire_detector", "stay_detector_reacquire"

    if current_state == "lost":
        return "lost", "remain_lost"

    return "manual_relock_needed", "manual_relock_persistent"



def stage5_v3_make_frame_decision(
    current_state: str,
    accepted_candidate: Optional[Dict[str, Any]],
    top_candidate: Optional[Dict[str, Any]],
    memory: Dict[str, Any],
    cfg: Stage5Config,
    *,
    dangerous_flag: bool,
    ambiguity_flag: bool,
    hard_identity_risk: bool,
    offscreen_edge: Optional[str],
) -> Stage5V3FrameDecision:
    current_state = stage5_v3_normalize_state(current_state)
    offscreen_flag = bool(offscreen_edge is not None)

    if accepted_candidate is None:
        next_state, reason = stage5_v3_next_state_without_accepted_candidate(
            current_state,
            memory,
            cfg,
            offscreen_edge=offscreen_edge,
            top_candidate_exists=top_candidate is not None,
            ambiguity_flag=ambiguity_flag,
        )
        return Stage5V3FrameDecision(
            previous_state=current_state,
            current_state=next_state,
            state_reason=reason,
            target_visible=False,
            accepted_candidate=None,
            top_candidate=top_candidate,
            dangerous_flag=bool(dangerous_flag),
            ambiguity_flag=bool(ambiguity_flag),
            offscreen_flag=offscreen_flag,
            offscreen_edge=offscreen_edge,
            update_allowed=False,
            relink_triggered=next_state in STAGE5_V3_REACQUIRE_STATES,
            relink_confirmed=False,
            memory_update_mode="never",
        )

    strong_visible = bool(
        stage5_v3_safe_anchor_confirmation(accepted_candidate, cfg)
        and stage5_float_or_none(accepted_candidate.get("composite_score")) is not None
        and float(accepted_candidate.get("composite_score")) >= float(cfg.strong_visible_composite_min)
    )
    strong_relink = bool(
        stage5_v3_strong_anchor_confirmation(accepted_candidate, cfg)
        and stage5_float_or_none(accepted_candidate.get("composite_score")) is not None
        and float(accepted_candidate.get("composite_score")) >= float(cfg.relink_composite_min)
    )

    if dangerous_flag or ambiguity_flag or hard_identity_risk:
        if not stage5_v3_danger_confirmation(accepted_candidate, cfg):
            next_state, reason = stage5_v3_next_state_without_accepted_candidate(
                current_state,
                memory,
                cfg,
                offscreen_edge=offscreen_edge,
                top_candidate_exists=True,
                ambiguity_flag=True,
            )
            return Stage5V3FrameDecision(
                previous_state=current_state,
                current_state=next_state,
                state_reason=f"danger_or_ambiguity_reject:{reason}",
                target_visible=False,
                accepted_candidate=None,
                top_candidate=top_candidate,
                dangerous_flag=bool(dangerous_flag),
                ambiguity_flag=bool(ambiguity_flag),
                offscreen_flag=offscreen_flag,
                offscreen_edge=offscreen_edge,
                update_allowed=False,
                relink_triggered=next_state in STAGE5_V3_REACQUIRE_STATES,
                relink_confirmed=False,
                memory_update_mode="never",
            )

    if current_state in STAGE5_V3_REACQUIRE_STATES or current_state in STAGE5_V3_OFFSCREEN_STATES:
        next_state = "relinked" if strong_relink else "weak_visible_hold"
        reason = "reacquire_confirmed" if strong_relink else "reacquire_partial_hold"
    elif current_state == "weak_visible_hold":
        next_state = "visible" if strong_visible else "weak_visible_hold"
        reason = "hold_recovered_to_visible" if strong_visible else "hold_candidate_accepted"
    else:
        next_state = "visible" if strong_visible else "weak_visible_hold"
        reason = "visible_strong_accept" if strong_visible else "visible_degraded_to_hold"

    update_allowed, update_reason = stage5_v3_should_allow_memory_update(
        next_state,
        accepted_candidate,
        cfg,
        dangerous_flag=dangerous_flag,
        ambiguity_flag=ambiguity_flag,
        hard_identity_risk=hard_identity_risk,
    )
    memory_update_mode = "safe_adaptive" if update_allowed else ("spatial_only" if next_state == "weak_visible_hold" else "never")
    return Stage5V3FrameDecision(
        previous_state=current_state,
        current_state=next_state,
        state_reason=f"{reason}|{update_reason}",
        target_visible=True,
        accepted_candidate=accepted_candidate,
        top_candidate=top_candidate,
        dangerous_flag=bool(dangerous_flag),
        ambiguity_flag=bool(ambiguity_flag),
        offscreen_flag=offscreen_flag,
        offscreen_edge=offscreen_edge,
        update_allowed=bool(update_allowed),
        relink_triggered=current_state in STAGE5_V3_REACQUIRE_STATES or current_state in STAGE5_V3_OFFSCREEN_STATES,
        relink_confirmed=bool(next_state == "relinked"),
        memory_update_mode=memory_update_mode,
    )



def stage5_v3_apply_decision_to_memory(
    memory: Dict[str, Any],
    decision: Stage5V3FrameDecision,
    frame_index: int,
    cfg: Stage5Config,
) -> Tuple[Optional[Dict[str, int]], Optional[Dict[str, int]], Optional[str]]:
    candidate = decision.accepted_candidate
    next_state = decision.current_state
    selected_bbox_xyxy = candidate.get("candidate_bbox_xyxy") if candidate is not None else None
    selected_center_xy = bbox_center_xy(selected_bbox_xyxy) if selected_bbox_xyxy is not None else None
    composite = stage5_float_or_none(candidate.get("composite_score")) if candidate is not None else None

    if decision.target_visible and selected_bbox_xyxy is not None and next_state in STAGE5_V3_VISIBLE_STATES:
        clear_policy_counters(memory)
        stage5_register_confident_observation(
            memory=memory,
            frame_index=int(frame_index),
            bbox_xyxy=selected_bbox_xyxy,
            confidence_score=float(composite) if composite is not None else 0.0,
        )
        memory["weak_frame_count"] = 0
        memory["lost_frame_count"] = 0
        decay = float(cfg.visible_certainty_decay)
        if decision.update_allowed:
            template_entry = stage5_make_template_entry(
                candidate.get("candidate_crop_bgr"),
                score_hint=composite,
                source_label=f"{STAGE5_V3_RUNTIME_NAME}_template_update",
            )
            identity_entry = make_identity_entry(
                crop_bgr=candidate.get("candidate_crop_bgr"),
                score_hint=composite,
                source_label=f"{STAGE5_V3_RUNTIME_NAME}_identity_update",
                cfg=STAGE5_IDENTITY_CFG,
            )
            stage5_push_template(memory, template_entry, cfg)
            stage5_push_identity_entry(memory, identity_entry, cfg)
            memory["recent_safe_update_count"] = int(memory.get("recent_safe_update_count", 0)) + 1
        else:
            memory["recent_blocked_update_count"] = int(memory.get("recent_blocked_update_count", 0)) + 1
        adaptive_block_reason = None if decision.update_allowed else "state_visible_but_update_blocked"
    elif decision.target_visible and selected_bbox_xyxy is not None and next_state == "weak_visible_hold":
        allow_spatial_update, spatial_reason = stage5_v3_should_allow_spatial_hold_update(
            candidate,
            cfg,
            dangerous_flag=decision.dangerous_flag,
            ambiguity_flag=decision.ambiguity_flag,
            hard_identity_risk=bool(candidate.get("hard_identity_risk")) if candidate is not None else False,
        )
        stage5_register_weak_observation(
            memory=memory,
            frame_index=int(frame_index),
            bbox_xyxy=selected_bbox_xyxy,
            confidence_score=float(composite) if composite is not None else 0.0,
            allow_spatial_update=allow_spatial_update,
        )
        memory["weak_frame_count"] = int(memory.get("weak_frame_count", 0)) + 1
        memory["lost_frame_count"] = 0
        decay = float(cfg.weak_certainty_decay)
        adaptive_block_reason = spatial_reason
    else:
        if decision.dangerous_flag:
            memory["drift_signal_count"] = int(memory.get("drift_signal_count", 0)) + 1
        memory["weak_frame_count"] = 0
        memory["lost_frame_count"] = int(memory.get("lost_frame_count", 0)) + 1
        if next_state in STAGE5_V3_REACQUIRE_STATES or next_state in STAGE5_V3_OFFSCREEN_STATES:
            memory["relink_attempt_count"] = int(memory.get("relink_attempt_count", 0)) + 1
        decay = float(cfg.lost_certainty_decay)
        adaptive_block_reason = "no_safe_visible_candidate"

    if decision.dangerous_flag:
        memory["recent_danger_count"] = min(6, int(memory.get("recent_danger_count", 0)) + 1)
    else:
        memory["recent_danger_count"] = max(0, int(memory.get("recent_danger_count", 0)) - 1)

    if decision.offscreen_edge is not None:
        memory["offscreen_expected_edge"] = str(decision.offscreen_edge)
    elif next_state not in STAGE5_V3_OFFSCREEN_STATES and next_state != "reacquire_edge_return":
        memory["offscreen_expected_edge"] = None

    memory["state"] = next_state
    policies = stage5_v3_build_state_policies(cfg)
    memory["local_mode_active"] = bool(policies.get(next_state, policies["visible"]).local_mode_active)
    memory["local_mode_reason"] = next_state if memory["local_mode_active"] else None

    prev_certainty = float(memory.get("time_decayed_certainty", 1.0))
    if composite is None:
        memory["time_decayed_certainty"] = stage5_clamp01(prev_certainty * decay)
    else:
        memory["time_decayed_certainty"] = stage5_clamp01(prev_certainty * decay + (1.0 - decay) * float(composite))

    return selected_bbox_xyxy, selected_center_xy, adaptive_block_reason



def track_stage5_direction_v3(
    video_path: Path,
    frame_indices: List[int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []

    for frame_index in frame_indices:
        frame_info = read_video_frame_at_index(video_path, int(frame_index))
        frame_bgr = frame_info["frame_bgr"]
        frame_time_sec = round_float(frame_info.get("frame_time_sec"), 4)
        frame_h, frame_w = frame_bgr.shape[:2]

        memory["state"] = stage5_v3_normalize_state(memory.get("state", "visible"))
        previous_state = str(memory.get("state", "visible"))
        search_region_xyxy, predicted_center_xy = stage5_v3_build_search_region(
            frame_bgr=frame_bgr,
            memory=memory,
            cfg=cfg,
        )

        ranked_candidates = stage5_v3_rank_candidates(
            frame_bgr=frame_bgr,
            search_region_xyxy=search_region_xyxy,
            predicted_center_xy=predicted_center_xy,
            memory=memory,
            cfg=cfg,
        )
        top_candidate = ranked_candidates[0] if ranked_candidates else None
        candidate_bbox_xyxy = top_candidate.get("candidate_bbox_xyxy") if top_candidate is not None else None
        match_score_fixed = stage5_float_or_none(top_candidate.get("match_score_fixed")) if top_candidate is not None else None
        match_score_adaptive = stage5_float_or_none(top_candidate.get("match_score_adaptive")) if top_candidate is not None else None
        raw_composite_score = stage5_float_or_none(top_candidate.get("raw_composite_score_after_scoring")) if top_candidate is not None else None
        fused_composite_score = stage5_float_or_none(top_candidate.get("composite_score")) if top_candidate is not None else None
        scale_ratio_hint = stage5_float_or_none(top_candidate.get("scale_ratio_hint")) if top_candidate is not None else None
        motion_consistency_hint = stage5_float_or_none(top_candidate.get("motion_consistency_hint")) if top_candidate is not None else None
        appearance_similarity_hint = stage5_float_or_none(top_candidate.get("appearance_similarity_hint")) if top_candidate is not None else None
        identity_similarity_hint = stage5_float_or_none(top_candidate.get("identity_similarity_hint")) if top_candidate is not None else None
        team_color_agreement = stage5_float_or_none(top_candidate.get("team_color_agreement")) if top_candidate is not None else None
        role_side_prior = stage5_float_or_none(top_candidate.get("role_side_prior")) if top_candidate is not None else None
        boots_similarity_hint = stage5_float_or_none(top_candidate.get("boots_similarity_hint")) if top_candidate is not None else None
        verifier_score = stage5_float_or_none(top_candidate.get("verifier_score")) if top_candidate is not None else None
        verifier_label = top_candidate.get("verifier_label") if top_candidate is not None else None
        proposal_source = top_candidate.get("proposal_source") if top_candidate is not None else None
        proposal_layer = top_candidate.get("proposal_layer") if top_candidate is not None else None
        layer_a_track_score = stage5_float_or_none(top_candidate.get("layer_a_track_score")) if top_candidate is not None else None
        layer_a_point_count = int(top_candidate.get("layer_a_point_count", 0)) if top_candidate is not None else 0
        best_rank_gap = stage5_float_or_none(top_candidate.get("best_rank_gap")) if top_candidate is not None else None
        nearby_candidate_count = int(top_candidate.get("nearby_candidate_count", 0)) if top_candidate is not None else 0
        nearby_high_score_candidate_count = int(top_candidate.get("nearby_high_score_candidate_count", 0)) if top_candidate is not None else 0
        close_overlap_candidate_count = int(top_candidate.get("close_overlap_candidate_count", 0)) if top_candidate is not None else 0

        drift_diag = stage5_build_drift_diagnostics(
            memory=memory,
            cfg=cfg,
            bbox_xyxy=candidate_bbox_xyxy,
            match_score_fixed=match_score_fixed,
            match_score_adaptive=match_score_adaptive,
            identity_similarity_hint=identity_similarity_hint,
            composite_score=fused_composite_score,
            scale_ratio_hint=scale_ratio_hint,
            motion_consistency_hint=motion_consistency_hint,
            nearby_candidate_count=nearby_candidate_count,
            nearby_high_score_candidate_count=nearby_high_score_candidate_count,
            close_overlap_candidate_count=close_overlap_candidate_count,
            best_rank_gap=best_rank_gap,
        )

        dangerous_flag = bool(drift_diag.get("dangerous_scene"))
        hard_identity_risk = bool(drift_diag.get("hard_identity_risk"))
        ambiguity_flag = bool(drift_diag.get("identity_ambiguity")) or bool(hard_identity_risk)
        if best_rank_gap is not None and float(best_rank_gap) <= float(cfg.dangerous_rank_gap_max) and nearby_candidate_count > 0:
            ambiguity_flag = True
        offscreen_edge = stage5_infer_offscreen_edge(memory, frame_w=frame_w, frame_h=frame_h)

        update_policy_counters(
            memory,
            dangerous_scene=bool(dangerous_flag or ambiguity_flag),
            hard_identity_risk=hard_identity_risk,
            offscreen_edge=offscreen_edge,
        )

        accepted_candidate, top_candidate, selection_reason = stage5_v3_choose_candidate_for_state(
            ranked_candidates,
            previous_state,
            memory,
            cfg,
            dangerous_flag=dangerous_flag,
            ambiguity_flag=ambiguity_flag,
            frame_w=frame_w,
            frame_h=frame_h,
        )

        decision = stage5_v3_make_frame_decision(
            previous_state,
            accepted_candidate,
            top_candidate,
            memory,
            cfg,
            dangerous_flag=dangerous_flag,
            ambiguity_flag=ambiguity_flag,
            hard_identity_risk=hard_identity_risk,
            offscreen_edge=offscreen_edge,
        )
        selected_bbox_xyxy, selected_center_xy, adaptive_update_block_reason = stage5_v3_apply_decision_to_memory(
            memory,
            decision,
            frame_index=int(frame_index),
            cfg=cfg,
        )

        tracking_method = (
            f"{STAGE5_V3_RUNTIME_NAME}:{decision.current_state}:{proposal_source or 'no_candidate'}"
            if top_candidate is not None else f"{STAGE5_V3_RUNTIME_NAME}:{decision.current_state}:no_candidate"
        )
        record = {
            "frame_index": int(frame_index),
            "frame_time_sec": frame_time_sec,
            "state": decision.current_state,
            "previous_state": decision.previous_state,
            "current_state": decision.current_state,
            "state_reason": decision.state_reason,
            "target_visible": bool(decision.target_visible),
            "tracking_confidence_hint": round_float(memory.get("time_decayed_certainty"), 4),
            "tracking_method": tracking_method,
            "match_score_fixed": round_float(match_score_fixed, 4) if match_score_fixed is not None else None,
            "match_score_adaptive": round_float(match_score_adaptive, 4) if match_score_adaptive is not None else None,
            "raw_composite_score": round_float(raw_composite_score, 4) if raw_composite_score is not None else None,
            "danger_penalty": 0.0,
            "composite_score": round_float(fused_composite_score, 4) if fused_composite_score is not None else None,
            "candidate_bbox_xyxy": candidate_bbox_xyxy,
            "selected_target_bbox_xyxy": selected_bbox_xyxy if decision.target_visible else None,
            "search_region_xyxy": search_region_xyxy,
            "predicted_center_xy": predicted_center_xy,
            "selected_center_xy": selected_center_xy,
            "scale_ratio_hint": round_float(scale_ratio_hint, 4) if scale_ratio_hint is not None else None,
            "motion_consistency_hint": round_float(motion_consistency_hint, 4) if motion_consistency_hint is not None else None,
            "appearance_similarity_hint": round_float(appearance_similarity_hint, 4) if appearance_similarity_hint is not None else None,
            "identity_similarity_hint": round_float(identity_similarity_hint, 4) if identity_similarity_hint is not None else None,
            "team_color_agreement": round_float(team_color_agreement, 4) if team_color_agreement is not None else None,
            "role_side_prior": round_float(role_side_prior, 4) if role_side_prior is not None else None,
            "boots_similarity_hint": round_float(boots_similarity_hint, 4) if boots_similarity_hint is not None else None,
            "verifier_score": round_float(verifier_score, 4) if verifier_score is not None else None,
            "verifier_label": verifier_label,
            "proposal_source": proposal_source,
            "proposal_layer": proposal_layer,
            "layer_a_track_score": round_float(layer_a_track_score, 4) if layer_a_track_score is not None else None,
            "layer_a_point_count": layer_a_point_count,
            "fixed_adaptive_gap": drift_diag.get("fixed_adaptive_gap"),
            "best_rank_gap": drift_diag.get("best_rank_gap"),
            "drift_signal": bool(drift_diag.get("drift_signal")),
            "dangerous_scene": bool(dangerous_flag),
            "dangerous_overlap": bool(drift_diag.get("dangerous_overlap")),
            "identity_ambiguity": bool(ambiguity_flag),
            "goalmouth_crowding": bool(drift_diag.get("goalmouth_crowding")),
            "bbox_collapse": bool(drift_diag.get("bbox_collapse")),
            "hard_identity_risk": bool(hard_identity_risk),
            "adaptive_update_allowed": bool(decision.update_allowed),
            "adaptive_update_block_reason": adaptive_update_block_reason,
            "ambiguity_hold_count": int(memory.get("ambiguity_hold_count", 0)),
            "hard_identity_risk_count": int(memory.get("hard_identity_risk_count", 0)),
            "offscreen_edge_consistency_count": int(memory.get("offscreen_edge_consistency_count", 0)),
            "bbox_area_ratio_vs_recent_confident": drift_diag.get("bbox_area_ratio_vs_recent_confident"),
            "bbox_aspect_ratio_vs_recent_confident": drift_diag.get("bbox_aspect_ratio_vs_recent_confident"),
            "nearby_candidate_count": nearby_candidate_count,
            "nearby_high_score_candidate_count": nearby_high_score_candidate_count,
            "close_overlap_candidate_count": close_overlap_candidate_count,
            "relink_triggered": bool(decision.relink_triggered),
            "relink_confirmed": bool(decision.relink_confirmed),
            "local_mode_active": bool(memory.get("local_mode_active", False)),
            "offscreen_expected_edge": memory.get("offscreen_expected_edge"),
            "memory_snapshot_compact": stage5_compact_memory_snapshot(memory),
            "notes_or_reason": selection_reason,
            "dangerous_flag": bool(decision.dangerous_flag),
            "ambiguity_flag": bool(decision.ambiguity_flag),
            "offscreen_flag": bool(decision.offscreen_flag),
            "update_allowed": bool(decision.update_allowed),
            "state_machine_runtime": STAGE5_V3_RUNTIME_NAME,
        }
        records.append(record)

    return records



def build_stage5_timeline_object_v3(
    stage5_inputs: Dict[str, Any],
    video_metadata: Dict[str, Any],
    processing_plan: Dict[str, Any],
    records: List[Dict[str, Any]],
    warm_start_info: Dict[str, Any],
    cfg: Stage5Config,
) -> Dict[str, Any]:
    timeline = build_stage5_timeline_object(
        stage5_inputs=stage5_inputs,
        video_metadata=video_metadata,
        processing_plan=processing_plan,
        records=records,
        warm_start_info=warm_start_info,
        cfg=cfg,
    )
    state_counts = Counter(str(r.get("state") or "") for r in records)
    summary = timeline.get("summary", {})
    summary.update({
        "visible_frame_count": int(sum(state_counts.get(s, 0) for s in ["visible"])),
        "weak_visible_hold_frame_count": int(state_counts.get("weak_visible_hold", 0)),
        "reacquire_local_frame_count": int(state_counts.get("reacquire_local", 0)),
        "reacquire_detector_frame_count": int(state_counts.get("reacquire_detector", 0)),
        "reacquire_edge_return_frame_count": int(state_counts.get("reacquire_edge_return", 0)),
        "lost_frame_count": int(state_counts.get("lost", 0)),
        "offscreen_frame_count": int(sum(state_counts.get(s, 0) for s in STAGE5_V3_OFFSCREEN_STATES)),
        "relinked_frame_count": int(state_counts.get("relinked", 0)),
        "manual_relock_needed_frame_count": int(state_counts.get("manual_relock_needed", 0)),
        "state_counts": dict(state_counts),
        "longest_visible_run": stage5_longest_run(records, STAGE5_V3_VISIBLE_STATES | STAGE5_V3_HOLD_STATES),
        "longest_lost_run": stage5_longest_run(records, {"lost", "manual_relock_needed", "reacquire_local", "reacquire_detector", "reacquire_edge_return"} | STAGE5_V3_OFFSCREEN_STATES),
        "state_machine_runtime": STAGE5_V3_RUNTIME_NAME,
    })
    timeline["summary"] = summary
    timeline["stage_version"] = "1.3-v3-state-machine"
    timeline["state_machine_runtime"] = STAGE5_V3_RUNTIME_NAME
    timeline["state_machine_contract"] = {
        "visible_states": sorted(STAGE5_V3_VISIBLE_STATES),
        "hold_states": sorted(STAGE5_V3_HOLD_STATES),
        "reacquire_states": sorted(STAGE5_V3_REACQUIRE_STATES),
        "offscreen_states": sorted(STAGE5_V3_OFFSCREEN_STATES),
    }
    return timeline



def run_stage_5_v3(
    cfg: Stage5Config,
    stage5_inputs: Dict[str, Any],
    stage5_paths: Dict[str, Path],
) -> Dict[str, Any]:
    cfg = apply_stage5_tuning_profile(cfg, DEFAULT_STAGE5_TUNING_PROFILE)
    localization = stage5_inputs["initial_target_localization"]
    working_video_path = stage5_inputs["working_video_path"]
    fixed_template_bgr = load_image_bgr(stage5_inputs["initial_target_crop_path"])
    video_metadata = get_video_metadata(working_video_path)
    frame_count = int(video_metadata["frame_count"])
    selection_frame_index = int(localization["working_video_selection_frame_index"])

    warm_start_info = stage5_pick_warm_start_records(stage5_inputs, selection_frame_index)
    processing_plan = build_stage5_processing_ranges(
        selection_frame_index=selection_frame_index,
        frame_count=frame_count,
        warm_start_info=warm_start_info,
        cfg=cfg,
    )

    embedded_records = dict(warm_start_info["embedded_records"])

    forward_memory = stage5_initialize_memory(localization, fixed_template_bgr, cfg)
    stage5_bootstrap_memory_from_records(
        memory=forward_memory,
        video_path=working_video_path,
        warm_records=warm_start_info["forward_records"],
        cfg=cfg,
    )
    forward_memory["state"] = stage5_v3_normalize_state(forward_memory.get("state", "visible"))
    forward_records = track_stage5_direction_v3(
        video_path=working_video_path,
        frame_indices=processing_plan["forward_indices"],
        memory=forward_memory,
        cfg=cfg,
    )

    backward_memory = stage5_initialize_memory(localization, fixed_template_bgr, cfg)
    stage5_bootstrap_memory_from_records(
        memory=backward_memory,
        video_path=working_video_path,
        warm_records=warm_start_info["backward_records"],
        cfg=cfg,
    )
    backward_memory["state"] = stage5_v3_normalize_state(backward_memory.get("state", "visible"))
    backward_records = track_stage5_direction_v3(
        video_path=working_video_path,
        frame_indices=processing_plan["backward_indices"],
        memory=backward_memory,
        cfg=cfg,
    )

    for record in forward_records + backward_records:
        embedded_records[int(record["frame_index"])] = record

    ordered_records = [
        embedded_records[idx]
        for idx in sorted(embedded_records.keys())
        if processing_plan["processing_start_frame_index"] <= idx <= processing_plan["processing_end_frame_index"]
    ]

    timeline = build_stage5_timeline_object_v3(
        stage5_inputs=stage5_inputs,
        video_metadata=video_metadata,
        processing_plan=processing_plan,
        records=ordered_records,
        warm_start_info=warm_start_info,
        cfg=cfg,
    )

    trust_report = {
        "schema_version": "1.0",
        "stage": "stage_5_trust_outputs",
        "created_at_utc": current_utc_iso(),
        "quality_summary": timeline.get("quality_summary", {}),
        "trust_spans": timeline.get("trust_spans", []),
        "clip_candidates": timeline.get("clip_candidates", []),
    }
    eval_metrics = {
        "schema_version": "1.0",
        "stage": "stage_5_eval_metrics",
        "created_at_utc": current_utc_iso(),
        **timeline.get("eval_metrics", {}),
    }
    stress_report = build_stage5_stress_report(ordered_records, eval_metrics=eval_metrics)
    eval_pack = build_eval_pack_spec()

    coach_outputs = build_coach_output_package(
        working_video_path=working_video_path,
        records=ordered_records,
        trust_report=trust_report,
        eval_metrics=eval_metrics,
        output_json_path=stage5_paths["stage5_coach_outputs_json"],
        coach_report_md_path=stage5_paths["stage5_coach_report_md"],
        export_clips_dir=stage5_paths["stage5_export_clips_dir"],
        max_clips=5,
    )

    activity_report = build_stage5_activity_report(ordered_records)
    player_card_inputs = build_player_card_inputs(
        trust_report=trust_report,
        eval_metrics=eval_metrics,
        coach_outputs=coach_outputs,
        activity_report=activity_report,
    )
    player_outputs = build_player_output_package(
        trust_report=trust_report,
        eval_metrics=eval_metrics,
        coach_outputs=coach_outputs,
        activity_report=activity_report,
        player_card_inputs=player_card_inputs,
        output_json_path=stage5_paths["stage5_player_outputs_json"],
    )
    final_match_review_bundle = build_final_match_review_bundle(
        trust_report=trust_report,
        eval_metrics=eval_metrics,
        coach_outputs=coach_outputs,
        activity_report=activity_report,
        player_card_inputs=player_card_inputs,
        player_outputs=player_outputs,
        output_json_path=stage5_paths["stage5_final_bundle_json"],
        output_markdown_path=stage5_paths["stage5_final_bundle_md"],
    )
    model_result_bundle = build_model_result_bundle(
        trust_report=trust_report,
        eval_metrics=eval_metrics,
        coach_outputs=coach_outputs,
        activity_report=activity_report,
        player_card_inputs=player_card_inputs,
        stress_report=stress_report,
        eval_pack=eval_pack,
        output_json_path=stage5_paths["stage5_model_bundle_json"],
        output_markdown_path=stage5_paths["stage5_model_bundle_md"],
    )
    readiness_audit = build_model_readiness_audit(
        trust_report=trust_report,
        eval_metrics=eval_metrics,
        stress_report=stress_report,
        player_card_inputs=player_card_inputs,
        model_result_bundle=model_result_bundle,
        output_json_path=stage5_paths["stage5_readiness_audit_json"],
        output_markdown_path=stage5_paths["stage5_readiness_audit_md"],
    )

    source_fps = float(video_metadata["fps"] or 0.0)
    debug_video_fps = source_fps if (cfg.debug_video_use_source_fps and source_fps > 0) else float(cfg.debug_video_fps_fallback)
    if cfg.render_debug_video:
        render_stage5_debug_video(
            video_path=working_video_path,
            records=ordered_records,
            output_video_path=stage5_paths["stage5_debug_video"],
            debug_fps=debug_video_fps,
        )

    stage5_manifest = {
        "schema_version": "1.2",
        "stage": "stage_5_persistent_single_target_tracking",
        "created_at_utc": current_utc_iso(),
        "config": asdict(cfg),
        "policy_tuning_profile": DEFAULT_STAGE5_TUNING_PROFILE.name,
        "state_machine_runtime": STAGE5_V3_RUNTIME_NAME,
        "source_artifacts": {
            "stage3_manifest_path": str(stage5_inputs["stage3_manifest_path"]),
            "initial_target_localization_path": str(stage5_inputs["initial_target_localization_path"]),
            "initial_target_crop_path": str(stage5_inputs["initial_target_crop_path"]),
            "working_video_path": str(stage5_inputs["working_video_path"]),
            "stage4_manifest_path": str(stage5_inputs["stage4_manifest_path"]) if stage5_inputs["stage4_manifest_path"] is not None else None,
            "stage4_timeline_path": str(stage5_inputs["stage4_timeline_path"]) if stage5_inputs["stage4_timeline_path"] is not None else None,
        },
        "output_artifacts": {
            "stage5_persistent_target_timeline_json": str(stage5_paths["stage5_timeline_json"]),
            "stage5_manifest_json": str(stage5_paths["stage5_manifest_json"]),
            "stage5_trust_report_json": str(stage5_paths["stage5_trust_report_json"]),
            "stage5_eval_metrics_json": str(stage5_paths["stage5_eval_metrics_json"]),
            "stage5_coach_outputs_json": str(stage5_paths["stage5_coach_outputs_json"]),
            "stage5_activity_report_json": str(stage5_paths["stage5_activity_report_json"]),
            "stage5_player_card_inputs_json": str(stage5_paths["stage5_player_card_inputs_json"]),
            "stage5_player_outputs_json": str(stage5_paths["stage5_player_outputs_json"]),
            "stage5_final_bundle_json": str(stage5_paths["stage5_final_bundle_json"]),
            "stage5_final_bundle_md": str(stage5_paths["stage5_final_bundle_md"]),
            "stage5_model_bundle_json": str(stage5_paths["stage5_model_bundle_json"]),
            "stage5_model_bundle_md": str(stage5_paths["stage5_model_bundle_md"]),
            "stage5_readiness_audit_json": str(stage5_paths["stage5_readiness_audit_json"]),
            "stage5_readiness_audit_md": str(stage5_paths["stage5_readiness_audit_md"]),
            "stage5_final_model_package_json": str(stage5_paths["stage5_final_model_package_json"]),
            "stage5_final_model_package_md": str(stage5_paths["stage5_final_model_package_md"]),
            "stage5_stress_report_json": str(stage5_paths["stage5_stress_report_json"]),
            "stage5_eval_pack_json": str(stage5_paths["stage5_eval_pack_json"]),
            "stage5_coach_report_md": str(stage5_paths["stage5_coach_report_md"]),
            "stage5_export_clips_dir": str(stage5_paths["stage5_export_clips_dir"]),
            "stage5_persistent_tracking_debug_mp4": str(stage5_paths["stage5_debug_video"]),
        },
        "warm_start_diagnostics": warm_start_info["diagnostics"],
        "loader_diagnostics": stage5_inputs.get("loader_diagnostics", {}),
        "timeline_summary": timeline["summary"],
        "quality_summary": trust_report["quality_summary"],
        "eval_metrics": eval_metrics,
        "stress_summary": stress_report.get("stress_summary", {}),
        "activity_summary": activity_report.get("activity_summary", {}),
        "player_card_tier": player_card_inputs.get("card_tier"),
        "player_confidence_badge": (player_outputs.get("player_view") or {}).get("confidence_badge"),
        "bundle_kind": final_match_review_bundle.get("bundle_kind"),
        "primary_model_bundle_kind": model_result_bundle.get("bundle_kind"),
        "model_readiness_verdict": readiness_audit.get("verdict"),
        "model_readiness_score_0_100": readiness_audit.get("overall_score_0_100"),
        "state_machine_contract": {
            "visible_states": sorted(STAGE5_V3_VISIBLE_STATES),
            "hold_states": sorted(STAGE5_V3_HOLD_STATES),
            "reacquire_states": sorted(STAGE5_V3_REACQUIRE_STATES),
            "offscreen_states": sorted(STAGE5_V3_OFFSCREEN_STATES),
            "dangerous_memory_update_forbidden": True,
            "ambiguous_memory_update_forbidden": True,
        },
        "readiness": {
            "stage_5_complete": True,
            "persistent_single_target_tracking_ready": True,
            "phase_detection_started": False,
            "clip_builder_started": True,
            "report_generation_started": True,
        },
    }

    final_model_package = build_final_model_package(
        model_result_bundle=model_result_bundle,
        readiness_audit=readiness_audit,
        stage5_manifest=stage5_manifest,
        output_json_path=stage5_paths["stage5_final_model_package_json"],
        output_markdown_path=stage5_paths["stage5_final_model_package_md"],
    )
    stage5_manifest["final_model_package_kind"] = final_model_package.get("artifact_kind")

    save_json(timeline, stage5_paths["stage5_timeline_json"])
    save_json(trust_report, stage5_paths["stage5_trust_report_json"])
    save_json(eval_metrics, stage5_paths["stage5_eval_metrics_json"])
    save_json(activity_report, stage5_paths["stage5_activity_report_json"])
    save_json(player_card_inputs, stage5_paths["stage5_player_card_inputs_json"])
    save_json(player_outputs, stage5_paths["stage5_player_outputs_json"])
    save_json(stress_report, stage5_paths["stage5_stress_report_json"])
    save_json(eval_pack, stage5_paths["stage5_eval_pack_json"])
    save_json(final_match_review_bundle, stage5_paths["stage5_final_bundle_json"])
    save_json(model_result_bundle, stage5_paths["stage5_model_bundle_json"])
    save_json(readiness_audit, stage5_paths["stage5_readiness_audit_json"])
    save_json(final_model_package, stage5_paths["stage5_final_model_package_json"])
    save_json(stage5_manifest, stage5_paths["stage5_manifest_json"])

    return {
        "stage5_timeline": timeline,
        "stage5_trust_report": trust_report,
        "stage5_eval_metrics": eval_metrics,
        "stage5_coach_outputs": coach_outputs,
        "stage5_activity_report": activity_report,
        "stage5_player_card_inputs": player_card_inputs,
        "stage5_player_outputs": player_outputs,
        "stage5_stress_report": stress_report,
        "stage5_eval_pack": eval_pack,
        "stage5_final_match_review_bundle": final_match_review_bundle,
        "stage5_model_result_bundle": model_result_bundle,
        "stage5_readiness_audit": readiness_audit,
        "stage5_final_model_package": final_model_package,
        "stage5_manifest": stage5_manifest,
        "warm_start_info": warm_start_info,
    }


# ===== STAGE 5 V3 CANDIDATE PIPELINE RUNTIME (Layer A / Layer B / Merger) =====
STAGE5_V3_CANDIDATE_PIPELINE_NAME = "stage5_v3_candidate_pipeline"


@dataclass(frozen=True)
class Stage5V3GeneratorPolicy:
    state_name: str
    allow_layer_a_flow: bool = True
    allow_motion_continuation: bool = True
    allow_local_templates: bool = True
    allow_detector_roi: bool = True
    allow_detector_widened: bool = False
    allow_detector_edge_return: bool = False
    allow_full_frame_fallback: bool = False
    prefer_detector: bool = False
    local_template_limit: int = 2
    detector_candidate_limit: int = 8
    duplicate_iou_threshold: float = 0.72


def stage5_v3_candidate_family(proposal_source: Optional[str]) -> str:
    src = str(proposal_source or "").strip().lower()
    if src.startswith("detector_") or src.startswith("roi_detector") or src == "roi_detector":
        return "detector"
    if src in {"layer_a_memory_flow", "motion_continuation"}:
        return "layer_a"
    if "template" in src:
        return "local_template"
    return "local_template"


def stage5_v3_build_generator_policy(state: str, cfg: Stage5Config, memory: Dict[str, Any]) -> Stage5V3GeneratorPolicy:
    state = stage5_v3_normalize_state(state)
    lost_frame_count = int(memory.get("lost_frame_count", 0))
    if state == "visible":
        return Stage5V3GeneratorPolicy(
            state_name=state,
            allow_detector_roi=bool(cfg.use_roi_detector_rescue and cfg.roi_detector_run_in_visible),
            allow_detector_widened=False,
            allow_detector_edge_return=False,
            allow_full_frame_fallback=False,
            prefer_detector=False,
            local_template_limit=2,
            detector_candidate_limit=int(cfg.roi_detector_max_candidates),
            duplicate_iou_threshold=0.78,
        )
    if state == "weak_visible_hold":
        return Stage5V3GeneratorPolicy(
            state_name=state,
            allow_detector_roi=bool(cfg.use_roi_detector_rescue),
            allow_detector_widened=True,
            allow_detector_edge_return=False,
            allow_full_frame_fallback=False,
            prefer_detector=False,
            local_template_limit=2,
            detector_candidate_limit=int(cfg.roi_detector_max_candidates),
            duplicate_iou_threshold=0.76,
        )
    if state == "reacquire_local":
        return Stage5V3GeneratorPolicy(
            state_name=state,
            allow_detector_roi=bool(cfg.use_roi_detector_rescue),
            allow_detector_widened=True,
            allow_detector_edge_return=False,
            allow_full_frame_fallback=lost_frame_count >= 6,
            prefer_detector=False,
            local_template_limit=2,
            detector_candidate_limit=int(cfg.roi_detector_max_candidates) + 2,
            duplicate_iou_threshold=0.74,
        )
    if state == "reacquire_detector":
        return Stage5V3GeneratorPolicy(
            state_name=state,
            allow_detector_roi=bool(cfg.use_roi_detector_rescue),
            allow_detector_widened=True,
            allow_detector_edge_return=False,
            allow_full_frame_fallback=lost_frame_count >= 4,
            prefer_detector=True,
            local_template_limit=1,
            detector_candidate_limit=int(cfg.roi_detector_max_candidates) + 4,
            duplicate_iou_threshold=0.72,
        )
    if state == "reacquire_edge_return" or state in STAGE5_V3_OFFSCREEN_STATES:
        return Stage5V3GeneratorPolicy(
            state_name=state,
            allow_detector_roi=bool(cfg.use_roi_detector_rescue),
            allow_detector_widened=True,
            allow_detector_edge_return=True,
            allow_full_frame_fallback=lost_frame_count >= 5,
            prefer_detector=True,
            local_template_limit=1,
            detector_candidate_limit=int(cfg.roi_detector_max_candidates) + 4,
            duplicate_iou_threshold=0.70,
        )
    if state == "lost":
        return Stage5V3GeneratorPolicy(
            state_name=state,
            allow_detector_roi=bool(cfg.use_roi_detector_rescue),
            allow_detector_widened=True,
            allow_detector_edge_return=True,
            allow_full_frame_fallback=True,
            prefer_detector=True,
            allow_local_templates=False,
            local_template_limit=0,
            detector_candidate_limit=int(cfg.roi_detector_max_candidates) + 6,
            duplicate_iou_threshold=0.68,
        )
    if state == "manual_relock_needed":
        return Stage5V3GeneratorPolicy(
            state_name=state,
            allow_layer_a_flow=False,
            allow_motion_continuation=False,
            allow_local_templates=False,
            allow_detector_roi=bool(cfg.use_roi_detector_rescue),
            allow_detector_widened=True,
            allow_detector_edge_return=True,
            allow_full_frame_fallback=True,
            prefer_detector=True,
            local_template_limit=0,
            detector_candidate_limit=int(cfg.roi_detector_max_candidates) + 8,
            duplicate_iou_threshold=0.66,
        )
    return Stage5V3GeneratorPolicy(state_name=state)


def stage5_v3_candidate_source_priority(state: str) -> Dict[str, float]:
    state = stage5_v3_normalize_state(state)
    visible_like = {"visible", "weak_visible_hold", "relinked", "reacquire_local"}
    if state in visible_like:
        return {
            "layer_a_memory_flow": 5.20,
            "motion_continuation": 4.75,
            "fixed_template_local_roi": 4.30,
            "adaptive_template_local_roi": 4.00,
            "detector_roi_search": 3.70,
            "detector_roi_widened": 3.20,
            "detector_edge_return": 3.00,
            "detector_full_frame_fallback": 2.60,
        }
    if state == "reacquire_detector":
        return {
            "detector_roi_search": 5.30,
            "detector_roi_widened": 5.10,
            "detector_full_frame_fallback": 4.60,
            "layer_a_memory_flow": 4.20,
            "motion_continuation": 3.90,
            "fixed_template_local_roi": 3.40,
            "adaptive_template_local_roi": 3.10,
            "detector_edge_return": 4.80,
        }
    if state == "reacquire_edge_return" or state in STAGE5_V3_OFFSCREEN_STATES:
        return {
            "detector_edge_return": 5.40,
            "detector_roi_widened": 5.10,
            "detector_roi_search": 4.90,
            "detector_full_frame_fallback": 4.50,
            "layer_a_memory_flow": 3.90,
            "motion_continuation": 3.70,
            "fixed_template_local_roi": 3.20,
            "adaptive_template_local_roi": 3.00,
        }
    if state in {"lost", "manual_relock_needed"}:
        return {
            "detector_full_frame_fallback": 5.60,
            "detector_edge_return": 5.20,
            "detector_roi_widened": 5.00,
            "detector_roi_search": 4.80,
            "layer_a_memory_flow": 3.20,
            "motion_continuation": 3.00,
            "fixed_template_local_roi": 2.80,
            "adaptive_template_local_roi": 2.60,
        }
    return {
        "layer_a_memory_flow": 5.0,
        "motion_continuation": 4.6,
        "fixed_template_local_roi": 4.1,
        "adaptive_template_local_roi": 3.8,
        "detector_roi_search": 3.6,
        "detector_roi_widened": 3.2,
        "detector_edge_return": 3.0,
        "detector_full_frame_fallback": 2.5,
    }


def stage5_v3_annotate_candidate_proposal(
    proposal: Dict[str, Any],
    *,
    proposal_source: str,
    proposal_layer: str,
    proposal_generator: str,
    proposal_variant: str,
    proposal_region_kind: str,
    proposal_search_region_xyxy: Optional[Dict[str, int]],
) -> Dict[str, Any]:
    out = dict(proposal)
    out["proposal_source"] = proposal_source
    out["proposal_layer"] = proposal_layer
    out["proposal_generator"] = proposal_generator
    out["proposal_variant"] = proposal_variant
    out["proposal_region_kind"] = proposal_region_kind
    out["proposal_search_region_xyxy"] = copy.deepcopy(proposal_search_region_xyxy) if proposal_search_region_xyxy is not None else None
    out.setdefault("proposal_alias_sources", [proposal_source])
    out.setdefault("proposal_alias_generators", [proposal_generator])
    out.setdefault("proposal_merge_count", 1)
    return out


def stage5_v3_full_frame_roi(frame_bgr) -> Dict[str, int]:
    h, w = frame_bgr.shape[:2]
    return {"x1": 0, "y1": 0, "x2": int(max(1, w - 1)), "y2": int(max(1, h - 1))}


def stage5_v3_expand_roi(frame_bgr, bbox_xyxy: Optional[Dict[str, int]], ratio: float, min_pad_px: int = 8) -> Optional[Dict[str, int]]:
    if bbox_xyxy is None:
        return None
    return expand_bbox_xyxy(
        bbox_xyxy,
        image_w=int(frame_bgr.shape[1]),
        image_h=int(frame_bgr.shape[0]),
        expand_ratio=float(ratio),
        min_pad_px=int(min_pad_px),
    )


def stage5_v3_build_edge_return_roi(
    frame_bgr,
    edge: Optional[str],
    ref_bbox: Optional[Dict[str, int]],
    predicted_center_xy: Optional[Dict[str, int]],
) -> Optional[Dict[str, int]]:
    if edge is None:
        return None
    frame_h, frame_w = frame_bgr.shape[:2]
    ref_bbox = ref_bbox or make_valid_bbox_xyxy_or_none(0, 0, frame_w - 1, frame_h - 1, frame_w, frame_h)
    if ref_bbox is None:
        return None
    ref_w, ref_h = stage5_bbox_size_xy(ref_bbox)
    band_w = max(int(ref_w * 2.2), int(frame_w * 0.22), 64)
    band_h = max(int(ref_h * 2.2), int(frame_h * 0.22), 64)
    cx = int(predicted_center_xy["x"]) if predicted_center_xy is not None else int(round((ref_bbox["x1"] + ref_bbox["x2"]) / 2.0))
    cy = int(predicted_center_xy["y"]) if predicted_center_xy is not None else int(round((ref_bbox["y1"] + ref_bbox["y2"]) / 2.0))

    if edge == "left":
        return make_valid_bbox_xyxy_or_none(0, cy - band_h, band_w, cy + band_h, frame_w, frame_h)
    if edge == "right":
        return make_valid_bbox_xyxy_or_none(frame_w - band_w, cy - band_h, frame_w - 1, cy + band_h, frame_w, frame_h)
    if edge == "top":
        return make_valid_bbox_xyxy_or_none(cx - band_w, 0, cx + band_w, band_h, frame_w, frame_h)
    if edge == "bottom":
        return make_valid_bbox_xyxy_or_none(cx - band_w, frame_h - band_h, cx + band_w, frame_h - 1, frame_w, frame_h)
    return None


def stage5_v3_template_entries_from_memory(memory: Dict[str, Any], cfg: Stage5Config, limit: int) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    fixed_gray = memory.get("fixed_template_gray")
    fixed_w = memory.get("fixed_template_width")
    fixed_h = memory.get("fixed_template_height")
    fixed_hist = memory.get("fixed_template_hist")
    if fixed_gray is not None and fixed_w is not None and fixed_h is not None:
        entries.append({
            "source_label": "fixed_template_local_roi",
            "gray": fixed_gray,
            "hist": fixed_hist,
            "width": int(fixed_w),
            "height": int(fixed_h),
            "score_hint": 1.0,
        })
    adaptive_entries = list(memory.get("adaptive_template_bank", []))[: max(0, int(limit) - 1)]
    for entry in adaptive_entries:
        if entry.get("gray") is None or entry.get("width") is None or entry.get("height") is None:
            continue
        copied = dict(entry)
        copied["source_label"] = "adaptive_template_local_roi"
        entries.append(copied)
    return entries[: max(0, int(limit))]


def stage5_v3_local_template_proposals(
    frame_bgr,
    roi_xyxy: Optional[Dict[str, int]],
    memory: Dict[str, Any],
    cfg: Stage5Config,
    *,
    max_candidates: int,
) -> List[Dict[str, Any]]:
    if roi_xyxy is None or max_candidates <= 0:
        return []
    roi_bgr = crop_bbox_from_frame(frame_bgr, roi_xyxy)
    if roi_bgr is None or getattr(roi_bgr, "size", 0) == 0:
        return []
    search_gray = prepare_match_gray(roi_bgr)
    search_origin_xy = (int(roi_xyxy["x1"]), int(roi_xyxy["y1"]))
    entries = stage5_v3_template_entries_from_memory(memory, cfg, limit=max_candidates)
    if not entries:
        return []
    scales: Tuple[float, ...] = tuple(cfg.template_scale_factors[:2]) if len(cfg.template_scale_factors) >= 2 else tuple(cfg.template_scale_factors)
    if not scales:
        scales = (1.0,)
    proposals: List[Dict[str, Any]] = []
    for entry in entries:
        base_w = int(entry["width"])
        base_h = int(entry["height"])
        base_gray = entry["gray"]
        source_label = str(entry.get("source_label") or "adaptive_template_local_roi")
        for scale in scales:
            scaled_w = max(8, int(round(base_w * float(scale))))
            scaled_h = max(8, int(round(base_h * float(scale))))
            scaled_gray = stage5_resize_gray(base_gray, scaled_w, scaled_h)
            if scaled_gray is None:
                continue
            match = stage5_best_template_match(search_gray=search_gray, search_origin_xy=search_origin_xy, template_gray=scaled_gray)
            if match is None:
                continue
            raw_score = stage5_normalize_corr_score(match["raw_match_score"])
            if raw_score is None or float(raw_score) < 0.10:
                continue
            proposals.append(stage5_v3_annotate_candidate_proposal(
                {
                    "proposal_raw_match_score": round_float(raw_score, 4),
                    "proposal_template_scale": float(scale),
                    "candidate_bbox_xyxy": match["bbox_xyxy"],
                    "candidate_center_xy": bbox_center_xy(match["bbox_xyxy"]),
                },
                proposal_source=source_label,
                proposal_layer="A",
                proposal_generator="CandidateGeneratorA",
                proposal_variant="short_range_template",
                proposal_region_kind="predicted_roi",
                proposal_search_region_xyxy=roi_xyxy,
            ))
    proposals.sort(key=lambda p: float(p.get("proposal_raw_match_score") or 0.0), reverse=True)
    return proposals[: max_candidates]


class CandidateGeneratorA:
    def __init__(self, cfg: Stage5Config):
        self.cfg = cfg

    def _motion_continuation_proposal(
        self,
        frame_bgr,
        predicted_center_xy: Dict[str, int],
        memory: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        ref_bbox = memory.get("last_confident_bbox_xyxy") or memory.get("last_selected_bbox_xyxy")
        if ref_bbox is None or predicted_center_xy is None:
            return None
        ref_w, ref_h = stage5_bbox_size_xy(ref_bbox)
        candidate_bbox = stage5_make_bbox_from_center_and_size(
            center_xy=predicted_center_xy,
            width=max(10.0, ref_w),
            height=max(10.0, ref_h),
            frame_width=int(frame_bgr.shape[1]),
            frame_height=int(frame_bgr.shape[0]),
        )
        if candidate_bbox is None:
            return None
        last_center = memory.get("last_selected_center_xy") or memory.get("last_confident_center_xy")
        center_dist = stage5_center_distance_xy(predicted_center_xy, last_center) if last_center is not None else 0.0
        ref_diag = max(18.0, stage5_bbox_diag(ref_bbox))
        dist_penalty = min(0.32, float(center_dist or 0.0) / max(ref_diag * 2.4, 1e-6) * 0.32)
        lost_penalty = min(0.18, 0.03 * int(memory.get("lost_frame_count", 0)))
        score = stage5_clamp01(0.74 - dist_penalty - lost_penalty)
        return stage5_v3_annotate_candidate_proposal(
            {
                "proposal_raw_match_score": round_float(score, 4),
                "proposal_template_scale": None,
                "candidate_bbox_xyxy": candidate_bbox,
                "candidate_center_xy": bbox_center_xy(candidate_bbox),
            },
            proposal_source="motion_continuation",
            proposal_layer="A",
            proposal_generator="CandidateGeneratorA",
            proposal_variant="motion_continuation",
            proposal_region_kind="predicted_center",
            proposal_search_region_xyxy=None,
        )

    def generate(
        self,
        frame_bgr,
        search_region_xyxy: Dict[str, int],
        predicted_center_xy: Dict[str, int],
        memory: Dict[str, Any],
        state: str,
        policy: Stage5V3GeneratorPolicy,
    ) -> List[Dict[str, Any]]:
        proposals: List[Dict[str, Any]] = []
        ref_bbox = memory.get("last_confident_bbox_xyxy") or memory.get("last_selected_bbox_xyxy")

        if policy.allow_layer_a_flow:
            layer_a_prop = stage5_layer_a_memory_proposal(frame_bgr=frame_bgr, memory=memory, cfg=self.cfg)
            if layer_a_prop is not None:
                proposals.append(stage5_v3_annotate_candidate_proposal(
                    layer_a_prop,
                    proposal_source="layer_a_memory_flow",
                    proposal_layer="A",
                    proposal_generator="CandidateGeneratorA",
                    proposal_variant="optical_flow_continuity",
                    proposal_region_kind="full_frame",
                    proposal_search_region_xyxy=search_region_xyxy,
                ))

        if policy.allow_motion_continuation:
            motion_prop = self._motion_continuation_proposal(frame_bgr, predicted_center_xy, memory)
            if motion_prop is not None:
                proposals.append(motion_prop)

        if policy.allow_local_templates and ref_bbox is not None:
            local_roi = stage5_v3_expand_roi(frame_bgr, ref_bbox, ratio=0.85 if state in STAGE5_V3_VISIBLE_STATES else 1.10, min_pad_px=10)
            if local_roi is None:
                local_roi = search_region_xyxy
            proposals.extend(stage5_v3_local_template_proposals(
                frame_bgr=frame_bgr,
                roi_xyxy=local_roi,
                memory=memory,
                cfg=self.cfg,
                max_candidates=int(policy.local_template_limit),
            ))

        return proposals


class CandidateGeneratorB:
    def __init__(self, cfg: Stage5Config):
        self.cfg = cfg
        self.detector_cfg = RescueDetectorConfig(
            weights=str(cfg.roi_detector_weights),
            conf=float(cfg.roi_detector_conf),
            iou=float(cfg.roi_detector_iou),
            min_box_area=int(cfg.roi_detector_min_box_area),
            expand_px=int(cfg.roi_detector_expand_px),
            max_candidates=int(cfg.roi_detector_max_candidates) + 8,
        )

    def _detect(self, frame_bgr, roi_xyxy: Optional[Dict[str, int]], *, source: str, variant: str, region_kind: str) -> List[Dict[str, Any]]:
        if roi_xyxy is None:
            return []
        try:
            raw = detect_player_candidates_in_roi(frame_bgr=frame_bgr, roi_xyxy=roi_xyxy, cfg=self.detector_cfg)
        except Exception:
            return []
        out: List[Dict[str, Any]] = []
        for p in raw:
            out.append(stage5_v3_annotate_candidate_proposal(
                p,
                proposal_source=source,
                proposal_layer="B",
                proposal_generator="CandidateGeneratorB",
                proposal_variant=variant,
                proposal_region_kind=region_kind,
                proposal_search_region_xyxy=roi_xyxy,
            ))
        return out

    def generate(
        self,
        frame_bgr,
        search_region_xyxy: Dict[str, int],
        predicted_center_xy: Dict[str, int],
        memory: Dict[str, Any],
        state: str,
        policy: Stage5V3GeneratorPolicy,
    ) -> List[Dict[str, Any]]:
        proposals: List[Dict[str, Any]] = []
        if not bool(self.cfg.use_roi_detector_rescue):
            return proposals

        ref_bbox = memory.get("last_confident_bbox_xyxy") or memory.get("last_selected_bbox_xyxy")
        if policy.allow_detector_roi:
            proposals.extend(self._detect(
                frame_bgr,
                search_region_xyxy,
                source="detector_roi_search",
                variant="roi_detector",
                region_kind="search_roi",
            ))

        if policy.allow_detector_widened:
            widened_roi = stage5_v3_expand_roi(frame_bgr, search_region_xyxy, ratio=0.45 if state in STAGE5_V3_VISIBLE_STATES else 0.85, min_pad_px=16)
            proposals.extend(self._detect(
                frame_bgr,
                widened_roi,
                source="detector_roi_widened",
                variant="widened_detector",
                region_kind="widened_roi",
            ))

        if policy.allow_detector_edge_return:
            expected_edge = memory.get("offscreen_expected_edge") or stage5_v3_expected_edge_for_state(state)
            edge_roi = stage5_v3_build_edge_return_roi(frame_bgr, expected_edge, ref_bbox, predicted_center_xy)
            proposals.extend(self._detect(
                frame_bgr,
                edge_roi,
                source="detector_edge_return",
                variant="edge_return_detector",
                region_kind="edge_return_roi",
            ))

        if policy.allow_full_frame_fallback:
            proposals.extend(self._detect(
                frame_bgr,
                stage5_v3_full_frame_roi(frame_bgr),
                source="detector_full_frame_fallback",
                variant="full_frame_fallback",
                region_kind="full_frame",
            ))

        proposals.sort(key=lambda p: float(p.get("proposal_raw_match_score") or 0.0), reverse=True)
        return proposals[: max(1, int(policy.detector_candidate_limit))]


class CandidateMerger:
    def __init__(self, cfg: Stage5Config):
        self.cfg = cfg

    def merge(
        self,
        state: str,
        layer_a_proposals: List[Dict[str, Any]],
        layer_b_proposals: List[Dict[str, Any]],
        duplicate_iou_threshold: float,
    ) -> List[Dict[str, Any]]:
        priorities = stage5_v3_candidate_source_priority(state)
        combined: List[Dict[str, Any]] = []
        for proposal in list(layer_a_proposals or []) + list(layer_b_proposals or []):
            if proposal.get("candidate_bbox_xyxy") is None:
                continue
            src = str(proposal.get("proposal_source") or "")
            family = stage5_v3_candidate_family(src)
            proposal["proposal_family"] = family
            proposal["proposal_source_priority"] = float(priorities.get(src, 0.0))
            proposal.setdefault("proposal_alias_sources", [src])
            proposal.setdefault("proposal_alias_generators", [str(proposal.get("proposal_generator") or "unknown")])
            combined.append(proposal)

        combined.sort(
            key=lambda p: (
                float(p.get("proposal_source_priority") or 0.0),
                float(p.get("proposal_raw_match_score") or 0.0),
            ),
            reverse=True,
        )

        merged: List[Dict[str, Any]] = []
        for proposal in combined:
            bbox = proposal.get("candidate_bbox_xyxy")
            if bbox is None:
                continue
            merged_into_existing = False
            for kept in merged:
                kept_bbox = kept.get("candidate_bbox_xyxy")
                if kept_bbox is None:
                    continue
                if stage5_iou_xyxy(bbox, kept_bbox) >= float(duplicate_iou_threshold):
                    for src in proposal.get("proposal_alias_sources", [proposal.get("proposal_source")]):
                        if src not in kept.setdefault("proposal_alias_sources", []):
                            kept["proposal_alias_sources"].append(src)
                    for gen in proposal.get("proposal_alias_generators", [proposal.get("proposal_generator")]):
                        if gen not in kept.setdefault("proposal_alias_generators", []):
                            kept["proposal_alias_generators"].append(gen)
                    kept["proposal_merge_count"] = int(kept.get("proposal_merge_count", 1)) + 1
                    kept["proposal_merged_duplicate_count"] = int(kept.get("proposal_merged_duplicate_count", 0)) + 1
                    merged_into_existing = True
                    break
            if not merged_into_existing:
                proposal.setdefault("proposal_merged_duplicate_count", 0)
                merged.append(proposal)

        max_keep = max(10, int(self.cfg.roi_detector_max_candidates) + 6)
        return merged[:max_keep]


def stage5_v3_generate_candidates(
    frame_bgr,
    search_region_xyxy: Dict[str, int],
    predicted_center_xy: Dict[str, int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> List[Dict[str, Any]]:
    state = stage5_v3_normalize_state(memory.get("state", "visible"))
    generator_policy = stage5_v3_build_generator_policy(state, cfg, memory)
    generator_a = CandidateGeneratorA(cfg)
    generator_b = CandidateGeneratorB(cfg)
    merger = CandidateMerger(cfg)

    layer_a_proposals = generator_a.generate(
        frame_bgr=frame_bgr,
        search_region_xyxy=search_region_xyxy,
        predicted_center_xy=predicted_center_xy,
        memory=memory,
        state=state,
        policy=generator_policy,
    )
    layer_b_proposals = generator_b.generate(
        frame_bgr=frame_bgr,
        search_region_xyxy=search_region_xyxy,
        predicted_center_xy=predicted_center_xy,
        memory=memory,
        state=state,
        policy=generator_policy,
    )

    merged = merger.merge(
        state=state,
        layer_a_proposals=layer_a_proposals,
        layer_b_proposals=layer_b_proposals,
        duplicate_iou_threshold=float(generator_policy.duplicate_iou_threshold),
    )
    return merged


def stage5_v3_compact_candidate_summary(ranked_candidates: List[Dict[str, Any]], limit: int = 6) -> List[Dict[str, Any]]:
    compact: List[Dict[str, Any]] = []
    for rank_idx, cand in enumerate(ranked_candidates[: max(0, int(limit))], start=1):
        compact.append({
            "rank": int(rank_idx),
            "proposal_source": cand.get("proposal_source"),
            "proposal_layer": cand.get("proposal_layer"),
            "proposal_generator": cand.get("proposal_generator"),
            "proposal_variant": cand.get("proposal_variant"),
            "proposal_region_kind": cand.get("proposal_region_kind"),
            "proposal_family": cand.get("proposal_family"),
            "proposal_source_priority": round_float(cand.get("proposal_source_priority"), 4) if cand.get("proposal_source_priority") is not None else None,
            "composite_score": round_float(cand.get("composite_score"), 4) if cand.get("composite_score") is not None else None,
            "verifier_score": round_float(cand.get("verifier_score"), 4) if cand.get("verifier_score") is not None else None,
            "identity_similarity_hint": round_float(cand.get("identity_similarity_hint"), 4) if cand.get("identity_similarity_hint") is not None else None,
            "proposal_merge_count": int(cand.get("proposal_merge_count", 1)),
            "proposal_alias_sources": list(cand.get("proposal_alias_sources", [])),
        })
    return compact


def stage5_v3_rank_candidates(
    frame_bgr,
    search_region_xyxy: Dict[str, int],
    predicted_center_xy: Dict[str, int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> List[Dict[str, Any]]:
    proposals = stage5_v3_generate_candidates(
        frame_bgr=frame_bgr,
        search_region_xyxy=search_region_xyxy,
        predicted_center_xy=predicted_center_xy,
        memory=memory,
        cfg=cfg,
    )
    state = stage5_v3_normalize_state(memory.get("state", "visible"))
    policies = stage5_v3_build_state_policies(cfg)
    policy = policies.get(state, policies["visible"])

    ranked_candidates: List[Dict[str, Any]] = []
    for proposal in proposals:
        candidate_bbox_xyxy = proposal.get("candidate_bbox_xyxy")
        if candidate_bbox_xyxy is None:
            continue
        scored = stage5_score_candidate(
            frame_bgr=frame_bgr,
            candidate_bbox_xyxy=candidate_bbox_xyxy,
            predicted_center_xy=predicted_center_xy,
            memory=memory,
            cfg=cfg,
        )
        fused_composite, verifier_score, verifier_label = stage5_v3_fuse_candidate_scores(scored, proposal, memory, cfg)
        proposal_source = proposal.get("proposal_source")
        family = stage5_v3_candidate_family(proposal_source)
        fixed_score = stage5_float_or_none(scored.get("match_score_fixed"))
        identity_score = stage5_float_or_none(scored.get("identity_similarity_hint"))
        motion_score = stage5_float_or_none(scored.get("motion_consistency_hint"))
        source_priority = float(proposal.get("proposal_source_priority") or 0.0)
        layer_a_bonus = 1.0 if family == "layer_a" else 0.0
        detector_bonus = 1.0 if family == "detector" else 0.0

        if policy.prefer_detector:
            rank_tuple = (
                detector_bonus,
                source_priority,
                verifier_score if verifier_score is not None else -1.0,
                identity_score if identity_score is not None else -1.0,
                fused_composite if fused_composite is not None else -1.0,
                fixed_score if fixed_score is not None else -1.0,
                motion_score if motion_score is not None else -1.0,
                layer_a_bonus,
            )
        elif policy.local_mode_active:
            rank_tuple = (
                verifier_score if verifier_score is not None else -1.0,
                identity_score if identity_score is not None else -1.0,
                source_priority,
                fixed_score if fixed_score is not None else -1.0,
                fused_composite if fused_composite is not None else -1.0,
                motion_score if motion_score is not None else -1.0,
                layer_a_bonus,
                detector_bonus,
            )
        else:
            rank_tuple = (
                fused_composite if fused_composite is not None else -1.0,
                verifier_score if verifier_score is not None else -1.0,
                identity_score if identity_score is not None else -1.0,
                source_priority,
                fixed_score if fixed_score is not None else -1.0,
                motion_score if motion_score is not None else -1.0,
                layer_a_bonus,
                detector_bonus,
            )

        ranked_candidates.append({
            "candidate_bbox_xyxy": candidate_bbox_xyxy,
            "proposal_source": proposal_source,
            "proposal_family": family,
            "proposal_layer": proposal.get("proposal_layer") or ("B" if family == "detector" else ("A" if family == "layer_a" else "local")),
            "proposal_generator": proposal.get("proposal_generator"),
            "proposal_variant": proposal.get("proposal_variant"),
            "proposal_region_kind": proposal.get("proposal_region_kind"),
            "proposal_search_region_xyxy": proposal.get("proposal_search_region_xyxy"),
            "proposal_source_priority": round_float(source_priority, 4),
            "proposal_alias_sources": list(proposal.get("proposal_alias_sources", [])),
            "proposal_alias_generators": list(proposal.get("proposal_alias_generators", [])),
            "proposal_merge_count": int(proposal.get("proposal_merge_count", 1)),
            "proposal_merged_duplicate_count": int(proposal.get("proposal_merged_duplicate_count", 0)),
            "proposal_template_scale": proposal.get("proposal_template_scale"),
            "proposal_raw_match_score": proposal.get("proposal_raw_match_score"),
            "layer_a_track_score": stage5_float_or_none(proposal.get("layer_a_track_score")),
            "layer_a_point_count": int(proposal.get("layer_a_point_count", 0)) if proposal.get("layer_a_point_count") is not None else 0,
            **scored,
            "verifier_score": round_float(verifier_score, 4) if verifier_score is not None else None,
            "verifier_label": verifier_label,
            "raw_composite_score_after_scoring": scored.get("composite_score"),
            "composite_score": round_float(fused_composite, 4) if fused_composite is not None else None,
            "_rank_tuple": rank_tuple,
        })

    ranked_candidates.sort(key=lambda x: x["_rank_tuple"], reverse=True)

    if not ranked_candidates:
        return ranked_candidates

    best = ranked_candidates[0]
    best_bbox = best["candidate_bbox_xyxy"]
    best_center = bbox_center_xy(best_bbox)
    best_composite = stage5_float_or_none(best.get("composite_score"))

    ref_bbox = memory.get("last_confident_bbox_xyxy") or memory.get("last_selected_bbox_xyxy")
    ref_diag = max(24.0, stage5_bbox_diag(ref_bbox))
    nearby_dist_threshold = ref_diag * float(cfg.dangerous_nearby_center_dist_bbox_diag)

    nearby_candidate_count = 0
    nearby_high_score_candidate_count = 0
    close_overlap_candidate_count = 0
    second_best = stage5_float_or_none(ranked_candidates[1].get("composite_score")) if len(ranked_candidates) >= 2 else None
    best_rank_gap = None
    if best_composite is not None and second_best is not None:
        best_rank_gap = float(best_composite - second_best)

    for other in ranked_candidates[1:]:
        other_bbox = other["candidate_bbox_xyxy"]
        other_center = bbox_center_xy(other_bbox)
        center_dist = stage5_center_distance_xy(best_center, other_center)
        iou_with_best = stage5_iou_xyxy(best_bbox, other_bbox)
        is_nearby = bool(
            (center_dist is not None and center_dist <= nearby_dist_threshold)
            or iou_with_best >= float(cfg.dangerous_overlap_iou_threshold)
        )
        if not is_nearby:
            continue
        nearby_candidate_count += 1
        if iou_with_best >= float(cfg.dangerous_overlap_iou_threshold):
            close_overlap_candidate_count += 1
        other_composite = stage5_float_or_none(other.get("composite_score"))
        if best_composite is not None and other_composite is not None and (best_composite - other_composite) <= float(cfg.dangerous_nearby_score_delta_max):
            nearby_high_score_candidate_count += 1

    best.update({
        "proposal_count": len(ranked_candidates),
        "second_best_composite_score": round_float(second_best, 4) if second_best is not None else None,
        "best_rank_gap": round_float(best_rank_gap, 4) if best_rank_gap is not None else None,
        "nearby_candidate_count": int(nearby_candidate_count),
        "nearby_high_score_candidate_count": int(nearby_high_score_candidate_count),
        "close_overlap_candidate_count": int(close_overlap_candidate_count),
    })
    for cand in ranked_candidates:
        cand.setdefault("best_rank_gap", best.get("best_rank_gap"))
        cand.setdefault("nearby_candidate_count", best.get("nearby_candidate_count", 0))
        cand.setdefault("nearby_high_score_candidate_count", best.get("nearby_high_score_candidate_count", 0))
        cand.setdefault("close_overlap_candidate_count", best.get("close_overlap_candidate_count", 0))
        cand.pop("_rank_tuple", None)
    return ranked_candidates


_OLD_track_stage5_direction_v3 = track_stage5_direction_v3

def track_stage5_direction_v3(
    video_path: Path,
    frame_indices: Iterable[int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with VideoReader(video_path) as reader:
        for frame_index in frame_indices:
            frame = reader.read_frame(int(frame_index))
            frame_bgr = frame["frame_bgr"]
            frame_time_sec = frame["frame_time_sec"]
            frame_h = int(frame["frame_height"])
            frame_w = int(frame["frame_width"])

            previous_state = stage5_v3_normalize_state(memory.get("state", "visible"))
            memory["state"] = previous_state
            search_region_xyxy, predicted_center_xy = stage5_v3_build_search_region(
                frame_bgr=frame_bgr,
                memory=memory,
                cfg=cfg,
            )
            ranked_candidates = stage5_v3_rank_candidates(
                frame_bgr=frame_bgr,
                search_region_xyxy=search_region_xyxy,
                predicted_center_xy=predicted_center_xy,
                memory=memory,
                cfg=cfg,
            )
            top_candidate = ranked_candidates[0] if ranked_candidates else None
            candidate_bbox_xyxy = top_candidate.get("candidate_bbox_xyxy") if top_candidate is not None else None
            match_score_fixed = stage5_float_or_none(top_candidate.get("match_score_fixed")) if top_candidate is not None else None
            match_score_adaptive = stage5_float_or_none(top_candidate.get("match_score_adaptive")) if top_candidate is not None else None
            raw_composite_score = stage5_float_or_none(top_candidate.get("raw_composite_score_after_scoring")) if top_candidate is not None else None
            fused_composite_score = stage5_float_or_none(top_candidate.get("composite_score")) if top_candidate is not None else None
            scale_ratio_hint = stage5_float_or_none(top_candidate.get("scale_ratio_hint")) if top_candidate is not None else None
            motion_consistency_hint = stage5_float_or_none(top_candidate.get("motion_consistency_hint")) if top_candidate is not None else None
            appearance_similarity_hint = stage5_float_or_none(top_candidate.get("appearance_similarity_hint")) if top_candidate is not None else None
            identity_similarity_hint = stage5_float_or_none(top_candidate.get("identity_similarity_hint")) if top_candidate is not None else None
            team_color_agreement = stage5_float_or_none(top_candidate.get("team_color_agreement")) if top_candidate is not None else None
            role_side_prior = stage5_float_or_none(top_candidate.get("role_side_prior")) if top_candidate is not None else None
            boots_similarity_hint = stage5_float_or_none(top_candidate.get("boots_similarity_hint")) if top_candidate is not None else None
            verifier_score = stage5_float_or_none(top_candidate.get("verifier_score")) if top_candidate is not None else None
            verifier_label = top_candidate.get("verifier_label") if top_candidate is not None else None
            proposal_source = top_candidate.get("proposal_source") if top_candidate is not None else None
            proposal_layer = top_candidate.get("proposal_layer") if top_candidate is not None else None
            proposal_generator = top_candidate.get("proposal_generator") if top_candidate is not None else None
            proposal_variant = top_candidate.get("proposal_variant") if top_candidate is not None else None
            proposal_region_kind = top_candidate.get("proposal_region_kind") if top_candidate is not None else None
            proposal_source_priority = stage5_float_or_none(top_candidate.get("proposal_source_priority")) if top_candidate is not None else None
            proposal_alias_sources = list(top_candidate.get("proposal_alias_sources", [])) if top_candidate is not None else []
            proposal_merge_count = int(top_candidate.get("proposal_merge_count", 1)) if top_candidate is not None else 0
            layer_a_track_score = stage5_float_or_none(top_candidate.get("layer_a_track_score")) if top_candidate is not None else None
            layer_a_point_count = int(top_candidate.get("layer_a_point_count", 0)) if top_candidate is not None else 0
            best_rank_gap = stage5_float_or_none(top_candidate.get("best_rank_gap")) if top_candidate is not None else None
            nearby_candidate_count = int(top_candidate.get("nearby_candidate_count", 0)) if top_candidate is not None else 0
            nearby_high_score_candidate_count = int(top_candidate.get("nearby_high_score_candidate_count", 0)) if top_candidate is not None else 0
            close_overlap_candidate_count = int(top_candidate.get("close_overlap_candidate_count", 0)) if top_candidate is not None else 0

            drift_diag = stage5_build_drift_diagnostics(
                memory=memory,
                cfg=cfg,
                bbox_xyxy=candidate_bbox_xyxy,
                match_score_fixed=match_score_fixed,
                match_score_adaptive=match_score_adaptive,
                identity_similarity_hint=identity_similarity_hint,
                composite_score=fused_composite_score,
                scale_ratio_hint=scale_ratio_hint,
                motion_consistency_hint=motion_consistency_hint,
                nearby_candidate_count=nearby_candidate_count,
                nearby_high_score_candidate_count=nearby_high_score_candidate_count,
                close_overlap_candidate_count=close_overlap_candidate_count,
                best_rank_gap=best_rank_gap,
            )

            dangerous_flag = bool(drift_diag.get("dangerous_scene"))
            hard_identity_risk = bool(drift_diag.get("hard_identity_risk"))
            ambiguity_flag = bool(drift_diag.get("identity_ambiguity")) or bool(hard_identity_risk)
            if best_rank_gap is not None and float(best_rank_gap) <= float(cfg.dangerous_rank_gap_max) and nearby_candidate_count > 0:
                ambiguity_flag = True
            offscreen_edge = stage5_infer_offscreen_edge(memory, frame_w=frame_w, frame_h=frame_h)

            update_policy_counters(
                memory,
                dangerous_scene=bool(dangerous_flag or ambiguity_flag),
                hard_identity_risk=hard_identity_risk,
                offscreen_edge=offscreen_edge,
            )

            accepted_candidate, top_candidate, selection_reason = stage5_v3_choose_candidate_for_state(
                ranked_candidates,
                previous_state,
                memory,
                cfg,
                dangerous_flag=dangerous_flag,
                ambiguity_flag=ambiguity_flag,
                frame_w=frame_w,
                frame_h=frame_h,
            )

            decision = stage5_v3_make_frame_decision(
                previous_state,
                accepted_candidate,
                top_candidate,
                memory,
                cfg,
                dangerous_flag=dangerous_flag,
                ambiguity_flag=ambiguity_flag,
                hard_identity_risk=hard_identity_risk,
                offscreen_edge=offscreen_edge,
            )
            selected_bbox_xyxy, selected_center_xy, adaptive_update_block_reason = stage5_v3_apply_decision_to_memory(
                memory,
                decision,
                frame_index=int(frame_index),
                cfg=cfg,
            )

            tracking_method = (
                f"{STAGE5_V3_RUNTIME_NAME}:{decision.current_state}:{proposal_source or 'no_candidate'}"
                if top_candidate is not None else f"{STAGE5_V3_RUNTIME_NAME}:{decision.current_state}:no_candidate"
            )
            record = {
                "frame_index": int(frame_index),
                "frame_time_sec": frame_time_sec,
                "state": decision.current_state,
                "previous_state": decision.previous_state,
                "current_state": decision.current_state,
                "state_reason": decision.state_reason,
                "target_visible": bool(decision.target_visible),
                "tracking_confidence_hint": round_float(memory.get("time_decayed_certainty"), 4),
                "tracking_method": tracking_method,
                "match_score_fixed": round_float(match_score_fixed, 4) if match_score_fixed is not None else None,
                "match_score_adaptive": round_float(match_score_adaptive, 4) if match_score_adaptive is not None else None,
                "raw_composite_score": round_float(raw_composite_score, 4) if raw_composite_score is not None else None,
                "danger_penalty": 0.0,
                "composite_score": round_float(fused_composite_score, 4) if fused_composite_score is not None else None,
                "candidate_bbox_xyxy": candidate_bbox_xyxy,
                "selected_target_bbox_xyxy": selected_bbox_xyxy if decision.target_visible else None,
                "search_region_xyxy": search_region_xyxy,
                "predicted_center_xy": predicted_center_xy,
                "selected_center_xy": selected_center_xy,
                "scale_ratio_hint": round_float(scale_ratio_hint, 4) if scale_ratio_hint is not None else None,
                "motion_consistency_hint": round_float(motion_consistency_hint, 4) if motion_consistency_hint is not None else None,
                "appearance_similarity_hint": round_float(appearance_similarity_hint, 4) if appearance_similarity_hint is not None else None,
                "identity_similarity_hint": round_float(identity_similarity_hint, 4) if identity_similarity_hint is not None else None,
                "team_color_agreement": round_float(team_color_agreement, 4) if team_color_agreement is not None else None,
                "role_side_prior": round_float(role_side_prior, 4) if role_side_prior is not None else None,
                "boots_similarity_hint": round_float(boots_similarity_hint, 4) if boots_similarity_hint is not None else None,
                "verifier_score": round_float(verifier_score, 4) if verifier_score is not None else None,
                "verifier_label": verifier_label,
                "proposal_source": proposal_source,
                "proposal_layer": proposal_layer,
                "proposal_generator": proposal_generator,
                "proposal_variant": proposal_variant,
                "proposal_region_kind": proposal_region_kind,
                "proposal_source_priority": round_float(proposal_source_priority, 4) if proposal_source_priority is not None else None,
                "proposal_alias_sources": proposal_alias_sources,
                "proposal_merge_count": proposal_merge_count,
                "candidate_ranked_summary": stage5_v3_compact_candidate_summary(ranked_candidates, limit=6),
                "candidate_generation_runtime": STAGE5_V3_CANDIDATE_PIPELINE_NAME,
                "layer_a_track_score": round_float(layer_a_track_score, 4) if layer_a_track_score is not None else None,
                "layer_a_point_count": layer_a_point_count,
                "fixed_adaptive_gap": drift_diag.get("fixed_adaptive_gap"),
                "best_rank_gap": drift_diag.get("best_rank_gap"),
                "drift_signal": bool(drift_diag.get("drift_signal")),
                "dangerous_scene": bool(dangerous_flag),
                "dangerous_overlap": bool(drift_diag.get("dangerous_overlap")),
                "identity_ambiguity": bool(ambiguity_flag),
                "goalmouth_crowding": bool(drift_diag.get("goalmouth_crowding")),
                "bbox_collapse": bool(drift_diag.get("bbox_collapse")),
                "hard_identity_risk": bool(hard_identity_risk),
                "adaptive_update_allowed": bool(decision.update_allowed),
                "adaptive_update_block_reason": adaptive_update_block_reason,
                "ambiguity_hold_count": int(memory.get("ambiguity_hold_count", 0)),
                "hard_identity_risk_count": int(memory.get("hard_identity_risk_count", 0)),
                "offscreen_edge_consistency_count": int(memory.get("offscreen_edge_consistency_count", 0)),
                "bbox_area_ratio_vs_recent_confident": drift_diag.get("bbox_area_ratio_vs_recent_confident"),
                "bbox_aspect_ratio_vs_recent_confident": drift_diag.get("bbox_aspect_ratio_vs_recent_confident"),
                "nearby_candidate_count": nearby_candidate_count,
                "nearby_high_score_candidate_count": nearby_high_score_candidate_count,
                "close_overlap_candidate_count": close_overlap_candidate_count,
                "relink_triggered": bool(decision.relink_triggered),
                "relink_confirmed": bool(decision.relink_confirmed),
                "local_mode_active": bool(memory.get("local_mode_active", False)),
                "offscreen_expected_edge": memory.get("offscreen_expected_edge"),
                "memory_snapshot_compact": stage5_compact_memory_snapshot(memory),
                "notes_or_reason": selection_reason,
                "dangerous_flag": bool(decision.dangerous_flag),
                "ambiguity_flag": bool(decision.ambiguity_flag),
                "offscreen_flag": bool(decision.offscreen_flag),
                "update_allowed": bool(decision.update_allowed),
                "state_machine_runtime": STAGE5_V3_RUNTIME_NAME,
            }
            records.append(record)

    return records


def build_stage5_timeline_object_v3(
    stage5_inputs: Dict[str, Any],
    video_metadata: Dict[str, Any],
    processing_plan: Dict[str, Any],
    records: List[Dict[str, Any]],
    warm_start_info: Dict[str, Any],
    cfg: Stage5Config,
) -> Dict[str, Any]:
    timeline = build_stage5_timeline_object(
        stage5_inputs=stage5_inputs,
        video_metadata=video_metadata,
        processing_plan=processing_plan,
        records=records,
        warm_start_info=warm_start_info,
        cfg=cfg,
    )
    state_counts = Counter(str(r.get("state") or "") for r in records)
    top_source_counts = Counter(str(r.get("proposal_source") or "no_candidate") for r in records)
    summary = timeline.get("summary", {})
    summary.update({
        "visible_frame_count": int(sum(state_counts.get(s, 0) for s in ["visible"])),
        "weak_visible_hold_frame_count": int(state_counts.get("weak_visible_hold", 0)),
        "reacquire_local_frame_count": int(state_counts.get("reacquire_local", 0)),
        "reacquire_detector_frame_count": int(state_counts.get("reacquire_detector", 0)),
        "reacquire_edge_return_frame_count": int(state_counts.get("reacquire_edge_return", 0)),
        "lost_frame_count": int(state_counts.get("lost", 0)),
        "offscreen_frame_count": int(sum(state_counts.get(s, 0) for s in STAGE5_V3_OFFSCREEN_STATES)),
        "relinked_frame_count": int(state_counts.get("relinked", 0)),
        "manual_relock_needed_frame_count": int(state_counts.get("manual_relock_needed", 0)),
        "state_counts": dict(state_counts),
        "top_proposal_source_counts": dict(top_source_counts),
        "longest_visible_run": stage5_longest_run(records, STAGE5_V3_VISIBLE_STATES | STAGE5_V3_HOLD_STATES),
        "longest_lost_run": stage5_longest_run(records, {"lost", "manual_relock_needed", "reacquire_local", "reacquire_detector", "reacquire_edge_return"} | STAGE5_V3_OFFSCREEN_STATES),
        "state_machine_runtime": STAGE5_V3_RUNTIME_NAME,
        "candidate_generation_runtime": STAGE5_V3_CANDIDATE_PIPELINE_NAME,
    })
    timeline["summary"] = summary
    timeline["stage_version"] = "1.4-v3-state-machine-detector-proposals"
    timeline["state_machine_runtime"] = STAGE5_V3_RUNTIME_NAME
    timeline["candidate_generation_runtime"] = STAGE5_V3_CANDIDATE_PIPELINE_NAME
    timeline["state_machine_contract"] = {
        "visible_states": sorted(STAGE5_V3_VISIBLE_STATES),
        "hold_states": sorted(STAGE5_V3_HOLD_STATES),
        "reacquire_states": sorted(STAGE5_V3_REACQUIRE_STATES),
        "offscreen_states": sorted(STAGE5_V3_OFFSCREEN_STATES),
    }
    return timeline


run_stage_5_v3_runtime = run_stage_5_v3


def do_stage5_v3(args):
    cfg = Stage5Config(stage4_manifest_path=args.stage4_manifest, fallback_stage3_manifest_path=args.stage3_manifest)
    inputs = load_stage5_inputs(Path(cfg.stage4_manifest_path), Path(cfg.fallback_stage3_manifest_path))
    paths = build_stage5_output_paths(inputs, cfg)
    outputs = run_stage_5_v3_runtime(cfg, inputs, paths)
    print(paths['stage5_manifest_json'])
    print(paths['stage5_final_model_package_json'])
    return outputs


# Make v3 the default Stage 5 path while keeping explicit legacy access.
do_stage5 = do_stage5_v3


def build_parser():
    parser = build_parser_layered_v2()
    sub = _find_subparsers_action(parser)
    _maybe_add_stage5_alias_parser(sub)
    _maybe_add_stage5_v3_scaffold_parser(sub)
    return parser




# ===== STAGE 5 V3 IDENTITY MEMORY RUNTIME =====

STAGE5_V3_IDENTITY_RUNTIME_NAME = "stage5_v3_identity_memory_runtime"


@dataclass(frozen=True)
class Stage5V3IdentityCueWeights:
    full_body: float = 0.32
    torso: float = 0.24
    boots: float = 0.15
    color: float = 0.15
    face: float = 0.14


@dataclass(frozen=True)
class Stage5V3IdentityMemoryConfig:
    frozen_bank_size: int = 4
    trusted_bank_size: int = 18
    session_bank_size: int = 10
    negative_bank_size: int = 12
    bank_topk: int = 3
    frozen_bank_weight: float = 0.46
    trusted_bank_weight: float = 0.34
    session_bank_weight: float = 0.20
    negative_penalty_scale: float = 0.65
    session_update_min_composite: float = 0.56
    trusted_update_min_composite: float = 0.70
    trusted_update_min_identity: float = 0.62
    negative_memory_max_identity_for_push: float = 0.52
    negative_memory_min_proposal_score: float = 0.44
    face_min_height_px: int = 72
    face_min_width_px: int = 28
    face_min_variance: float = 55.0


DEFAULT_STAGE5_V3_IDENTITY_CUE_WEIGHTS = Stage5V3IdentityCueWeights()
DEFAULT_STAGE5_V3_IDENTITY_MEMORY_CFG = Stage5V3IdentityMemoryConfig()

_STAGE5_V3_LEARNED_IDENTITY_BACKEND_CACHE: Dict[str, Any] = {
    "tried": False,
    "backend": None,
    "backend_kind": "fallback_handcrafted",
    "reason": "not_attempted",
}


def stage5_v3_get_learned_identity_backend() -> Optional[Dict[str, Any]]:
    cache = _STAGE5_V3_LEARNED_IDENTITY_BACKEND_CACHE
    if cache["tried"]:
        return cache["backend"]

    cache["tried"] = True
    requested_backend = str(os.environ.get("STAGE5_IDENTITY_BACKEND", "")).strip().lower()
    if not requested_backend or requested_backend in {"0", "none", "handcrafted", "fallback"}:
        cache["backend"] = None
        cache["backend_kind"] = "fallback_handcrafted"
        cache["reason"] = "env_not_requesting_learned_backend"
        return None

    try:
        import torch  # noqa: F401
    except Exception as exc:
        cache["backend"] = None
        cache["backend_kind"] = "fallback_handcrafted"
        cache["reason"] = f"torch_unavailable:{type(exc).__name__}"
        return None

    # A real learned backend can be plugged in here later.
    # We intentionally do not fake one if the environment is not wired for it.
    cache["backend"] = None
    cache["backend_kind"] = "fallback_handcrafted"
    cache["reason"] = f"requested_backend_unwired:{requested_backend}"
    return None


def stage5_v3_identity_backend_kind() -> str:
    stage5_v3_get_learned_identity_backend()
    return str(_STAGE5_V3_LEARNED_IDENTITY_BACKEND_CACHE.get("backend_kind") or "fallback_handcrafted")


def stage5_v3_identity_backend_reason() -> str:
    stage5_v3_get_learned_identity_backend()
    return str(_STAGE5_V3_LEARNED_IDENTITY_BACKEND_CACHE.get("reason") or "unknown")


def stage5_v3_optional_face_crop(
    crop_bgr: Optional[np.ndarray],
    cfg: Stage5V3IdentityMemoryConfig = DEFAULT_STAGE5_V3_IDENTITY_MEMORY_CFG,
) -> Optional[np.ndarray]:
    if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
        return None
    h, w = crop_bgr.shape[:2]
    if h < int(cfg.face_min_height_px) or w < int(cfg.face_min_width_px):
        return None

    y1 = int(round(h * 0.04))
    y2 = int(round(h * 0.30))
    x1 = int(round(w * 0.24))
    x2 = int(round(w * 0.76))
    if y2 <= y1 or x2 <= x1:
        return None
    face = crop_bgr[y1:y2, x1:x2]
    if face.size == 0:
        return None
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    if float(np.var(gray)) < float(cfg.face_min_variance):
        return None
    return face


def stage5_v3_try_extract_learned_embedding(image_bgr: Optional[np.ndarray], part_name: str) -> Optional[np.ndarray]:
    backend = stage5_v3_get_learned_identity_backend()
    if backend is None:
        return None
    extractor = backend.get("extractor")
    if extractor is None:
        return None
    try:
        emb = extractor(image_bgr=image_bgr, part_name=part_name)
    except Exception:
        return None
    if emb is None:
        return None
    emb = np.asarray(emb, dtype=np.float32).reshape(-1)
    return _l2_normalize(emb)


def stage5_v3_make_identity_observation(
    crop_bgr: Optional[np.ndarray],
    *,
    source_label: str,
    quality_score: Optional[float] = None,
    frame_index: Optional[int] = None,
    state: Optional[str] = None,
    memory_type: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
        return None

    torso_bgr = extract_torso_crop(crop_bgr, STAGE5_IDENTITY_CFG)
    face_bgr = stage5_v3_optional_face_crop(crop_bgr)

    full_body_learned = stage5_v3_try_extract_learned_embedding(crop_bgr, "full_body")
    torso_learned = stage5_v3_try_extract_learned_embedding(torso_bgr, "torso") if torso_bgr is not None else None
    face_learned = stage5_v3_try_extract_learned_embedding(face_bgr, "face") if face_bgr is not None else None

    full_body_fallback = build_handcrafted_embedding(crop_bgr, STAGE5_IDENTITY_CFG, STAGE5_IDENTITY_CFG.full_size)
    torso_fallback = build_handcrafted_embedding(torso_bgr, STAGE5_IDENTITY_CFG, STAGE5_IDENTITY_CFG.torso_size) if torso_bgr is not None else None
    face_fallback = build_handcrafted_embedding(face_bgr, STAGE5_IDENTITY_CFG, (32, 32)) if face_bgr is not None else None

    boots_signature = stage5_build_boots_signature(crop_bgr)
    color_signature = build_team_color_signature(crop_bgr, DEFAULT_TEAM_COLOR_CFG)

    return {
        "source_label": str(source_label),
        "quality_score": round_float(quality_score, 4) if quality_score is not None else None,
        "frame_index": int(frame_index) if frame_index is not None else None,
        "state": str(state) if state is not None else None,
        "memory_type": str(memory_type) if memory_type is not None else None,
        "backend_kind": stage5_v3_identity_backend_kind(),
        "backend_reason": stage5_v3_identity_backend_reason(),
        "cues": {
            "full_body_learned_embedding": full_body_learned,
            "torso_learned_embedding": torso_learned,
            "face_learned_embedding": face_learned,
            "full_body_fallback_embedding": full_body_fallback,
            "torso_fallback_embedding": torso_fallback,
            "face_fallback_embedding": face_fallback,
            "boots_signature": boots_signature,
            "color_signature": color_signature,
            "has_face_cue": face_bgr is not None,
        },
    }


def stage5_v3_identity_bank_container(memory: Dict[str, Any]) -> Dict[str, Any]:
    container = memory.setdefault("identity_memory_v3", {
        "runtime_name": STAGE5_V3_IDENTITY_RUNTIME_NAME,
        "backend_kind": stage5_v3_identity_backend_kind(),
        "backend_reason": stage5_v3_identity_backend_reason(),
        "frozen_seed_memory": deque(maxlen=int(DEFAULT_STAGE5_V3_IDENTITY_MEMORY_CFG.frozen_bank_size)),
        "trusted_adaptive_memory": deque(maxlen=int(DEFAULT_STAGE5_V3_IDENTITY_MEMORY_CFG.trusted_bank_size)),
        "short_term_session_memory": deque(maxlen=int(DEFAULT_STAGE5_V3_IDENTITY_MEMORY_CFG.session_bank_size)),
        "negative_memory": deque(maxlen=int(DEFAULT_STAGE5_V3_IDENTITY_MEMORY_CFG.negative_bank_size)),
        "last_positive_update_frame_index": None,
        "last_negative_update_frame_index": None,
    })
    container["runtime_name"] = STAGE5_V3_IDENTITY_RUNTIME_NAME
    container["backend_kind"] = stage5_v3_identity_backend_kind()
    container["backend_reason"] = stage5_v3_identity_backend_reason()
    return container


def stage5_v3_push_memory_observation(
    memory: Dict[str, Any],
    memory_bucket_name: str,
    observation: Optional[Dict[str, Any]],
) -> None:
    if observation is None:
        return
    container = stage5_v3_identity_bank_container(memory)
    bank = container.get(memory_bucket_name)
    if bank is None:
        return
    obs_copy = copy.deepcopy(observation)
    obs_copy["memory_type"] = memory_bucket_name
    bank.appendleft(obs_copy)


def stage5_v3_compare_color_signatures(a: Optional[Dict[str, Any]], b: Optional[Dict[str, Any]]) -> Optional[float]:
    if a is None or b is None:
        return None
    hist_a = a.get("hist")
    hist_b = b.get("hist")
    if hist_a is None or hist_b is None:
        return None
    arr_a = np.asarray(hist_a, dtype=np.float32).reshape(-1)
    arr_b = np.asarray(hist_b, dtype=np.float32).reshape(-1)
    if arr_a.shape != arr_b.shape or arr_a.size == 0:
        return None
    score = float(np.dot(arr_a, arr_b))
    return stage5_clamp01(score)


def stage5_v3_pick_vector_similarity(
    cand_learned: Optional[np.ndarray],
    ref_learned: Optional[np.ndarray],
    cand_fallback: Optional[np.ndarray],
    ref_fallback: Optional[np.ndarray],
) -> Tuple[Optional[float], str]:
    learned_score = cosine_similarity(cand_learned, ref_learned)
    if learned_score is not None:
        return float(learned_score), "learned"
    fallback_score = cosine_similarity(cand_fallback, ref_fallback)
    if fallback_score is not None:
        return float(fallback_score), "fallback"
    return None, "missing"


def stage5_v3_score_identity_entry(
    candidate_observation: Dict[str, Any],
    memory_observation: Dict[str, Any],
    cue_weights: Stage5V3IdentityCueWeights = DEFAULT_STAGE5_V3_IDENTITY_CUE_WEIGHTS,
) -> Optional[Dict[str, Any]]:
    cand_cues = (candidate_observation or {}).get("cues") or {}
    mem_cues = (memory_observation or {}).get("cues") or {}

    cue_scores: Dict[str, Any] = {}

    full_score, full_backend = stage5_v3_pick_vector_similarity(
        cand_cues.get("full_body_learned_embedding"),
        mem_cues.get("full_body_learned_embedding"),
        cand_cues.get("full_body_fallback_embedding"),
        mem_cues.get("full_body_fallback_embedding"),
    )
    if full_score is not None:
        cue_scores["full_body"] = {"score": float(full_score), "backend": full_backend}

    torso_score, torso_backend = stage5_v3_pick_vector_similarity(
        cand_cues.get("torso_learned_embedding"),
        mem_cues.get("torso_learned_embedding"),
        cand_cues.get("torso_fallback_embedding"),
        mem_cues.get("torso_fallback_embedding"),
    )
    if torso_score is not None:
        cue_scores["torso"] = {"score": float(torso_score), "backend": torso_backend}

    face_score, face_backend = stage5_v3_pick_vector_similarity(
        cand_cues.get("face_learned_embedding"),
        mem_cues.get("face_learned_embedding"),
        cand_cues.get("face_fallback_embedding"),
        mem_cues.get("face_fallback_embedding"),
    )
    if face_score is not None:
        cue_scores["face"] = {"score": float(face_score), "backend": face_backend}

    boots_score = stage5_compare_boots_signature(cand_cues.get("boots_signature"), mem_cues.get("boots_signature"))
    if boots_score is not None:
        cue_scores["boots"] = {"score": float(boots_score), "backend": "signature"}

    color_score = stage5_v3_compare_color_signatures(cand_cues.get("color_signature"), mem_cues.get("color_signature"))
    if color_score is not None:
        cue_scores["color"] = {"score": float(color_score), "backend": "signature"}

    if not cue_scores:
        return None

    weight_map = {
        "full_body": float(cue_weights.full_body),
        "torso": float(cue_weights.torso),
        "boots": float(cue_weights.boots),
        "color": float(cue_weights.color),
        "face": float(cue_weights.face),
    }
    weighted_scores = []
    weighted_weights = []
    for cue_name, payload in cue_scores.items():
        score = payload.get("score")
        weight = weight_map.get(cue_name, 0.0)
        if score is None or weight <= 0.0:
            continue
        weighted_scores.append(float(score))
        weighted_weights.append(float(weight))

    if not weighted_scores:
        return None

    total_w = float(sum(weighted_weights))
    combined = stage5_clamp01(float(sum(v * w for v, w in zip(weighted_scores, weighted_weights)) / max(1e-6, total_w)))
    return {
        "score": combined,
        "cue_scores": cue_scores,
        "source_label": memory_observation.get("source_label"),
        "memory_type": memory_observation.get("memory_type"),
        "backend_kind": memory_observation.get("backend_kind"),
        "quality_score": memory_observation.get("quality_score"),
    }


def stage5_v3_score_identity_bucket(
    candidate_observation: Optional[Dict[str, Any]],
    bank_entries: Iterable[Dict[str, Any]],
    bucket_name: str,
    cfg: Stage5V3IdentityMemoryConfig = DEFAULT_STAGE5_V3_IDENTITY_MEMORY_CFG,
) -> Dict[str, Any]:
    if candidate_observation is None:
        return {
            "bucket_name": bucket_name,
            "best_score": None,
            "avg_topk_score": None,
            "best_source": None,
            "best_entry": None,
            "best_cue_scores": {},
            "match_count": 0,
        }

    scored_entries: List[Dict[str, Any]] = []
    for entry in list(bank_entries or []):
        scored = stage5_v3_score_identity_entry(candidate_observation, entry)
        if scored is not None:
            scored_entries.append(scored)

    if not scored_entries:
        return {
            "bucket_name": bucket_name,
            "best_score": None,
            "avg_topk_score": None,
            "best_source": None,
            "best_entry": None,
            "best_cue_scores": {},
            "match_count": 0,
        }

    scored_entries.sort(key=lambda x: float(x.get("score") or 0.0), reverse=True)
    topk = scored_entries[: max(1, int(cfg.bank_topk))]
    return {
        "bucket_name": bucket_name,
        "best_score": float(scored_entries[0]["score"]),
        "avg_topk_score": float(np.mean([float(x["score"]) for x in topk])),
        "best_source": scored_entries[0].get("source_label"),
        "best_entry": scored_entries[0],
        "best_cue_scores": scored_entries[0].get("cue_scores") or {},
        "match_count": len(scored_entries),
    }


def stage5_v3_flatten_cue_scores(cue_scores: Dict[str, Any]) -> Dict[str, Optional[float]]:
    flat: Dict[str, Optional[float]] = {}
    for cue_name in ["full_body", "torso", "boots", "color", "face"]:
        payload = (cue_scores or {}).get(cue_name) or {}
        score = payload.get("score")
        flat[cue_name] = round_float(score, 4) if score is not None else None
    return flat


def stage5_v3_score_identity_pipeline(
    candidate_crop_bgr: Optional[np.ndarray],
    memory: Dict[str, Any],
    cfg: Stage5V3IdentityMemoryConfig = DEFAULT_STAGE5_V3_IDENTITY_MEMORY_CFG,
) -> Dict[str, Any]:
    container = stage5_v3_identity_bank_container(memory)
    candidate_observation = stage5_v3_make_identity_observation(
        candidate_crop_bgr,
        source_label="candidate_runtime_observation",
        quality_score=None,
        state=memory.get("state"),
        memory_type="candidate",
    )

    frozen_report = stage5_v3_score_identity_bucket(candidate_observation, container.get("frozen_seed_memory", []), "frozen_seed_memory", cfg)
    trusted_report = stage5_v3_score_identity_bucket(candidate_observation, container.get("trusted_adaptive_memory", []), "trusted_adaptive_memory", cfg)
    session_report = stage5_v3_score_identity_bucket(candidate_observation, container.get("short_term_session_memory", []), "short_term_session_memory", cfg)
    negative_report = stage5_v3_score_identity_bucket(candidate_observation, container.get("negative_memory", []), "negative_memory", cfg)

    positive_terms = []
    positive_weights = []
    for score, weight in [
        (frozen_report.get("best_score"), cfg.frozen_bank_weight),
        (trusted_report.get("avg_topk_score") or trusted_report.get("best_score"), cfg.trusted_bank_weight),
        (session_report.get("avg_topk_score") or session_report.get("best_score"), cfg.session_bank_weight),
    ]:
        if score is not None:
            positive_terms.append(float(score))
            positive_weights.append(float(weight))

    positive_score = None
    if positive_terms:
        positive_score = stage5_clamp01(float(sum(v * w for v, w in zip(positive_terms, positive_weights)) / max(1e-6, sum(positive_weights))))

    negative_best = negative_report.get("best_score")
    negative_penalty = 0.0
    if negative_best is not None:
        reference_positive = positive_score if positive_score is not None else 0.0
        negative_penalty = max(0.0, float(negative_best) - max(0.18, reference_positive - 0.08)) * float(cfg.negative_penalty_scale)
        negative_penalty = stage5_clamp01(negative_penalty)

    final_identity_score = None
    if positive_score is not None:
        final_identity_score = stage5_clamp01(float(positive_score) - float(negative_penalty))

    best_bucket_name = None
    best_bucket_score = -1.0
    for bucket_name, report in [
        ("frozen_seed_memory", frozen_report),
        ("trusted_adaptive_memory", trusted_report),
        ("short_term_session_memory", session_report),
    ]:
        score = report.get("best_score")
        if score is not None and float(score) > best_bucket_score:
            best_bucket_score = float(score)
            best_bucket_name = bucket_name

    best_cue_scores = {}
    if best_bucket_name == "frozen_seed_memory":
        best_cue_scores = frozen_report.get("best_cue_scores") or {}
    elif best_bucket_name == "trusted_adaptive_memory":
        best_cue_scores = trusted_report.get("best_cue_scores") or {}
    elif best_bucket_name == "short_term_session_memory":
        best_cue_scores = session_report.get("best_cue_scores") or {}

    return {
        "runtime_name": STAGE5_V3_IDENTITY_RUNTIME_NAME,
        "backend_kind": container.get("backend_kind"),
        "backend_reason": container.get("backend_reason"),
        "candidate_observation": candidate_observation,
        "frozen_report": frozen_report,
        "trusted_report": trusted_report,
        "session_report": session_report,
        "negative_report": negative_report,
        "positive_score": round_float(positive_score, 4) if positive_score is not None else None,
        "negative_penalty": round_float(negative_penalty, 4),
        "final_identity_score": round_float(final_identity_score, 4) if final_identity_score is not None else None,
        "best_bucket_name": best_bucket_name,
        "best_bucket_score": round_float(best_bucket_score, 4) if best_bucket_score >= 0.0 else None,
        "best_cue_scores": stage5_v3_flatten_cue_scores(best_cue_scores),
    }


def stage5_v3_safe_positive_update_allowed(
    decision: Stage5V3FrameDecision,
    candidate: Optional[Dict[str, Any]],
    cfg: Stage5V3IdentityMemoryConfig = DEFAULT_STAGE5_V3_IDENTITY_MEMORY_CFG,
) -> Tuple[bool, bool]:
    if candidate is None:
        return False, False
    if not decision.update_allowed:
        return False, False
    if decision.dangerous_flag or decision.ambiguity_flag or decision.offscreen_flag:
        return False, False
    if decision.current_state not in STAGE5_V3_VISIBLE_STATES:
        return False, False

    composite = stage5_float_or_none(candidate.get("composite_score"))
    identity = stage5_float_or_none(candidate.get("identity_similarity_hint"))
    session_ok = composite is not None and float(composite) >= float(cfg.session_update_min_composite)
    trusted_ok = session_ok and identity is not None and float(identity) >= float(cfg.trusted_update_min_identity) and float(composite) >= float(cfg.trusted_update_min_composite)
    return session_ok, trusted_ok


def stage5_v3_maybe_push_negative_memory(
    memory: Dict[str, Any],
    decision: Stage5V3FrameDecision,
    frame_index: int,
    cfg: Stage5V3IdentityMemoryConfig = DEFAULT_STAGE5_V3_IDENTITY_MEMORY_CFG,
) -> None:
    candidate = decision.top_candidate
    if candidate is None:
        return
    if decision.accepted_candidate is candidate:
        return
    if not (decision.dangerous_flag or decision.ambiguity_flag or decision.current_state in STAGE5_V3_REACQUIRE_STATES or decision.current_state in STAGE5_V3_OFFSCREEN_STATES or decision.current_state in {"lost", "manual_relock_needed"}):
        return
    identity_score = stage5_float_or_none(candidate.get("identity_similarity_hint"))
    proposal_score = stage5_float_or_none(candidate.get("proposal_raw_match_score"))
    if identity_score is not None and float(identity_score) > float(cfg.negative_memory_max_identity_for_push):
        return
    if proposal_score is None or float(proposal_score) < float(cfg.negative_memory_min_proposal_score):
        return

    observation = stage5_v3_make_identity_observation(
        candidate.get("candidate_crop_bgr"),
        source_label=f"negative_candidate:{candidate.get('proposal_source') or 'unknown'}",
        quality_score=proposal_score,
        frame_index=frame_index,
        state=decision.current_state,
        memory_type="negative_memory",
    )
    if observation is None:
        return
    stage5_v3_push_memory_observation(memory, "negative_memory", observation)
    container = stage5_v3_identity_bank_container(memory)
    container["last_negative_update_frame_index"] = int(frame_index)


_STAGE5_V3_PRE_IDENTITY_COMPACT_MEMORY_SNAPSHOT = stage5_compact_memory_snapshot


def stage5_compact_memory_snapshot(memory: Dict[str, Any]) -> Dict[str, Any]:
    snapshot = _STAGE5_V3_PRE_IDENTITY_COMPACT_MEMORY_SNAPSHOT(memory)
    container = stage5_v3_identity_bank_container(memory)
    snapshot.update({
        "identity_runtime": STAGE5_V3_IDENTITY_RUNTIME_NAME,
        "identity_backend_kind": container.get("backend_kind"),
        "identity_backend_reason": container.get("backend_reason"),
        "identity_frozen_bank_count": len(container.get("frozen_seed_memory", [])),
        "identity_trusted_bank_count": len(container.get("trusted_adaptive_memory", [])),
        "identity_session_bank_count": len(container.get("short_term_session_memory", [])),
        "identity_negative_bank_count": len(container.get("negative_memory", [])),
        "identity_last_positive_update_frame_index": container.get("last_positive_update_frame_index"),
        "identity_last_negative_update_frame_index": container.get("last_negative_update_frame_index"),
    })
    return snapshot


_STAGE5_V3_PRE_IDENTITY_INITIALIZE_MEMORY = stage5_initialize_memory


def stage5_initialize_memory(
    localization: Dict[str, Any],
    fixed_template_bgr,
    cfg: Stage5Config,
) -> Dict[str, Any]:
    memory = _STAGE5_V3_PRE_IDENTITY_INITIALIZE_MEMORY(localization, fixed_template_bgr, cfg)
    container = stage5_v3_identity_bank_container(memory)

    # Rebuild the v3 banks deterministically from the seed crop.
    container["frozen_seed_memory"].clear()
    container["trusted_adaptive_memory"].clear()
    container["short_term_session_memory"].clear()
    container["negative_memory"].clear()

    seed_observation = stage5_v3_make_identity_observation(
        fixed_template_bgr,
        source_label="frozen_seed_identity",
        quality_score=1.0,
        frame_index=int(localization.get("working_video_selection_frame_index", 0)),
        state="visible",
        memory_type="frozen_seed_memory",
    )
    if seed_observation is not None:
        stage5_v3_push_memory_observation(memory, "frozen_seed_memory", seed_observation)
    memory["identity_runtime_name"] = STAGE5_V3_IDENTITY_RUNTIME_NAME
    return memory


_STAGE5_V3_PRE_IDENTITY_BOOTSTRAP_MEMORY = stage5_bootstrap_memory_from_records


def stage5_bootstrap_memory_from_records(
    memory: Dict[str, Any],
    video_path: Path,
    warm_records: List[Dict[str, Any]],
    cfg: Stage5Config,
) -> Dict[str, Any]:
    out = _STAGE5_V3_PRE_IDENTITY_BOOTSTRAP_MEMORY(memory, video_path, warm_records, cfg)
    container = stage5_v3_identity_bank_container(memory)

    safe_records: List[Dict[str, Any]] = []
    for record in warm_records or []:
        state = str(record.get("state") or "")
        bbox_xyxy = record.get("selected_target_bbox_xyxy") or record.get("target_bbox_xyxy")
        score_hint = record.get("composite_score")
        if score_hint is None:
            score_hint = record.get("match_score")
        score_ok = score_hint is not None and float(score_hint) >= float(DEFAULT_STAGE5_V3_IDENTITY_MEMORY_CFG.session_update_min_composite)
        if bbox_xyxy is None or state not in {"visible", "relinked"} or not score_ok:
            continue
        safe_records.append(record)

    safe_records = safe_records[-6:]
    container["trusted_adaptive_memory"].clear()
    container["short_term_session_memory"].clear()
    for idx, record in enumerate(safe_records):
        try:
            frame_index = int(record["frame_index"])
            frame_info = read_video_frame_at_index(video_path, frame_index)
            frame_bgr = frame_info["frame_bgr"]
            bbox_xyxy = record.get("selected_target_bbox_xyxy") or record.get("target_bbox_xyxy")
            crop_bgr = crop_bbox_from_frame(frame_bgr, bbox_xyxy)
            score_hint = record.get("composite_score")
            if score_hint is None:
                score_hint = record.get("match_score")
            observation = stage5_v3_make_identity_observation(
                crop_bgr,
                source_label="warm_start_safe_identity",
                quality_score=score_hint,
                frame_index=frame_index,
                state=record.get("state"),
                memory_type="trusted_adaptive_memory",
            )
            if observation is None:
                continue
            if score_hint is not None and float(score_hint) >= float(DEFAULT_STAGE5_V3_IDENTITY_MEMORY_CFG.trusted_update_min_composite):
                stage5_v3_push_memory_observation(memory, "trusted_adaptive_memory", observation)
            stage5_v3_push_memory_observation(memory, "short_term_session_memory", observation)
        except Exception:
            continue
    return out


_STAGE5_V3_PRE_IDENTITY_SCORE_CANDIDATE = stage5_score_candidate


def stage5_score_candidate(
    frame_bgr,
    candidate_bbox_xyxy: Dict[str, int],
    predicted_center_xy: Dict[str, int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> Dict[str, Any]:
    legacy_scored = _STAGE5_V3_PRE_IDENTITY_SCORE_CANDIDATE(
        frame_bgr=frame_bgr,
        candidate_bbox_xyxy=candidate_bbox_xyxy,
        predicted_center_xy=predicted_center_xy,
        memory=memory,
        cfg=cfg,
    )

    candidate_crop_bgr = legacy_scored.get("candidate_crop_bgr")
    identity_report = stage5_v3_score_identity_pipeline(candidate_crop_bgr, memory)
    new_identity_score = stage5_float_or_none(identity_report.get("final_identity_score"))
    identity_positive_score = stage5_float_or_none(identity_report.get("positive_score"))
    identity_negative_penalty = stage5_float_or_none(identity_report.get("negative_penalty"))

    legacy_identity_score = stage5_float_or_none(legacy_scored.get("identity_similarity_hint"))
    frozen_identity_score = stage5_float_or_none((identity_report.get("frozen_report") or {}).get("best_score"))
    trusted_identity_score = stage5_float_or_none((identity_report.get("trusted_report") or {}).get("avg_topk_score") or (identity_report.get("trusted_report") or {}).get("best_score"))
    session_identity_score = stage5_float_or_none((identity_report.get("session_report") or {}).get("avg_topk_score") or (identity_report.get("session_report") or {}).get("best_score"))

    cue_scores = identity_report.get("best_cue_scores") or {}
    boots_similarity = stage5_float_or_none(cue_scores.get("boots"))
    color_similarity = stage5_float_or_none(cue_scores.get("color"))
    face_similarity = stage5_float_or_none(cue_scores.get("face"))
    full_body_similarity = stage5_float_or_none(cue_scores.get("full_body"))
    torso_similarity = stage5_float_or_none(cue_scores.get("torso"))

    fixed_score = stage5_float_or_none(legacy_scored.get("match_score_fixed"))
    adaptive_score = stage5_float_or_none(legacy_scored.get("match_score_adaptive"))
    motion_score = stage5_float_or_none(legacy_scored.get("motion_consistency_hint"))
    scale_score = stage5_float_or_none(legacy_scored.get("scale_consistency_hint"))
    role_side_prior = stage5_float_or_none(legacy_scored.get("role_side_prior"))

    composite_terms = []
    composite_weights = []
    if new_identity_score is not None:
        composite_terms.append(float(new_identity_score))
        composite_weights.append(0.46)
    elif legacy_identity_score is not None:
        # fallback only when the new identity runtime cannot score the crop
        composite_terms.append(float(legacy_identity_score))
        composite_weights.append(0.22)
    if fixed_score is not None:
        composite_terms.append(float(fixed_score))
        composite_weights.append(0.16)
    if adaptive_score is not None:
        composite_terms.append(float(adaptive_score))
        composite_weights.append(0.08)
    if motion_score is not None:
        composite_terms.append(float(motion_score))
        composite_weights.append(0.14)
    if scale_score is not None:
        composite_terms.append(float(scale_score))
        composite_weights.append(0.06)
    if color_similarity is not None:
        composite_terms.append(float(color_similarity))
        composite_weights.append(0.06)
    if boots_similarity is not None:
        composite_terms.append(float(boots_similarity))
        composite_weights.append(0.04)
    if role_side_prior is not None:
        composite_terms.append(float(role_side_prior))
        composite_weights.append(0.02)

    new_composite_score = None
    if composite_terms:
        new_composite_score = stage5_clamp01(float(sum(v * w for v, w in zip(composite_terms, composite_weights)) / max(1e-6, sum(composite_weights))))

    appearance_candidates = []
    for score in [fixed_score, adaptive_score, new_identity_score, color_similarity, boots_similarity]:
        if score is not None:
            appearance_candidates.append(float(score))
    new_appearance_similarity = max(appearance_candidates) if appearance_candidates else None

    legacy_scored["legacy_identity_similarity_hint"] = round_float(legacy_identity_score, 4) if legacy_identity_score is not None else None
    legacy_scored["identity_memory_runtime"] = STAGE5_V3_IDENTITY_RUNTIME_NAME
    legacy_scored["identity_backend_kind"] = identity_report.get("backend_kind")
    legacy_scored["identity_backend_reason"] = identity_report.get("backend_reason")
    legacy_scored["identity_bank_best_bucket"] = identity_report.get("best_bucket_name")
    legacy_scored["identity_bank_best_source"] = (
        (identity_report.get("frozen_report") or {}).get("best_source")
        if identity_report.get("best_bucket_name") == "frozen_seed_memory" else
        (identity_report.get("trusted_report") or {}).get("best_source")
        if identity_report.get("best_bucket_name") == "trusted_adaptive_memory" else
        (identity_report.get("session_report") or {}).get("best_source")
    )
    legacy_scored["identity_frozen_score"] = round_float(frozen_identity_score, 4) if frozen_identity_score is not None else None
    legacy_scored["identity_trusted_score"] = round_float(trusted_identity_score, 4) if trusted_identity_score is not None else None
    legacy_scored["identity_session_score"] = round_float(session_identity_score, 4) if session_identity_score is not None else None
    legacy_scored["identity_positive_score"] = round_float(identity_positive_score, 4) if identity_positive_score is not None else None
    legacy_scored["identity_negative_penalty"] = round_float(identity_negative_penalty, 4) if identity_negative_penalty is not None else None
    legacy_scored["identity_full_body_score"] = round_float(full_body_similarity, 4) if full_body_similarity is not None else None
    legacy_scored["identity_torso_score"] = round_float(torso_similarity, 4) if torso_similarity is not None else None
    legacy_scored["identity_face_score"] = round_float(face_similarity, 4) if face_similarity is not None else None
    legacy_scored["identity_color_score"] = round_float(color_similarity, 4) if color_similarity is not None else None
    legacy_scored["identity_boots_score"] = round_float(boots_similarity, 4) if boots_similarity is not None else None
    legacy_scored["match_score_identity_fixed"] = round_float(frozen_identity_score, 4) if frozen_identity_score is not None else None
    legacy_scored["match_score_identity_adaptive"] = round_float(trusted_identity_score if trusted_identity_score is not None else session_identity_score, 4) if (trusted_identity_score is not None or session_identity_score is not None) else None
    legacy_scored["identity_similarity_hint"] = round_float(new_identity_score, 4) if new_identity_score is not None else (round_float(legacy_identity_score, 4) if legacy_identity_score is not None else None)
    legacy_scored["appearance_similarity_hint"] = round_float(new_appearance_similarity, 4) if new_appearance_similarity is not None else None
    legacy_scored["team_color_agreement"] = round_float(color_similarity, 4) if color_similarity is not None else legacy_scored.get("team_color_agreement")
    legacy_scored["boots_similarity_hint"] = round_float(boots_similarity, 4) if boots_similarity is not None else legacy_scored.get("boots_similarity_hint")
    legacy_scored["legacy_raw_composite_before_identity_v3"] = legacy_scored.get("composite_score")
    legacy_scored["composite_score"] = round_float(new_composite_score, 4) if new_composite_score is not None else legacy_scored.get("composite_score")
    return legacy_scored


_STAGE5_V3_PRE_IDENTITY_FUSE = stage5_v3_fuse_candidate_scores


def stage5_v3_fuse_candidate_scores(
    scored: Dict[str, Any],
    proposal: Dict[str, Any],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    raw_composite = stage5_float_or_none(scored.get("composite_score"))
    verifier = stage5_lightweight_yesno_verifier(scored=scored, proposal=proposal, memory=memory, cfg=cfg)
    verifier_score = stage5_float_or_none(verifier.get("yes_prob"))
    layer_a_track_score = stage5_float_or_none(proposal.get("layer_a_track_score"))
    identity_score = stage5_float_or_none(scored.get("identity_similarity_hint"))
    negative_penalty = stage5_float_or_none(scored.get("identity_negative_penalty"))

    terms = []
    weights = []
    if raw_composite is not None:
        terms.append(float(raw_composite))
        weights.append(0.58)
    if verifier_score is not None:
        terms.append(float(verifier_score))
        weights.append(0.24)
    if layer_a_track_score is not None:
        terms.append(float(layer_a_track_score))
        weights.append(0.10)
    if identity_score is not None:
        terms.append(float(identity_score))
        weights.append(0.08)

    fused = None
    if terms:
        fused = stage5_clamp01(float(sum(v * w for v, w in zip(terms, weights)) / max(1e-6, sum(weights))))

    if fused is not None and negative_penalty is not None:
        fused = stage5_clamp01(float(fused) - 0.35 * float(negative_penalty))

    label = verifier.get("label")
    if label == "reject" and fused is not None:
        fused = min(fused, 0.40)
    if label == "accept" and fused is not None and identity_score is not None and float(identity_score) >= 0.68:
        fused = stage5_clamp01(float(fused) + 0.03)

    return fused, verifier_score, label


_STAGE5_V3_PRE_IDENTITY_APPLY_DECISION = stage5_v3_apply_decision_to_memory


def stage5_v3_apply_decision_to_memory(
    memory: Dict[str, Any],
    decision: Stage5V3FrameDecision,
    frame_index: int,
    cfg: Stage5Config,
) -> Tuple[Optional[Dict[str, int]], Optional[Dict[str, int]], Optional[str]]:
    selected_bbox_xyxy, selected_center_xy, adaptive_block_reason = _STAGE5_V3_PRE_IDENTITY_APPLY_DECISION(
        memory=memory,
        decision=decision,
        frame_index=frame_index,
        cfg=cfg,
    )

    candidate = decision.accepted_candidate
    session_ok, trusted_ok = stage5_v3_safe_positive_update_allowed(decision, candidate)
    if candidate is not None and session_ok:
        observation = stage5_v3_make_identity_observation(
            candidate.get("candidate_crop_bgr"),
            source_label=f"{STAGE5_V3_RUNTIME_NAME}_positive_update",
            quality_score=stage5_float_or_none(candidate.get("composite_score")),
            frame_index=int(frame_index),
            state=decision.current_state,
            memory_type="short_term_session_memory",
        )
        if observation is not None:
            stage5_v3_push_memory_observation(memory, "short_term_session_memory", observation)
            container = stage5_v3_identity_bank_container(memory)
            container["last_positive_update_frame_index"] = int(frame_index)
            if trusted_ok:
                stage5_v3_push_memory_observation(memory, "trusted_adaptive_memory", observation)

    if not decision.update_allowed:
        adaptive_block_reason = adaptive_block_reason or "v3_identity_update_not_allowed"

    stage5_v3_maybe_push_negative_memory(memory, decision, frame_index)
    return selected_bbox_xyxy, selected_center_xy, adaptive_block_reason


def build_stage5_timeline_object_v3(
    stage5_inputs: Dict[str, Any],
    video_metadata: Dict[str, Any],
    processing_plan: Dict[str, Any],
    records: List[Dict[str, Any]],
    warm_start_info: Dict[str, Any],
    cfg: Stage5Config,
) -> Dict[str, Any]:
    timeline = build_stage5_timeline_object(
        stage5_inputs=stage5_inputs,
        video_metadata=video_metadata,
        processing_plan=processing_plan,
        records=records,
        warm_start_info=warm_start_info,
        cfg=cfg,
    )
    state_counts = Counter(str(r.get("state") or "") for r in records)
    top_source_counts = Counter(str(r.get("proposal_source") or "no_candidate") for r in records)
    summary = timeline.get("summary", {})
    summary.update({
        "visible_frame_count": int(sum(state_counts.get(s, 0) for s in ["visible"])),
        "weak_visible_hold_frame_count": int(state_counts.get("weak_visible_hold", 0)),
        "reacquire_local_frame_count": int(state_counts.get("reacquire_local", 0)),
        "reacquire_detector_frame_count": int(state_counts.get("reacquire_detector", 0)),
        "reacquire_edge_return_frame_count": int(state_counts.get("reacquire_edge_return", 0)),
        "lost_frame_count": int(state_counts.get("lost", 0)),
        "offscreen_frame_count": int(sum(state_counts.get(s, 0) for s in STAGE5_V3_OFFSCREEN_STATES)),
        "relinked_frame_count": int(state_counts.get("relinked", 0)),
        "manual_relock_needed_frame_count": int(state_counts.get("manual_relock_needed", 0)),
        "state_counts": dict(state_counts),
        "top_proposal_source_counts": dict(top_source_counts),
        "longest_visible_run": stage5_longest_run(records, STAGE5_V3_VISIBLE_STATES | STAGE5_V3_HOLD_STATES),
        "longest_lost_run": stage5_longest_run(records, {"lost", "manual_relock_needed", "reacquire_local", "reacquire_detector", "reacquire_edge_return"} | STAGE5_V3_OFFSCREEN_STATES),
        "state_machine_runtime": STAGE5_V3_RUNTIME_NAME,
        "candidate_generation_runtime": STAGE5_V3_CANDIDATE_PIPELINE_NAME,
        "identity_runtime": STAGE5_V3_IDENTITY_RUNTIME_NAME,
    })
    timeline["summary"] = summary
    timeline["stage_version"] = "1.5-v3-state-machine-detector-proposals-identity-memory"
    timeline["state_machine_runtime"] = STAGE5_V3_RUNTIME_NAME
    timeline["candidate_generation_runtime"] = STAGE5_V3_CANDIDATE_PIPELINE_NAME
    timeline["identity_runtime"] = STAGE5_V3_IDENTITY_RUNTIME_NAME
    timeline["state_machine_contract"] = {
        "visible_states": sorted(STAGE5_V3_VISIBLE_STATES),
        "hold_states": sorted(STAGE5_V3_HOLD_STATES),
        "reacquire_states": sorted(STAGE5_V3_REACQUIRE_STATES),
        "offscreen_states": sorted(STAGE5_V3_OFFSCREEN_STATES),
        "dangerous_memory_update_forbidden": True,
        "ambiguous_memory_update_forbidden": True,
    }
    return timeline



_STAGE5_V3_PRE_IDENTITY_TRACK_DIRECTION = track_stage5_direction_v3


def track_stage5_direction_v3(
    video_path: Path,
    frame_indices: List[int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> List[Dict[str, Any]]:
    records = _STAGE5_V3_PRE_IDENTITY_TRACK_DIRECTION(
        video_path=video_path,
        frame_indices=frame_indices,
        memory=memory,
        cfg=cfg,
    )
    for record in records:
        snapshot = record.get("memory_snapshot_compact") or {}
        record["identity_runtime"] = STAGE5_V3_IDENTITY_RUNTIME_NAME
        record["identity_backend_kind"] = snapshot.get("identity_backend_kind")
        record["identity_backend_reason"] = snapshot.get("identity_backend_reason")
        record["identity_frozen_bank_count"] = snapshot.get("identity_frozen_bank_count")
        record["identity_trusted_bank_count"] = snapshot.get("identity_trusted_bank_count")
        record["identity_session_bank_count"] = snapshot.get("identity_session_bank_count")
        record["identity_negative_bank_count"] = snapshot.get("identity_negative_bank_count")
    return records


# ===== STAGE5 V3 VERIFIER RUNTIME (accept / hold / reject) =====

STAGE5_V3_VERIFIER_RUNTIME_NAME = "stage5_v3_verifier_calibrated_rule_engine"


@dataclass(frozen=True)
class Stage5V3VerifierCalibrationProfile:
    state_name: str
    accept_min_support: float
    accept_max_risk: float
    accept_min_margin: float
    accept_min_identity: float
    hold_min_support: float
    hold_max_risk: float
    hold_min_margin: float
    hold_min_identity: float
    max_distance_norm_accept: float
    max_time_gap_norm_accept: float
    detector_preferred: bool = False
    local_continuity_tolerant: bool = False
    strict_mode: bool = False


@dataclass
class Stage5V3VerifierFeatures:
    state_type: str
    candidate_source_type: str
    candidate_source_family: str
    frozen_identity_similarity: Optional[float] = None
    trusted_memory_similarity: Optional[float] = None
    session_memory_similarity: Optional[float] = None
    torso_similarity: Optional[float] = None
    boots_similarity: Optional[float] = None
    team_color_similarity: Optional[float] = None
    team_color_mismatch: Optional[float] = None
    negative_memory_penalty: Optional[float] = None
    motion_consistency: Optional[float] = None
    distance_to_predicted_position: Optional[float] = None
    distance_to_predicted_norm: Optional[float] = None
    candidate_source_priority: Optional[float] = None
    ambiguity_score: Optional[float] = None
    overlap_risk: Optional[float] = None
    time_since_last_confident_sighting: Optional[int] = None
    time_since_last_confident_norm: Optional[float] = None
    full_body_similarity: Optional[float] = None
    face_similarity: Optional[float] = None
    proposal_raw_score: Optional[float] = None
    source_support: Optional[float] = None
    source_risk: Optional[float] = None
    identity_anchor: Optional[float] = None
    support_score: Optional[float] = None
    risk_score: Optional[float] = None
    decision_margin: Optional[float] = None


@dataclass
class Stage5V3VerifierResult:
    runtime_name: str
    outcome: str
    score: float
    support_score: Optional[float]
    risk_score: Optional[float]
    decision_margin: Optional[float]
    primary_reason: str
    reason_codes: List[str] = field(default_factory=list)
    calibration_profile: Optional[str] = None
    feature_vector: Dict[str, Any] = field(default_factory=dict)
    hard_veto_triggered: bool = False


def stage5_v3_build_verifier_profiles(cfg: Stage5Config) -> Dict[str, Stage5V3VerifierCalibrationProfile]:
    detector_states = {"reacquire_detector", "reacquire_edge_return", "lost", "manual_relock_needed"} | STAGE5_V3_OFFSCREEN_STATES
    profiles: Dict[str, Stage5V3VerifierCalibrationProfile] = {}
    for state_name in sorted(STAGE5_V3_ALL_STATES):
        if state_name == "visible":
            profiles[state_name] = Stage5V3VerifierCalibrationProfile(
                state_name=state_name,
                accept_min_support=0.60,
                accept_max_risk=0.34,
                accept_min_margin=0.12,
                accept_min_identity=0.52,
                hold_min_support=0.48,
                hold_max_risk=0.52,
                hold_min_margin=-0.04,
                hold_min_identity=0.40,
                max_distance_norm_accept=0.90,
                max_time_gap_norm_accept=0.75,
                local_continuity_tolerant=True,
            )
        elif state_name == "weak_visible_hold":
            profiles[state_name] = Stage5V3VerifierCalibrationProfile(
                state_name=state_name,
                accept_min_support=0.56,
                accept_max_risk=0.40,
                accept_min_margin=0.06,
                accept_min_identity=0.48,
                hold_min_support=0.44,
                hold_max_risk=0.58,
                hold_min_margin=-0.08,
                hold_min_identity=0.35,
                max_distance_norm_accept=1.15,
                max_time_gap_norm_accept=1.00,
                local_continuity_tolerant=True,
            )
        elif state_name == "reacquire_local":
            profiles[state_name] = Stage5V3VerifierCalibrationProfile(
                state_name=state_name,
                accept_min_support=0.60,
                accept_max_risk=0.38,
                accept_min_margin=0.08,
                accept_min_identity=0.50,
                hold_min_support=0.46,
                hold_max_risk=0.56,
                hold_min_margin=-0.06,
                hold_min_identity=0.38,
                max_distance_norm_accept=1.20,
                max_time_gap_norm_accept=1.10,
                local_continuity_tolerant=True,
            )
        elif state_name in detector_states:
            strict_hold_margin = -0.02 if state_name not in {"lost", "manual_relock_needed"} else 0.02
            profiles[state_name] = Stage5V3VerifierCalibrationProfile(
                state_name=state_name,
                accept_min_support=0.68 if state_name in {"lost", "manual_relock_needed"} else 0.66,
                accept_max_risk=0.26 if state_name in {"lost", "manual_relock_needed"} else 0.30,
                accept_min_margin=0.18 if state_name in {"lost", "manual_relock_needed"} else 0.14,
                accept_min_identity=0.60 if state_name in {"lost", "manual_relock_needed"} else 0.58,
                hold_min_support=0.52 if state_name in {"lost", "manual_relock_needed"} else 0.50,
                hold_max_risk=0.40 if state_name in {"lost", "manual_relock_needed"} else 0.48,
                hold_min_margin=strict_hold_margin,
                hold_min_identity=0.45 if state_name in {"lost", "manual_relock_needed"} else 0.42,
                max_distance_norm_accept=1.35,
                max_time_gap_norm_accept=1.25,
                detector_preferred=True,
                strict_mode=True,
            )
        elif state_name == "relinked":
            profiles[state_name] = Stage5V3VerifierCalibrationProfile(
                state_name=state_name,
                accept_min_support=0.64,
                accept_max_risk=0.34,
                accept_min_margin=0.10,
                accept_min_identity=0.56,
                hold_min_support=0.50,
                hold_max_risk=0.50,
                hold_min_margin=-0.02,
                hold_min_identity=0.40,
                max_distance_norm_accept=1.00,
                max_time_gap_norm_accept=0.85,
            )
        else:
            profiles[state_name] = Stage5V3VerifierCalibrationProfile(
                state_name=state_name,
                accept_min_support=0.62,
                accept_max_risk=0.34,
                accept_min_margin=0.10,
                accept_min_identity=0.52,
                hold_min_support=0.48,
                hold_max_risk=0.52,
                hold_min_margin=-0.04,
                hold_min_identity=0.38,
                max_distance_norm_accept=1.00,
                max_time_gap_norm_accept=0.90,
            )
    return profiles


def stage5_v3_verifier_source_support(state: str, family: str) -> Tuple[float, float]:
    state = stage5_v3_normalize_state(state)
    family = str(family or "local_template")
    detector_states = {"reacquire_detector", "reacquire_edge_return", "lost", "manual_relock_needed"} | STAGE5_V3_OFFSCREEN_STATES
    if state in detector_states:
        mapping = {
            "detector": (0.82, 0.18),
            "layer_a": (0.46, 0.54),
            "local_template": (0.34, 0.66),
        }
    elif state in {"weak_visible_hold", "reacquire_local"}:
        mapping = {
            "detector": (0.58, 0.42),
            "layer_a": (0.76, 0.24),
            "local_template": (0.54, 0.46),
        }
    else:
        mapping = {
            "detector": (0.48, 0.52),
            "layer_a": (0.72, 0.28),
            "local_template": (0.62, 0.38),
        }
    return mapping.get(family, (0.50, 0.50))


def stage5_v3_compute_ambiguity_score(candidate: Dict[str, Any], cfg: Stage5Config) -> float:
    nearby = int(candidate.get("nearby_candidate_count", 0) or 0)
    nearby_high = int(candidate.get("nearby_high_score_candidate_count", 0) or 0)
    rank_gap = stage5_float_or_none(candidate.get("best_rank_gap"))
    score = 0.0
    if nearby > 0:
        score += min(0.30, 0.10 * float(nearby))
    if nearby_high > 0:
        score += min(0.45, 0.22 * float(nearby_high))
    if rank_gap is not None:
        denom = max(float(cfg.dangerous_rank_gap_max) * 2.0, 1e-6)
        score += 0.35 * stage5_clamp01((denom - max(0.0, float(rank_gap))) / denom)
    return stage5_clamp01(score)


def stage5_v3_compute_overlap_risk(candidate: Dict[str, Any]) -> float:
    close_overlap = int(candidate.get("close_overlap_candidate_count", 0) or 0)
    nearby = int(candidate.get("nearby_candidate_count", 0) or 0)
    nearby_high = int(candidate.get("nearby_high_score_candidate_count", 0) or 0)
    score = min(1.0, 0.55 * float(close_overlap) + 0.10 * float(nearby) + 0.18 * float(nearby_high))
    return stage5_clamp01(score)


def stage5_v3_feature_weighted_mean(items: List[Tuple[Optional[float], float]]) -> Optional[float]:
    vals = []
    weights = []
    for value, weight in items:
        if value is None:
            continue
        vals.append(float(value))
        weights.append(float(weight))
    if not vals:
        return None
    return stage5_clamp01(float(sum(v * w for v, w in zip(vals, weights)) / max(1e-6, sum(weights))))


def stage5_v3_build_verifier_features(
    scored: Dict[str, Any],
    proposal: Dict[str, Any],
    memory: Dict[str, Any],
    cfg: Stage5Config,
    *,
    predicted_center_xy: Optional[Dict[str, int]],
    state: str,
) -> Stage5V3VerifierFeatures:
    state = stage5_v3_normalize_state(state)
    family = str(proposal.get("proposal_family") or stage5_v3_candidate_family(proposal.get("proposal_source")))
    source_type = str(proposal.get("proposal_source") or "unknown")

    frozen = stage5_float_or_none(scored.get("identity_frozen_score"))
    trusted = stage5_float_or_none(scored.get("identity_trusted_score"))
    session = stage5_float_or_none(scored.get("identity_session_score"))
    torso = stage5_float_or_none(scored.get("identity_torso_score"))
    boots = stage5_float_or_none(scored.get("identity_boots_score"))
    team = stage5_float_or_none(scored.get("identity_color_score") if scored.get("identity_color_score") is not None else scored.get("team_color_agreement"))
    team_mismatch = None if team is None else stage5_clamp01(1.0 - float(team))
    negative_penalty = stage5_float_or_none(scored.get("identity_negative_penalty"))
    motion = stage5_float_or_none(scored.get("motion_consistency_hint"))
    proposal_raw = stage5_float_or_none(proposal.get("proposal_raw_match_score"))
    source_priority = stage5_float_or_none(proposal.get("proposal_source_priority"))
    full_body = stage5_float_or_none(scored.get("identity_full_body_score"))
    face = stage5_float_or_none(scored.get("identity_face_score"))

    candidate_bbox = scored.get("candidate_bbox_xyxy") or proposal.get("candidate_bbox_xyxy")
    candidate_center = scored.get("candidate_center_xy") or (bbox_center_xy(candidate_bbox) if candidate_bbox is not None else None)
    ref_bbox = memory.get("last_selected_bbox_xyxy") or memory.get("last_confident_bbox_xyxy") or candidate_bbox
    ref_diag = max(18.0, stage5_bbox_diag(ref_bbox))

    distance_px = None
    distance_norm = None
    if predicted_center_xy is not None and candidate_center is not None:
        distance_px = stage5_center_distance_xy(predicted_center_xy, candidate_center)
        if distance_px is not None:
            distance_norm = min(1.5, float(distance_px) / max(ref_diag * 1.6, 1.0))

    ambiguity_score = stage5_v3_compute_ambiguity_score(scored, cfg)
    overlap_risk = stage5_v3_compute_overlap_risk(scored)

    current_frame_index = memory.get("_stage5_current_frame_index")
    last_confident_frame_index = memory.get("last_seen_frame_index")
    time_since_last = None
    time_gap_norm = None
    if current_frame_index is not None and last_confident_frame_index is not None:
        time_since_last = max(0, int(current_frame_index) - int(last_confident_frame_index))
        time_gap_norm = min(1.5, float(time_since_last) / max(1.0, float(cfg.no_candidate_lost_after)))

    source_support, source_risk = stage5_v3_verifier_source_support(state, family)
    identity_anchor = stage5_v3_feature_weighted_mean([
        (frozen, 0.34),
        (trusted, 0.33),
        (session, 0.23),
        (torso, 0.10),
    ])
    spatial_consistency = None if distance_norm is None else stage5_clamp01(1.0 - min(1.0, float(distance_norm)))

    support_score = stage5_v3_feature_weighted_mean([
        (frozen, 0.18),
        (trusted, 0.16),
        (session, 0.12),
        (torso, 0.10),
        (boots, 0.08),
        (team, 0.08),
        (motion, 0.12),
        (spatial_consistency, 0.10),
        (source_support, 0.06),
        (full_body, 0.06),
        (face, 0.04),
        (proposal_raw, 0.04),
    ])
    risk_score = stage5_v3_feature_weighted_mean([
        (negative_penalty, 0.28),
        (team_mismatch, 0.12),
        (None if motion is None else stage5_clamp01(1.0 - float(motion)), 0.10),
        (None if spatial_consistency is None else stage5_clamp01(1.0 - float(spatial_consistency)), 0.12),
        (ambiguity_score, 0.18),
        (overlap_risk, 0.10),
        (None if time_gap_norm is None else stage5_clamp01(float(time_gap_norm)), 0.10),
        (source_risk, 0.10),
    ])
    decision_margin = None
    if support_score is not None or risk_score is not None:
        decision_margin = (float(support_score or 0.0) - float(risk_score or 0.0))

    return Stage5V3VerifierFeatures(
        state_type=state,
        candidate_source_type=source_type,
        candidate_source_family=family,
        frozen_identity_similarity=round_float(frozen, 4) if frozen is not None else None,
        trusted_memory_similarity=round_float(trusted, 4) if trusted is not None else None,
        session_memory_similarity=round_float(session, 4) if session is not None else None,
        torso_similarity=round_float(torso, 4) if torso is not None else None,
        boots_similarity=round_float(boots, 4) if boots is not None else None,
        team_color_similarity=round_float(team, 4) if team is not None else None,
        team_color_mismatch=round_float(team_mismatch, 4) if team_mismatch is not None else None,
        negative_memory_penalty=round_float(negative_penalty, 4) if negative_penalty is not None else None,
        motion_consistency=round_float(motion, 4) if motion is not None else None,
        distance_to_predicted_position=round_float(distance_px, 4) if distance_px is not None else None,
        distance_to_predicted_norm=round_float(distance_norm, 4) if distance_norm is not None else None,
        candidate_source_priority=round_float(source_priority, 4) if source_priority is not None else None,
        ambiguity_score=round_float(ambiguity_score, 4),
        overlap_risk=round_float(overlap_risk, 4),
        time_since_last_confident_sighting=int(time_since_last) if time_since_last is not None else None,
        time_since_last_confident_norm=round_float(time_gap_norm, 4) if time_gap_norm is not None else None,
        full_body_similarity=round_float(full_body, 4) if full_body is not None else None,
        face_similarity=round_float(face, 4) if face is not None else None,
        proposal_raw_score=round_float(proposal_raw, 4) if proposal_raw is not None else None,
        source_support=round_float(source_support, 4),
        source_risk=round_float(source_risk, 4),
        identity_anchor=round_float(identity_anchor, 4) if identity_anchor is not None else None,
        support_score=round_float(support_score, 4) if support_score is not None else None,
        risk_score=round_float(risk_score, 4) if risk_score is not None else None,
        decision_margin=round_float(decision_margin, 4) if decision_margin is not None else None,
    )


def stage5_v3_verifier_hard_vetoes(
    features: Stage5V3VerifierFeatures,
    profile: Stage5V3VerifierCalibrationProfile,
) -> Tuple[bool, str, List[str]]:
    reasons: List[str] = []
    identity_anchor = stage5_float_or_none(features.identity_anchor)
    negative_penalty = stage5_float_or_none(features.negative_memory_penalty)
    team_mismatch = stage5_float_or_none(features.team_color_mismatch)
    boots = stage5_float_or_none(features.boots_similarity)
    distance_norm = stage5_float_or_none(features.distance_to_predicted_norm)
    motion = stage5_float_or_none(features.motion_consistency)
    overlap_risk = stage5_float_or_none(features.overlap_risk)
    ambiguity = stage5_float_or_none(features.ambiguity_score)
    family = str(features.candidate_source_family)

    if negative_penalty is not None and identity_anchor is not None and float(negative_penalty) >= 0.55 and float(identity_anchor) < 0.62:
        reasons.append("negative_memory_veto")
    if team_mismatch is not None and boots is not None and identity_anchor is not None:
        if float(team_mismatch) >= 0.78 and float(boots) < 0.42 and float(identity_anchor) < 0.58:
            reasons.append("team_boots_identity_veto")
    if distance_norm is not None and motion is not None:
        if float(distance_norm) > max(1.45, float(profile.max_distance_norm_accept) + 0.35) and float(motion) < 0.28 and family != "detector":
            reasons.append("far_from_prediction_veto")
    if profile.detector_preferred and family != "detector" and identity_anchor is not None and float(identity_anchor) < max(0.62, float(profile.accept_min_identity)):
        reasons.append("detector_priority_veto")
    if overlap_risk is not None and ambiguity is not None and identity_anchor is not None:
        if float(overlap_risk) >= 0.82 and float(ambiguity) >= 0.72 and float(identity_anchor) < 0.66:
            reasons.append("ambiguity_overlap_veto")

    if reasons:
        return True, reasons[0], reasons
    return False, "", []


def stage5_v3_verify_candidate(
    scored: Dict[str, Any],
    proposal: Dict[str, Any],
    memory: Dict[str, Any],
    cfg: Stage5Config,
    *,
    predicted_center_xy: Optional[Dict[str, int]],
    state: str,
) -> Stage5V3VerifierResult:
    state = stage5_v3_normalize_state(state)
    profiles = stage5_v3_build_verifier_profiles(cfg)
    profile = profiles.get(state, profiles["visible"])
    features = stage5_v3_build_verifier_features(
        scored=scored,
        proposal=proposal,
        memory=memory,
        cfg=cfg,
        predicted_center_xy=predicted_center_xy,
        state=state,
    )

    hard_veto, primary_veto, veto_reasons = stage5_v3_verifier_hard_vetoes(features, profile)
    support = stage5_float_or_none(features.support_score) or 0.0
    risk = stage5_float_or_none(features.risk_score) or 0.0
    margin = stage5_float_or_none(features.decision_margin) or 0.0
    identity_anchor = stage5_float_or_none(features.identity_anchor) or 0.0
    distance_norm = stage5_float_or_none(features.distance_to_predicted_norm)
    time_gap_norm = stage5_float_or_none(features.time_since_last_confident_norm)

    reason_codes: List[str] = []
    if hard_veto:
        outcome = "reject"
        score = stage5_clamp01(max(0.02, 0.28 + 0.25 * support - 0.45 * risk))
        primary_reason = primary_veto
        reason_codes.extend(veto_reasons)
    else:
        accept_checks = []
        if support >= float(profile.accept_min_support):
            accept_checks.append("support_ok")
        else:
            reason_codes.append("support_below_accept")
        if risk <= float(profile.accept_max_risk):
            accept_checks.append("risk_ok")
        else:
            reason_codes.append("risk_above_accept")
        if margin >= float(profile.accept_min_margin):
            accept_checks.append("margin_ok")
        else:
            reason_codes.append("margin_below_accept")
        if identity_anchor >= float(profile.accept_min_identity):
            accept_checks.append("identity_ok")
        else:
            reason_codes.append("identity_below_accept")
        if distance_norm is None or float(distance_norm) <= float(profile.max_distance_norm_accept):
            accept_checks.append("distance_ok")
        else:
            reason_codes.append("distance_above_accept")
        if time_gap_norm is None or float(time_gap_norm) <= float(profile.max_time_gap_norm_accept):
            accept_checks.append("time_gap_ok")
        else:
            reason_codes.append("time_gap_above_accept")

        accept_ready = len(accept_checks) == 6
        hold_ready = bool(
            support >= float(profile.hold_min_support)
            and risk <= float(profile.hold_max_risk)
            and margin >= float(profile.hold_min_margin)
            and identity_anchor >= float(profile.hold_min_identity)
        )

        if accept_ready:
            outcome = "accept"
            score = stage5_clamp01(0.70 + 0.30 * stage5_clamp01((margin - float(profile.accept_min_margin) + 0.25) / 0.50))
            primary_reason = "accepted_by_calibrated_profile"
        elif hold_ready:
            outcome = "hold"
            score = stage5_clamp01(0.42 + 0.20 * stage5_clamp01((support - float(profile.hold_min_support) + 0.15) / 0.40))
            primary_reason = "held_by_calibrated_profile"
        else:
            outcome = "reject"
            score = stage5_clamp01(max(0.03, 0.22 + 0.18 * support - 0.30 * risk))
            primary_reason = reason_codes[0] if reason_codes else "rejected_by_calibrated_profile"

    feature_vector = asdict(features)
    return Stage5V3VerifierResult(
        runtime_name=STAGE5_V3_VERIFIER_RUNTIME_NAME,
        outcome=outcome,
        score=round_float(score, 4) if score is not None else 0.0,
        support_score=round_float(support, 4),
        risk_score=round_float(risk, 4),
        decision_margin=round_float(margin, 4),
        primary_reason=primary_reason,
        reason_codes=list(dict.fromkeys(reason_codes or ([primary_veto] if hard_veto else []))),
        calibration_profile=profile.state_name,
        feature_vector=feature_vector,
        hard_veto_triggered=bool(hard_veto),
    )


_STAGE5_V3_PRE_VERIFIER_FUSE = stage5_v3_fuse_candidate_scores
_STAGE5_V3_PRE_VERIFIER_RANK_CANDIDATES = stage5_v3_rank_candidates
_STAGE5_V3_PRE_VERIFIER_CANDIDATE_PASSES_POLICY = stage5_v3_candidate_passes_policy
_STAGE5_V3_PRE_VERIFIER_COMPACT_SUMMARY = stage5_v3_compact_candidate_summary


def stage5_v3_fuse_candidate_scores(
    scored: Dict[str, Any],
    proposal: Dict[str, Any],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    verifier = stage5_v3_verify_candidate(
        scored=scored,
        proposal=proposal,
        memory=memory,
        cfg=cfg,
        predicted_center_xy=memory.get("_stage5_current_predicted_center_xy"),
        state=memory.get("state", "visible"),
    )
    verifier_score = stage5_float_or_none(verifier.score)
    raw_support = stage5_float_or_none(verifier.support_score)
    raw_risk = stage5_float_or_none(verifier.risk_score)
    raw_composite = stage5_float_or_none(scored.get("composite_score"))
    layer_a_track_score = stage5_float_or_none(proposal.get("layer_a_track_score"))
    identity_score = stage5_float_or_none(scored.get("identity_similarity_hint"))

    fused = stage5_v3_feature_weighted_mean([
        (raw_composite, 0.34),
        (raw_support, 0.28),
        (verifier_score, 0.18),
        (identity_score, 0.10),
        (layer_a_track_score, 0.10),
    ])
    if fused is not None and raw_risk is not None:
        fused = stage5_clamp01(float(fused) - 0.28 * float(raw_risk))

    label = verifier.outcome
    if label == "reject" and fused is not None:
        fused = min(float(fused), 0.34)
    elif label == "hold" and fused is not None:
        fused = min(float(fused), 0.59)
    elif label == "accept" and fused is not None:
        fused = stage5_clamp01(float(fused) + 0.03)

    return (round_float(fused, 4) if fused is not None else None), verifier_score, label


def stage5_v3_rank_candidates(
    frame_bgr,
    search_region_xyxy: Dict[str, int],
    predicted_center_xy: Dict[str, int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> List[Dict[str, Any]]:
    proposals = stage5_v3_generate_candidates(
        frame_bgr=frame_bgr,
        search_region_xyxy=search_region_xyxy,
        predicted_center_xy=predicted_center_xy,
        memory=memory,
        cfg=cfg,
    )
    state = stage5_v3_normalize_state(memory.get("state", "visible"))
    policies = stage5_v3_build_state_policies(cfg)
    policy = policies.get(state, policies["visible"])

    ranked_candidates: List[Dict[str, Any]] = []
    for proposal in proposals:
        candidate_bbox_xyxy = proposal.get("candidate_bbox_xyxy")
        if candidate_bbox_xyxy is None:
            continue
        scored = stage5_score_candidate(
            frame_bgr=frame_bgr,
            candidate_bbox_xyxy=candidate_bbox_xyxy,
            predicted_center_xy=predicted_center_xy,
            memory=memory,
            cfg=cfg,
        )
        verifier = stage5_v3_verify_candidate(
            scored=scored,
            proposal=proposal,
            memory=memory,
            cfg=cfg,
            predicted_center_xy=predicted_center_xy,
            state=state,
        )
        fused_composite, verifier_score, verifier_label = stage5_v3_fuse_candidate_scores(scored, proposal, memory, cfg)

        proposal_source = proposal.get("proposal_source")
        family = stage5_v3_candidate_family(proposal_source)
        fixed_score = stage5_float_or_none(scored.get("match_score_fixed"))
        identity_score = stage5_float_or_none(scored.get("identity_similarity_hint"))
        motion_score = stage5_float_or_none(scored.get("motion_consistency_hint"))
        source_priority = float(proposal.get("proposal_source_priority") or 0.0)
        verifier_support = stage5_float_or_none(verifier.support_score)
        verifier_risk = stage5_float_or_none(verifier.risk_score)
        verifier_margin = stage5_float_or_none(verifier.decision_margin)
        outcome_rank = {"accept": 2.0, "hold": 1.0, "reject": 0.0}.get(verifier_label or "reject", 0.0)
        layer_a_bonus = 1.0 if family == "layer_a" else 0.0
        detector_bonus = 1.0 if family == "detector" else 0.0

        if policy.prefer_detector:
            rank_tuple = (
                outcome_rank,
                detector_bonus,
                verifier_score if verifier_score is not None else -1.0,
                verifier_support if verifier_support is not None else -1.0,
                identity_score if identity_score is not None else -1.0,
                fused_composite if fused_composite is not None else -1.0,
                source_priority,
                -(verifier_risk if verifier_risk is not None else 1.0),
                verifier_margin if verifier_margin is not None else -1.0,
                fixed_score if fixed_score is not None else -1.0,
                motion_score if motion_score is not None else -1.0,
                layer_a_bonus,
            )
        elif policy.local_mode_active:
            rank_tuple = (
                outcome_rank,
                verifier_score if verifier_score is not None else -1.0,
                verifier_support if verifier_support is not None else -1.0,
                identity_score if identity_score is not None else -1.0,
                source_priority,
                fixed_score if fixed_score is not None else -1.0,
                fused_composite if fused_composite is not None else -1.0,
                -(verifier_risk if verifier_risk is not None else 1.0),
                verifier_margin if verifier_margin is not None else -1.0,
                motion_score if motion_score is not None else -1.0,
                layer_a_bonus,
                detector_bonus,
            )
        else:
            rank_tuple = (
                outcome_rank,
                fused_composite if fused_composite is not None else -1.0,
                verifier_score if verifier_score is not None else -1.0,
                verifier_support if verifier_support is not None else -1.0,
                identity_score if identity_score is not None else -1.0,
                source_priority,
                fixed_score if fixed_score is not None else -1.0,
                -(verifier_risk if verifier_risk is not None else 1.0),
                verifier_margin if verifier_margin is not None else -1.0,
                motion_score if motion_score is not None else -1.0,
                layer_a_bonus,
                detector_bonus,
            )

        ranked_candidates.append({
            "candidate_bbox_xyxy": candidate_bbox_xyxy,
            "proposal_source": proposal_source,
            "proposal_family": family,
            "proposal_layer": proposal.get("proposal_layer") or ("B" if family == "detector" else ("A" if family == "layer_a" else "local")),
            "proposal_generator": proposal.get("proposal_generator"),
            "proposal_variant": proposal.get("proposal_variant"),
            "proposal_region_kind": proposal.get("proposal_region_kind"),
            "proposal_search_region_xyxy": proposal.get("proposal_search_region_xyxy"),
            "proposal_source_priority": round_float(source_priority, 4),
            "proposal_alias_sources": list(proposal.get("proposal_alias_sources", [])),
            "proposal_alias_generators": list(proposal.get("proposal_alias_generators", [])),
            "proposal_merge_count": int(proposal.get("proposal_merge_count", 1)),
            "proposal_merged_duplicate_count": int(proposal.get("proposal_merged_duplicate_count", 0)),
            "proposal_template_scale": proposal.get("proposal_template_scale"),
            "proposal_raw_match_score": proposal.get("proposal_raw_match_score"),
            "layer_a_track_score": stage5_float_or_none(proposal.get("layer_a_track_score")),
            "layer_a_point_count": int(proposal.get("layer_a_point_count", 0)) if proposal.get("layer_a_point_count") is not None else 0,
            **scored,
            "verifier_runtime": STAGE5_V3_VERIFIER_RUNTIME_NAME,
            "verifier_score": round_float(verifier_score, 4) if verifier_score is not None else None,
            "verifier_label": verifier_label,
            "verifier_outcome": verifier.outcome,
            "verifier_primary_reason": verifier.primary_reason,
            "verifier_reason_codes": list(verifier.reason_codes),
            "verifier_support_score": round_float(verifier.support_score, 4) if verifier.support_score is not None else None,
            "verifier_risk_score": round_float(verifier.risk_score, 4) if verifier.risk_score is not None else None,
            "verifier_decision_margin": round_float(verifier.decision_margin, 4) if verifier.decision_margin is not None else None,
            "verifier_feature_vector": verifier.feature_vector,
            "verifier_calibration_profile": verifier.calibration_profile,
            "verifier_hard_veto": bool(verifier.hard_veto_triggered),
            "raw_composite_score_after_scoring": scored.get("composite_score"),
            "composite_score": round_float(fused_composite, 4) if fused_composite is not None else None,
            "_rank_tuple": rank_tuple,
        })

    ranked_candidates.sort(key=lambda x: x["_rank_tuple"], reverse=True)

    if not ranked_candidates:
        return ranked_candidates

    best = ranked_candidates[0]
    best_bbox = best["candidate_bbox_xyxy"]
    best_center = bbox_center_xy(best_bbox)
    best_composite = stage5_float_or_none(best.get("composite_score"))

    ref_bbox = memory.get("last_confident_bbox_xyxy") or memory.get("last_selected_bbox_xyxy")
    ref_diag = max(24.0, stage5_bbox_diag(ref_bbox))
    nearby_dist_threshold = ref_diag * float(cfg.dangerous_nearby_center_dist_bbox_diag)

    nearby_candidate_count = 0
    nearby_high_score_candidate_count = 0
    close_overlap_candidate_count = 0
    second_best = stage5_float_or_none(ranked_candidates[1].get("composite_score")) if len(ranked_candidates) >= 2 else None
    best_rank_gap = None
    if best_composite is not None and second_best is not None:
        best_rank_gap = float(best_composite - second_best)

    for other in ranked_candidates[1:]:
        other_bbox = other["candidate_bbox_xyxy"]
        other_center = bbox_center_xy(other_bbox)
        center_dist = stage5_center_distance_xy(best_center, other_center)
        iou_with_best = stage5_iou_xyxy(best_bbox, other_bbox)
        is_nearby = bool(
            (center_dist is not None and center_dist <= nearby_dist_threshold)
            or iou_with_best >= float(cfg.dangerous_overlap_iou_threshold)
        )
        if not is_nearby:
            continue
        nearby_candidate_count += 1
        if iou_with_best >= float(cfg.dangerous_overlap_iou_threshold):
            close_overlap_candidate_count += 1
        other_composite = stage5_float_or_none(other.get("composite_score"))
        if best_composite is not None and other_composite is not None and (best_composite - other_composite) <= float(cfg.dangerous_nearby_score_delta_max):
            nearby_high_score_candidate_count += 1

    best.update({
        "proposal_count": len(ranked_candidates),
        "second_best_composite_score": round_float(second_best, 4) if second_best is not None else None,
        "best_rank_gap": round_float(best_rank_gap, 4) if best_rank_gap is not None else None,
        "nearby_candidate_count": int(nearby_candidate_count),
        "nearby_high_score_candidate_count": int(nearby_high_score_candidate_count),
        "close_overlap_candidate_count": int(close_overlap_candidate_count),
    })
    for cand in ranked_candidates:
        cand.setdefault("best_rank_gap", best.get("best_rank_gap"))
        cand.setdefault("nearby_candidate_count", best.get("nearby_candidate_count", 0))
        cand.setdefault("nearby_high_score_candidate_count", best.get("nearby_high_score_candidate_count", 0))
        cand.setdefault("close_overlap_candidate_count", best.get("close_overlap_candidate_count", 0))
        fv = cand.get("verifier_feature_vector") or {}
        if isinstance(fv, dict):
            fv.setdefault("ambiguity_score", cand.get("verifier_feature_vector", {}).get("ambiguity_score", stage5_v3_compute_ambiguity_score(cand, cfg)))
            fv.setdefault("overlap_risk", cand.get("verifier_feature_vector", {}).get("overlap_risk", stage5_v3_compute_overlap_risk(cand)))
            if cand.get("best_rank_gap") is not None:
                fv.setdefault("best_rank_gap", cand.get("best_rank_gap"))
        cand.pop("_rank_tuple", None)
    return ranked_candidates


def stage5_v3_candidate_passes_policy(
    candidate: Dict[str, Any],
    policy: Stage5V3StatePolicy,
    cfg: Stage5Config,
    *,
    dangerous_flag: bool,
    ambiguity_flag: bool,
    expected_edge: Optional[str],
    frame_w: int,
    frame_h: int,
) -> Tuple[bool, str]:
    family = str(candidate.get("proposal_family") or "")
    if family not in set(policy.allowed_candidate_families):
        return False, f"family_blocked:{family}"

    composite = stage5_float_or_none(candidate.get("composite_score"))
    identity = stage5_float_or_none(candidate.get("identity_similarity_hint"))
    verifier_outcome = str(candidate.get("verifier_outcome") or candidate.get("verifier_label") or "reject")
    verifier_score = stage5_float_or_none(candidate.get("verifier_score"))

    if composite is None or float(composite) < float(policy.min_composite):
        return False, "composite_below_state_min"
    if policy.require_anchor:
        fixed = stage5_float_or_none(candidate.get("match_score_fixed"))
        anchor_ok = bool(
            (fixed is not None and float(fixed) >= float(policy.min_fixed))
            or (identity is not None and float(identity) >= float(policy.min_identity))
        )
        if not anchor_ok:
            return False, "anchor_below_state_min"

    if policy.prefer_detector and family != "detector":
        if composite is None or float(composite) < max(float(policy.min_composite), 0.84):
            return False, f"detector_priority_block:{family}"

    if policy.edge_return_bias and expected_edge is not None:
        if not stage5_v3_candidate_touches_edge(candidate.get("candidate_bbox_xyxy"), expected_edge, frame_w, frame_h):
            if composite is None or float(composite) < 0.84:
                return False, f"edge_return_block:{expected_edge}"

    if dangerous_flag or ambiguity_flag:
        if not stage5_v3_danger_confirmation(candidate, cfg):
            return False, "danger_guard_failed"

    if verifier_outcome != "accept":
        return False, f"verifier_{verifier_outcome}:{candidate.get('verifier_primary_reason') or 'not_accepted'}"
    if verifier_score is not None and float(verifier_score) < max(0.40, float(policy.min_verifier) - 0.06):
        return False, "verifier_score_floor_failed"

    return True, "accepted_by_state_policy_and_verifier"


def stage5_v3_compact_candidate_summary(ranked_candidates: List[Dict[str, Any]], limit: int = 6) -> List[Dict[str, Any]]:
    compact: List[Dict[str, Any]] = []
    for rank_idx, cand in enumerate(ranked_candidates[: max(0, int(limit))], start=1):
        compact.append({
            "rank": int(rank_idx),
            "proposal_source": cand.get("proposal_source"),
            "proposal_layer": cand.get("proposal_layer"),
            "proposal_generator": cand.get("proposal_generator"),
            "proposal_variant": cand.get("proposal_variant"),
            "proposal_region_kind": cand.get("proposal_region_kind"),
            "proposal_family": cand.get("proposal_family"),
            "proposal_source_priority": round_float(cand.get("proposal_source_priority"), 4) if cand.get("proposal_source_priority") is not None else None,
            "composite_score": round_float(cand.get("composite_score"), 4) if cand.get("composite_score") is not None else None,
            "verifier_score": round_float(cand.get("verifier_score"), 4) if cand.get("verifier_score") is not None else None,
            "verifier_outcome": cand.get("verifier_outcome"),
            "verifier_primary_reason": cand.get("verifier_primary_reason"),
            "verifier_support_score": round_float(cand.get("verifier_support_score"), 4) if cand.get("verifier_support_score") is not None else None,
            "verifier_risk_score": round_float(cand.get("verifier_risk_score"), 4) if cand.get("verifier_risk_score") is not None else None,
            "identity_similarity_hint": round_float(cand.get("identity_similarity_hint"), 4) if cand.get("identity_similarity_hint") is not None else None,
            "proposal_merge_count": int(cand.get("proposal_merge_count", 1)),
            "proposal_alias_sources": list(cand.get("proposal_alias_sources", [])),
        })
    return compact


_STAGE5_V3_PRE_VERIFIER_TRACK_DIRECTION = track_stage5_direction_v3


def track_stage5_direction_v3(
    video_path: Path,
    frame_indices: Iterable[int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with VideoReader(video_path) as reader:
        for frame_index in frame_indices:
            frame = reader.read_frame(int(frame_index))
            frame_bgr = frame["frame_bgr"]
            frame_time_sec = frame["frame_time_sec"]
            frame_h = int(frame["frame_height"])
            frame_w = int(frame["frame_width"])

            memory["_stage5_current_frame_index"] = int(frame_index)
            previous_state = stage5_v3_normalize_state(memory.get("state", "visible"))
            memory["state"] = previous_state
            search_region_xyxy, predicted_center_xy = stage5_v3_build_search_region(
                frame_bgr=frame_bgr,
                memory=memory,
                cfg=cfg,
            )
            memory["_stage5_current_predicted_center_xy"] = predicted_center_xy
            ranked_candidates = stage5_v3_rank_candidates(
                frame_bgr=frame_bgr,
                search_region_xyxy=search_region_xyxy,
                predicted_center_xy=predicted_center_xy,
                memory=memory,
                cfg=cfg,
            )
            top_candidate = ranked_candidates[0] if ranked_candidates else None
            candidate_bbox_xyxy = top_candidate.get("candidate_bbox_xyxy") if top_candidate is not None else None
            match_score_fixed = stage5_float_or_none(top_candidate.get("match_score_fixed")) if top_candidate is not None else None
            match_score_adaptive = stage5_float_or_none(top_candidate.get("match_score_adaptive")) if top_candidate is not None else None
            raw_composite_score = stage5_float_or_none(top_candidate.get("raw_composite_score_after_scoring")) if top_candidate is not None else None
            fused_composite_score = stage5_float_or_none(top_candidate.get("composite_score")) if top_candidate is not None else None
            scale_ratio_hint = stage5_float_or_none(top_candidate.get("scale_ratio_hint")) if top_candidate is not None else None
            motion_consistency_hint = stage5_float_or_none(top_candidate.get("motion_consistency_hint")) if top_candidate is not None else None
            appearance_similarity_hint = stage5_float_or_none(top_candidate.get("appearance_similarity_hint")) if top_candidate is not None else None
            identity_similarity_hint = stage5_float_or_none(top_candidate.get("identity_similarity_hint")) if top_candidate is not None else None
            team_color_agreement = stage5_float_or_none(top_candidate.get("team_color_agreement")) if top_candidate is not None else None
            role_side_prior = stage5_float_or_none(top_candidate.get("role_side_prior")) if top_candidate is not None else None
            boots_similarity_hint = stage5_float_or_none(top_candidate.get("boots_similarity_hint")) if top_candidate is not None else None
            verifier_score = stage5_float_or_none(top_candidate.get("verifier_score")) if top_candidate is not None else None
            verifier_label = top_candidate.get("verifier_label") if top_candidate is not None else None
            verifier_outcome = top_candidate.get("verifier_outcome") if top_candidate is not None else None
            verifier_primary_reason = top_candidate.get("verifier_primary_reason") if top_candidate is not None else None
            verifier_reason_codes = list(top_candidate.get("verifier_reason_codes", [])) if top_candidate is not None else []
            verifier_support_score = stage5_float_or_none(top_candidate.get("verifier_support_score")) if top_candidate is not None else None
            verifier_risk_score = stage5_float_or_none(top_candidate.get("verifier_risk_score")) if top_candidate is not None else None
            verifier_decision_margin = stage5_float_or_none(top_candidate.get("verifier_decision_margin")) if top_candidate is not None else None
            verifier_feature_vector = copy.deepcopy(top_candidate.get("verifier_feature_vector")) if top_candidate is not None else None
            proposal_source = top_candidate.get("proposal_source") if top_candidate is not None else None
            proposal_layer = top_candidate.get("proposal_layer") if top_candidate is not None else None
            proposal_generator = top_candidate.get("proposal_generator") if top_candidate is not None else None
            proposal_variant = top_candidate.get("proposal_variant") if top_candidate is not None else None
            proposal_region_kind = top_candidate.get("proposal_region_kind") if top_candidate is not None else None
            proposal_source_priority = stage5_float_or_none(top_candidate.get("proposal_source_priority")) if top_candidate is not None else None
            proposal_alias_sources = list(top_candidate.get("proposal_alias_sources", [])) if top_candidate is not None else []
            proposal_merge_count = int(top_candidate.get("proposal_merge_count", 1)) if top_candidate is not None else 0
            layer_a_track_score = stage5_float_or_none(top_candidate.get("layer_a_track_score")) if top_candidate is not None else None
            layer_a_point_count = int(top_candidate.get("layer_a_point_count", 0)) if top_candidate is not None else 0
            best_rank_gap = stage5_float_or_none(top_candidate.get("best_rank_gap")) if top_candidate is not None else None
            nearby_candidate_count = int(top_candidate.get("nearby_candidate_count", 0)) if top_candidate is not None else 0
            nearby_high_score_candidate_count = int(top_candidate.get("nearby_high_score_candidate_count", 0)) if top_candidate is not None else 0
            close_overlap_candidate_count = int(top_candidate.get("close_overlap_candidate_count", 0)) if top_candidate is not None else 0

            drift_diag = stage5_build_drift_diagnostics(
                memory=memory,
                cfg=cfg,
                bbox_xyxy=candidate_bbox_xyxy,
                match_score_fixed=match_score_fixed,
                match_score_adaptive=match_score_adaptive,
                identity_similarity_hint=identity_similarity_hint,
                composite_score=fused_composite_score,
                scale_ratio_hint=scale_ratio_hint,
                motion_consistency_hint=motion_consistency_hint,
                nearby_candidate_count=nearby_candidate_count,
                nearby_high_score_candidate_count=nearby_high_score_candidate_count,
                close_overlap_candidate_count=close_overlap_candidate_count,
                best_rank_gap=best_rank_gap,
            )

            dangerous_flag = bool(drift_diag.get("dangerous_scene"))
            hard_identity_risk = bool(drift_diag.get("hard_identity_risk"))
            ambiguity_flag = bool(drift_diag.get("identity_ambiguity")) or bool(hard_identity_risk)
            if best_rank_gap is not None and float(best_rank_gap) <= float(cfg.dangerous_rank_gap_max) and nearby_candidate_count > 0:
                ambiguity_flag = True
            offscreen_edge = stage5_infer_offscreen_edge(memory, frame_w=frame_w, frame_h=frame_h)

            update_policy_counters(
                memory,
                dangerous_scene=bool(dangerous_flag or ambiguity_flag),
                hard_identity_risk=hard_identity_risk,
                offscreen_edge=offscreen_edge,
            )

            accepted_candidate, top_candidate, selection_reason = stage5_v3_choose_candidate_for_state(
                ranked_candidates,
                previous_state,
                memory,
                cfg,
                dangerous_flag=dangerous_flag,
                ambiguity_flag=ambiguity_flag,
                frame_w=frame_w,
                frame_h=frame_h,
            )

            decision = stage5_v3_make_frame_decision(
                previous_state,
                accepted_candidate,
                top_candidate,
                memory,
                cfg,
                dangerous_flag=dangerous_flag,
                ambiguity_flag=ambiguity_flag,
                hard_identity_risk=hard_identity_risk,
                offscreen_edge=offscreen_edge,
            )
            selected_bbox_xyxy, selected_center_xy, adaptive_update_block_reason = stage5_v3_apply_decision_to_memory(
                memory,
                decision,
                frame_index=int(frame_index),
                cfg=cfg,
            )

            tracking_method = (
                f"{STAGE5_V3_RUNTIME_NAME}:{decision.current_state}:{proposal_source or 'no_candidate'}"
                if top_candidate is not None else f"{STAGE5_V3_RUNTIME_NAME}:{decision.current_state}:no_candidate"
            )
            final_decision_type = "accept" if accepted_candidate is not None else (str(verifier_outcome or "reject") if top_candidate is not None else "reject")
            final_decision_reason = (
                verifier_primary_reason
                if top_candidate is not None and verifier_primary_reason is not None else selection_reason
            )
            record = {
                "frame_index": int(frame_index),
                "frame_time_sec": frame_time_sec,
                "state": decision.current_state,
                "previous_state": decision.previous_state,
                "current_state": decision.current_state,
                "state_reason": decision.state_reason,
                "target_visible": bool(decision.target_visible),
                "tracking_confidence_hint": round_float(memory.get("time_decayed_certainty"), 4),
                "tracking_method": tracking_method,
                "match_score_fixed": round_float(match_score_fixed, 4) if match_score_fixed is not None else None,
                "match_score_adaptive": round_float(match_score_adaptive, 4) if match_score_adaptive is not None else None,
                "raw_composite_score": round_float(raw_composite_score, 4) if raw_composite_score is not None else None,
                "danger_penalty": 0.0,
                "composite_score": round_float(fused_composite_score, 4) if fused_composite_score is not None else None,
                "candidate_bbox_xyxy": candidate_bbox_xyxy,
                "selected_target_bbox_xyxy": selected_bbox_xyxy if decision.target_visible else None,
                "search_region_xyxy": search_region_xyxy,
                "predicted_center_xy": predicted_center_xy,
                "selected_center_xy": selected_center_xy,
                "scale_ratio_hint": round_float(scale_ratio_hint, 4) if scale_ratio_hint is not None else None,
                "motion_consistency_hint": round_float(motion_consistency_hint, 4) if motion_consistency_hint is not None else None,
                "appearance_similarity_hint": round_float(appearance_similarity_hint, 4) if appearance_similarity_hint is not None else None,
                "identity_similarity_hint": round_float(identity_similarity_hint, 4) if identity_similarity_hint is not None else None,
                "team_color_agreement": round_float(team_color_agreement, 4) if team_color_agreement is not None else None,
                "role_side_prior": round_float(role_side_prior, 4) if role_side_prior is not None else None,
                "boots_similarity_hint": round_float(boots_similarity_hint, 4) if boots_similarity_hint is not None else None,
                "verifier_runtime": STAGE5_V3_VERIFIER_RUNTIME_NAME,
                "verifier_score": round_float(verifier_score, 4) if verifier_score is not None else None,
                "verifier_label": verifier_label,
                "verifier_outcome": verifier_outcome,
                "verifier_primary_reason": verifier_primary_reason,
                "verifier_reason_codes": verifier_reason_codes,
                "verifier_support_score": round_float(verifier_support_score, 4) if verifier_support_score is not None else None,
                "verifier_risk_score": round_float(verifier_risk_score, 4) if verifier_risk_score is not None else None,
                "verifier_decision_margin": round_float(verifier_decision_margin, 4) if verifier_decision_margin is not None else None,
                "verifier_feature_vector": verifier_feature_vector,
                "proposal_source": proposal_source,
                "proposal_layer": proposal_layer,
                "proposal_generator": proposal_generator,
                "proposal_variant": proposal_variant,
                "proposal_region_kind": proposal_region_kind,
                "proposal_source_priority": round_float(proposal_source_priority, 4) if proposal_source_priority is not None else None,
                "proposal_alias_sources": proposal_alias_sources,
                "proposal_merge_count": proposal_merge_count,
                "candidate_ranked_summary": stage5_v3_compact_candidate_summary(ranked_candidates, limit=6),
                "candidate_generation_runtime": STAGE5_V3_CANDIDATE_PIPELINE_NAME,
                "layer_a_track_score": round_float(layer_a_track_score, 4) if layer_a_track_score is not None else None,
                "layer_a_point_count": layer_a_point_count,
                "fixed_adaptive_gap": drift_diag.get("fixed_adaptive_gap"),
                "best_rank_gap": drift_diag.get("best_rank_gap"),
                "drift_signal": bool(drift_diag.get("drift_signal")),
                "dangerous_scene": bool(dangerous_flag),
                "dangerous_overlap": bool(drift_diag.get("dangerous_overlap")),
                "identity_ambiguity": bool(ambiguity_flag),
                "goalmouth_crowding": bool(drift_diag.get("goalmouth_crowding")),
                "bbox_collapse": bool(drift_diag.get("bbox_collapse")),
                "hard_identity_risk": bool(hard_identity_risk),
                "adaptive_update_allowed": bool(decision.update_allowed),
                "adaptive_update_block_reason": adaptive_update_block_reason,
                "ambiguity_hold_count": int(memory.get("ambiguity_hold_count", 0)),
                "hard_identity_risk_count": int(memory.get("hard_identity_risk_count", 0)),
                "offscreen_edge_consistency_count": int(memory.get("offscreen_edge_consistency_count", 0)),
                "bbox_area_ratio_vs_recent_confident": drift_diag.get("bbox_area_ratio_vs_recent_confident"),
                "bbox_aspect_ratio_vs_recent_confident": drift_diag.get("bbox_aspect_ratio_vs_recent_confident"),
                "nearby_candidate_count": nearby_candidate_count,
                "nearby_high_score_candidate_count": nearby_high_score_candidate_count,
                "close_overlap_candidate_count": close_overlap_candidate_count,
                "relink_triggered": bool(decision.relink_triggered),
                "relink_confirmed": bool(decision.relink_confirmed),
                "local_mode_active": bool(memory.get("local_mode_active", False)),
                "offscreen_expected_edge": memory.get("offscreen_expected_edge"),
                "memory_snapshot_compact": stage5_compact_memory_snapshot(memory),
                "notes_or_reason": selection_reason,
                "dangerous_flag": bool(decision.dangerous_flag),
                "ambiguity_flag": bool(decision.ambiguity_flag),
                "offscreen_flag": bool(decision.offscreen_flag),
                "update_allowed": bool(decision.update_allowed),
                "final_decision_type": final_decision_type,
                "final_decision_reason": final_decision_reason,
                "final_commit_allowed": bool(accepted_candidate is not None),
                "state_machine_runtime": STAGE5_V3_RUNTIME_NAME,
            }
            records.append(record)

    memory.pop("_stage5_current_frame_index", None)
    memory.pop("_stage5_current_predicted_center_xy", None)
    return records


_STAGE5_V3_PRE_VERIFIER_BUILD_TIMELINE = build_stage5_timeline_object_v3


def build_stage5_timeline_object_v3(
    stage5_inputs: Dict[str, Any],
    video_metadata: Dict[str, Any],
    processing_plan: Dict[str, Any],
    records: List[Dict[str, Any]],
    warm_start_info: Dict[str, Any],
    cfg: Stage5Config,
) -> Dict[str, Any]:
    timeline = _STAGE5_V3_PRE_VERIFIER_BUILD_TIMELINE(
        stage5_inputs=stage5_inputs,
        video_metadata=video_metadata,
        processing_plan=processing_plan,
        records=records,
        warm_start_info=warm_start_info,
        cfg=cfg,
    )
    summary = timeline.get("summary", {})
    verifier_outcome_counts = Counter(str(r.get("final_decision_type") or "unknown") for r in records)
    summary.update({
        "verifier_runtime": STAGE5_V3_VERIFIER_RUNTIME_NAME,
        "verifier_outcome_counts": dict(verifier_outcome_counts),
    })
    timeline["summary"] = summary
    timeline["verifier_runtime"] = STAGE5_V3_VERIFIER_RUNTIME_NAME
    timeline["stage_version"] = "1.6-v3-state-machine-detector-proposals-identity-memory-verifier"
    return timeline


# ===== FINAL CLI ENTRYPOINT FIXES (v3 runtime) =====
_DEFER_CLI_ENTRYPOINT_UNTIL_EOF = True


def _finalized_main_entrypoint() -> None:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == '__main__' and False:  # deferred to true EOF entrypoint after all late-stage overrides
    _finalized_main_entrypoint()


# ===== STAGE5 V3 OFF-SCREEN RECOVERY + EVALUATION HARNESS RUNTIME =====

STAGE5_V3_OFFSCREEN_RUNTIME_NAME = "stage5_v3_offscreen_recovery_runtime"
STAGE5_V3_EVAL_HARNESS_NAME = "stage5_v3_evaluation_harness"


def _stage5_union_bbox_xyxy(a: Optional[Dict[str, int]], b: Optional[Dict[str, int]], frame_w: int, frame_h: int) -> Optional[Dict[str, int]]:
    if a is None:
        return copy.deepcopy(b) if b is not None else None
    if b is None:
        return copy.deepcopy(a)
    return make_valid_bbox_xyxy_or_none(
        x1=min(int(a['x1']), int(b['x1'])),
        y1=min(int(a['y1']), int(b['y1'])),
        x2=max(int(a['x2']), int(b['x2'])),
        y2=max(int(a['y2']), int(b['y2'])),
        image_w=int(frame_w),
        image_h=int(frame_h),
    )


def _stage5_direction_label(dx: float, dy: float) -> str:
    if abs(dx) >= abs(dy):
        return 'left' if dx < 0 else 'right'
    return 'top' if dy < 0 else 'bottom'


def _stage5_make_offscreen_context(memory: Dict[str, Any], edge: Optional[str], frame_index: int, frame_w: int, frame_h: int) -> Dict[str, Any]:
    ref_bbox = copy.deepcopy(memory.get('last_selected_bbox_xyxy') or memory.get('last_confident_bbox_xyxy'))
    ref_center = copy.deepcopy(memory.get('last_selected_center_xy') or memory.get('last_confident_center_xy'))
    velocity_xy = copy.deepcopy(memory.get('velocity_xy') or {'dx': 0.0, 'dy': 0.0})
    dx = float((velocity_xy or {}).get('dx', 0.0) or 0.0)
    dy = float((velocity_xy or {}).get('dy', 0.0) or 0.0)
    inferred_edge = str(edge or memory.get('offscreen_expected_edge') or _stage5_direction_label(dx, dy))
    direction = _stage5_direction_label(dx, dy)
    return {
        'active': True,
        'exit_side': inferred_edge,
        'expected_return_side': inferred_edge,
        'exit_velocity_xy': {'dx': dx, 'dy': dy},
        'exit_direction': direction,
        'offscreen_start_frame_index': int(frame_index),
        'frames_since_start': 0,
        'start_bbox_xyxy': ref_bbox,
        'start_center_xy': ref_center,
        'search_widening_steps': 0,
        'full_frame_fallback_allowed': False,
        'frame_width': int(frame_w),
        'frame_height': int(frame_h),
        'return_success': None,
        'return_frame_index': None,
    }


def stage5_v3_update_offscreen_context(
    memory: Dict[str, Any],
    previous_state: str,
    current_state: str,
    frame_index: int,
    *,
    offscreen_edge: Optional[str],
    target_visible: bool,
    accepted_candidate: Optional[Dict[str, Any]],
    frame_w: Optional[int] = None,
    frame_h: Optional[int] = None,
) -> None:
    previous_state = stage5_v3_normalize_state(previous_state)
    current_state = stage5_v3_normalize_state(current_state)
    frame_w = int(frame_w or memory.get('frame_width_hint') or 0)
    frame_h = int(frame_h or memory.get('frame_height_hint') or 0)
    context = copy.deepcopy(memory.get('offscreen_recovery_context') or {})
    entering_offscreen = current_state in STAGE5_V3_OFFSCREEN_STATES and previous_state not in STAGE5_V3_OFFSCREEN_STATES
    staying_offscreen = current_state in STAGE5_V3_OFFSCREEN_STATES and previous_state in STAGE5_V3_OFFSCREEN_STATES
    in_edge_return = current_state == 'reacquire_edge_return'
    leaving_recovery = previous_state in STAGE5_V3_OFFSCREEN_STATES or previous_state == 'reacquire_edge_return'

    if entering_offscreen or (current_state in STAGE5_V3_OFFSCREEN_STATES and not context):
        context = _stage5_make_offscreen_context(memory, offscreen_edge, frame_index, max(frame_w, 1), max(frame_h, 1))
    elif staying_offscreen or in_edge_return:
        if context:
            context['frames_since_start'] = max(int(context.get('frames_since_start', 0)) + 1, int(frame_index) - int(context.get('offscreen_start_frame_index', frame_index)))
            context['search_widening_steps'] = min(12, int(context.get('frames_since_start', 0)))
            context['full_frame_fallback_allowed'] = bool(int(context.get('frames_since_start', 0)) >= 6)
            if offscreen_edge is not None:
                context['expected_return_side'] = str(offscreen_edge)
        elif current_state in STAGE5_V3_OFFSCREEN_STATES:
            context = _stage5_make_offscreen_context(memory, offscreen_edge, frame_index, max(frame_w, 1), max(frame_h, 1))

    if leaving_recovery and current_state not in STAGE5_V3_OFFSCREEN_STATES and current_state != 'reacquire_edge_return':
        if context:
            success = bool(target_visible and accepted_candidate is not None and current_state in {'relinked', 'visible', 'weak_visible_hold'})
            context['active'] = False
            context['return_success'] = success
            context['return_frame_index'] = int(frame_index) if success else None
            context['resolved_state'] = current_state
            memory['last_offscreen_episode'] = copy.deepcopy(context)
            memory['last_offscreen_return_success'] = success
            memory['last_offscreen_return_frame_index'] = int(frame_index) if success else None
        if current_state not in STAGE5_V3_OFFSCREEN_STATES:
            context = {}

    if context:
        memory['offscreen_recovery_context'] = context
        memory['offscreen_expected_edge'] = str(context.get('expected_return_side') or memory.get('offscreen_expected_edge') or '') or memory.get('offscreen_expected_edge')
    else:
        memory['offscreen_recovery_context'] = {}


_PRE_STAGE5_V3_BUILD_SEARCH_REGION = stage5_v3_build_search_region


def stage5_v3_build_search_region(
    frame_bgr,
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> Tuple[Dict[str, int], Dict[str, int]]:
    base_roi, predicted_center = _PRE_STAGE5_V3_BUILD_SEARCH_REGION(frame_bgr=frame_bgr, memory=memory, cfg=cfg)
    frame_h, frame_w = frame_bgr.shape[:2]
    state = stage5_v3_normalize_state(memory.get('state', 'visible'))
    context = copy.deepcopy(memory.get('offscreen_recovery_context') or {})
    expected_edge = str((context.get('expected_return_side') or memory.get('offscreen_expected_edge') or stage5_v3_expected_edge_for_state(state) or '')).strip() or None
    memory['_stage5_offscreen_search_mode'] = 'normal'
    memory['_stage5_offscreen_expected_return_roi_xyxy'] = None
    memory['_stage5_offscreen_full_frame_fallback_allowed'] = False

    if state not in STAGE5_V3_OFFSCREEN_STATES and state != 'reacquire_edge_return':
        return base_roi, predicted_center

    ref_bbox = copy.deepcopy(memory.get('last_confident_bbox_xyxy') or memory.get('last_selected_bbox_xyxy'))
    if ref_bbox is None:
        return base_roi, predicted_center
    ref_center = copy.deepcopy(memory.get('last_confident_center_xy') or memory.get('last_selected_center_xy') or predicted_center)
    velocity_xy = copy.deepcopy((context.get('exit_velocity_xy') if context else None) or memory.get('velocity_xy') or {'dx': 0.0, 'dy': 0.0})
    dx = float((velocity_xy or {}).get('dx', 0.0) or 0.0)
    dy = float((velocity_xy or {}).get('dy', 0.0) or 0.0)
    frames_since_start = int((context.get('frames_since_start') if context else memory.get('lost_frame_count')) or 0)
    ref_w, ref_h = stage5_bbox_size_xy(ref_bbox)
    ref_w = max(14.0, float(ref_w))
    ref_h = max(14.0, float(ref_h))

    expected_center = copy.deepcopy(predicted_center)
    if ref_center is not None:
        expected_center = {
            'x': int(round(float(ref_center.get('x', predicted_center['x'])) + dx * min(6.0, 1.0 + frames_since_start * 0.85))),
            'y': int(round(float(ref_center.get('y', predicted_center['y'])) + dy * min(6.0, 1.0 + frames_since_start * 0.85))),
        }
    expected_center['x'] = clamp_int(int(expected_center['x']), 0, max(0, frame_w - 1))
    expected_center['y'] = clamp_int(int(expected_center['y']), 0, max(0, frame_h - 1))

    if expected_edge in {'left', 'right'}:
        expected_center['x'] = int(round(ref_w * 0.7)) if expected_edge == 'left' else int(round(frame_w - 1 - ref_w * 0.7))
        expected_center['y'] = clamp_int(int(round(expected_center['y'])), int(ref_h * 0.5), max(int(ref_h * 0.5), frame_h - 1 - int(ref_h * 0.5)))
    elif expected_edge in {'top', 'bottom'}:
        expected_center['y'] = int(round(ref_h * 0.7)) if expected_edge == 'top' else int(round(frame_h - 1 - ref_h * 0.7))
        expected_center['x'] = clamp_int(int(round(expected_center['x'])), int(ref_w * 0.5), max(int(ref_w * 0.5), frame_w - 1 - int(ref_w * 0.5)))

    expected_bbox = stage5_make_bbox_from_center_and_size(
        center_xy=expected_center,
        width=max(ref_w * 1.1, 18.0),
        height=max(ref_h * 1.1, 18.0),
        frame_width=frame_w,
        frame_height=frame_h,
    ) or ref_bbox
    ratio = min(4.8, 1.45 + frames_since_start * 0.28)
    expected_return_roi = expand_bbox_xyxy(
        expected_bbox,
        image_w=frame_w,
        image_h=frame_h,
        expand_ratio=float(ratio),
        min_pad_px=max(18, int(min(ref_w, ref_h) * 0.20)),
    )
    edge_roi = stage5_v3_build_edge_return_roi(frame_bgr, expected_edge, ref_bbox, expected_center)
    merged_roi = _stage5_union_bbox_xyxy(expected_return_roi, edge_roi, frame_w, frame_h)
    merged_roi = _stage5_union_bbox_xyxy(merged_roi, base_roi if state == 'reacquire_edge_return' else None, frame_w, frame_h)
    merged_roi = merged_roi or expected_return_roi or edge_roi or base_roi
    if merged_roi is None:
        merged_roi = {'x1': 0, 'y1': 0, 'x2': frame_w - 1, 'y2': frame_h - 1}

    memory['_stage5_offscreen_search_mode'] = 'edge_return_expected'
    memory['_stage5_offscreen_expected_return_roi_xyxy'] = copy.deepcopy(merged_roi)
    memory['_stage5_offscreen_full_frame_fallback_allowed'] = bool(frames_since_start >= 6)
    memory['_stage5_offscreen_expected_center_xy'] = copy.deepcopy(expected_center)
    return merged_roi, expected_center


_PRE_STAGE5_V3_BUILD_EDGE_RETURN_ROI = stage5_v3_build_edge_return_roi


def stage5_v3_build_edge_return_roi(
    frame_bgr,
    edge: Optional[str],
    ref_bbox: Optional[Dict[str, int]],
    predicted_center_xy: Optional[Dict[str, int]],
) -> Optional[Dict[str, int]]:
    roi = _PRE_STAGE5_V3_BUILD_EDGE_RETURN_ROI(frame_bgr, edge, ref_bbox, predicted_center_xy)
    if roi is None or edge is None:
        return roi
    frame_h, frame_w = frame_bgr.shape[:2]
    ref_bbox = ref_bbox or make_valid_bbox_xyxy_or_none(0, 0, frame_w - 1, frame_h - 1, frame_w, frame_h)
    if ref_bbox is None:
        return roi
    ref_w, ref_h = stage5_bbox_size_xy(ref_bbox)
    extra = max(20, int(max(ref_w, ref_h) * 0.75))
    if edge in {'left', 'right'}:
        widened = make_valid_bbox_xyxy_or_none(
            x1=0 if edge == 'left' else int(roi['x1']) - extra,
            y1=int(roi['y1']) - extra,
            x2=int(roi['x2']) + extra if edge == 'left' else frame_w - 1,
            y2=int(roi['y2']) + extra,
            image_w=frame_w,
            image_h=frame_h,
        )
    else:
        widened = make_valid_bbox_xyxy_or_none(
            x1=int(roi['x1']) - extra,
            y1=0 if edge == 'top' else int(roi['y1']) - extra,
            x2=int(roi['x2']) + extra,
            y2=int(roi['y2']) + extra if edge == 'top' else frame_h - 1,
            image_w=frame_w,
            image_h=frame_h,
        )
    return widened or roi


_PRE_STAGE5_V3_BUILD_GENERATOR_POLICY = stage5_v3_build_generator_policy


def stage5_v3_build_generator_policy(state: str, cfg: Stage5Config, memory: Dict[str, Any]) -> Stage5V3GeneratorPolicy:
    policy = _PRE_STAGE5_V3_BUILD_GENERATOR_POLICY(state, cfg, memory)
    state = stage5_v3_normalize_state(state)
    context = memory.get('offscreen_recovery_context') or {}
    frames_since_start = int(context.get('frames_since_start', 0) or 0)
    full_frame_allowed = bool(frames_since_start >= 6 or int(memory.get('lost_frame_count', 0)) >= 8)
    if state == 'reacquire_edge_return' or state in STAGE5_V3_OFFSCREEN_STATES:
        return replace(
            policy,
            allow_detector_roi=True,
            allow_detector_widened=True,
            allow_detector_edge_return=True,
            allow_full_frame_fallback=full_frame_allowed if state in STAGE5_V3_OFFSCREEN_STATES else bool(full_frame_allowed or policy.allow_full_frame_fallback),
            prefer_detector=True,
            allow_local_templates=bool(frames_since_start <= 2),
            local_template_limit=1 if frames_since_start <= 2 else 0,
            detector_candidate_limit=max(int(policy.detector_candidate_limit), int(cfg.roi_detector_max_candidates) + 6),
            duplicate_iou_threshold=min(float(policy.duplicate_iou_threshold), 0.68),
        )
    if state in {'lost', 'manual_relock_needed'}:
        return replace(policy, allow_full_frame_fallback=True, prefer_detector=True)
    return policy


_PRE_STAGE5_V3_APPLY_DECISION_TO_MEMORY = stage5_v3_apply_decision_to_memory


def stage5_v3_apply_decision_to_memory(
    memory: Dict[str, Any],
    decision: Stage5V3FrameDecision,
    frame_index: int,
    cfg: Stage5Config,
) -> Tuple[Optional[Dict[str, int]], Optional[Dict[str, int]], Optional[str]]:
    prev_state = stage5_v3_normalize_state(memory.get('state', 'visible'))
    selected_bbox_xyxy, selected_center_xy, adaptive_block_reason = _PRE_STAGE5_V3_APPLY_DECISION_TO_MEMORY(
        memory=memory,
        decision=decision,
        frame_index=frame_index,
        cfg=cfg,
    )
    frame_w = int(memory.get('frame_width_hint') or 0)
    frame_h = int(memory.get('frame_height_hint') or 0)
    stage5_v3_update_offscreen_context(
        memory,
        previous_state=prev_state,
        current_state=decision.current_state,
        frame_index=int(frame_index),
        offscreen_edge=decision.offscreen_edge,
        target_visible=bool(decision.target_visible),
        accepted_candidate=decision.accepted_candidate,
        frame_w=frame_w,
        frame_h=frame_h,
    )
    return selected_bbox_xyxy, selected_center_xy, adaptive_block_reason


_PRE_STAGE5_COMPACT_MEMORY_SNAPSHOT = stage5_compact_memory_snapshot


def stage5_compact_memory_snapshot(memory: Dict[str, Any]) -> Dict[str, Any]:
    compact = _PRE_STAGE5_COMPACT_MEMORY_SNAPSHOT(memory)
    ctx = copy.deepcopy(memory.get('offscreen_recovery_context') or {})
    compact.update({
        'offscreen_runtime': STAGE5_V3_OFFSCREEN_RUNTIME_NAME,
        'offscreen_recovery_active': bool(ctx.get('active')),
        'offscreen_exit_side': ctx.get('exit_side'),
        'offscreen_expected_return_side': ctx.get('expected_return_side'),
        'offscreen_start_frame_index': ctx.get('offscreen_start_frame_index'),
        'offscreen_frames_since_start': int(ctx.get('frames_since_start', 0) or 0),
        'offscreen_search_widening_steps': int(ctx.get('search_widening_steps', 0) or 0),
        'offscreen_full_frame_fallback_allowed': bool(ctx.get('full_frame_fallback_allowed')),
        'offscreen_exit_velocity_xy': copy.deepcopy(ctx.get('exit_velocity_xy')),
        'offscreen_exit_direction': ctx.get('exit_direction'),
        'last_offscreen_return_success': memory.get('last_offscreen_return_success'),
        'last_offscreen_return_frame_index': memory.get('last_offscreen_return_frame_index'),
        'offscreen_expected_return_roi_xyxy': copy.deepcopy(memory.get('_stage5_offscreen_expected_return_roi_xyxy')),
        'offscreen_search_mode': memory.get('_stage5_offscreen_search_mode'),
    })
    return compact


_PRE_STAGE5_V3_TRACK_DIRECTION_OFFSCREEN = track_stage5_direction_v3


def track_stage5_direction_v3(
    video_path: Path,
    frame_indices: Iterable[int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> List[Dict[str, Any]]:
    records = []
    with VideoReader(video_path) as reader:
        memory['frame_width_hint'] = int(reader.width)
        memory['frame_height_hint'] = int(reader.height)
        records = _PRE_STAGE5_V3_TRACK_DIRECTION_OFFSCREEN(
            video_path=video_path,
            frame_indices=list(frame_indices),
            memory=memory,
            cfg=cfg,
        )
    for record in records:
        snapshot = record.get('memory_snapshot_compact') or {}
        record['offscreen_runtime'] = STAGE5_V3_OFFSCREEN_RUNTIME_NAME
        record['offscreen_exit_side'] = snapshot.get('offscreen_exit_side')
        record['offscreen_expected_return_side'] = snapshot.get('offscreen_expected_return_side')
        record['offscreen_start_frame_index'] = snapshot.get('offscreen_start_frame_index')
        record['offscreen_frames_since_start'] = snapshot.get('offscreen_frames_since_start')
        record['offscreen_search_widening_steps'] = snapshot.get('offscreen_search_widening_steps')
        record['offscreen_full_frame_fallback_allowed'] = snapshot.get('offscreen_full_frame_fallback_allowed')
        record['offscreen_exit_velocity_xy'] = copy.deepcopy(snapshot.get('offscreen_exit_velocity_xy'))
        record['offscreen_exit_direction'] = snapshot.get('offscreen_exit_direction')
        record['offscreen_expected_return_roi_xyxy'] = copy.deepcopy(snapshot.get('offscreen_expected_return_roi_xyxy'))
        record['offscreen_search_mode'] = snapshot.get('offscreen_search_mode')
    memory.pop('frame_width_hint', None)
    memory.pop('frame_height_hint', None)
    return records


def _stage5_transition_counts(records: List[Dict[str, Any]]) -> Dict[Tuple[str, str], int]:
    counts: Dict[Tuple[str, str], int] = {}
    for rec in records:
        prev_state = str(rec.get('previous_state') or '')
        curr_state = str(rec.get('current_state') or rec.get('state') or '')
        key = (prev_state, curr_state)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _stage5_find_offscreen_episodes(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    episodes: List[Dict[str, Any]] = []
    active = None
    for idx, rec in enumerate(records):
        state = str(rec.get('current_state') or rec.get('state') or '')
        if state in STAGE5_V3_OFFSCREEN_STATES:
            if active is None:
                active = {
                    'start_index': idx,
                    'start_frame_index': rec.get('frame_index'),
                    'exit_side': rec.get('offscreen_exit_side') or rec.get('offscreen_expected_return_side') or state.split('offscreen_', 1)[1],
                    'frames': [rec],
                }
            else:
                active['frames'].append(rec)
        else:
            if active is not None:
                tail_records = records[idx:min(len(records), idx + 20)]
                success = any(str(r.get('current_state') or r.get('state') or '') in {'relinked', 'visible', 'weak_visible_hold'} and str(r.get('final_decision_type') or '') == 'accept' for r in tail_records)
                wrong = any(str(r.get('final_decision_type') or '') == 'accept' and bool(r.get('identity_ambiguity') or r.get('hard_identity_risk') or r.get('dangerous_scene')) for r in tail_records)
                active['end_index'] = idx - 1
                active['end_frame_index'] = active['frames'][-1].get('frame_index') if active['frames'] else active.get('start_frame_index')
                active['duration_frames'] = len(active['frames'])
                active['return_success'] = success
                active['wrong_recovery'] = wrong and success
                active['resolved_by'] = (tail_records[0].get('current_state') if tail_records else state)
                episodes.append(active)
                active = None
    if active is not None:
        active['end_index'] = len(records) - 1
        active['end_frame_index'] = active['frames'][-1].get('frame_index') if active['frames'] else active.get('start_frame_index')
        active['duration_frames'] = len(active['frames'])
        active['return_success'] = False
        active['wrong_recovery'] = False
        active['resolved_by'] = 'unresolved'
        episodes.append(active)
    return episodes


def _stage5_detect_switch_events(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records):
        if str(rec.get('final_decision_type') or '') != 'accept':
            continue
        fv = rec.get('verifier_feature_vector') or {}
        negative_penalty = float(fv.get('negative_memory_penalty') or 0.0)
        identity_anchor = float(fv.get('identity_anchor') or rec.get('identity_similarity_hint') or 0.0)
        source = str(rec.get('proposal_source') or '')
        risky = bool(rec.get('identity_ambiguity') or rec.get('hard_identity_risk') or rec.get('dangerous_scene'))
        abrupt = float(rec.get('best_rank_gap') or 1.0) <= 0.05 and int(rec.get('nearby_candidate_count') or 0) > 0
        detector_recovery = source.startswith('detector_')
        if (risky and detector_recovery and identity_anchor < 0.58) or (negative_penalty >= 0.18) or abrupt:
            silent = str(rec.get('previous_state') or '') in {'visible', 'weak_visible_hold', 'relinked'} and str(rec.get('current_state') or '') in {'visible', 'weak_visible_hold', 'relinked'}
            events.append({
                'frame_index': rec.get('frame_index'),
                'state': rec.get('current_state') or rec.get('state'),
                'proposal_source': source,
                'identity_anchor': round_float(identity_anchor, 4),
                'negative_penalty': round_float(negative_penalty, 4),
                'silent_switch': silent,
                'reason': 'heuristic_risky_detector_accept',
            })
    return events


def _stage5_compute_recovery_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    episodes = _stage5_find_offscreen_episodes(records)
    switch_events = _stage5_detect_switch_events(records)
    recovery_attempts = 0
    recovery_success = 0
    wrong_recovery = 0
    for idx, rec in enumerate(records):
        state = str(rec.get('current_state') or rec.get('state') or '')
        if state in {'reacquire_local', 'reacquire_detector', 'reacquire_edge_return'}:
            if idx == 0 or str(records[idx - 1].get('current_state') or records[idx - 1].get('state') or '') not in {'reacquire_local', 'reacquire_detector', 'reacquire_edge_return'}:
                recovery_attempts += 1
                tail = records[idx:min(len(records), idx + 18)]
                success = any(str(r.get('current_state') or r.get('state') or '') in {'relinked', 'visible', 'weak_visible_hold'} and str(r.get('final_decision_type') or '') == 'accept' for r in tail)
                wrong = any(str(r.get('final_decision_type') or '') == 'accept' and bool(r.get('identity_ambiguity') or r.get('hard_identity_risk')) for r in tail)
                if success:
                    recovery_success += 1
                if wrong:
                    wrong_recovery += 1
    offscreen_success = sum(1 for ep in episodes if ep.get('return_success'))
    offscreen_wrong = sum(1 for ep in episodes if ep.get('wrong_recovery'))
    return {
        'offscreen_episodes': episodes,
        'switch_events': switch_events,
        'switch_count': len(switch_events),
        'silent_switch_count': sum(1 for ev in switch_events if ev.get('silent_switch')),
        'recovery_success_rate': _pct(recovery_success, recovery_attempts),
        'wrong_recovery_rate': _pct(wrong_recovery, recovery_attempts),
        'manual_relock_count': _count_state_entries(records, exact='manual_relock_needed'),
        'offscreen_return_success': _pct(offscreen_success, len(episodes)),
        'offscreen_wrong_recovery_count': offscreen_wrong,
        'recovery_attempt_count': recovery_attempts,
        'recovery_success_count': recovery_success,
        'wrong_recovery_count': wrong_recovery,
    }


_PRE_EVALUATE_STAGE5_RECORDS = evaluate_stage5_records


def evaluate_stage5_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    base = _PRE_EVALUATE_STAGE5_RECORDS(records)
    annotated = annotate_records_with_trust(records)
    recovery = _stage5_compute_recovery_metrics(annotated)
    total = len(annotated)
    base.update({
        'switch_count': int(recovery['switch_count']),
        'silent_switch_count': int(recovery['silent_switch_count']),
        'recovery_success_rate': recovery['recovery_success_rate'],
        'wrong_recovery_rate': recovery['wrong_recovery_rate'],
        'manual_relock_count': int(recovery['manual_relock_count']),
        'offscreen_return_success': recovery['offscreen_return_success'],
        'trusted_coverage_pct': base.get('trusted_coverage_pct'),
        'usable_coverage_pct': base.get('usable_coverage_pct'),
        'longest_unusable_run': int(base.get('longest_unusable_run') or 0),
        'evaluation_ground_truth_mode': 'heuristic_runtime_diagnostics',
        'evaluation_honesty_note': 'Switch and wrong-recovery metrics are heuristic unless external labels are provided.',
        'offscreen_episode_count': len(recovery['offscreen_episodes']),
        'offscreen_runtime': STAGE5_V3_OFFSCREEN_RUNTIME_NAME,
        'usable_frame_count': sum(1 for r in annotated if r.get('trust_label') in {'trusted', 'usable'}),
        'trusted_frame_count': sum(1 for r in annotated if r.get('trust_label') == 'trusted'),
        'total_frame_count': total,
    })
    return base


def stage5_v3_build_eval_harness(records: List[Dict[str, Any]], eval_metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    annotated = annotate_records_with_trust(records)
    eval_metrics = copy.deepcopy(eval_metrics or evaluate_stage5_records(annotated))
    offscreen = _stage5_find_offscreen_episodes(annotated)
    switches = _stage5_detect_switch_events(annotated)
    stress_spans = detect_stage5_stress_spans(annotated)

    def _slice_case(case_id: str, predicate):
        spans = []
        active = None
        for idx, rec in enumerate(annotated):
            if predicate(rec):
                if active is None:
                    active = {'case_id': case_id, 'start_index': idx, 'records': [rec]}
                else:
                    active['records'].append(rec)
            elif active is not None:
                active['end_index'] = idx - 1
                active['frame_count'] = len(active['records'])
                spans.append(active)
                active = None
        if active is not None:
            active['end_index'] = len(annotated) - 1
            active['frame_count'] = len(active['records'])
            spans.append(active)
        return spans

    suite = {
        'short_continuity_tests': _slice_case('short_continuity', lambda r: str(r.get('current_state') or r.get('state') or '') in {'visible', 'weak_visible_hold'} and not bool(r.get('dangerous_scene'))),
        'dense_overlap_tests': _slice_case('dense_overlap', lambda r: bool(r.get('dangerous_overlap')) or int(r.get('close_overlap_candidate_count') or 0) > 0),
        'offscreen_tests': offscreen,
        'impostor_silent_switch_tests': switches,
    }

    readiness = 'ready_for_pilot' if (float(eval_metrics.get('trusted_coverage_pct') or 0.0) >= 45.0 and int(eval_metrics.get('manual_relock_count') or 0) <= 2 and int(eval_metrics.get('silent_switch_count') or 0) <= 3) else 'needs_hardening'
    if float(eval_metrics.get('offscreen_return_success') or 0.0) < 50.0:
        readiness = 'needs_hardening'

    return {
        'harness_name': STAGE5_V3_EVAL_HARNESS_NAME,
        'runtime_name': STAGE5_V3_OFFSCREEN_RUNTIME_NAME,
        'generated_at_utc': current_utc_iso(),
        'ground_truth_mode': eval_metrics.get('evaluation_ground_truth_mode'),
        'suite_structure': {
            'short_continuity_tests': {'count': len(suite['short_continuity_tests'])},
            'dense_overlap_tests': {'count': len(suite['dense_overlap_tests'])},
            'offscreen_tests': {'count': len(suite['offscreen_tests'])},
            'impostor_silent_switch_tests': {'count': len(suite['impostor_silent_switch_tests'])},
        },
        'stress_span_count': len(stress_spans),
        'metrics': eval_metrics,
        'suite_cases': suite,
        'readiness': readiness,
        'readiness_reasons': [
            'trusted_coverage_floor' if float(eval_metrics.get('trusted_coverage_pct') or 0.0) < 45.0 else 'trusted_ok',
            'offscreen_return_floor' if float(eval_metrics.get('offscreen_return_success') or 0.0) < 50.0 else 'offscreen_ok',
            'silent_switch_guard' if int(eval_metrics.get('silent_switch_count') or 0) > 3 else 'silent_switch_ok',
            'manual_relock_guard' if int(eval_metrics.get('manual_relock_count') or 0) > 2 else 'manual_relock_ok',
        ],
        'notes': 'Harness is diagnostics-first. Without external labels, switch-like metrics remain heuristic but inspectable.',
    }


_PRE_BUILD_STAGE5_STRESS_REPORT = build_stage5_stress_report


def build_stage5_stress_report(records: List[Dict[str, Any]], eval_metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    report = _PRE_BUILD_STAGE5_STRESS_REPORT(records, eval_metrics=eval_metrics)
    harness = stage5_v3_build_eval_harness(records, eval_metrics=eval_metrics)
    summary = report.get('stress_summary', {})
    summary.update({
        'switch_count': (eval_metrics or {}).get('switch_count'),
        'silent_switch_count': (eval_metrics or {}).get('silent_switch_count'),
        'offscreen_return_success': (eval_metrics or {}).get('offscreen_return_success'),
        'recovery_success_rate': (eval_metrics or {}).get('recovery_success_rate'),
        'wrong_recovery_rate': (eval_metrics or {}).get('wrong_recovery_rate'),
        'readiness': harness.get('readiness'),
    })
    report['stress_summary'] = summary
    report['evaluation_harness'] = {
        'name': harness.get('harness_name'),
        'readiness': harness.get('readiness'),
        'suite_structure': harness.get('suite_structure'),
    }
    return report


_PRE_BUILD_STAGE5_TIMELINE_V3_OFFSCREEN = build_stage5_timeline_object_v3


def build_stage5_timeline_object_v3(
    stage5_inputs: Dict[str, Any],
    video_metadata: Dict[str, Any],
    processing_plan: Dict[str, Any],
    records: List[Dict[str, Any]],
    warm_start_info: Dict[str, Any],
    cfg: Stage5Config,
) -> Dict[str, Any]:
    timeline = _PRE_BUILD_STAGE5_TIMELINE_V3_OFFSCREEN(
        stage5_inputs=stage5_inputs,
        video_metadata=video_metadata,
        processing_plan=processing_plan,
        records=records,
        warm_start_info=warm_start_info,
        cfg=cfg,
    )
    summary = timeline.get('summary', {})
    metrics = timeline.get('eval_metrics') or evaluate_stage5_records(records)
    summary.update({
        'offscreen_runtime': STAGE5_V3_OFFSCREEN_RUNTIME_NAME,
        'switch_count': metrics.get('switch_count'),
        'silent_switch_count': metrics.get('silent_switch_count'),
        'offscreen_return_success': metrics.get('offscreen_return_success'),
        'recovery_success_rate': metrics.get('recovery_success_rate'),
        'wrong_recovery_rate': metrics.get('wrong_recovery_rate'),
        'manual_relock_count': metrics.get('manual_relock_count'),
    })
    timeline['summary'] = summary
    timeline['offscreen_runtime'] = STAGE5_V3_OFFSCREEN_RUNTIME_NAME
    timeline['eval_metrics'] = metrics
    return timeline


_PRE_RUN_STAGE5_V3_RUNTIME = run_stage_5_v3_runtime


def _stage5_find_records_in_manifest(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(manifest, dict):
        return []
    timeline = manifest.get('timeline') or {}
    records = timeline.get('records')
    if isinstance(records, list):
        return records
    if isinstance(manifest.get('records'), list):
        return manifest.get('records')
    stage5_manifest = manifest.get('stage5_manifest')
    if isinstance(stage5_manifest, dict):
        return _stage5_find_records_in_manifest(stage5_manifest)
    return []


def run_stage_5_v3_runtime(cfg: Stage5Config, stage5_inputs: Dict[str, Any], stage5_paths: Dict[str, Any]) -> Dict[str, Any]:
    outputs = _PRE_RUN_STAGE5_V3_RUNTIME(cfg, stage5_inputs, stage5_paths)
    manifest = outputs.get('stage5_manifest') or {}
    records = _stage5_find_records_in_manifest(manifest)
    eval_metrics = outputs.get('stage5_eval_metrics') or evaluate_stage5_records(records)
    harness = stage5_v3_build_eval_harness(records, eval_metrics=eval_metrics)
    outputs['stage5_eval_harness'] = harness
    manifest['evaluation_harness'] = {
        'name': harness.get('harness_name'),
        'runtime_name': harness.get('runtime_name'),
        'readiness': harness.get('readiness'),
        'suite_structure': harness.get('suite_structure'),
        'metrics': harness.get('metrics'),
    }
    outputs['stage5_manifest'] = manifest
    manifest_path = Path(stage5_paths['stage5_manifest_json'])
    harness_path = manifest_path.parent / 'stage5_evaluation_harness.json'
    save_json(harness, harness_path)
    save_json(manifest, manifest_path)
    outputs['stage5_evaluation_harness_json'] = str(harness_path)
    return outputs


def run_stage_5_v3(cfg: Stage5Config, stage5_inputs: Dict[str, Any], stage5_paths: Dict[str, Any]) -> Dict[str, Any]:
    return run_stage_5_v3_runtime(cfg, stage5_inputs, stage5_paths)


def do_stage5_eval_harness(args):
    manifest_path = Path(args.stage5_manifest)
    manifest = load_json(manifest_path)
    records = _stage5_find_records_in_manifest(manifest)
    eval_metrics = copy.deepcopy((manifest.get('timeline') or {}).get('eval_metrics') or manifest.get('eval_metrics') or evaluate_stage5_records(records))
    harness = stage5_v3_build_eval_harness(records, eval_metrics=eval_metrics)
    output_json = Path(args.output_json) if getattr(args, 'output_json', None) else manifest_path.parent / 'stage5_evaluation_harness.json'
    save_json(harness, output_json)
    return {
        'stage5_evaluation_harness': harness,
        'stage5_evaluation_harness_json': str(output_json),
    }


_PRE_BUILD_PARSER_OFFSCREEN_EVAL = build_parser


def build_parser():
    import argparse
    parser = _PRE_BUILD_PARSER_OFFSCREEN_EVAL()
    subparsers = None
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            subparsers = action
            break
    if subparsers is not None and 'stage5_eval_harness' not in subparsers.choices:
        p = subparsers.add_parser('stage5_eval_harness', help='Build off-screen recovery evaluation harness from an existing stage5 manifest')
        p.add_argument('--stage5_manifest', required=True)
        p.add_argument('--output_json', default=None)
        p.set_defaults(func=do_stage5_eval_harness)
    return parser


# Keep the default stage5 route on the new runtime with off-screen + evaluation harness.
do_stage5 = do_stage5_v3


# ===== FINAL INTEGRATION EOF PATCH =====
# Keep legacy Stage 5 explicit and secondary; keep v3 as the default runtime.
do_stage5_legacy = do_stage5_legacy_v2
do_stage5 = do_stage5_v3

_PRE_BUILD_PARSER_FINAL_INTEGRATED = build_parser

def build_parser():
    parser = _PRE_BUILD_PARSER_FINAL_INTEGRATED()
    parser.description = 'Single-player football model pipeline runner (final integrated Stage 5 v3 runtime)'
    return parser


def _final_integrated_main_entrypoint() -> None:
    parser = build_parser()
    args = parser.parse_args()
    result = args.func(args)
    if isinstance(result, dict):
        out = result.get('stage5_evaluation_harness_json') or result.get('stage5_manifest_json') or result.get('stage4_manifest_json') or result.get('stage3_manifest_json') or result.get('stage2_manifest_json') or result.get('stage1_manifest_json') or result.get('selection_json')
        if out:
            print(out)



# ===== LEARNED STAGE5 PATCH: CUTIE MEMORY + PRTREID RESTORATION =====

STAGE5_CUTIE_RUNTIME_NAME = "stage5_cutie_memory_layer"
STAGE5_PRTREID_RUNTIME_NAME = "stage5_prtreid_restoration_layer"

_STAGE5_CUTIE_BACKEND_CACHE: Dict[str, Any] = {
    "tried": False,
    "backend": None,
    "backend_kind": "unavailable",
    "reason": "not_attempted",
}


def _stage5_env_text(*keys: str) -> str:
    for key in keys:
        value = os.environ.get(key)
        if value is None:
            continue
        value = str(value).strip()
        if value:
            return value
    return ""


def _stage5_add_repo_root_to_syspath(env_key: str) -> Optional[str]:
    repo_root = _stage5_env_text(env_key)
    if not repo_root:
        return None
    try:
        from pathlib import Path as _Path
        import sys as _sys
        path = _Path(repo_root)
        if path.exists():
            path_str = str(path.resolve())
            if path_str not in _sys.path:
                _sys.path.insert(0, path_str)
            return path_str
    except Exception:
        return None
    return None


def _stage5_import_callable(callable_path: str):
    import importlib
    if ":" in callable_path:
        module_name, attr_name = callable_path.split(":", 1)
    elif "." in callable_path:
        module_name, attr_name = callable_path.rsplit(".", 1)
    else:
        raise ValueError(f"Invalid callable path: {callable_path}")
    module = importlib.import_module(module_name)
    attr = getattr(module, attr_name)
    if not callable(attr):
        raise TypeError(f"Imported attribute is not callable: {callable_path}")
    return attr


def stage5_cutie_get_backend() -> Optional[Dict[str, Any]]:
    cache = _STAGE5_CUTIE_BACKEND_CACHE
    if cache["tried"]:
        return cache["backend"]

    cache["tried"] = True
    requested = _stage5_env_text("STAGE5_CUTIE_BACKEND").lower()
    if not requested or requested in {"0", "none", "off", "disabled"}:
        cache["backend"] = None
        cache["backend_kind"] = "unavailable"
        cache["reason"] = "env_not_requesting_cutie"
        return None

    _stage5_add_repo_root_to_syspath("STAGE5_CUTIE_REPO_ROOT")

    callable_path = _stage5_env_text("STAGE5_CUTIE_CALLABLE", "STAGE5_CUTIE_TRACKER_CALLABLE")
    if callable_path:
        try:
            tracker_builder = _stage5_import_callable(callable_path)
            tracker_obj = tracker_builder()
            cache["backend"] = {
                "kind": "cutie_callable",
                "tracker": tracker_obj,
            }
            cache["backend_kind"] = "cutie_callable"
            cache["reason"] = "loaded_from_callable"
            return cache["backend"]
        except Exception as exc:
            cache["backend"] = None
            cache["backend_kind"] = "unavailable"
            cache["reason"] = f"cutie_callable_load_failed:{type(exc).__name__}"
            return None

    if requested not in {"auto", "cutie", "official", "default"}:
        cache["backend"] = None
        cache["backend_kind"] = "unavailable"
        cache["reason"] = f"unsupported_cutie_backend:{requested}"
        return None

    try:
        import torch
        from torchvision import transforms as _tv_transforms
        from cutie.utils.get_default_model import get_default_model
        from cutie.inference.inference_core import InferenceCore
    except Exception as exc:
        cache["backend"] = None
        cache["backend_kind"] = "unavailable"
        cache["reason"] = f"cutie_import_failed:{type(exc).__name__}"
        return None

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = get_default_model()
        if hasattr(model, "to"):
            model = model.to(device)
        if hasattr(model, "eval"):
            model.eval()
        to_tensor = _tv_transforms.ToTensor()
        cache["backend"] = {
            "kind": "cutie_official",
            "torch": torch,
            "device": device,
            "model": model,
            "InferenceCore": InferenceCore,
            "to_tensor": to_tensor,
            "max_internal_size": int(os.environ.get("STAGE5_CUTIE_MAX_INTERNAL_SIZE", "480")),
        }
        cache["backend_kind"] = "cutie_official"
        cache["reason"] = "loaded_official_repo"
        return cache["backend"]
    except Exception as exc:
        cache["backend"] = None
        cache["backend_kind"] = "unavailable"
        cache["reason"] = f"cutie_model_init_failed:{type(exc).__name__}"
        return None


def stage5_cutie_backend_kind() -> str:
    stage5_cutie_get_backend()
    return str(_STAGE5_CUTIE_BACKEND_CACHE.get("backend_kind") or "unavailable")


def stage5_cutie_backend_reason() -> str:
    stage5_cutie_get_backend()
    return str(_STAGE5_CUTIE_BACKEND_CACHE.get("reason") or "unknown")


def stage5_cutie_backend_available() -> bool:
    return stage5_cutie_get_backend() is not None


def stage5_prtreid_backend_available() -> bool:
    kind = stage5_v3_identity_backend_kind()
    return kind.startswith("prtreid")


def stage5_cutie_memory_container(memory: Dict[str, Any]) -> Dict[str, Any]:
    container = memory.setdefault("cutie_memory_runtime", {
        "runtime_name": STAGE5_CUTIE_RUNTIME_NAME,
        "backend_kind": stage5_cutie_backend_kind(),
        "backend_reason": stage5_cutie_backend_reason(),
        "processor": None,
        "tracker": None,
        "initialized": False,
        "last_bbox_xyxy": None,
        "last_mask_bbox_xyxy": None,
        "last_confidence": None,
        "last_path_used": None,
        "last_fallback_reason": None,
        "last_frame_index": None,
        "reinit_count": 0,
        "miss_count": 0,
    })
    container["runtime_name"] = STAGE5_CUTIE_RUNTIME_NAME
    container["backend_kind"] = stage5_cutie_backend_kind()
    container["backend_reason"] = stage5_cutie_backend_reason()
    return container


def _stage5_rect_mask_from_bbox(bbox_xyxy: Dict[str, int], frame_h: int, frame_w: int) -> np.ndarray:
    mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
    x1 = max(0, min(frame_w - 1, int(bbox_xyxy["x1"])))
    y1 = max(0, min(frame_h - 1, int(bbox_xyxy["y1"])))
    x2 = max(0, min(frame_w - 1, int(bbox_xyxy["x2"])))
    y2 = max(0, min(frame_h - 1, int(bbox_xyxy["y2"])))
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 1
    return mask


def _stage5_bbox_from_binary_mask(mask_np: np.ndarray, frame_w: int, frame_h: int) -> Optional[Dict[str, int]]:
    if mask_np is None or getattr(mask_np, "size", 0) == 0:
        return None
    ys, xs = np.where(mask_np > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x1 = int(xs.min())
    y1 = int(ys.min())
    x2 = int(xs.max()) + 1
    y2 = int(ys.max()) + 1
    return make_valid_bbox_xyxy_or_none(x1, y1, x2, y2, frame_w, frame_h)


def _stage5_cutie_tensor_from_bgr(frame_bgr, backend: Dict[str, Any]):
    image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    tensor = backend["to_tensor"](image_rgb).to(backend["device"]).float()
    return tensor


def stage5_cutie_register_accepted_target(
    memory: Dict[str, Any],
    frame_bgr,
    bbox_xyxy: Optional[Dict[str, int]],
    *,
    frame_index: Optional[int] = None,
    force_reinit: bool = False,
) -> None:
    container = stage5_cutie_memory_container(memory)
    backend = stage5_cutie_get_backend()
    container["last_bbox_xyxy"] = copy.deepcopy(bbox_xyxy)
    container["last_frame_index"] = int(frame_index) if frame_index is not None else container.get("last_frame_index")
    container["last_path_used"] = "accepted_target"
    if backend is None or bbox_xyxy is None or frame_bgr is None:
        container["initialized"] = False if backend is None else container.get("initialized", False)
        container["last_fallback_reason"] = stage5_cutie_backend_reason() if backend is None else container.get("last_fallback_reason")
        return

    frame_h, frame_w = frame_bgr.shape[:2]
    if backend.get("kind") == "cutie_official":
        if not force_reinit and container.get("initialized") and container.get("processor") is not None:
            return
        try:
            torch = backend["torch"]
            image_tensor = _stage5_cutie_tensor_from_bgr(frame_bgr, backend)
            processor = backend["InferenceCore"](backend["model"], cfg=backend["model"].cfg)
            processor.max_internal_size = int(backend.get("max_internal_size") or 480)
            init_mask = _stage5_rect_mask_from_bbox(bbox_xyxy, frame_h, frame_w)
            mask_tensor = torch.from_numpy(init_mask).to(backend["device"])
            objects = [1]
            with torch.inference_mode():
                processor.step(image_tensor, mask_tensor, objects=objects)
            container["processor"] = processor
            container["initialized"] = True
            container["last_mask_bbox_xyxy"] = copy.deepcopy(bbox_xyxy)
            container["last_confidence"] = 1.0
            container["reinit_count"] = int(container.get("reinit_count", 0)) + 1
            container["last_fallback_reason"] = None
        except Exception as exc:
            container["initialized"] = False
            container["processor"] = None
            container["last_fallback_reason"] = f"cutie_reinit_failed:{type(exc).__name__}"
        return

    tracker = backend.get("tracker")
    if tracker is None:
        container["initialized"] = False
        container["last_fallback_reason"] = "cutie_tracker_missing"
        return

    try:
        if hasattr(tracker, "initialize"):
            tracker.initialize(frame_bgr=frame_bgr, bbox_xyxy=copy.deepcopy(bbox_xyxy), frame_index=frame_index)
        elif callable(tracker):
            tracker(frame_bgr=frame_bgr, bbox_xyxy=copy.deepcopy(bbox_xyxy), frame_index=frame_index, mode="initialize")
        container["tracker"] = tracker
        container["initialized"] = True
        container["last_mask_bbox_xyxy"] = copy.deepcopy(bbox_xyxy)
        container["last_confidence"] = 1.0
        container["reinit_count"] = int(container.get("reinit_count", 0)) + 1
        container["last_fallback_reason"] = None
    except Exception as exc:
        container["initialized"] = False
        container["last_fallback_reason"] = f"cutie_callable_init_failed:{type(exc).__name__}"


def stage5_cutie_step(memory: Dict[str, Any], frame_bgr, *, frame_index: Optional[int] = None) -> Optional[Dict[str, Any]]:
    container = stage5_cutie_memory_container(memory)
    backend = stage5_cutie_get_backend()
    ref_bbox = memory.get("last_selected_bbox_xyxy") or memory.get("last_confident_bbox_xyxy") or container.get("last_bbox_xyxy")
    if backend is None or frame_bgr is None or ref_bbox is None:
        container["last_fallback_reason"] = stage5_cutie_backend_reason() if backend is None else "missing_frame_or_reference_bbox"
        return None

    if not container.get("initialized"):
        stage5_cutie_register_accepted_target(memory, frame_bgr, ref_bbox, frame_index=frame_index, force_reinit=True)
        if not container.get("initialized"):
            return None

    frame_h, frame_w = frame_bgr.shape[:2]
    if backend.get("kind") == "cutie_official":
        processor = container.get("processor")
        if processor is None:
            container["last_fallback_reason"] = "cutie_processor_missing"
            return None
        try:
            torch = backend["torch"]
            image_tensor = _stage5_cutie_tensor_from_bgr(frame_bgr, backend)
            with torch.inference_mode():
                output_prob = processor.step(image_tensor)
            mask = processor.output_prob_to_mask(output_prob)
            mask_np = mask.detach().cpu().numpy().astype(np.uint8)
            bbox_xyxy = _stage5_bbox_from_binary_mask(mask_np, frame_w, frame_h)
            if bbox_xyxy is None:
                container["miss_count"] = int(container.get("miss_count", 0)) + 1
                container["last_fallback_reason"] = "cutie_mask_empty"
                return None
            obj_prob = None
            try:
                if output_prob.ndim >= 3 and int(output_prob.shape[0]) >= 2:
                    obj_prob = float(output_prob[1].max().detach().cpu().item())
            except Exception:
                obj_prob = None
            conf = stage5_clamp01(obj_prob if obj_prob is not None else 0.72)
            container["last_bbox_xyxy"] = copy.deepcopy(bbox_xyxy)
            container["last_mask_bbox_xyxy"] = copy.deepcopy(bbox_xyxy)
            container["last_confidence"] = conf
            container["last_frame_index"] = int(frame_index) if frame_index is not None else container.get("last_frame_index")
            container["last_path_used"] = "cutie_step"
            container["last_fallback_reason"] = None
            return {
                "proposal_source": "cutie_memory_flow",
                "candidate_bbox_xyxy": bbox_xyxy,
                "candidate_center_xy": bbox_center_xy(bbox_xyxy),
                "proposal_raw_match_score": round_float(conf, 4),
                "layer_a_track_score": round_float(conf, 4),
                "layer_a_point_count": None,
                "cutie_path_used": True,
                "cutie_confidence": round_float(conf, 4),
                "cutie_backend_kind": stage5_cutie_backend_kind(),
                "cutie_backend_reason": stage5_cutie_backend_reason(),
            }
        except Exception as exc:
            container["miss_count"] = int(container.get("miss_count", 0)) + 1
            container["last_fallback_reason"] = f"cutie_step_failed:{type(exc).__name__}"
            return None

    tracker = container.get("tracker")
    if tracker is None:
        container["last_fallback_reason"] = "cutie_tracker_missing"
        return None
    try:
        if hasattr(tracker, "step"):
            out = tracker.step(frame_bgr=frame_bgr, frame_index=frame_index, ref_bbox_xyxy=copy.deepcopy(ref_bbox))
        else:
            out = tracker(frame_bgr=frame_bgr, frame_index=frame_index, ref_bbox_xyxy=copy.deepcopy(ref_bbox), mode="step")
        bbox_xyxy = out.get("bbox_xyxy") or out.get("candidate_bbox_xyxy")
        bbox_xyxy = make_valid_bbox_xyxy_or_none(
            x1=int(bbox_xyxy["x1"]),
            y1=int(bbox_xyxy["y1"]),
            x2=int(bbox_xyxy["x2"]),
            y2=int(bbox_xyxy["y2"]),
            image_w=frame_w,
            image_h=frame_h,
        ) if bbox_xyxy is not None else None
        if bbox_xyxy is None:
            container["last_fallback_reason"] = "cutie_callable_returned_no_bbox"
            return None
        conf = stage5_clamp01(float(out.get("confidence", out.get("score", 0.72))))
        container["last_bbox_xyxy"] = copy.deepcopy(bbox_xyxy)
        container["last_mask_bbox_xyxy"] = copy.deepcopy(bbox_xyxy)
        container["last_confidence"] = conf
        container["last_frame_index"] = int(frame_index) if frame_index is not None else container.get("last_frame_index")
        container["last_path_used"] = "cutie_step"
        container["last_fallback_reason"] = None
        return {
            "proposal_source": "cutie_memory_flow",
            "candidate_bbox_xyxy": bbox_xyxy,
            "candidate_center_xy": bbox_center_xy(bbox_xyxy),
            "proposal_raw_match_score": round_float(conf, 4),
            "layer_a_track_score": round_float(conf, 4),
            "layer_a_point_count": None,
            "cutie_path_used": True,
            "cutie_confidence": round_float(conf, 4),
            "cutie_backend_kind": stage5_cutie_backend_kind(),
            "cutie_backend_reason": stage5_cutie_backend_reason(),
        }
    except Exception as exc:
        container["last_fallback_reason"] = f"cutie_callable_step_failed:{type(exc).__name__}"
        return None


def stage5_cutie_mark_missed(memory: Dict[str, Any]) -> None:
    container = stage5_cutie_memory_container(memory)
    container["miss_count"] = int(container.get("miss_count", 0)) + 1
    if container.get("miss_count", 0) >= 3:
        container["initialized"] = False
        container["processor"] = None


_STAGE5_LEARNED_PATCH_PRE_LAYER_A_MEMORY_PROPOSAL = stage5_layer_a_memory_proposal


def stage5_layer_a_memory_proposal(
    frame_bgr,
    memory: Dict[str, Any],
    cfg: Stage5Config,
    patch_cfg: Stage5LayeredPatchConfig = DEFAULT_STAGE5_LAYERED_PATCH_CFG,
) -> Optional[Dict[str, Any]]:
    frame_index = memory.get("_stage5_current_frame_index")
    cutie_prop = stage5_cutie_step(memory, frame_bgr, frame_index=frame_index)
    if cutie_prop is not None:
        return cutie_prop
    legacy_prop = _STAGE5_LEARNED_PATCH_PRE_LAYER_A_MEMORY_PROPOSAL(frame_bgr=frame_bgr, memory=memory, cfg=cfg, patch_cfg=patch_cfg)
    if legacy_prop is not None:
        legacy_prop = dict(legacy_prop)
        legacy_prop.setdefault("cutie_path_used", False)
        legacy_prop.setdefault("cutie_confidence", None)
        legacy_prop.setdefault("cutie_backend_kind", stage5_cutie_backend_kind())
        legacy_prop.setdefault("cutie_backend_reason", stage5_cutie_backend_reason())
        legacy_prop.setdefault("cutie_fallback_reason", stage5_cutie_memory_container(memory).get("last_fallback_reason") or stage5_cutie_backend_reason())
    return legacy_prop


_STAGE5_LEARNED_PATCH_PRE_CANDIDATE_FAMILY = stage5_v3_candidate_family


def stage5_v3_candidate_family(proposal_source: Optional[str]) -> str:
    src = str(proposal_source or "").strip().lower()
    if src == "cutie_memory_flow":
        return "layer_a"
    return _STAGE5_LEARNED_PATCH_PRE_CANDIDATE_FAMILY(proposal_source)


# Replace the old unwired learned-identity adapter with a real PRTReID-first loader.
_STAGE5_V3_LEARNED_IDENTITY_BACKEND_CACHE = {
    "tried": False,
    "backend": None,
    "backend_kind": "fallback_handcrafted",
    "reason": "not_attempted",
}


def stage5_v3_get_learned_identity_backend() -> Optional[Dict[str, Any]]:
    cache = _STAGE5_V3_LEARNED_IDENTITY_BACKEND_CACHE
    if cache["tried"]:
        return cache["backend"]

    cache["tried"] = True
    requested_backend = _stage5_env_text("STAGE5_PRTREID_BACKEND", "STAGE5_IDENTITY_BACKEND").strip().lower()
    if not requested_backend or requested_backend in {"0", "none", "handcrafted", "fallback", "disabled"}:
        cache["backend"] = None
        cache["backend_kind"] = "fallback_handcrafted"
        cache["reason"] = "env_not_requesting_prtreid"
        return None

    _stage5_add_repo_root_to_syspath("STAGE5_PRTREID_REPO_ROOT")
    extractor_path = _stage5_env_text("STAGE5_PRTREID_EXTRACTOR_CALLABLE", "STAGE5_PRTREID_CALLABLE")
    builder_path = _stage5_env_text("STAGE5_PRTREID_BUILDER_CALLABLE", "STAGE5_PRTREID_BUILDER")

    if extractor_path:
        try:
            extractor_fn = _stage5_import_callable(extractor_path)
            cache["backend"] = {
                "extractor": lambda image_bgr, part_name: extractor_fn(image_bgr=image_bgr, part_name=part_name),
            }
            cache["backend_kind"] = "prtreid_callable_extractor"
            cache["reason"] = "loaded_from_callable"
            return cache["backend"]
        except Exception as exc:
            cache["backend"] = None
            cache["backend_kind"] = "fallback_handcrafted"
            cache["reason"] = f"prtreid_callable_load_failed:{type(exc).__name__}"
            return None

    if builder_path:
        try:
            builder_fn = _stage5_import_callable(builder_path)
            backend_obj = builder_fn()
            extractor = getattr(backend_obj, "extract_embedding", None) or getattr(backend_obj, "extractor", None)
            if extractor is None and callable(backend_obj):
                extractor = backend_obj
            if extractor is None:
                raise TypeError("builder_returned_no_extractor")
            cache["backend"] = {
                "extractor": lambda image_bgr, part_name: extractor(image_bgr=image_bgr, part_name=part_name),
                "object": backend_obj,
            }
            cache["backend_kind"] = "prtreid_builder_object"
            cache["reason"] = "loaded_from_builder"
            return cache["backend"]
        except Exception as exc:
            cache["backend"] = None
            cache["backend_kind"] = "fallback_handcrafted"
            cache["reason"] = f"prtreid_builder_failed:{type(exc).__name__}"
            return None

    try:
        import prtreid  # noqa: F401
    except Exception as exc:
        cache["backend"] = None
        cache["backend_kind"] = "fallback_handcrafted"
        cache["reason"] = f"prtreid_import_failed:{type(exc).__name__}"
        return None

    cache["backend"] = None
    cache["backend_kind"] = "fallback_handcrafted"
    cache["reason"] = "prtreid_package_present_but_no_extractor_configured"
    return None


def stage5_v3_identity_backend_kind() -> str:
    stage5_v3_get_learned_identity_backend()
    return str(_STAGE5_V3_LEARNED_IDENTITY_BACKEND_CACHE.get("backend_kind") or "fallback_handcrafted")


def stage5_v3_identity_backend_reason() -> str:
    stage5_v3_get_learned_identity_backend()
    return str(_STAGE5_V3_LEARNED_IDENTITY_BACKEND_CACHE.get("reason") or "unknown")


_STAGE5_LEARNED_PATCH_PRE_INITIALIZE_MEMORY = stage5_initialize_memory


def stage5_initialize_memory(
    localization: Dict[str, Any],
    fixed_template_bgr,
    cfg: Stage5Config,
) -> Dict[str, Any]:
    memory = _STAGE5_LEARNED_PATCH_PRE_INITIALIZE_MEMORY(localization, fixed_template_bgr, cfg)
    cutie_container = stage5_cutie_memory_container(memory)
    memory["cutie_runtime_name"] = STAGE5_CUTIE_RUNTIME_NAME
    memory["prtreid_runtime_name"] = STAGE5_PRTREID_RUNTIME_NAME
    cutie_container["last_bbox_xyxy"] = copy.deepcopy(localization.get("initial_target_region_xyxy") or memory.get("last_selected_bbox_xyxy"))
    return memory


_STAGE5_LEARNED_PATCH_PRE_SCORE_CANDIDATE = stage5_score_candidate


def stage5_score_candidate(
    frame_bgr,
    candidate_bbox_xyxy: Dict[str, int],
    predicted_center_xy: Dict[str, int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> Dict[str, Any]:
    pre = _STAGE5_LEARNED_PATCH_PRE_SCORE_CANDIDATE(
        frame_bgr=frame_bgr,
        candidate_bbox_xyxy=candidate_bbox_xyxy,
        predicted_center_xy=predicted_center_xy,
        memory=memory,
        cfg=cfg,
    )

    state = stage5_v3_normalize_state(memory.get("state", "visible"))
    candidate_crop_bgr = pre.get("candidate_crop_bgr")
    identity_report = stage5_v3_score_identity_pipeline(candidate_crop_bgr, memory)
    backend_kind = stage5_v3_identity_backend_kind()
    backend_reason = stage5_v3_identity_backend_reason()
    learned_backend_available = stage5_prtreid_backend_available()

    learned_reid_score = stage5_float_or_none(identity_report.get("final_identity_score")) if learned_backend_available else None
    positive_score = stage5_float_or_none(identity_report.get("positive_score")) if learned_backend_available else None
    negative_penalty = stage5_float_or_none(identity_report.get("negative_penalty")) if learned_backend_available else 0.0

    handcrafted_fallback_score = stage5_float_or_none(pre.get("legacy_identity_similarity_hint"))
    if handcrafted_fallback_score is None:
        handcrafted_fallback_score = stage5_float_or_none(pre.get("identity_similarity_hint"))

    fixed_score = stage5_float_or_none(pre.get("match_score_fixed"))
    adaptive_score = stage5_float_or_none(pre.get("match_score_adaptive"))
    motion_score = stage5_float_or_none(pre.get("motion_consistency_hint"))
    scale_score = stage5_float_or_none(pre.get("scale_consistency_hint"))
    color_score = stage5_float_or_none(pre.get("team_color_agreement"))
    boots_score = stage5_float_or_none(pre.get("boots_similarity_hint"))
    role_side_prior = stage5_float_or_none(pre.get("role_side_prior"))

    if state in STAGE5_V3_REACQUIRE_STATES or state in STAGE5_V3_OFFSCREEN_STATES or state in {"lost", "manual_relock_needed"}:
        terms = [
            (learned_reid_score, 0.62),
            (positive_score, 0.08),
            (fixed_score, 0.06),
            (adaptive_score, 0.03),
            (motion_score, 0.09),
            (scale_score, 0.04),
            (color_score, 0.04),
            (boots_score, 0.03),
            (handcrafted_fallback_score if not learned_backend_available else None, 0.11),
        ]
    elif state == "weak_visible_hold":
        terms = [
            (learned_reid_score, 0.34),
            (fixed_score, 0.10),
            (adaptive_score, 0.05),
            (motion_score, 0.18),
            (scale_score, 0.08),
            (color_score, 0.05),
            (boots_score, 0.03),
            (role_side_prior, 0.02),
            (handcrafted_fallback_score if not learned_backend_available else None, 0.15),
        ]
    else:
        terms = [
            (learned_reid_score, 0.36),
            (fixed_score, 0.10),
            (adaptive_score, 0.05),
            (motion_score, 0.20),
            (scale_score, 0.09),
            (color_score, 0.05),
            (boots_score, 0.03),
            (role_side_prior, 0.02),
            (handcrafted_fallback_score if not learned_backend_available else None, 0.10),
        ]

    composite_score = stage5_v3_feature_weighted_mean(terms)
    if composite_score is not None and negative_penalty is not None:
        composite_score = stage5_clamp01(float(composite_score) - 0.42 * float(negative_penalty))
    if composite_score is not None and (state in STAGE5_V3_REACQUIRE_STATES or state in STAGE5_V3_OFFSCREEN_STATES or state in {"lost", "manual_relock_needed"}) and not learned_backend_available:
        composite_score = min(float(composite_score), 0.64)

    pre["legacy_raw_composite_before_learned_patch"] = pre.get("composite_score")
    pre["composite_score"] = round_float(composite_score, 4) if composite_score is not None else pre.get("composite_score")
    pre["raw_composite_score_after_scoring"] = pre.get("composite_score")
    pre["learned_reid_score"] = round_float(learned_reid_score, 4) if learned_reid_score is not None else None
    pre["learned_reid_positive_score"] = round_float(positive_score, 4) if positive_score is not None else None
    pre["learned_reid_negative_penalty"] = round_float(negative_penalty, 4) if negative_penalty is not None else None
    pre["learned_reid_backend_kind"] = backend_kind
    pre["learned_reid_backend_reason"] = backend_reason
    pre["prtreid_path_used"] = bool(learned_backend_available and learned_reid_score is not None)
    pre["identity_source_mode"] = "learned_prtreid" if (learned_backend_available and learned_reid_score is not None) else "fallback_handcrafted_aux"
    pre["handcrafted_identity_fallback_score"] = round_float(handcrafted_fallback_score, 4) if handcrafted_fallback_score is not None else None
    pre["handcrafted_identity_is_fallback_only"] = True
    pre["identity_similarity_hint"] = round_float(learned_reid_score, 4) if learned_reid_score is not None else (round_float(handcrafted_fallback_score, 4) if handcrafted_fallback_score is not None else None)
    pre["appearance_similarity_hint"] = round_float(max([x for x in [fixed_score, adaptive_score, learned_reid_score, color_score, boots_score, handcrafted_fallback_score] if x is not None]), 4) if any(x is not None for x in [fixed_score, adaptive_score, learned_reid_score, color_score, boots_score, handcrafted_fallback_score]) else None
    pre["fallback_reason_if_models_unavailable"] = backend_reason if not learned_backend_available else None
    return pre


_STAGE5_LEARNED_PATCH_PRE_FUSE_CANDIDATE = stage5_v3_fuse_candidate_scores


def stage5_v3_fuse_candidate_scores(
    scored: Dict[str, Any],
    proposal: Dict[str, Any],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    verifier = stage5_v3_verify_candidate(
        scored=scored,
        proposal=proposal,
        memory=memory,
        cfg=cfg,
        predicted_center_xy=memory.get("_stage5_current_predicted_center_xy"),
        state=memory.get("state", "visible"),
    )
    state = stage5_v3_normalize_state(memory.get("state", "visible"))
    verifier_score = stage5_float_or_none(verifier.score)
    verifier_support = stage5_float_or_none(verifier.support_score)
    verifier_risk = stage5_float_or_none(verifier.risk_score)
    raw_composite = stage5_float_or_none(scored.get("composite_score"))
    cutie_score = stage5_float_or_none(proposal.get("cutie_confidence"))
    layer_a_track_score = stage5_float_or_none(proposal.get("layer_a_track_score"))
    learned_reid = stage5_float_or_none(scored.get("learned_reid_score"))
    fallback_identity = stage5_float_or_none(scored.get("handcrafted_identity_fallback_score"))

    if state in STAGE5_V3_REACQUIRE_STATES or state in STAGE5_V3_OFFSCREEN_STATES or state in {"lost", "manual_relock_needed"}:
        fused = stage5_v3_feature_weighted_mean([
            (raw_composite, 0.18),
            (verifier_support, 0.20),
            (verifier_score, 0.12),
            (learned_reid, 0.38),
            (fallback_identity if not stage5_prtreid_backend_available() else None, 0.06),
            (cutie_score if proposal.get("proposal_family") == "layer_a" else None, 0.06),
        ])
    elif state == "weak_visible_hold":
        fused = stage5_v3_feature_weighted_mean([
            (raw_composite, 0.30),
            (verifier_support, 0.20),
            (verifier_score, 0.14),
            (cutie_score or layer_a_track_score, 0.20),
            (learned_reid, 0.10),
            (fallback_identity if not stage5_prtreid_backend_available() else None, 0.06),
        ])
    else:
        fused = stage5_v3_feature_weighted_mean([
            (raw_composite, 0.30),
            (verifier_support, 0.18),
            (verifier_score, 0.14),
            (cutie_score or layer_a_track_score, 0.22),
            (learned_reid, 0.10),
            (fallback_identity if not stage5_prtreid_backend_available() else None, 0.06),
        ])

    if fused is not None and verifier_risk is not None:
        fused = stage5_clamp01(float(fused) - 0.25 * float(verifier_risk))

    label = verifier.outcome
    if label == "reject" and fused is not None:
        fused = min(float(fused), 0.32)
    elif label == "hold" and fused is not None:
        fused = min(float(fused), 0.58)
    elif label == "accept" and fused is not None:
        fused = stage5_clamp01(float(fused) + 0.03)

    return (round_float(fused, 4) if fused is not None else None), verifier_score, label


_STAGE5_LEARNED_PATCH_PRE_RANK_CANDIDATES = stage5_v3_rank_candidates


def _stage5_learned_rerank_tuple(candidate: Dict[str, Any], state: str) -> Tuple[Any, ...]:
    label = str(candidate.get("verifier_label") or candidate.get("verifier_outcome") or "reject")
    outcome_rank = {"accept": 2.0, "hold": 1.0, "reject": 0.0}.get(label, 0.0)
    family = str(candidate.get("proposal_family") or stage5_v3_candidate_family(candidate.get("proposal_source")))
    cutie_used = 1.0 if bool(candidate.get("cutie_path_used")) else 0.0
    cutie_conf = stage5_float_or_none(candidate.get("cutie_confidence"))
    learned_reid = stage5_float_or_none(candidate.get("learned_reid_score"))
    fallback_identity = stage5_float_or_none(candidate.get("handcrafted_identity_fallback_score"))
    fused = stage5_float_or_none(candidate.get("composite_score"))
    verifier_support = stage5_float_or_none(candidate.get("verifier_support_score"))
    verifier_score = stage5_float_or_none(candidate.get("verifier_score"))
    verifier_risk = stage5_float_or_none(candidate.get("verifier_risk_score"))
    motion = stage5_float_or_none(candidate.get("motion_consistency_hint"))
    source_priority = stage5_float_or_none(candidate.get("proposal_source_priority")) or 0.0
    detector_bonus = 1.0 if family == "detector" else 0.0
    layer_a_bonus = 1.0 if family == "layer_a" else 0.0

    if state in STAGE5_V3_REACQUIRE_STATES or state in STAGE5_V3_OFFSCREEN_STATES or state in {"lost", "manual_relock_needed"}:
        return (
            outcome_rank,
            detector_bonus,
            learned_reid if learned_reid is not None else (-1.0 if stage5_prtreid_backend_available() else (fallback_identity if fallback_identity is not None else -1.0)),
            verifier_support if verifier_support is not None else -1.0,
            fused if fused is not None else -1.0,
            verifier_score if verifier_score is not None else -1.0,
            -(verifier_risk if verifier_risk is not None else 1.0),
            source_priority,
            cutie_conf if cutie_conf is not None else -1.0,
            layer_a_bonus,
            motion if motion is not None else -1.0,
        )
    if state == "weak_visible_hold":
        return (
            outcome_rank,
            cutie_used,
            cutie_conf if cutie_conf is not None else -1.0,
            verifier_support if verifier_support is not None else -1.0,
            fused if fused is not None else -1.0,
            learned_reid if learned_reid is not None else (fallback_identity if fallback_identity is not None else -1.0),
            verifier_score if verifier_score is not None else -1.0,
            source_priority,
            detector_bonus,
            motion if motion is not None else -1.0,
        )
    return (
        outcome_rank,
        cutie_used,
        cutie_conf if cutie_conf is not None else -1.0,
        fused if fused is not None else -1.0,
        verifier_support if verifier_support is not None else -1.0,
        learned_reid if learned_reid is not None else (fallback_identity if fallback_identity is not None else -1.0),
        verifier_score if verifier_score is not None else -1.0,
        source_priority,
        layer_a_bonus,
        detector_bonus,
        motion if motion is not None else -1.0,
    )


def _stage5_recompute_rank_diagnostics(ranked_candidates: List[Dict[str, Any]], memory: Dict[str, Any], cfg: Stage5Config) -> None:
    if not ranked_candidates:
        return
    best = ranked_candidates[0]
    best_bbox = best.get("candidate_bbox_xyxy")
    if best_bbox is None:
        return
    best_center = bbox_center_xy(best_bbox)
    best_composite = stage5_float_or_none(best.get("composite_score"))
    second_best = stage5_float_or_none(ranked_candidates[1].get("composite_score")) if len(ranked_candidates) >= 2 else None
    best_rank_gap = (best_composite - second_best) if (best_composite is not None and second_best is not None) else None
    ref_bbox = memory.get("last_confident_bbox_xyxy") or memory.get("last_selected_bbox_xyxy") or best_bbox
    ref_diag = max(24.0, stage5_bbox_diag(ref_bbox))
    nearby_dist_threshold = ref_diag * float(cfg.dangerous_nearby_center_dist_bbox_diag)
    nearby_candidate_count = 0
    nearby_high_score_candidate_count = 0
    close_overlap_candidate_count = 0
    for other in ranked_candidates[1:]:
        other_bbox = other.get("candidate_bbox_xyxy")
        if other_bbox is None:
            continue
        other_center = bbox_center_xy(other_bbox)
        center_dist = stage5_center_distance_xy(best_center, other_center)
        iou_with_best = stage5_iou_xyxy(best_bbox, other_bbox)
        is_nearby = bool(
            (center_dist is not None and center_dist <= nearby_dist_threshold)
            or iou_with_best >= float(cfg.dangerous_overlap_iou_threshold)
        )
        if not is_nearby:
            continue
        nearby_candidate_count += 1
        if iou_with_best >= float(cfg.dangerous_overlap_iou_threshold):
            close_overlap_candidate_count += 1
        other_score = stage5_float_or_none(other.get("composite_score"))
        if best_composite is not None and other_score is not None and (best_composite - other_score) <= float(cfg.dangerous_nearby_score_delta_max):
            nearby_high_score_candidate_count += 1
    best.update({
        "proposal_count": len(ranked_candidates),
        "second_best_composite_score": round_float(second_best, 4) if second_best is not None else None,
        "best_rank_gap": round_float(best_rank_gap, 4) if best_rank_gap is not None else None,
        "nearby_candidate_count": int(nearby_candidate_count),
        "nearby_high_score_candidate_count": int(nearby_high_score_candidate_count),
        "close_overlap_candidate_count": int(close_overlap_candidate_count),
    })
    for cand in ranked_candidates:
        cand["best_rank_gap"] = best.get("best_rank_gap")
        cand["nearby_candidate_count"] = int(best.get("nearby_candidate_count", 0))
        cand["nearby_high_score_candidate_count"] = int(best.get("nearby_high_score_candidate_count", 0))
        cand["close_overlap_candidate_count"] = int(best.get("close_overlap_candidate_count", 0))



def stage5_v3_rank_candidates(
    frame_bgr,
    search_region_xyxy: Dict[str, int],
    predicted_center_xy: Dict[str, int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> List[Dict[str, Any]]:
    ranked = _STAGE5_LEARNED_PATCH_PRE_RANK_CANDIDATES(
        frame_bgr=frame_bgr,
        search_region_xyxy=search_region_xyxy,
        predicted_center_xy=predicted_center_xy,
        memory=memory,
        cfg=cfg,
    )
    state = stage5_v3_normalize_state(memory.get("state", "visible"))
    for cand in ranked:
        cand["proposal_family"] = cand.get("proposal_family") or stage5_v3_candidate_family(cand.get("proposal_source"))
        cand["cutie_path_used"] = bool(cand.get("cutie_path_used") or cand.get("proposal_source") == "cutie_memory_flow")
        cand["prtreid_path_used"] = bool(cand.get("prtreid_path_used"))
    ranked.sort(key=lambda c: _stage5_learned_rerank_tuple(c, state), reverse=True)
    _stage5_recompute_rank_diagnostics(ranked, memory, cfg)
    return ranked


_STAGE5_LEARNED_PATCH_PRE_CHOOSE_CANDIDATE = stage5_v3_choose_candidate_for_state


def stage5_v3_choose_candidate_for_state(
    ranked_candidates: List[Dict[str, Any]],
    state: str,
    memory: Dict[str, Any],
    cfg: Stage5Config,
    *,
    dangerous_flag: bool,
    ambiguity_flag: bool,
    frame_w: int,
    frame_h: int,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], str]:
    state = stage5_v3_normalize_state(state)
    top_candidate = ranked_candidates[0] if ranked_candidates else None
    if not ranked_candidates:
        return None, None, "no_ranked_candidates"

    if state in STAGE5_V3_VISIBLE_STATES:
        for cand in ranked_candidates:
            if not bool(cand.get("cutie_path_used")):
                continue
            cutie_conf = stage5_float_or_none(cand.get("cutie_confidence"))
            fused = stage5_float_or_none(cand.get("composite_score"))
            if cutie_conf is not None and fused is not None and cutie_conf >= 0.52 and fused >= max(0.52, float(cfg.strong_visible_composite_min) - 0.12) and str(cand.get("verifier_label") or "") != "reject":
                cand["state_policy_reason"] = "cutie_direct_continuity_accept"
                return cand, top_candidate, "cutie_direct_continuity_accept"

    if state == "weak_visible_hold":
        for cand in ranked_candidates:
            cutie_conf = stage5_float_or_none(cand.get("cutie_confidence"))
            fused = stage5_float_or_none(cand.get("composite_score"))
            learned = stage5_float_or_none(cand.get("learned_reid_score"))
            if bool(cand.get("cutie_path_used")) and cutie_conf is not None and fused is not None and cutie_conf >= 0.40 and fused >= 0.48 and str(cand.get("verifier_label") or "") != "reject":
                cand["state_policy_reason"] = "cutie_hold_accept"
                return cand, top_candidate, "cutie_hold_accept"
            if str(cand.get("proposal_family")) == "detector" and learned is not None and fused is not None and learned >= 0.66 and fused >= 0.58:
                cand["state_policy_reason"] = "detector_prtreid_rescue_from_hold"
                return cand, top_candidate, "detector_prtreid_rescue_from_hold"

    if state in STAGE5_V3_REACQUIRE_STATES or state in STAGE5_V3_OFFSCREEN_STATES or state in {"lost", "manual_relock_needed"}:
        if stage5_prtreid_backend_available():
            for cand in ranked_candidates:
                if str(cand.get("proposal_family")) != "detector":
                    continue
                learned = stage5_float_or_none(cand.get("learned_reid_score"))
                fused = stage5_float_or_none(cand.get("composite_score"))
                verifier_label = str(cand.get("verifier_label") or "")
                if learned is None or fused is None:
                    continue
                min_reid = max(0.60, float(cfg.relink_min_identity_confirmation) - 0.04)
                min_fused = max(0.56, float(cfg.relink_composite_min) - 0.10)
                if learned >= min_reid and fused >= min_fused and verifier_label != "reject":
                    cand["state_policy_reason"] = "prtreid_detector_restore_accept"
                    return cand, top_candidate, "prtreid_detector_restore_accept"
            return None, top_candidate, "no_prtreid_detector_candidate_passed"

        for cand in ranked_candidates:
            ok, reason = stage5_v3_candidate_passes_policy(
                cand,
                stage5_v3_build_state_policies(cfg).get(state, stage5_v3_build_state_policies(cfg)["visible"]),
                cfg,
                dangerous_flag=dangerous_flag,
                ambiguity_flag=ambiguity_flag,
                expected_edge=memory.get("offscreen_expected_edge") or stage5_v3_expected_edge_for_state(state),
                frame_w=frame_w,
                frame_h=frame_h,
            )
            cand["state_policy_reason"] = f"fallback_only:{reason}"
            if ok:
                return cand, top_candidate, f"fallback_only:{reason}"
        return None, top_candidate, f"prtreid_unavailable:{stage5_v3_identity_backend_reason()}"

    return _STAGE5_LEARNED_PATCH_PRE_CHOOSE_CANDIDATE(
        ranked_candidates,
        state,
        memory,
        cfg,
        dangerous_flag=dangerous_flag,
        ambiguity_flag=ambiguity_flag,
        frame_w=frame_w,
        frame_h=frame_h,
    )


_STAGE5_LEARNED_PATCH_PRE_MAKE_DECISION = stage5_v3_make_frame_decision


def stage5_v3_make_frame_decision(
    current_state: str,
    accepted_candidate: Optional[Dict[str, Any]],
    top_candidate: Optional[Dict[str, Any]],
    memory: Dict[str, Any],
    cfg: Stage5Config,
    *,
    dangerous_flag: bool,
    ambiguity_flag: bool,
    hard_identity_risk: bool,
    offscreen_edge: Optional[str],
) -> Stage5V3FrameDecision:
    decision = _STAGE5_LEARNED_PATCH_PRE_MAKE_DECISION(
        current_state=current_state,
        accepted_candidate=accepted_candidate,
        top_candidate=top_candidate,
        memory=memory,
        cfg=cfg,
        dangerous_flag=dangerous_flag,
        ambiguity_flag=ambiguity_flag,
        hard_identity_risk=hard_identity_risk,
        offscreen_edge=offscreen_edge,
    )
    current_state_norm = stage5_v3_normalize_state(current_state)
    in_recovery = current_state_norm in STAGE5_V3_REACQUIRE_STATES or current_state_norm in STAGE5_V3_OFFSCREEN_STATES or current_state_norm in {"lost", "manual_relock_needed"}
    if accepted_candidate is None and in_recovery:
        if stage5_prtreid_backend_available():
            decision.state_reason = f"prtreid_no_safe_candidate|{decision.state_reason}"
        else:
            decision.state_reason = f"prtreid_unavailable:{stage5_v3_identity_backend_reason()}|{decision.state_reason}"
        return decision

    if accepted_candidate is not None and in_recovery:
        learned = stage5_float_or_none(accepted_candidate.get("learned_reid_score"))
        verifier_label = str(accepted_candidate.get("verifier_label") or "")
        fused = stage5_float_or_none(accepted_candidate.get("composite_score"))
        if learned is not None and fused is not None and learned >= max(0.60, float(cfg.relink_min_identity_confirmation) - 0.04) and fused >= max(0.56, float(cfg.relink_composite_min) - 0.10) and verifier_label != "reject":
            decision.current_state = "relinked"
            decision.target_visible = True
            decision.relink_triggered = True
            decision.relink_confirmed = True
            decision.state_reason = f"prtreid_restore_confirmed|{decision.state_reason}"
        elif not stage5_prtreid_backend_available():
            decision.state_reason = f"fallback_detector_accept_without_prtreid|{decision.state_reason}"
    return decision


_STAGE5_LEARNED_PATCH_PRE_APPLY_DECISION = stage5_v3_apply_decision_to_memory


def stage5_v3_apply_decision_to_memory(
    memory: Dict[str, Any],
    decision: Stage5V3FrameDecision,
    frame_index: int,
    cfg: Stage5Config,
) -> Tuple[Optional[Dict[str, int]], Optional[Dict[str, int]], Optional[str]]:
    selected_bbox_xyxy, selected_center_xy, adaptive_block_reason = _STAGE5_LEARNED_PATCH_PRE_APPLY_DECISION(
        memory=memory,
        decision=decision,
        frame_index=frame_index,
        cfg=cfg,
    )
    frame_bgr = memory.get("_stage5_current_frame_bgr")
    if decision.target_visible and selected_bbox_xyxy is not None and frame_bgr is not None:
        accepted_candidate = decision.accepted_candidate or {}
        force_reinit = bool(decision.relink_triggered) or str(accepted_candidate.get("proposal_family") or "") != "layer_a"
        stage5_cutie_register_accepted_target(
            memory,
            frame_bgr,
            selected_bbox_xyxy,
            frame_index=int(frame_index),
            force_reinit=force_reinit,
        )
    else:
        stage5_cutie_mark_missed(memory)
    return selected_bbox_xyxy, selected_center_xy, adaptive_block_reason


_STAGE5_LEARNED_PATCH_PRE_MEMORY_SNAPSHOT = stage5_compact_memory_snapshot


def stage5_compact_memory_snapshot(memory: Dict[str, Any]) -> Dict[str, Any]:
    compact = _STAGE5_LEARNED_PATCH_PRE_MEMORY_SNAPSHOT(memory)
    cutie_container = stage5_cutie_memory_container(memory)
    compact.update({
        "cutie_runtime": STAGE5_CUTIE_RUNTIME_NAME,
        "cutie_backend_kind": stage5_cutie_backend_kind(),
        "cutie_backend_reason": stage5_cutie_backend_reason(),
        "cutie_model_available": bool(stage5_cutie_backend_available()),
        "cutie_memory_initialized": bool(cutie_container.get("initialized")),
        "cutie_last_path_used": cutie_container.get("last_path_used"),
        "cutie_last_confidence": round_float(cutie_container.get("last_confidence"), 4) if cutie_container.get("last_confidence") is not None else None,
        "cutie_last_fallback_reason": cutie_container.get("last_fallback_reason"),
        "cutie_reinit_count": int(cutie_container.get("reinit_count", 0)),
        "cutie_miss_count": int(cutie_container.get("miss_count", 0)),
        "prtreid_runtime": STAGE5_PRTREID_RUNTIME_NAME,
        "prtreid_backend_kind": stage5_v3_identity_backend_kind(),
        "prtreid_backend_reason": stage5_v3_identity_backend_reason(),
        "prtreid_model_available": bool(stage5_prtreid_backend_available()),
    })
    return compact


# Full override so the per-frame records expose Cutie/PRTReID routing explicitly and the Cutie layer sees the current frame.
def track_stage5_direction_v3(
    video_path: Path,
    frame_indices: Iterable[int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with VideoReader(video_path) as reader:
        memory['frame_width_hint'] = int(reader.width)
        memory['frame_height_hint'] = int(reader.height)
        for frame_index in list(frame_indices):
            frame = reader.read_frame(int(frame_index))
            frame_bgr = frame["frame_bgr"]
            frame_time_sec = frame.get("frame_time_sec")
            frame_h = int(frame["frame_height"])
            frame_w = int(frame["frame_width"])

            memory["_stage5_current_frame_bgr"] = frame_bgr
            memory["_stage5_current_frame_index"] = int(frame_index)

            previous_state = stage5_v3_normalize_state(memory.get("state", "visible"))
            memory["state"] = previous_state
            search_region_xyxy, predicted_center_xy = stage5_v3_build_search_region(
                frame_bgr=frame_bgr,
                memory=memory,
                cfg=cfg,
            )
            memory["_stage5_current_predicted_center_xy"] = copy.deepcopy(predicted_center_xy)
            ranked_candidates = stage5_v3_rank_candidates(
                frame_bgr=frame_bgr,
                search_region_xyxy=search_region_xyxy,
                predicted_center_xy=predicted_center_xy,
                memory=memory,
                cfg=cfg,
            )
            top_candidate = ranked_candidates[0] if ranked_candidates else None
            candidate_bbox_xyxy = top_candidate.get("candidate_bbox_xyxy") if top_candidate is not None else None
            match_score_fixed = stage5_float_or_none(top_candidate.get("match_score_fixed")) if top_candidate is not None else None
            match_score_adaptive = stage5_float_or_none(top_candidate.get("match_score_adaptive")) if top_candidate is not None else None
            raw_composite_score = stage5_float_or_none(top_candidate.get("raw_composite_score_after_scoring")) if top_candidate is not None else None
            fused_composite_score = stage5_float_or_none(top_candidate.get("composite_score")) if top_candidate is not None else None
            scale_ratio_hint = stage5_float_or_none(top_candidate.get("scale_ratio_hint")) if top_candidate is not None else None
            motion_consistency_hint = stage5_float_or_none(top_candidate.get("motion_consistency_hint")) if top_candidate is not None else None
            appearance_similarity_hint = stage5_float_or_none(top_candidate.get("appearance_similarity_hint")) if top_candidate is not None else None
            identity_similarity_hint = stage5_float_or_none(top_candidate.get("identity_similarity_hint")) if top_candidate is not None else None
            learned_reid_score = stage5_float_or_none(top_candidate.get("learned_reid_score")) if top_candidate is not None else None
            team_color_agreement = stage5_float_or_none(top_candidate.get("team_color_agreement")) if top_candidate is not None else None
            role_side_prior = stage5_float_or_none(top_candidate.get("role_side_prior")) if top_candidate is not None else None
            boots_similarity_hint = stage5_float_or_none(top_candidate.get("boots_similarity_hint")) if top_candidate is not None else None
            verifier_score = stage5_float_or_none(top_candidate.get("verifier_score")) if top_candidate is not None else None
            verifier_label = top_candidate.get("verifier_label") if top_candidate is not None else None
            proposal_source = top_candidate.get("proposal_source") if top_candidate is not None else None
            proposal_layer = top_candidate.get("proposal_layer") if top_candidate is not None else None
            proposal_generator = top_candidate.get("proposal_generator") if top_candidate is not None else None
            proposal_variant = top_candidate.get("proposal_variant") if top_candidate is not None else None
            proposal_region_kind = top_candidate.get("proposal_region_kind") if top_candidate is not None else None
            proposal_source_priority = stage5_float_or_none(top_candidate.get("proposal_source_priority")) if top_candidate is not None else None
            proposal_alias_sources = list(top_candidate.get("proposal_alias_sources", [])) if top_candidate is not None else []
            proposal_merge_count = int(top_candidate.get("proposal_merge_count", 1)) if top_candidate is not None else 0
            layer_a_track_score = stage5_float_or_none(top_candidate.get("layer_a_track_score")) if top_candidate is not None else None
            layer_a_point_count = int(top_candidate.get("layer_a_point_count", 0)) if top_candidate is not None and top_candidate.get("layer_a_point_count") is not None else 0
            best_rank_gap = stage5_float_or_none(top_candidate.get("best_rank_gap")) if top_candidate is not None else None
            nearby_candidate_count = int(top_candidate.get("nearby_candidate_count", 0)) if top_candidate is not None else 0
            nearby_high_score_candidate_count = int(top_candidate.get("nearby_high_score_candidate_count", 0)) if top_candidate is not None else 0
            close_overlap_candidate_count = int(top_candidate.get("close_overlap_candidate_count", 0)) if top_candidate is not None else 0

            drift_diag = stage5_build_drift_diagnostics(
                memory=memory,
                cfg=cfg,
                bbox_xyxy=candidate_bbox_xyxy,
                match_score_fixed=match_score_fixed,
                match_score_adaptive=match_score_adaptive,
                identity_similarity_hint=identity_similarity_hint,
                composite_score=fused_composite_score,
                scale_ratio_hint=scale_ratio_hint,
                motion_consistency_hint=motion_consistency_hint,
                nearby_candidate_count=nearby_candidate_count,
                nearby_high_score_candidate_count=nearby_high_score_candidate_count,
                close_overlap_candidate_count=close_overlap_candidate_count,
                best_rank_gap=best_rank_gap,
            )

            dangerous_flag = bool(drift_diag.get("dangerous_scene"))
            hard_identity_risk = bool(drift_diag.get("hard_identity_risk"))
            ambiguity_flag = bool(drift_diag.get("identity_ambiguity")) or bool(hard_identity_risk)
            if best_rank_gap is not None and float(best_rank_gap) <= float(cfg.dangerous_rank_gap_max) and nearby_candidate_count > 0:
                ambiguity_flag = True
            offscreen_edge = stage5_infer_offscreen_edge(memory, frame_w=frame_w, frame_h=frame_h)

            update_policy_counters(
                memory,
                dangerous_scene=bool(dangerous_flag or ambiguity_flag),
                hard_identity_risk=hard_identity_risk,
                offscreen_edge=offscreen_edge,
            )

            accepted_candidate, top_candidate, selection_reason = stage5_v3_choose_candidate_for_state(
                ranked_candidates,
                previous_state,
                memory,
                cfg,
                dangerous_flag=dangerous_flag,
                ambiguity_flag=ambiguity_flag,
                frame_w=frame_w,
                frame_h=frame_h,
            )

            decision = stage5_v3_make_frame_decision(
                previous_state,
                accepted_candidate,
                top_candidate,
                memory,
                cfg,
                dangerous_flag=dangerous_flag,
                ambiguity_flag=ambiguity_flag,
                hard_identity_risk=hard_identity_risk,
                offscreen_edge=offscreen_edge,
            )
            selected_bbox_xyxy, selected_center_xy, adaptive_update_block_reason = stage5_v3_apply_decision_to_memory(
                memory,
                decision,
                frame_index=int(frame_index),
                cfg=cfg,
            )

            tracking_method = (
                f"{STAGE5_V3_RUNTIME_NAME}:{decision.current_state}:{proposal_source or 'no_candidate'}"
                if top_candidate is not None else f"{STAGE5_V3_RUNTIME_NAME}:{decision.current_state}:no_candidate"
            )
            snapshot = stage5_compact_memory_snapshot(memory)
            record = {
                "frame_index": int(frame_index),
                "frame_time_sec": round_float(frame_time_sec, 4),
                "state": decision.current_state,
                "previous_state": decision.previous_state,
                "current_state": decision.current_state,
                "state_reason": decision.state_reason,
                "target_visible": bool(decision.target_visible),
                "tracking_confidence_hint": round_float(memory.get("time_decayed_certainty"), 4),
                "tracking_method": tracking_method,
                "match_score_fixed": round_float(match_score_fixed, 4) if match_score_fixed is not None else None,
                "match_score_adaptive": round_float(match_score_adaptive, 4) if match_score_adaptive is not None else None,
                "raw_composite_score": round_float(raw_composite_score, 4) if raw_composite_score is not None else None,
                "danger_penalty": 0.0,
                "composite_score": round_float(fused_composite_score, 4) if fused_composite_score is not None else None,
                "candidate_bbox_xyxy": candidate_bbox_xyxy,
                "selected_target_bbox_xyxy": selected_bbox_xyxy if decision.target_visible else None,
                "search_region_xyxy": search_region_xyxy,
                "predicted_center_xy": predicted_center_xy,
                "selected_center_xy": selected_center_xy,
                "scale_ratio_hint": round_float(scale_ratio_hint, 4) if scale_ratio_hint is not None else None,
                "motion_consistency_hint": round_float(motion_consistency_hint, 4) if motion_consistency_hint is not None else None,
                "appearance_similarity_hint": round_float(appearance_similarity_hint, 4) if appearance_similarity_hint is not None else None,
                "identity_similarity_hint": round_float(identity_similarity_hint, 4) if identity_similarity_hint is not None else None,
                "learned_reid_score": round_float(learned_reid_score, 4) if learned_reid_score is not None else None,
                "team_color_agreement": round_float(team_color_agreement, 4) if team_color_agreement is not None else None,
                "role_side_prior": round_float(role_side_prior, 4) if role_side_prior is not None else None,
                "boots_similarity_hint": round_float(boots_similarity_hint, 4) if boots_similarity_hint is not None else None,
                "verifier_score": round_float(verifier_score, 4) if verifier_score is not None else None,
                "verifier_label": verifier_label,
                "proposal_source": proposal_source,
                "proposal_layer": proposal_layer,
                "proposal_generator": proposal_generator,
                "proposal_variant": proposal_variant,
                "proposal_region_kind": proposal_region_kind,
                "proposal_source_priority": round_float(proposal_source_priority, 4) if proposal_source_priority is not None else None,
                "proposal_alias_sources": proposal_alias_sources,
                "proposal_merge_count": proposal_merge_count,
                "layer_a_track_score": round_float(layer_a_track_score, 4) if layer_a_track_score is not None else None,
                "layer_a_point_count": layer_a_point_count,
                "best_rank_gap": drift_diag.get("best_rank_gap"),
                "drift_signal": bool(drift_diag.get("drift_signal")),
                "dangerous_scene": bool(dangerous_flag),
                "dangerous_overlap": bool(drift_diag.get("dangerous_overlap")),
                "identity_ambiguity": bool(ambiguity_flag),
                "goalmouth_crowding": bool(drift_diag.get("goalmouth_crowding")),
                "bbox_collapse": bool(drift_diag.get("bbox_collapse")),
                "hard_identity_risk": bool(hard_identity_risk),
                "adaptive_update_allowed": bool(decision.update_allowed),
                "adaptive_update_block_reason": adaptive_update_block_reason,
                "ambiguity_hold_count": int(memory.get("ambiguity_hold_count", 0)),
                "hard_identity_risk_count": int(memory.get("hard_identity_risk_count", 0)),
                "offscreen_edge_consistency_count": int(memory.get("offscreen_edge_consistency_count", 0)),
                "bbox_area_ratio_vs_recent_confident": drift_diag.get("bbox_area_ratio_vs_recent_confident"),
                "bbox_aspect_ratio_vs_recent_confident": drift_diag.get("bbox_aspect_ratio_vs_recent_confident"),
                "nearby_candidate_count": nearby_candidate_count,
                "nearby_high_score_candidate_count": nearby_high_score_candidate_count,
                "close_overlap_candidate_count": close_overlap_candidate_count,
                "relink_triggered": bool(decision.relink_triggered),
                "relink_confirmed": bool(decision.relink_confirmed),
                "local_mode_active": bool(memory.get("local_mode_active", False)),
                "offscreen_expected_edge": memory.get("offscreen_expected_edge"),
                "memory_snapshot_compact": snapshot,
                "notes_or_reason": selection_reason,
                "dangerous_flag": bool(decision.dangerous_flag),
                "ambiguity_flag": bool(decision.ambiguity_flag),
                "offscreen_flag": bool(decision.offscreen_flag),
                "update_allowed": bool(decision.update_allowed),
                "state_machine_runtime": STAGE5_V3_RUNTIME_NAME,
                "cutie_path_used": bool(top_candidate.get("cutie_path_used")) if top_candidate is not None else False,
                "cutie_confidence": round_float(top_candidate.get("cutie_confidence"), 4) if top_candidate is not None and top_candidate.get("cutie_confidence") is not None else None,
                "cutie_backend_kind": (top_candidate.get("cutie_backend_kind") if top_candidate is not None else None) or snapshot.get("cutie_backend_kind"),
                "cutie_backend_reason": (top_candidate.get("cutie_backend_reason") if top_candidate is not None else None) or snapshot.get("cutie_backend_reason"),
                "prtreid_path_used": bool(top_candidate.get("prtreid_path_used")) if top_candidate is not None else False,
                "prtreid_backend_kind": (top_candidate.get("learned_reid_backend_kind") if top_candidate is not None else None) or snapshot.get("prtreid_backend_kind"),
                "prtreid_backend_reason": (top_candidate.get("learned_reid_backend_reason") if top_candidate is not None else None) or snapshot.get("prtreid_backend_reason"),
                "handcrafted_identity_fallback_score": round_float(top_candidate.get("handcrafted_identity_fallback_score"), 4) if top_candidate is not None and top_candidate.get("handcrafted_identity_fallback_score") is not None else None,
                "identity_source_mode": top_candidate.get("identity_source_mode") if top_candidate is not None else None,
                "fallback_reason_if_models_unavailable": top_candidate.get("fallback_reason_if_models_unavailable") if top_candidate is not None else snapshot.get("prtreid_backend_reason"),
            }
            records.append(record)

            memory.pop("_stage5_current_predicted_center_xy", None)
            memory.pop("_stage5_current_frame_bgr", None)
            memory.pop("_stage5_current_frame_index", None)
        memory.pop('frame_width_hint', None)
        memory.pop('frame_height_hint', None)
    return records


_STAGE5_LEARNED_PATCH_PRE_BUILD_TIMELINE = build_stage5_timeline_object_v3


def build_stage5_timeline_object_v3(
    stage5_inputs: Dict[str, Any],
    video_metadata: Dict[str, Any],
    processing_plan: Dict[str, Any],
    records: List[Dict[str, Any]],
    warm_start_info: Dict[str, Any],
    cfg: Stage5Config,
) -> Dict[str, Any]:
    timeline = _STAGE5_LEARNED_PATCH_PRE_BUILD_TIMELINE(
        stage5_inputs=stage5_inputs,
        video_metadata=video_metadata,
        processing_plan=processing_plan,
        records=records,
        warm_start_info=warm_start_info,
        cfg=cfg,
    )
    summary = timeline.get("summary", {})
    summary.update({
        "cutie_runtime": STAGE5_CUTIE_RUNTIME_NAME,
        "cutie_backend_kind": stage5_cutie_backend_kind(),
        "cutie_backend_reason": stage5_cutie_backend_reason(),
        "cutie_path_used_frame_count": int(sum(1 for r in records if r.get("cutie_path_used"))),
        "prtreid_runtime": STAGE5_PRTREID_RUNTIME_NAME,
        "prtreid_backend_kind": stage5_v3_identity_backend_kind(),
        "prtreid_backend_reason": stage5_v3_identity_backend_reason(),
        "prtreid_path_used_frame_count": int(sum(1 for r in records if r.get("prtreid_path_used"))),
        "learned_reid_scored_frame_count": int(sum(1 for r in records if r.get("learned_reid_score") is not None)),
        "handcrafted_fallback_frame_count": int(sum(1 for r in records if r.get("identity_source_mode") == "fallback_handcrafted_aux")),
    })
    timeline["summary"] = summary
    timeline["cutie_runtime"] = STAGE5_CUTIE_RUNTIME_NAME
    timeline["prtreid_runtime"] = STAGE5_PRTREID_RUNTIME_NAME
    return timeline


_PRE_STAGE5_LEARNED_PATCH_RUN_RUNTIME = run_stage_5_v3_runtime


def run_stage_5_v3_runtime(cfg: Stage5Config, stage5_inputs: Dict[str, Any], stage5_paths: Dict[str, Any]) -> Dict[str, Any]:
    outputs = _PRE_STAGE5_LEARNED_PATCH_RUN_RUNTIME(cfg, stage5_inputs, stage5_paths)
    manifest = outputs.get("stage5_manifest") or {}
    timeline = manifest.get("timeline") or {}
    summary = timeline.get("summary") or {}
    runtime_status = {
        "cutie_runtime": STAGE5_CUTIE_RUNTIME_NAME,
        "cutie_backend_kind": stage5_cutie_backend_kind(),
        "cutie_backend_reason": stage5_cutie_backend_reason(),
        "cutie_model_available": bool(stage5_cutie_backend_available()),
        "prtreid_runtime": STAGE5_PRTREID_RUNTIME_NAME,
        "prtreid_backend_kind": stage5_v3_identity_backend_kind(),
        "prtreid_backend_reason": stage5_v3_identity_backend_reason(),
        "prtreid_model_available": bool(stage5_prtreid_backend_available()),
        "handcrafted_identity_role": "fallback_only_auxiliary",
    }
    summary.update(runtime_status)
    timeline["summary"] = summary
    timeline["runtime_status"] = runtime_status
    manifest["timeline"] = timeline
    manifest["runtime_status"] = runtime_status
    outputs["stage5_manifest"] = manifest
    outputs["stage5_runtime_status"] = runtime_status
    try:
        save_json(manifest, stage5_paths["stage5_manifest_json"])
    except Exception:
        pass
    return outputs


def run_stage_5_v3(cfg: Stage5Config, stage5_inputs: Dict[str, Any], stage5_paths: Dict[str, Any]) -> Dict[str, Any]:
    return run_stage_5_v3_runtime(cfg, stage5_inputs, stage5_paths)



# ===== LEARNED STAGE5 PATCH: SAM2 MEMORY + PRTREID RESTORATION =====

STAGE5_SAM2_RUNTIME_NAME = "stage5_sam2_memory_layer"

_STAGE5_SAM2_BACKEND_CACHE: Dict[str, Any] = {
    "tried": False,
    "backend": None,
    "backend_kind": "unavailable",
    "reason": "not_attempted",
}


def stage5_sam2_get_backend() -> Optional[Dict[str, Any]]:
    cache = _STAGE5_SAM2_BACKEND_CACHE
    if cache["tried"]:
        return cache["backend"]

    cache["tried"] = True
    requested = _stage5_env_text("STAGE5_SAM2_BACKEND").strip().lower()
    if not requested or requested in {"0", "none", "off", "disabled"}:
        cache["backend"] = None
        cache["backend_kind"] = "unavailable"
        cache["reason"] = "env_not_requesting_sam2"
        return None

    _stage5_add_repo_root_to_syspath("STAGE5_SAM2_REPO_ROOT")
    callable_path = _stage5_env_text("STAGE5_SAM2_CALLABLE", "STAGE5_SAM2_TRACKER_CALLABLE")
    if callable_path:
        try:
            tracker_builder = _stage5_import_callable(callable_path)
            tracker_obj = tracker_builder()
            cache["backend"] = {"kind": "sam2_callable", "tracker": tracker_obj}
            cache["backend_kind"] = "sam2_callable"
            cache["reason"] = "loaded_from_callable"
            return cache["backend"]
        except Exception as exc:
            cache["backend"] = None
            cache["backend_kind"] = "unavailable"
            cache["reason"] = f"sam2_callable_load_failed:{type(exc).__name__}"
            return None

    if requested not in {"auto", "sam2", "official", "hf", "default"}:
        cache["backend"] = None
        cache["backend_kind"] = "unavailable"
        cache["reason"] = f"unsupported_sam2_backend:{requested}"
        return None

    try:
        import torch
    except Exception as exc:
        cache["backend"] = None
        cache["backend_kind"] = "unavailable"
        cache["reason"] = f"sam2_torch_import_failed:{type(exc).__name__}"
        return None

    hf_model_id = _stage5_env_text("STAGE5_SAM2_HF_MODEL", "STAGE5_SAM2_MODEL_ID")
    model_cfg = _stage5_env_text("STAGE5_SAM2_MODEL_CFG")
    checkpoint = _stage5_env_text("STAGE5_SAM2_CHECKPOINT")

    try:
        if hf_model_id:
            from sam2.sam2_video_predictor import SAM2VideoPredictor

            def _factory():
                return SAM2VideoPredictor.from_pretrained(hf_model_id)

            cache["backend"] = {
                "kind": "sam2_hf_video_predictor",
                "torch": torch,
                "predictor_factory": _factory,
                "hf_model_id": hf_model_id,
                "buffer_frames": max(2, int(_stage5_env_text("STAGE5_SAM2_BUFFER_FRAMES") or "6")),
            }
            cache["backend_kind"] = "sam2_hf_video_predictor"
            cache["reason"] = "loaded_from_hf"
            return cache["backend"]

        from sam2.build_sam import build_sam2_video_predictor
        if not model_cfg or not checkpoint:
            cache["backend"] = None
            cache["backend_kind"] = "unavailable"
            cache["reason"] = "sam2_requires_model_cfg_and_checkpoint"
            return None

        def _factory():
            return build_sam2_video_predictor(model_cfg, checkpoint)

        cache["backend"] = {
            "kind": "sam2_official_video_predictor",
            "torch": torch,
            "predictor_factory": _factory,
            "model_cfg": model_cfg,
            "checkpoint": checkpoint,
            "buffer_frames": max(2, int(_stage5_env_text("STAGE5_SAM2_BUFFER_FRAMES") or "6")),
        }
        cache["backend_kind"] = "sam2_official_video_predictor"
        cache["reason"] = "loaded_official_repo"
        return cache["backend"]
    except Exception as exc:
        cache["backend"] = None
        cache["backend_kind"] = "unavailable"
        cache["reason"] = f"sam2_import_or_init_failed:{type(exc).__name__}"
        return None


def stage5_sam2_backend_kind() -> str:
    stage5_sam2_get_backend()
    return str(_STAGE5_SAM2_BACKEND_CACHE.get("backend_kind") or "unavailable")


def stage5_sam2_backend_reason() -> str:
    stage5_sam2_get_backend()
    return str(_STAGE5_SAM2_BACKEND_CACHE.get("reason") or "unknown")


def stage5_sam2_backend_available() -> bool:
    return stage5_sam2_get_backend() is not None


def stage5_sam2_memory_container(memory: Dict[str, Any]) -> Dict[str, Any]:
    backend = stage5_sam2_get_backend()
    buffer_frames = int((backend or {}).get("buffer_frames") or max(2, int(_stage5_env_text("STAGE5_SAM2_BUFFER_FRAMES") or "6")))
    container = memory.setdefault("sam2_memory_runtime", {
        "runtime_name": STAGE5_SAM2_RUNTIME_NAME,
        "backend_kind": stage5_sam2_backend_kind(),
        "backend_reason": stage5_sam2_backend_reason(),
        "initialized": False,
        "tracker": None,
        "frame_buffer": [],
        "buffer_frames": buffer_frames,
        "anchor_bbox_xyxy": None,
        "last_bbox_xyxy": None,
        "last_mask_bbox_xyxy": None,
        "last_confidence": None,
        "last_path_used": None,
        "last_fallback_reason": None,
        "last_frame_index": None,
        "reinit_count": 0,
        "miss_count": 0,
        "temp_dir": None,
    })
    container["runtime_name"] = STAGE5_SAM2_RUNTIME_NAME
    container["backend_kind"] = stage5_sam2_backend_kind()
    container["backend_reason"] = stage5_sam2_backend_reason()
    container["buffer_frames"] = int(container.get("buffer_frames") or buffer_frames)
    return container


def _stage5_cleanup_temp_dir(path_str: Optional[str]) -> None:
    if not path_str:
        return
    try:
        shutil.rmtree(path_str, ignore_errors=True)
    except Exception:
        pass


def _stage5_sam2_prepare_clip_dir(container: Dict[str, Any]) -> Optional[Path]:
    frames = list(container.get("frame_buffer") or [])
    if not frames:
        return None
    import tempfile
    old_dir = container.get("temp_dir")
    _stage5_cleanup_temp_dir(old_dir)
    clip_dir = Path(tempfile.mkdtemp(prefix="stage5_sam2_clip_"))
    for idx, item in enumerate(frames):
        frame_bgr = item.get("frame_bgr")
        if frame_bgr is None:
            continue
        out_path = clip_dir / f"{idx:06d}.jpg"
        cv2.imwrite(str(out_path), frame_bgr)
    container["temp_dir"] = str(clip_dir)
    return clip_dir


def _stage5_sam2_append_frame(container: Dict[str, Any], frame_bgr, frame_index: Optional[int]) -> None:
    if frame_bgr is None:
        return
    frames = list(container.get("frame_buffer") or [])
    frames.append({
        "frame_index": int(frame_index) if frame_index is not None else None,
        "frame_bgr": frame_bgr.copy(),
    })
    keep = max(2, int(container.get("buffer_frames") or 6))
    if len(frames) > keep:
        frames = frames[-keep:]
    container["frame_buffer"] = frames
    container["last_frame_index"] = int(frame_index) if frame_index is not None else container.get("last_frame_index")


def stage5_sam2_register_accepted_target(
    memory: Dict[str, Any],
    frame_bgr,
    bbox_xyxy: Optional[Dict[str, int]],
    *,
    frame_index: Optional[int] = None,
    force_reinit: bool = False,
) -> None:
    container = stage5_sam2_memory_container(memory)
    backend = stage5_sam2_get_backend()
    container["last_bbox_xyxy"] = copy.deepcopy(bbox_xyxy)
    container["anchor_bbox_xyxy"] = copy.deepcopy(bbox_xyxy)
    container["last_frame_index"] = int(frame_index) if frame_index is not None else container.get("last_frame_index")
    container["last_path_used"] = "accepted_target"

    if backend is None or bbox_xyxy is None or frame_bgr is None:
        container["initialized"] = False if backend is None else container.get("initialized", False)
        container["last_fallback_reason"] = stage5_sam2_backend_reason() if backend is None else container.get("last_fallback_reason")
        return

    if backend.get("kind") == "sam2_callable":
        tracker = backend.get("tracker")
        if tracker is None:
            container["initialized"] = False
            container["last_fallback_reason"] = "sam2_tracker_missing"
            return
        try:
            if hasattr(tracker, "initialize"):
                tracker.initialize(frame_bgr=frame_bgr, bbox_xyxy=copy.deepcopy(bbox_xyxy), frame_index=frame_index)
            elif callable(tracker):
                tracker(frame_bgr=frame_bgr, bbox_xyxy=copy.deepcopy(bbox_xyxy), frame_index=frame_index, mode="initialize")
            container["tracker"] = tracker
            container["initialized"] = True
            container["frame_buffer"] = [{"frame_index": int(frame_index) if frame_index is not None else None, "frame_bgr": frame_bgr.copy()}]
            container["last_mask_bbox_xyxy"] = copy.deepcopy(bbox_xyxy)
            container["last_confidence"] = 1.0
            container["reinit_count"] = int(container.get("reinit_count", 0)) + 1
            container["last_fallback_reason"] = None
            return
        except Exception as exc:
            container["initialized"] = False
            container["last_fallback_reason"] = f"sam2_callable_init_failed:{type(exc).__name__}"
            return

    if force_reinit or not container.get("initialized"):
        container["frame_buffer"] = []
    _stage5_sam2_append_frame(container, frame_bgr, frame_index)
    container["initialized"] = True
    container["last_mask_bbox_xyxy"] = copy.deepcopy(bbox_xyxy)
    container["last_confidence"] = 1.0
    container["reinit_count"] = int(container.get("reinit_count", 0)) + 1
    container["last_fallback_reason"] = None


def _stage5_sam2_call_add_box(predictor, inference_state, frame_idx: int, obj_id: int, box_xyxy: Dict[str, int]):
    box = np.array([float(box_xyxy["x1"]), float(box_xyxy["y1"]), float(box_xyxy["x2"]), float(box_xyxy["y2"])], dtype=np.float32)
    attempts = [
        dict(inference_state=inference_state, frame_idx=frame_idx, obj_id=obj_id, points=None, labels=None, box=box),
        dict(state=inference_state, frame_idx=frame_idx, obj_id=obj_id, points=None, labels=None, box=box),
    ]
    last_exc = None
    for kwargs in attempts:
        try:
            return predictor.add_new_points_or_box(**kwargs)
        except TypeError as exc:
            last_exc = exc
            continue
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("sam2_add_box_failed")


def stage5_sam2_step(memory: Dict[str, Any], frame_bgr, *, frame_index: Optional[int] = None) -> Optional[Dict[str, Any]]:
    container = stage5_sam2_memory_container(memory)
    backend = stage5_sam2_get_backend()
    ref_bbox = memory.get("last_selected_bbox_xyxy") or memory.get("last_confident_bbox_xyxy") or container.get("anchor_bbox_xyxy") or container.get("last_bbox_xyxy")
    if backend is None or frame_bgr is None or ref_bbox is None:
        container["last_fallback_reason"] = stage5_sam2_backend_reason() if backend is None else "missing_frame_or_reference_bbox"
        return None

    if backend.get("kind") == "sam2_callable":
        tracker = container.get("tracker") or backend.get("tracker")
        if tracker is None:
            container["last_fallback_reason"] = "sam2_tracker_missing"
            return None
        if not container.get("initialized"):
            stage5_sam2_register_accepted_target(memory, frame_bgr, ref_bbox, frame_index=frame_index, force_reinit=True)
            if not container.get("initialized"):
                return None
        try:
            if hasattr(tracker, "step"):
                out = tracker.step(frame_bgr=frame_bgr, frame_index=frame_index, ref_bbox_xyxy=copy.deepcopy(ref_bbox))
            else:
                out = tracker(frame_bgr=frame_bgr, frame_index=frame_index, ref_bbox_xyxy=copy.deepcopy(ref_bbox), mode="step")
            frame_h, frame_w = frame_bgr.shape[:2]
            bbox_xyxy = out.get("bbox_xyxy") or out.get("candidate_bbox_xyxy")
            bbox_xyxy = make_valid_bbox_xyxy_or_none(
                x1=int(bbox_xyxy["x1"]), y1=int(bbox_xyxy["y1"]), x2=int(bbox_xyxy["x2"]), y2=int(bbox_xyxy["y2"]), image_w=frame_w, image_h=frame_h,
            ) if bbox_xyxy is not None else None
            if bbox_xyxy is None:
                container["last_fallback_reason"] = "sam2_callable_returned_no_bbox"
                return None
            conf = stage5_clamp01(float(out.get("confidence", out.get("score", 0.72))))
            container["last_bbox_xyxy"] = copy.deepcopy(bbox_xyxy)
            container["last_mask_bbox_xyxy"] = copy.deepcopy(bbox_xyxy)
            container["last_confidence"] = conf
            container["last_frame_index"] = int(frame_index) if frame_index is not None else container.get("last_frame_index")
            container["last_path_used"] = "sam2_step"
            container["last_fallback_reason"] = None
            return {
                "proposal_source": "sam2_memory_flow",
                "candidate_bbox_xyxy": bbox_xyxy,
                "candidate_center_xy": bbox_center_xy(bbox_xyxy),
                "proposal_raw_match_score": round_float(conf, 4),
                "layer_a_track_score": round_float(conf, 4),
                "layer_a_point_count": None,
                "sam2_path_used": True,
                "sam2_confidence": round_float(conf, 4),
                "sam2_backend_kind": stage5_sam2_backend_kind(),
                "sam2_backend_reason": stage5_sam2_backend_reason(),
            }
        except Exception as exc:
            container["last_fallback_reason"] = f"sam2_callable_step_failed:{type(exc).__name__}"
            return None

    if not container.get("initialized"):
        stage5_sam2_register_accepted_target(memory, frame_bgr, ref_bbox, frame_index=frame_index, force_reinit=True)
        if not container.get("initialized"):
            return None
    _stage5_sam2_append_frame(container, frame_bgr, frame_index)
    clip_dir = _stage5_sam2_prepare_clip_dir(container)
    if clip_dir is None:
        container["last_fallback_reason"] = "sam2_clip_dir_prepare_failed"
        return None

    predictor = None
    try:
        torch = backend["torch"]
        predictor = backend["predictor_factory"]()
        try:
            inference_state = predictor.init_state(video_path=str(clip_dir))
        except TypeError:
            inference_state = predictor.init_state(str(clip_dir))
        if hasattr(predictor, "reset_state"):
            try:
                predictor.reset_state(inference_state)
            except Exception:
                pass
        anchor_idx = 0
        anchor_bbox = container.get("anchor_bbox_xyxy") or ref_bbox
        _stage5_sam2_call_add_box(predictor, inference_state, anchor_idx, 1, anchor_bbox)
        target_frame_idx = len(container.get("frame_buffer") or []) - 1
        last_logits = None
        last_out_obj_ids = None
        from contextlib import nullcontext as _stage5_nullcontext
        ctx = torch.inference_mode() if hasattr(torch, "inference_mode") else _stage5_nullcontext()
        with ctx:
            for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
                out_idx = int(out_frame_idx)
                if out_idx != target_frame_idx:
                    continue
                last_out_obj_ids = out_obj_ids
                if out_mask_logits is None:
                    continue
                if hasattr(out_mask_logits, "shape") and len(out_mask_logits) >= 1:
                    select_idx = 0
                    try:
                        if out_obj_ids is not None:
                            obj_list = [int(x) for x in list(out_obj_ids)]
                            if 1 in obj_list:
                                select_idx = obj_list.index(1)
                    except Exception:
                        select_idx = 0
                    last_logits = out_mask_logits[select_idx]
                else:
                    last_logits = out_mask_logits
        if last_logits is None:
            container["miss_count"] = int(container.get("miss_count", 0)) + 1
            container["last_fallback_reason"] = "sam2_no_mask_logits_for_target_frame"
            return None
        if hasattr(last_logits, "detach"):
            logits_cpu = last_logits.detach().cpu()
            mask_np = (logits_cpu > 0.0).numpy().astype(np.uint8)
            try:
                conf = float(torch.sigmoid(logits_cpu).max().item())
            except Exception:
                conf = 0.72
        else:
            logits_np = np.asarray(last_logits)
            mask_np = (logits_np > 0.0).astype(np.uint8)
            conf = 0.72
        mask_np = np.squeeze(mask_np)
        frame_h, frame_w = frame_bgr.shape[:2]
        bbox_xyxy = _stage5_bbox_from_binary_mask(mask_np, frame_w, frame_h)
        if bbox_xyxy is None:
            container["miss_count"] = int(container.get("miss_count", 0)) + 1
            container["last_fallback_reason"] = "sam2_mask_empty"
            return None
        conf = stage5_clamp01(conf)
        container["last_bbox_xyxy"] = copy.deepcopy(bbox_xyxy)
        container["last_mask_bbox_xyxy"] = copy.deepcopy(bbox_xyxy)
        container["last_confidence"] = conf
        container["last_frame_index"] = int(frame_index) if frame_index is not None else container.get("last_frame_index")
        container["last_path_used"] = "sam2_step"
        container["last_fallback_reason"] = None
        return {
            "proposal_source": "sam2_memory_flow",
            "candidate_bbox_xyxy": bbox_xyxy,
            "candidate_center_xy": bbox_center_xy(bbox_xyxy),
            "proposal_raw_match_score": round_float(conf, 4),
            "layer_a_track_score": round_float(conf, 4),
            "layer_a_point_count": None,
            "sam2_path_used": True,
            "sam2_confidence": round_float(conf, 4),
            "sam2_backend_kind": stage5_sam2_backend_kind(),
            "sam2_backend_reason": stage5_sam2_backend_reason(),
        }
    except Exception as exc:
        container["miss_count"] = int(container.get("miss_count", 0)) + 1
        container["last_fallback_reason"] = f"sam2_step_failed:{type(exc).__name__}"
        return None
    finally:
        _stage5_cleanup_temp_dir(container.get("temp_dir"))
        container["temp_dir"] = None


def stage5_sam2_mark_missed(memory: Dict[str, Any]) -> None:
    container = stage5_sam2_memory_container(memory)
    container["miss_count"] = int(container.get("miss_count", 0)) + 1
    if container.get("miss_count", 0) >= 3 and stage5_sam2_backend_available():
        container["initialized"] = False
        container["frame_buffer"] = []
        _stage5_cleanup_temp_dir(container.get("temp_dir"))
        container["temp_dir"] = None


_STAGE5_SAM2_PRE_LAYER_A_MEMORY_PROPOSAL = stage5_layer_a_memory_proposal


def stage5_layer_a_memory_proposal(
    frame_bgr,
    memory: Dict[str, Any],
    cfg: Stage5Config,
    patch_cfg: Stage5LayeredPatchConfig = DEFAULT_STAGE5_LAYERED_PATCH_CFG,
) -> Optional[Dict[str, Any]]:
    frame_index = memory.get("_stage5_current_frame_index")
    sam2_prop = stage5_sam2_step(memory, frame_bgr, frame_index=frame_index)
    if sam2_prop is not None:
        return sam2_prop
    legacy_prop = _STAGE5_LEARNED_PATCH_PRE_LAYER_A_MEMORY_PROPOSAL(frame_bgr=frame_bgr, memory=memory, cfg=cfg, patch_cfg=patch_cfg)
    if legacy_prop is not None:
        legacy_prop = dict(legacy_prop)
        legacy_prop.setdefault("sam2_path_used", False)
        legacy_prop.setdefault("sam2_confidence", None)
        legacy_prop.setdefault("sam2_backend_kind", stage5_sam2_backend_kind())
        legacy_prop.setdefault("sam2_backend_reason", stage5_sam2_backend_reason())
        legacy_prop.setdefault("sam2_fallback_reason", stage5_sam2_memory_container(memory).get("last_fallback_reason") or stage5_sam2_backend_reason())
        legacy_prop["cutie_path_used"] = False
    return legacy_prop


_STAGE5_SAM2_PRE_CANDIDATE_FAMILY = stage5_v3_candidate_family


def stage5_v3_candidate_family(proposal_source: Optional[str]) -> str:
    src = str(proposal_source or "").strip().lower()
    if src == "sam2_memory_flow":
        return "layer_a"
    return _STAGE5_SAM2_PRE_CANDIDATE_FAMILY(proposal_source)


_STAGE5_SAM2_PRE_INITIALIZE_MEMORY = stage5_initialize_memory


def stage5_initialize_memory(
    localization: Dict[str, Any],
    fixed_template_bgr,
    cfg: Stage5Config,
) -> Dict[str, Any]:
    memory = _STAGE5_SAM2_PRE_INITIALIZE_MEMORY(localization, fixed_template_bgr, cfg)
    sam2_container = stage5_sam2_memory_container(memory)
    memory["layer_a_runtime_name"] = STAGE5_SAM2_RUNTIME_NAME
    memory["sam2_runtime_name"] = STAGE5_SAM2_RUNTIME_NAME
    memory["prtreid_runtime_name"] = STAGE5_PRTREID_RUNTIME_NAME
    sam2_container["last_bbox_xyxy"] = copy.deepcopy(localization.get("initial_target_region_xyxy") or memory.get("last_selected_bbox_xyxy"))
    sam2_container["anchor_bbox_xyxy"] = copy.deepcopy(sam2_container["last_bbox_xyxy"])
    memory["cutie_branch_active"] = False
    return memory


_STAGE5_SAM2_PRE_FUSE_CANDIDATE = stage5_v3_fuse_candidate_scores


def stage5_v3_fuse_candidate_scores(
    scored: Dict[str, Any],
    proposal: Dict[str, Any],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    verifier = stage5_v3_verify_candidate(
        scored=scored,
        proposal=proposal,
        memory=memory,
        cfg=cfg,
        predicted_center_xy=memory.get("_stage5_current_predicted_center_xy"),
        state=memory.get("state", "visible"),
    )
    state = stage5_v3_normalize_state(memory.get("state", "visible"))
    verifier_score = stage5_float_or_none(verifier.score)
    verifier_support = stage5_float_or_none(verifier.support_score)
    verifier_risk = stage5_float_or_none(verifier.risk_score)
    raw_composite = stage5_float_or_none(scored.get("composite_score"))
    sam2_score = stage5_float_or_none(proposal.get("sam2_confidence"))
    layer_a_track_score = stage5_float_or_none(proposal.get("layer_a_track_score"))
    learned_reid = stage5_float_or_none(scored.get("learned_reid_score"))
    fallback_identity = stage5_float_or_none(scored.get("handcrafted_identity_fallback_score"))

    if state in STAGE5_V3_REACQUIRE_STATES or state in STAGE5_V3_OFFSCREEN_STATES or state in {"lost", "manual_relock_needed"}:
        fused = stage5_v3_feature_weighted_mean([
            (raw_composite, 0.18),
            (verifier_support, 0.20),
            (verifier_score, 0.12),
            (learned_reid, 0.38),
            (fallback_identity if not stage5_prtreid_backend_available() else None, 0.06),
            (sam2_score if proposal.get("proposal_family") == "layer_a" else None, 0.06),
        ])
    elif state == "weak_visible_hold":
        fused = stage5_v3_feature_weighted_mean([
            (raw_composite, 0.30),
            (verifier_support, 0.20),
            (verifier_score, 0.14),
            (sam2_score or layer_a_track_score, 0.20),
            (learned_reid, 0.10),
            (fallback_identity if not stage5_prtreid_backend_available() else None, 0.06),
        ])
    else:
        fused = stage5_v3_feature_weighted_mean([
            (raw_composite, 0.30),
            (verifier_support, 0.18),
            (verifier_score, 0.14),
            (sam2_score or layer_a_track_score, 0.22),
            (learned_reid, 0.10),
            (fallback_identity if not stage5_prtreid_backend_available() else None, 0.06),
        ])

    if fused is not None and verifier_risk is not None:
        fused = stage5_clamp01(float(fused) - 0.25 * float(verifier_risk))

    label = verifier.outcome
    if label == "reject" and fused is not None:
        fused = min(float(fused), 0.32)
    elif label == "hold" and fused is not None:
        fused = min(float(fused), 0.58)
    elif label == "accept" and fused is not None:
        fused = stage5_clamp01(float(fused) + 0.03)

    return (round_float(fused, 4) if fused is not None else None), verifier_score, label


_STAGE5_SAM2_PRE_RANK_CANDIDATES = stage5_v3_rank_candidates


def _stage5_sam2_rerank_tuple(candidate: Dict[str, Any], state: str) -> Tuple[Any, ...]:
    label = str(candidate.get("verifier_label") or candidate.get("verifier_outcome") or "reject")
    outcome_rank = {"accept": 2.0, "hold": 1.0, "reject": 0.0}.get(label, 0.0)
    family = str(candidate.get("proposal_family") or stage5_v3_candidate_family(candidate.get("proposal_source")))
    sam2_used = 1.0 if bool(candidate.get("sam2_path_used")) else 0.0
    sam2_conf = stage5_float_or_none(candidate.get("sam2_confidence"))
    learned_reid = stage5_float_or_none(candidate.get("learned_reid_score"))
    fallback_identity = stage5_float_or_none(candidate.get("handcrafted_identity_fallback_score"))
    fused = stage5_float_or_none(candidate.get("composite_score"))
    verifier_support = stage5_float_or_none(candidate.get("verifier_support_score"))
    verifier_score = stage5_float_or_none(candidate.get("verifier_score"))
    verifier_risk = stage5_float_or_none(candidate.get("verifier_risk_score"))
    motion = stage5_float_or_none(candidate.get("motion_consistency_hint"))
    source_priority = stage5_float_or_none(candidate.get("proposal_source_priority")) or 0.0
    detector_bonus = 1.0 if family == "detector" else 0.0
    layer_a_bonus = 1.0 if family == "layer_a" else 0.0

    if state in STAGE5_V3_REACQUIRE_STATES or state in STAGE5_V3_OFFSCREEN_STATES or state in {"lost", "manual_relock_needed"}:
        return (
            outcome_rank,
            detector_bonus,
            learned_reid if learned_reid is not None else (-1.0 if stage5_prtreid_backend_available() else (fallback_identity if fallback_identity is not None else -1.0)),
            verifier_support if verifier_support is not None else -1.0,
            fused if fused is not None else -1.0,
            verifier_score if verifier_score is not None else -1.0,
            -(verifier_risk if verifier_risk is not None else 1.0),
            source_priority,
            sam2_conf if sam2_conf is not None else -1.0,
            layer_a_bonus,
            motion if motion is not None else -1.0,
        )
    if state == "weak_visible_hold":
        return (
            outcome_rank,
            sam2_used,
            sam2_conf if sam2_conf is not None else -1.0,
            verifier_support if verifier_support is not None else -1.0,
            fused if fused is not None else -1.0,
            learned_reid if learned_reid is not None else (fallback_identity if fallback_identity is not None else -1.0),
            verifier_score if verifier_score is not None else -1.0,
            source_priority,
            detector_bonus,
            motion if motion is not None else -1.0,
        )
    return (
        outcome_rank,
        sam2_used,
        sam2_conf if sam2_conf is not None else -1.0,
        fused if fused is not None else -1.0,
        verifier_support if verifier_support is not None else -1.0,
        learned_reid if learned_reid is not None else (fallback_identity if fallback_identity is not None else -1.0),
        verifier_score if verifier_score is not None else -1.0,
        source_priority,
        layer_a_bonus,
        detector_bonus,
        motion if motion is not None else -1.0,
    )


def stage5_v3_rank_candidates(
    frame_bgr,
    search_region_xyxy: Dict[str, int],
    predicted_center_xy: Dict[str, int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> List[Dict[str, Any]]:
    ranked = _STAGE5_SAM2_PRE_RANK_CANDIDATES(
        frame_bgr=frame_bgr,
        search_region_xyxy=search_region_xyxy,
        predicted_center_xy=predicted_center_xy,
        memory=memory,
        cfg=cfg,
    )
    state = stage5_v3_normalize_state(memory.get("state", "visible"))
    for cand in ranked:
        cand["proposal_family"] = cand.get("proposal_family") or stage5_v3_candidate_family(cand.get("proposal_source"))
        cand["sam2_path_used"] = bool(cand.get("sam2_path_used") or cand.get("proposal_source") == "sam2_memory_flow")
        cand["prtreid_path_used"] = bool(cand.get("prtreid_path_used"))
        cand["cutie_path_used"] = False
    ranked.sort(key=lambda c: _stage5_sam2_rerank_tuple(c, state), reverse=True)
    _stage5_recompute_rank_diagnostics(ranked, memory, cfg)
    return ranked


_STAGE5_SAM2_PRE_CHOOSE_CANDIDATE = stage5_v3_choose_candidate_for_state


def stage5_v3_choose_candidate_for_state(
    ranked_candidates: List[Dict[str, Any]],
    state: str,
    memory: Dict[str, Any],
    cfg: Stage5Config,
    *,
    dangerous_flag: bool,
    ambiguity_flag: bool,
    frame_w: int,
    frame_h: int,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], str]:
    state = stage5_v3_normalize_state(state)
    top_candidate = ranked_candidates[0] if ranked_candidates else None
    if not ranked_candidates:
        return None, None, "no_ranked_candidates"

    if state in STAGE5_V3_VISIBLE_STATES:
        for cand in ranked_candidates:
            if not bool(cand.get("sam2_path_used")):
                continue
            sam2_conf = stage5_float_or_none(cand.get("sam2_confidence"))
            fused = stage5_float_or_none(cand.get("composite_score"))
            if sam2_conf is not None and fused is not None and sam2_conf >= 0.52 and fused >= max(0.52, float(cfg.strong_visible_composite_min) - 0.12) and str(cand.get("verifier_label") or "") != "reject":
                cand["state_policy_reason"] = "sam2_direct_continuity_accept"
                return cand, top_candidate, "sam2_direct_continuity_accept"

    if state == "weak_visible_hold":
        for cand in ranked_candidates:
            sam2_conf = stage5_float_or_none(cand.get("sam2_confidence"))
            fused = stage5_float_or_none(cand.get("composite_score"))
            learned = stage5_float_or_none(cand.get("learned_reid_score"))
            if bool(cand.get("sam2_path_used")) and sam2_conf is not None and fused is not None and sam2_conf >= 0.40 and fused >= 0.48 and str(cand.get("verifier_label") or "") != "reject":
                cand["state_policy_reason"] = "sam2_hold_accept"
                return cand, top_candidate, "sam2_hold_accept"
            if str(cand.get("proposal_family")) == "detector" and learned is not None and fused is not None and learned >= 0.66 and fused >= 0.58:
                cand["state_policy_reason"] = "detector_prtreid_rescue_from_hold"
                return cand, top_candidate, "detector_prtreid_rescue_from_hold"

    if state in STAGE5_V3_REACQUIRE_STATES or state in STAGE5_V3_OFFSCREEN_STATES or state in {"lost", "manual_relock_needed"}:
        if stage5_prtreid_backend_available():
            for cand in ranked_candidates:
                if str(cand.get("proposal_family")) != "detector":
                    continue
                learned = stage5_float_or_none(cand.get("learned_reid_score"))
                fused = stage5_float_or_none(cand.get("composite_score"))
                verifier_label = str(cand.get("verifier_label") or "")
                if learned is None or fused is None:
                    continue
                min_reid = max(0.60, float(cfg.relink_min_identity_confirmation) - 0.04)
                min_fused = max(0.56, float(cfg.relink_composite_min) - 0.10)
                if learned >= min_reid and fused >= min_fused and verifier_label != "reject":
                    cand["state_policy_reason"] = "prtreid_detector_restore_accept"
                    return cand, top_candidate, "prtreid_detector_restore_accept"
            return None, top_candidate, "no_prtreid_detector_candidate_passed"

        for cand in ranked_candidates:
            ok, reason = stage5_v3_candidate_passes_policy(
                cand,
                stage5_v3_build_state_policies(cfg).get(state, stage5_v3_build_state_policies(cfg)["visible"]),
                cfg,
                dangerous_flag=dangerous_flag,
                ambiguity_flag=ambiguity_flag,
                expected_edge=memory.get("offscreen_expected_edge") or stage5_v3_expected_edge_for_state(state),
                frame_w=frame_w,
                frame_h=frame_h,
            )
            cand["state_policy_reason"] = f"fallback_only:{reason}"
            if ok:
                return cand, top_candidate, f"fallback_only:{reason}"
        return None, top_candidate, f"prtreid_unavailable:{stage5_v3_identity_backend_reason()}"

    return _STAGE5_SAM2_PRE_CHOOSE_CANDIDATE(
        ranked_candidates,
        state,
        memory,
        cfg,
        dangerous_flag=dangerous_flag,
        ambiguity_flag=ambiguity_flag,
        frame_w=frame_w,
        frame_h=frame_h,
    )


_STAGE5_SAM2_PRE_MAKE_DECISION = stage5_v3_make_frame_decision


def stage5_v3_make_frame_decision(
    current_state: str,
    accepted_candidate: Optional[Dict[str, Any]],
    top_candidate: Optional[Dict[str, Any]],
    memory: Dict[str, Any],
    cfg: Stage5Config,
    *,
    dangerous_flag: bool,
    ambiguity_flag: bool,
    hard_identity_risk: bool,
    offscreen_edge: Optional[str],
) -> Stage5V3FrameDecision:
    decision = _STAGE5_SAM2_PRE_MAKE_DECISION(
        current_state=current_state,
        accepted_candidate=accepted_candidate,
        top_candidate=top_candidate,
        memory=memory,
        cfg=cfg,
        dangerous_flag=dangerous_flag,
        ambiguity_flag=ambiguity_flag,
        hard_identity_risk=hard_identity_risk,
        offscreen_edge=offscreen_edge,
    )
    current_state_norm = stage5_v3_normalize_state(current_state)
    in_recovery = current_state_norm in STAGE5_V3_REACQUIRE_STATES or current_state_norm in STAGE5_V3_OFFSCREEN_STATES or current_state_norm in {"lost", "manual_relock_needed"}
    if accepted_candidate is None and in_recovery:
        if stage5_prtreid_backend_available():
            decision.state_reason = f"prtreid_no_safe_candidate|{decision.state_reason}"
        else:
            decision.state_reason = f"prtreid_unavailable:{stage5_v3_identity_backend_reason()}|{decision.state_reason}"
        return decision

    if accepted_candidate is not None and in_recovery:
        learned = stage5_float_or_none(accepted_candidate.get("learned_reid_score"))
        verifier_label = str(accepted_candidate.get("verifier_label") or "")
        fused = stage5_float_or_none(accepted_candidate.get("composite_score"))
        if learned is not None and fused is not None and learned >= max(0.60, float(cfg.relink_min_identity_confirmation) - 0.04) and fused >= max(0.56, float(cfg.relink_composite_min) - 0.10) and verifier_label != "reject":
            decision.current_state = "relinked"
            decision.target_visible = True
            decision.relink_triggered = True
            decision.relink_confirmed = True
            decision.state_reason = f"prtreid_restore_confirmed|{decision.state_reason}"
        elif not stage5_prtreid_backend_available():
            decision.state_reason = f"fallback_detector_accept_without_prtreid|{decision.state_reason}"
    return decision


_STAGE5_SAM2_PRE_APPLY_DECISION = stage5_v3_apply_decision_to_memory


def stage5_v3_apply_decision_to_memory(
    memory: Dict[str, Any],
    decision: Stage5V3FrameDecision,
    frame_index: int,
    cfg: Stage5Config,
) -> Tuple[Optional[Dict[str, int]], Optional[Dict[str, int]], Optional[str]]:
    selected_bbox_xyxy, selected_center_xy, adaptive_block_reason = _STAGE5_SAM2_PRE_APPLY_DECISION(
        memory=memory,
        decision=decision,
        frame_index=frame_index,
        cfg=cfg,
    )
    frame_bgr = memory.get("_stage5_current_frame_bgr")
    if decision.target_visible and selected_bbox_xyxy is not None and frame_bgr is not None:
        accepted_candidate = decision.accepted_candidate or {}
        force_reinit = bool(decision.relink_triggered) or str(accepted_candidate.get("proposal_family") or "") != "layer_a"
        stage5_sam2_register_accepted_target(
            memory,
            frame_bgr,
            selected_bbox_xyxy,
            frame_index=int(frame_index),
            force_reinit=force_reinit,
        )
    else:
        stage5_sam2_mark_missed(memory)
    return selected_bbox_xyxy, selected_center_xy, adaptive_block_reason


_STAGE5_SAM2_PRE_MEMORY_SNAPSHOT = stage5_compact_memory_snapshot


def stage5_compact_memory_snapshot(memory: Dict[str, Any]) -> Dict[str, Any]:
    compact = _STAGE5_SAM2_PRE_MEMORY_SNAPSHOT(memory)
    sam2_container = stage5_sam2_memory_container(memory)
    compact.update({
        "layer_a_runtime": STAGE5_SAM2_RUNTIME_NAME,
        "sam2_runtime": STAGE5_SAM2_RUNTIME_NAME,
        "sam2_backend_kind": stage5_sam2_backend_kind(),
        "sam2_backend_reason": stage5_sam2_backend_reason(),
        "sam2_model_available": bool(stage5_sam2_backend_available()),
        "sam2_memory_initialized": bool(sam2_container.get("initialized")),
        "sam2_last_path_used": sam2_container.get("last_path_used"),
        "sam2_last_confidence": round_float(sam2_container.get("last_confidence"), 4) if sam2_container.get("last_confidence") is not None else None,
        "sam2_last_fallback_reason": sam2_container.get("last_fallback_reason"),
        "sam2_reinit_count": int(sam2_container.get("reinit_count", 0)),
        "sam2_miss_count": int(sam2_container.get("miss_count", 0)),
        "prtreid_runtime": STAGE5_PRTREID_RUNTIME_NAME,
        "prtreid_backend_kind": stage5_v3_identity_backend_kind(),
        "prtreid_backend_reason": stage5_v3_identity_backend_reason(),
        "prtreid_model_available": bool(stage5_prtreid_backend_available()),
        "cutie_branch_active": False,
        "cutie_runtime": None,
    })
    return compact


_STAGE5_SAM2_PRE_TRACK = track_stage5_direction_v3


def track_stage5_direction_v3(
    video_path: Path,
    frame_indices: Iterable[int],
    memory: Dict[str, Any],
    cfg: Stage5Config,
) -> List[Dict[str, Any]]:
    records = _STAGE5_SAM2_PRE_TRACK(video_path, frame_indices, memory, cfg)
    for r in records:
        snapshot = r.get("memory_snapshot_compact") or {}
        sam2_path_used = bool(r.get("proposal_source") == "sam2_memory_flow" or snapshot.get("sam2_last_path_used") == "sam2_step")
        r["sam2_path_used"] = sam2_path_used
        r["sam2_confidence"] = round_float(r.get("layer_a_track_score"), 4) if sam2_path_used and r.get("layer_a_track_score") is not None else snapshot.get("sam2_last_confidence")
        r["sam2_backend_kind"] = snapshot.get("sam2_backend_kind")
        r["sam2_backend_reason"] = snapshot.get("sam2_backend_reason")
        r["layer_a_runtime"] = STAGE5_SAM2_RUNTIME_NAME
        r["cutie_branch_active"] = False
        r["cutie_path_used"] = False
        r["cutie_confidence"] = None
    return records


_STAGE5_SAM2_PRE_BUILD_TIMELINE = build_stage5_timeline_object_v3


def build_stage5_timeline_object_v3(
    stage5_inputs: Dict[str, Any],
    video_metadata: Dict[str, Any],
    processing_plan: Dict[str, Any],
    records: List[Dict[str, Any]],
    warm_start_info: Dict[str, Any],
    cfg: Stage5Config,
) -> Dict[str, Any]:
    timeline = _STAGE5_SAM2_PRE_BUILD_TIMELINE(
        stage5_inputs=stage5_inputs,
        video_metadata=video_metadata,
        processing_plan=processing_plan,
        records=records,
        warm_start_info=warm_start_info,
        cfg=cfg,
    )
    summary = timeline.get("summary", {})
    summary.update({
        "layer_a_runtime": STAGE5_SAM2_RUNTIME_NAME,
        "sam2_runtime": STAGE5_SAM2_RUNTIME_NAME,
        "sam2_backend_kind": stage5_sam2_backend_kind(),
        "sam2_backend_reason": stage5_sam2_backend_reason(),
        "sam2_path_used_frame_count": int(sum(1 for r in records if r.get("sam2_path_used"))),
        "prtreid_runtime": STAGE5_PRTREID_RUNTIME_NAME,
        "prtreid_backend_kind": stage5_v3_identity_backend_kind(),
        "prtreid_backend_reason": stage5_v3_identity_backend_reason(),
        "prtreid_path_used_frame_count": int(sum(1 for r in records if r.get("prtreid_path_used"))),
        "learned_reid_scored_frame_count": int(sum(1 for r in records if r.get("learned_reid_score") is not None)),
        "handcrafted_fallback_frame_count": int(sum(1 for r in records if r.get("identity_source_mode") == "fallback_handcrafted_aux")),
        "cutie_branch_active": False,
    })
    timeline["summary"] = summary
    timeline["layer_a_runtime"] = STAGE5_SAM2_RUNTIME_NAME
    timeline["sam2_runtime"] = STAGE5_SAM2_RUNTIME_NAME
    timeline["prtreid_runtime"] = STAGE5_PRTREID_RUNTIME_NAME
    return timeline


_STAGE5_SAM2_PRE_RUN_RUNTIME = run_stage_5_v3_runtime


def run_stage_5_v3_runtime(cfg: Stage5Config, stage5_inputs: Dict[str, Any], stage5_paths: Dict[str, Any]) -> Dict[str, Any]:
    outputs = _STAGE5_SAM2_PRE_RUN_RUNTIME(cfg, stage5_inputs, stage5_paths)
    manifest = outputs.get("stage5_manifest") or {}
    timeline = manifest.get("timeline") or {}
    summary = timeline.get("summary") or {}
    runtime_status = {
        "layer_a_runtime": STAGE5_SAM2_RUNTIME_NAME,
        "sam2_runtime": STAGE5_SAM2_RUNTIME_NAME,
        "sam2_backend_kind": stage5_sam2_backend_kind(),
        "sam2_backend_reason": stage5_sam2_backend_reason(),
        "sam2_model_available": bool(stage5_sam2_backend_available()),
        "prtreid_runtime": STAGE5_PRTREID_RUNTIME_NAME,
        "prtreid_backend_kind": stage5_v3_identity_backend_kind(),
        "prtreid_backend_reason": stage5_v3_identity_backend_reason(),
        "prtreid_model_available": bool(stage5_prtreid_backend_available()),
        "handcrafted_identity_role": "fallback_only_auxiliary",
        "cutie_branch_active": False,
    }
    summary.update(runtime_status)
    timeline["summary"] = summary
    timeline["runtime_status"] = runtime_status
    manifest["timeline"] = timeline
    manifest["runtime_status"] = runtime_status
    outputs["stage5_manifest"] = manifest
    outputs["stage5_runtime_status"] = runtime_status
    try:
        save_json(manifest, stage5_paths["stage5_manifest_json"])
    except Exception:
        pass
    return outputs


def run_stage_5_v3(cfg: Stage5Config, stage5_inputs: Dict[str, Any], stage5_paths: Dict[str, Any]) -> Dict[str, Any]:
    return run_stage_5_v3_runtime(cfg, stage5_inputs, stage5_paths)

if __name__ == '__main__':
    _final_integrated_main_entrypoint()
