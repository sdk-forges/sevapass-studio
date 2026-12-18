#!/usr/bin/env python3
"""
Independent 4-Layer Passport Seva (GPSP 2.0) Verification Oracle (v3):
  Layer 1: Raw-Byte JPEG Forensics (SOF0 baseline, 630x810, 3ch sRGB, 457 DPI, zero APP1..15/COM, 35-198 KB)
  Layer 2: Exact PhotoPass.ai /check Mirror (512px scale, 10th-percentile crown-to-chin 80-85% PASS with ZERO WARN,
           headTopY > 1%, 0.03*W-eroded BG check)
  Layer 3: ISO/IEC 29794-5 (BSI-OFIQ) Reference Metrics (IED >= 90px, CIELAB NaturalColour, IlluminationUniformity
           cheek histogram intersection, Shannon Entropy DynamicRange, Scharr BackgroundUniformity)
  Layer 4: Orthogonal Non-MediaPipe OpenCV Checks (border & 1..5px chroma halo, bottom torso continuity catching
           floating-head white-band padding, monochrome/B&W check, dark-lens sunglasses check, eye-gaze check,
           dedicated eye-ROI sharpness, OpenCV Haar cross-check)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
_PUBLIC_MODELS = SCRIPT_DIR.parent / "public" / "models"
MODELS_DIR = _PUBLIC_MODELS if (_PUBLIC_MODELS / "face_landmarker.task").exists() else (SCRIPT_DIR / "models")
FACE_MODEL = MODELS_DIR / "face_landmarker.task"
SEG_MODEL = MODELS_DIR / "selfie_multiclass_256x256.tflite"

CLEAN_FILENAME_RE = re.compile(r"^[a-z0-9_]+\.jpg$")


@dataclass
class CheckResult:
    code: str
    passed: bool
    measured: str
    expected: str
    severity: str = "HARD"

    def __post_init__(self) -> None:
        self.passed = bool(self.passed)


# ---------------------------------------------------------------------------
# Layer 1: Raw Binary JPEG Forensic Parser (Zero Trust)
# ---------------------------------------------------------------------------

def parse_jpeg_binary(raw: bytes) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "valid_soi": False,
        "valid_eoi": False,
        "is_baseline_sof0": False,
        "is_progressive_sof2": False,
        "sof_width": None,
        "sof_height": None,
        "sof_components": None,
        "jfif_found": False,
        "jfif_units": None,
        "jfif_x_dpi": None,
        "jfif_y_dpi": None,
        "exif_orientation": None,
        "stray_app_markers": [],
        "byte_size": len(raw),
    }
    if len(raw) < 4:
        return info
    info["valid_soi"] = raw[:2] == b"\xff\xd8"
    info["valid_eoi"] = raw[-2:] == b"\xff\xd9"
    if not info["valid_soi"]:
        return info

    pos = 2
    n = len(raw)
    while pos + 1 < n:
        if raw[pos] != 0xFF:
            break
        while pos < n and raw[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = raw[pos]
        pos += 1

        if marker in (0xD9, 0xDA):
            break
        if 0xD0 <= marker <= 0xD7 or marker == 0x01:
            continue

        if pos + 2 > n:
            break
        seg_len = struct.unpack(">H", raw[pos : pos + 2])[0]
        if seg_len < 2 or pos + seg_len > n:
            break
        seg_data = raw[pos + 2 : pos + seg_len]
        pos += seg_len

        if marker == 0xE0 and len(seg_data) >= 14 and seg_data[:5] == b"JFIF\x00":
            info["jfif_found"] = True
            units = seg_data[7]
            xd, yd = struct.unpack(">HH", seg_data[8:12])
            info["jfif_units"] = units
            if units == 1:
                info["jfif_x_dpi"] = xd
                info["jfif_y_dpi"] = yd
            elif units == 2:
                info["jfif_x_dpi"] = round(xd * 2.54)
                info["jfif_y_dpi"] = round(yd * 2.54)
        elif 0xE1 <= marker <= 0xEF:
            info["stray_app_markers"].append(f"APP{marker - 0xE0}")
        elif marker == 0xFE:
            info["stray_app_markers"].append("COM")
        elif marker == 0xC0 and len(seg_data) >= 6:
            info["is_baseline_sof0"] = True
            h, w, comps = struct.unpack(">HHB", seg_data[1:6])
            info["sof_height"] = h
            info["sof_width"] = w
            info["sof_components"] = comps
        elif marker == 0xC2 and len(seg_data) >= 6:
            info["is_progressive_sof2"] = True
            h, w, comps = struct.unpack(">HHB", seg_data[1:6])
            info["sof_height"] = h
            info["sof_width"] = w
            info["sof_components"] = comps

    try:
        from io import BytesIO
        with Image.open(BytesIO(raw)) as pil_img:
            exif = pil_img.getexif()
            if exif and 0x0112 in exif:
                info["exif_orientation"] = int(exif[0x0112])
    except Exception:
        pass

    return info


def audit_binary_jpeg(path: Path, profile: str = "india_passport") -> Tuple[List[CheckResult], Dict[str, Any]]:
    checks: List[CheckResult] = []
    if not path.exists():
        checks.append(CheckResult("FILE_EXISTS", False, "missing", "existing file"))
        return checks, {}

    raw = path.read_bytes()
    binfo = parse_jpeg_binary(raw)
    kb = len(raw) / 1024.0

    fname_ok = bool(CLEAN_FILENAME_RE.match(path.name))
    checks.append(CheckResult("FILENAME_ASCII_CLEAN", fname_ok, path.name, "^[a-z0-9_]+\\.jpg$"))

    baseline_ok = binfo["valid_soi"] and binfo["valid_eoi"] and binfo["is_baseline_sof0"] and not binfo["is_progressive_sof2"]
    fmt_desc = "baseline_SOF0" if baseline_ok else ("progressive_SOF2" if binfo["is_progressive_sof2"] else "invalid_or_non_jpeg")
    checks.append(CheckResult("JPEG_BASELINE_SOF0", baseline_ok, fmt_desc, "baseline SOF0 JPEG (FF D8..FF D9)"))

    ch_ok = binfo["sof_components"] == 3
    checks.append(CheckResult("COLOR_3CH_SRGB", ch_ok, str(binfo["sof_components"]), "3 channels (24-bit color)"))

    orient = binfo["exif_orientation"]
    stray = binfo["stray_app_markers"]
    orient_ok = orient in (None, 1) and len(stray) == 0
    checks.append(
        CheckResult(
            "EXIF_ORIENTATION_STRIPPED",
            orient_ok,
            "clean" if orient_ok else f"ori={orient}, stray={stray}",
            "Zero APP1..15 / COM / EXIF orientation",
        )
    )

    w, h = binfo["sof_width"], binfo["sof_height"]
    xdpi, ydpi = binfo["jfif_x_dpi"], binfo["jfif_y_dpi"]

    if profile == "india_passport":
        dim_ok = (w == 630 and h == 810)
        checks.append(CheckResult("MIN_RESOLUTION", dim_ok, f"{w}x{h}", "630x810 exact"))

        ratio_ok = bool(w and h and abs((w / h) - (630.0 / 810.0)) < 1e-4)
        checks.append(CheckResult("IMAGE_RATIO", ratio_ok, f"{w}:{h}" if w and h else "invalid", "7:9 exact (630x810)"))

        dpi_ok = (binfo["jfif_found"] and xdpi == 457 and ydpi == 457)
        checks.append(CheckResult("JFIF_DPI_METADATA", dpi_ok, f"{xdpi}x{ydpi} DPI", "457x457 DPI (35x45mm)"))

        size_ok = (35.0 <= kb <= 198.0)
        checks.append(CheckResult("FILE_SIZE_SWEET_SPOT", size_ok, f"{kb:.1f} KB", "35.0-198.0 KB (strict inside 10-250 KB)"))

    elif profile == "print4x6":
        dim_ok = (w == 1800 and h == 1200)
        checks.append(CheckResult("EXACT_PIXEL_DIMENSIONS", dim_ok, f"{w}x{h}", "1800x1200 exact (6x4 in @ 300 DPI)"))
        dpi_ok = (binfo["jfif_found"] and xdpi == 300 and ydpi == 300)
        checks.append(CheckResult("JFIF_DPI_METADATA", dpi_ok, f"{xdpi}x{ydpi} DPI", "300x300 DPI"))
        size_ok = (50.0 <= kb <= 4096.0)
        checks.append(CheckResult("FILE_SIZE_SWEET_SPOT", size_ok, f"{kb:.1f} KB", "50-4096 KB"))

    elif profile == "signature":
        dim_ok = (w == 600 and h == 200)
        checks.append(CheckResult("SIGNATURE_DIMENSIONS", dim_ok, f"{w}x{h}", "600x200 exact (3:1 GPSP 2.0)"))
        size_ok = (10.0 <= kb <= 95.0)
        checks.append(CheckResult("SIGNATURE_FILE_SIZE", size_ok, f"{kb:.1f} KB", "10.0-95.0 KB (10-100 KB GPSP 2.0)"))

    return checks, binfo


# ---------------------------------------------------------------------------
# Layers 2 + 3 + 4: PhotoPass Exact Mirror + BSI-OFIQ + Orthogonal OpenCV
# ---------------------------------------------------------------------------

class VisionOracle:
    def __init__(self) -> None:
        if not FACE_MODEL.exists() or not SEG_MODEL.exists():
            raise FileNotFoundError(f"Missing MediaPipe models in {MODELS_DIR}")

        face_opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(FACE_MODEL)),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=3,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
        )
        self.face_landmarker = mp_vision.FaceLandmarker.create_from_options(face_opts)

        seg_opts = mp_vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(SEG_MODEL)),
            output_category_mask=True,
            output_confidence_masks=True,
        )
        self.segmenter = mp_vision.ImageSegmenter.create_from_options(seg_opts)

        # Orthogonal non-MediaPipe Haar cascade for independent face verification
        haar_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.haar_face = cv2.CascadeClassifier(str(haar_path)) if haar_path.exists() else None

    @staticmethod
    def _matrix_to_euler_deg(mat: np.ndarray) -> Tuple[float, float, float]:
        R = mat[:3, :3]
        sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        if sy >= 1e-6:
            pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
            yaw = math.degrees(math.atan2(-R[2, 0], sy))
            roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        else:
            pitch = math.degrees(math.atan2(-R[1, 2], R[1, 1]))
            yaw = math.degrees(math.atan2(-R[2, 0], sy))
            roll = 0.0
        return pitch, yaw, roll

    @staticmethod
    def _eye_aspect_ratio(lms: List[Any], w: int, h: int, left: bool) -> float:
        if left:
            p1, p4, p2, p6, p3, p5 = lms[33], lms[133], lms[160], lms[144], lms[158], lms[153]
        else:
            p1, p4, p2, p6, p3, p5 = lms[362], lms[263], lms[385], lms[380], lms[387], lms[373]

        def dist(a: Any, b: Any) -> float:
            return math.hypot((a.x - b.x) * w, (a.y - b.y) * h)

        horiz = dist(p1, p4)
        return 0.0 if horiz < 1e-6 else (dist(p2, p6) + dist(p3, p5)) / (2.0 * horiz)

    def _detect_glasses(self, rgb: np.ndarray, lms: List[Any]) -> Dict[str, Any]:
        h, w = rgb.shape[:2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

        def pt(idx: int) -> Tuple[float, float]:
            return lms[idx].x * w, lms[idx].y * h

        le_out, le_in = pt(33), pt(133)
        re_in, re_out = pt(362), pt(263)
        bridge_pt, forehead_pt, nose_mid = pt(168), pt(10), pt(6)
        ipd = 0.5 * (
            math.hypot(re_in[0] - le_in[0], re_in[1] - le_in[1])
            + math.hypot(re_out[0] - le_out[0], re_out[1] - le_out[1])
        )
        if ipd < 10:
            return {"bridge_grad": 0.0, "bridge_dark_drop": 0.0, "rim_grad": 0.0, "glare_ratio": 0.0, "dark_lens": 0, "score": 0.0}

        fx, fy = int(forehead_pt[0]), int(forehead_pt[1] + ipd * 0.18)
        fr = max(4, int(ipd * 0.12))
        forehead_patch = gray[max(0, fy - fr) : min(h, fy + fr), max(0, fx - fr) : min(w, fx + fr)]
        forehead_mean = float(np.mean(forehead_patch)) if forehead_patch.size else 140.0

        bx0 = max(0, int(min(le_in[0], re_in[0]) + ipd * 0.04))
        bx1 = min(w, max(bx0 + 4, int(max(le_in[0], re_in[0]) - ipd * 0.04)))
        by0 = max(0, int(bridge_pt[1] - ipd * 0.12))
        by1 = min(h, max(by0 + 4, int(nose_mid[1] + ipd * 0.10)))
        bridge_patch = gray[by0:by1, bx0:bx1]

        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        bridge_sy = np.abs(sobel_y[by0:by1, bx0:bx1])
        bridge_grad = float(np.percentile(bridge_sy, 92)) if bridge_sy.size else 0.0
        row_means = np.mean(bridge_patch, axis=1) if bridge_patch.size else np.array([forehead_mean])
        bridge_dark_drop = float(forehead_mean - np.min(row_means))
        if bridge_patch.size and bridge_patch.shape[1] >= 3:
            edge_span = max(1, int(bridge_patch.shape[1] * 0.32))
            left_m = np.mean(bridge_patch[:, :edge_span], axis=1)
            right_m = np.mean(bridge_patch[:, -edge_span:], axis=1)
            bridge_cont_drop = float(forehead_mean - np.min(np.maximum(left_m, right_m)))
        else:
            bridge_cont_drop = bridge_dark_drop

        rim_grads = []
        for eye_out, eye_in, low_lid_idx in [(le_out, le_in, 145), (re_in, re_out, 374)]:
            low_lid = pt(low_lid_idx)
            rx0 = max(0, int(min(eye_out[0], eye_in[0])))
            rx1 = min(w, max(rx0 + 4, int(max(eye_out[0], eye_in[0]))))
            ry0 = max(0, int(low_lid[1] + ipd * 0.08))
            ry1 = min(h, max(ry0 + 4, int(low_lid[1] + ipd * 0.36)))
            sy_patch = np.abs(sobel_y[ry0:ry1, rx0:rx1])
            if sy_patch.size:
                rim_grads.append(float(np.max(np.median(sy_patch, axis=1))))
        rim_grad = float(np.mean(rim_grads)) if rim_grads else 0.0

        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        glare_fracs = []
        dark_lens = 0
        for eye_out, eye_in, up_idx, lo_idx in [(le_out, le_in, 159, 145), (re_in, re_out, 386, 374)]:
            up, lo = pt(up_idx), pt(lo_idx)
            gx0 = max(0, int(min(eye_out[0], eye_in[0]) - ipd * 0.08))
            gx1 = min(w, max(gx0 + 4, int(max(eye_out[0], eye_in[0]) + ipd * 0.08)))
            gy0 = max(0, int(up[1] - ipd * 0.14))
            gy1 = min(h, max(gy0 + 4, int(lo[1] + ipd * 0.24)))
            sub = hsv[gy0:gy1, gx0:gx1]
            if sub.size:
                glare = (sub[:, :, 2] > 235) & (sub[:, :, 1] < 30)
                glare_fracs.append(float(np.mean(glare)))
            eye_gray = gray[
                max(0, int(up[1] - ipd * 0.05)) : min(h, int(lo[1] + ipd * 0.05)),
                max(0, int(min(eye_out[0], eye_in[0]))) : min(w, int(max(eye_out[0], eye_in[0]))),
            ]
            if eye_gray.size and forehead_mean > 70 and float(np.mean(eye_gray)) < forehead_mean * 0.44 and float(np.mean(eye_gray)) < 58 and float(np.std(eye_gray)) < 28:
                dark_lens += 1
        glare_ratio = float(max(glare_fracs)) if glare_fracs else 0.0

        score = 0.0
        if rim_grad > 115.0:
            score += min(1.0, (rim_grad - 115.0) / 80.0) * 0.70
        if rim_grad > 55.0 and bridge_grad > 68.0:
            score += 0.55
        if bridge_grad > 95.0 and bridge_dark_drop > 45.0 and (bridge_cont_drop > 22.0 or rim_grad > 38.0):
            score += 0.45
        if glare_ratio > 0.018:
            score += 0.35
        if dark_lens >= 2:
            score += 0.75

        return {
            "bridge_grad": round(bridge_grad, 2),
            "bridge_dark_drop": round(bridge_dark_drop, 2),
            "bridge_cont_drop": round(bridge_cont_drop, 2),
            "rim_grad": round(rim_grad, 2),
            "glare_ratio": round(glare_ratio, 4),
            "dark_lens": dark_lens,
            "score": round(min(1.0, score), 3),
        }

    @staticmethod
    def _detect_red_eyes(rgb: np.ndarray, lms: List[Any], ipd_px: float, skin_rg: float = 1.25) -> float:
        if len(lms) <= 473:
            return 0.0
        h, w = rgb.shape[:2]
        r = max(3, int(round(ipd_px * 0.058)))
        cast_factor = max(0.95, min(1.45, skin_rg / 1.25))
        max_frac = 0.0
        yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
        circle = (xx * xx + yy * yy) <= (r + 0.5) ** 2
        for idx in (468, 473):
            cx, cy = int(round(lms[idx].x * w)), int(round(lms[idx].y * h))
            x0, x1 = max(0, cx - r), min(w, cx + r + 1)
            y0, y1 = max(0, cy - r), min(h, cy + r + 1)
            patch = rgb[y0:y1, x0:x1].astype(np.float32)
            cm = circle[y0 - (cy - r) : y1 - (cy - r), x0 - (cx - r) : x1 - (cx - r)]
            if patch.size == 0 or not np.any(cm):
                continue
            pts = patch[cm]
            R, G, B = pts[:, 0], pts[:, 1], pts[:, 2]
            gb_avg = 0.5 * (G + B)
            red_px = (R > 125.0) & (R > 1.72 * cast_factor * (gb_avg + 1.0)) & ((R - np.maximum(G, B)) > 48.0 * cast_factor)
            max_frac = max(max_frac, float(np.mean(red_px)))
        return round(max_frac, 4)

    def _photopass_exact_audit(self, rgb: np.ndarray) -> Dict[str, Any]:
        """Exact mirror of PhotoPass.ai /check browser implementation (512px scale, 10th-pct crown, 0.03*W eroded BG)."""
        orig_h, orig_w = rgb.shape[:2]
        scale = min(1.0, 512.0 / max(orig_w, orig_h))
        aw, ah = int(round(orig_w * scale)), int(round(orig_h * scale))
        small = cv2.resize(rgb, (aw, ah), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=small)
        fres = self.face_landmarker.detect(mp_img)
        sres = self.segmenter.segment(mp_img)
        if len(fres.face_landmarks) != 1:
            return {"passed": False, "head_pct": 0, "head_status": "FAIL", "bg_ok": False, "cutoff": True}
        lms = fres.face_landmarks[0]
        bg_conf = np.squeeze(sres.confidence_masks[0].numpy_view())
        if bg_conf.shape[:2] != (ah, aw):
            bg_conf = cv2.resize(bg_conf, (aw, ah), interpolation=cv2.INTER_LINEAR)
        fg = (1.0 - bg_conf) >= 0.5

        xs = [l.x * aw for l in lms]
        x0, x1 = max(0, int(math.floor(min(xs)))), min(aw - 1, int(math.ceil(max(xs))))
        top_ys = []
        for x in range(x0, x1 + 1):
            col = np.where(fg[:, x])[0]
            if len(col):
                top_ys.append(int(col[0]))
        top_ys.sort()
        head_top_y = top_ys[int(math.floor(0.1 * (len(top_ys) - 1)))] if top_ys else 0
        chin_y = lms[152].y * ah
        head_pct = int(round((chin_y - head_top_y) / ah * 100.0))
        cutoff = head_top_y <= 0.01 * ah
        head_status = "FAIL" if cutoff else ("PASS" if 80 <= head_pct <= 85 else ("WARN" if (77 <= head_pct <= 79 or 86 <= head_pct <= 88) else "FAIL"))

        s = round(0.03 * aw)
        fg_dil = cv2.dilate(fg.astype(np.uint8), np.ones((2 * s + 1, 2 * s + 1), np.uint8), iterations=1)
        pure_bg = fg_dil == 0
        sample_frac = float(np.mean(pure_bg))
        if sample_frac >= 0.03:
            bg_px = small[pure_bg]
            med_r, med_g, med_b = float(np.median(bg_px[:, 0])), float(np.median(bg_px[:, 1])), float(np.median(bg_px[:, 2]))
            med_luma = 0.299 * med_r + 0.587 * med_g + 0.114 * med_b
            chroma = max(med_r, med_g, med_b) - min(med_r, med_g, med_b)
            y_vals = 0.299 * bg_px[:, 0] + 0.587 * bg_px[:, 1] + 0.114 * bg_px[:, 2]
            luma_std = float(np.std(y_vals))
            outlier_frac = float(np.mean(np.abs(y_vals - med_luma) > 40.0))
            bg_ok = (med_luma >= 245.0 and chroma <= 6.0 and luma_std <= 6.0 and outlier_frac <= 0.005)
        else:
            med_luma, chroma, luma_std, outlier_frac, bg_ok = 0.0, 255.0, 255.0, 1.0, False

        return {
            "passed": (head_status == "PASS") and bg_ok,
            "head_pct": head_pct,
            "head_status": head_status,
            "top_y_pct": round(head_top_y / ah * 100.0, 2),
            "cutoff": cutoff,
            "bg_ok": bg_ok,
            "bg_med_luma": round(med_luma, 1),
            "bg_chroma": round(chroma, 1),
            "bg_std": round(luma_std, 2),
            "bg_outlier_frac": round(outlier_frac, 4),
        }

    @staticmethod
    def _measure_roi_sharpness(rgb: np.ndarray, x0: int, y0: int, x1: int, y1: int, norm_w: int = 256) -> Tuple[float, float]:
        roi = rgb[y0:y1, x0:x1]
        if roi.size == 0 or roi.shape[0] <= 12 or roi.shape[1] <= 12:
            return 0.0, 0.0
        scale = float(norm_w) / max(1.0, roi.shape[1])
        norm_roi = cv2.resize(
            roi,
            (norm_w, max(16, int(round(roi.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
        )
        gray_roi = cv2.cvtColor(norm_roi, cv2.COLOR_RGB2GRAY).astype(np.float64)
        roi_std = float(np.std(gray_roi))
        if roi_std > 3.0:
            k = max(0.7, min(2.2, 42.0 / roi_std))
            norm_gray = (gray_roi - float(np.mean(gray_roi))) * k + 128.0
        else:
            norm_gray = gray_roi
        lap_var = float(cv2.Laplacian(norm_gray, cv2.CV_64F).var())
        gx = cv2.Sobel(norm_gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(norm_gray, cv2.CV_64F, 0, 1, ksize=3)
        tenengrad = float(np.mean(gx * gx + gy * gy))
        return lap_var, tenengrad

    def audit_image(
        self,
        path: Path,
        mode: str = "export",
        save_contact_sheet: Optional[Path] = None,
    ) -> Dict[str, Any]:
        checks: List[CheckResult] = []
        metrics: Dict[str, Any] = {}

        if mode == "export":
            bin_checks, binfo = audit_binary_jpeg(path, profile="india_passport")
            checks.extend(bin_checks)
            metrics["binary"] = binfo

        pil_raw = Image.open(path)
        pil_img = ImageOps.exif_transpose(pil_raw).convert("RGB") if mode == "source" else pil_raw.convert("RGB")
        rgb = np.array(pil_img)
        h, w = rgb.shape[:2]
        metrics["decoded_size"] = [w, h]

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        face_res = self.face_landmarker.detect(mp_img)
        num_faces = len(face_res.face_landmarks)
        metrics["num_faces"] = num_faces

        if num_faces != 1:
            code = "NO_FACE_DETECTED" if num_faces == 0 else "MULTIPLE_FACES"
            checks.append(CheckResult(code, False, f"{num_faces} faces", "exactly 1 face"))
            return {
                "file": str(path),
                "mode": mode,
                "passed": False,
                "failed_codes": [c.code for c in checks if not c.passed and c.severity == "HARD"],
                "checks": [asdict(c) for c in checks],
                "metrics": metrics,
            }

        lms = face_res.face_landmarks[0]
        bs = {b.category_name: b.score for b in face_res.face_blendshapes[0]}
        mat = np.array(face_res.facial_transformation_matrixes[0])

        seg_res = self.segmenter.segment(mp_img)
        cat_mask = np.squeeze(seg_res.category_mask.numpy_view())
        if cat_mask.shape[:2] != (h, w):
            cat_mask = cv2.resize(cat_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        bg_conf = np.squeeze(seg_res.confidence_masks[0].numpy_view())
        if bg_conf.shape[:2] != (h, w):
            bg_conf = cv2.resize(bg_conf, (w, h), interpolation=cv2.INTER_LINEAR)
        fg_mask = (1.0 - bg_conf) >= 0.5

        xs = np.array([lm.x * w for lm in lms])
        ys = np.array([lm.y * h for lm in lms])
        face_min_x, face_max_x = float(np.min(xs)), float(np.max(xs))
        face_min_y, face_max_y = float(np.min(ys)), float(np.max(ys))
        face_w = face_max_x - face_min_x
        face_h = face_max_y - face_min_y
        chin_y = float(lms[152].y * h)
        forehead_y = float(lms[10].y * h)

        le_x = float((lms[33].x + lms[133].x) * 0.5 * w)
        le_y = float((lms[33].y + lms[133].y) * 0.5 * h)
        re_x = float((lms[362].x + lms[263].x) * 0.5 * w)
        re_y = float((lms[362].y + lms[263].y) * 0.5 * h)
        eye_mid_x = 0.5 * (le_x + re_x)
        eye_mid_y = 0.5 * (le_y + re_y)
        ipd_px = math.hypot(re_x - le_x, re_y - le_y)
        eye_roll_deg = math.degrees(math.atan2(re_y - le_y, re_x - le_x))
        pitch_deg, yaw_deg, _ = self._matrix_to_euler_deg(mat)

        # Dual crown measurement: top row (including turban/headwear cls 5 above forehead) + PhotoPass 10th-percentile
        yy_grid = np.arange(h)[:, None]
        head_mask = (cat_mask == 1) | (cat_mask == 3) | ((cat_mask == 5) & (yy_grid < forehead_y + face_w * 0.15))
        band_x0 = max(0, int(face_min_x - face_w * 0.22))
        band_x1 = min(w, int(face_max_x + face_w * 0.22))
        row_counts = np.sum(head_mask[:, band_x0:band_x1], axis=1)
        min_row_px = max(6, int(face_w * 0.06))
        valid_rows = np.where(row_counts >= min_row_px)[0]
        crown_y = float(valid_rows[0]) if len(valid_rows) else max(0.0, forehead_y - (chin_y - forehead_y) * 0.25)

        px0, px1 = max(0, int(math.floor(face_min_x))), min(w - 1, int(math.ceil(face_max_x)))
        col_tops = []
        for x in range(px0, px1 + 1):
            yc = np.where(fg_mask[:, x])[0]
            if len(yc):
                col_tops.append(int(yc[0]))
        col_tops.sort()
        crown_p10_y = float(col_tops[int(math.floor(0.1 * (len(col_tops) - 1)))]) if len(col_tops) >= 6 else crown_y

        head_p10_pct = ((chin_y - crown_p10_y) / h) * 100.0
        head_p10_round = int(round(head_p10_pct))
        eye_from_bottom_pct = ((h - eye_mid_y) / h) * 100.0
        face_width_ratio = face_w / w
        face_area_ratio = (face_w * face_h) / (w * h)
        center_offset_pct = abs((eye_mid_x / w) - 0.5) * 100.0

        # Monochrome / B&W check on foreground
        fg_rgb = rgb[cat_mask != 0].astype(np.float32)
        if len(fg_rgb) > 50:
            p95_rb = float(np.percentile(np.abs(fg_rgb[:, 0] - fg_rgb[:, 2]), 95))
            p95_rg = float(np.percentile(np.abs(fg_rgb[:, 0] - fg_rgb[:, 1]), 95))
            is_monochrome = (p95_rb < 11.0 and p95_rg < 9.0)
        else:
            p95_rb, p95_rg, is_monochrome = 30.0, 20.0, False

        # 1. Source resolution floor
        if mode == "source":
            needed_crop_h = max(1.0, chin_y - crown_p10_y) / 0.824
            needed_crop_w = needed_crop_h * (630.0 / 810.0)
            res_ok = (needed_crop_h >= 410.0 and needed_crop_w >= 315.0 and min(w, h) >= 420 and ipd_px >= 82.0)
            checks.append(
                CheckResult(
                    "MIN_RESOLUTION",
                    res_ok,
                    f"src={w}x{h}, crop_h={needed_crop_h:.0f}px, IED={ipd_px:.0f}px",
                    "min(w,h)>=420, crop_h>=410, IED>=82",
                )
            )
            if crown_y <= max(2.0, h * 0.005):
                checks.append(CheckResult("VERTICAL_POSITION", False, f"source crown clipped y={crown_y:.0f}px", "full head unclipped"))

        # 8. Tilted Face
        checks.append(CheckResult("TILTED_FACE", abs(eye_roll_deg) <= 3.0, f"roll={eye_roll_deg:+.2f}°", "|roll| <= 3.0°"))

        # 17. Non Frontal + Eye Gaze
        gaze_max = max(
            bs.get("eyeLookInLeft", 0.0), bs.get("eyeLookOutLeft", 0.0),
            bs.get("eyeLookInRight", 0.0), bs.get("eyeLookOutRight", 0.0),
            bs.get("eyeLookUpLeft", 0.0), bs.get("eyeLookUpRight", 0.0),
            bs.get("eyeLookDownLeft", 0.0), bs.get("eyeLookDownRight", 0.0),
        )
        iris_off = 0.0
        if len(lms) > 473:
            l_span = max(1e-4, abs(lms[133].x - lms[33].x))
            r_span = max(1e-4, abs(lms[263].x - lms[362].x))
            iris_off = max(
                abs((lms[468].x - 0.5 * (lms[33].x + lms[133].x)) / l_span),
                abs((lms[473].x - 0.5 * (lms[362].x + lms[263].x)) / r_span),
            )
        gaze_ok = (gaze_max <= 0.55 and iris_off <= 0.30)
        checks.append(
            CheckResult(
                "NON_FRONTAL",
                abs(yaw_deg) <= 6.5 and abs(pitch_deg) <= 7.5 and gaze_ok,
                f"yaw={yaw_deg:+.1f}°, pitch={pitch_deg:+.1f}°, gaze={gaze_max:.2f}",
                "|yaw|<=6.5°, |pitch|<=7.5°, gaze<=0.55",
            )
        )

        # 16. Eye Closed
        blink_l, blink_r = bs.get("eyeBlinkLeft", 0.0), bs.get("eyeBlinkRight", 0.0)
        ear_l, ear_r = self._eye_aspect_ratio(lms, w, h, True), self._eye_aspect_ratio(lms, w, h, False)
        checks.append(
            CheckResult(
                "EYE_CLOSED",
                blink_l <= 0.45 and blink_r <= 0.45 and min(ear_l, ear_r) >= 0.16,
                f"blink=({blink_l:.2f},{blink_r:.2f}), EAR=({ear_l:.2f},{ear_r:.2f})",
                "blink <= 0.45, EAR >= 0.16",
            )
        )

        gray_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

        # 15. Mouth Open (+ inner-lip visible teeth check)
        jaw_open = bs.get("jawOpen", 0.0)
        smile_avg = 0.5 * (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0))
        lip_gap_norm = (abs(lms[14].y - lms[13].y) * h) / max(1.0, ipd_px)
        teeth_frac = 0.0
        if lip_gap_norm >= 0.032:
            m_left = min(lms[78].x, lms[308].x) * w
            m_right = max(lms[78].x, lms[308].x) * w
            m_span = max(4.0, m_right - m_left)
            mx0 = max(0, min(w - 2, int(math.floor(m_left + m_span * 0.15))))
            mx1 = min(w, max(mx0 + 2, int(math.ceil(m_right - m_span * 0.15))))
            my0 = max(0, min(h - 2, int(math.floor(min(lms[13].y, lms[14].y) * h))))
            my1 = min(h, max(my0 + 1, int(math.ceil(max(lms[13].y, lms[14].y) * h))))
            up_lip_y = max(0, min(h - 1, int(round(lms[0].y * h))))
            lo_lip_y = max(0, min(h - 1, int(round(lms[17].y * h))))
            lip_cx = max(0, min(w - 1, int(round(0.5 * (mx0 + mx1)))))
            ref_lip_lum = 0.5 * (float(gray_full[up_lip_y, lip_cx]) + float(gray_full[lo_lip_y, lip_cx]))
            patch_rgb = rgb[my0:my1, mx0:mx1].astype(np.float32)
            patch_lum = gray_full[my0:my1, mx0:mx1]
            if patch_rgb.size:
                mx_c = np.max(patch_rgb, axis=2)
                mn_c = np.min(patch_rgb, axis=2)
                sat_c = np.where(mx_c > 0, ((mx_c - mn_c) / np.maximum(1.0, mx_c)) * 255.0, 0.0)
                teeth_frac = float(np.mean((patch_lum > 185.0) & (sat_c < 44.0) & (patch_lum > ref_lip_lum + 38.0)))
        teeth_visible = teeth_frac >= 0.14
        checks.append(
            CheckResult(
                "MOUTH_OPEN",
                jaw_open <= 0.12 and lip_gap_norm <= 0.085 and smile_avg <= 0.30 and not teeth_visible,
                f"jaw={jaw_open:.3f}, lip={lip_gap_norm:.3f}, smile={smile_avg:.2f}, teeth={teeth_frac:.2f}",
                "jaw <= 0.12, lip <= 0.085, smile <= 0.30, no teeth",
            )
        )

        # 18. Glasses Reflection (+ Dark Sunglasses, bindi-safe)
        glasses_info = self._detect_glasses(rgb, lms)
        checks.append(
            CheckResult(
                "GLASSES_REFLECTION",
                glasses_info["score"] < 0.45,
                f"score={glasses_info['score']:.2f} (rim={glasses_info['rim_grad']:.1f}, bridge={glasses_info['bridge_grad']:.1f}, dark={glasses_info['dark_lens']})",
                "score < 0.45 (no glasses/sunglasses)",
            )
        )

        # Upper-mid cheek ROIs (OFIQ: above beard!)
        mouth_y = 0.5 * (lms[13].y + lms[14].y) * h
        emd = max(ipd_px * 0.6, mouth_y - eye_mid_y)
        side = max(8, int(round(0.30 * ipd_px)))

        def _cheek_box(cx: float, cy: float) -> Tuple[np.ndarray, np.ndarray]:
            x0 = max(0, min(w - 2, int(round(cx - side * 0.5))))
            y0 = max(0, min(h - 2, int(round(cy + 0.44 * emd))))
            x1 = min(w, x0 + side)
            y1 = min(h, y0 + side)
            return rgb[y0:y1, x0:x1], gray_full[y0:y1, x0:x1]

        lc_rgb, lc_g = _cheek_box(le_x, le_y)
        rc_rgb, rc_g = _cheek_box(re_x, re_y)
        both_cheeks = np.vstack([lc_rgb.reshape(-1, 3), rc_rgb.reshape(-1, 3)]) if lc_rgb.size and rc_rgb.size else np.array([[150, 120, 95]])
        ck_r, ck_g, ck_b = [float(x) for x in np.mean(both_cheeks, axis=0)]
        cheek_rg = ck_r / max(1.0, ck_g)

        # 14. Red Eyes (normalized against local cheek R/G)
        red_eye_frac = self._detect_red_eyes(rgb, lms, ipd_px, cheek_rg)
        checks.append(CheckResult("RED_EYES", red_eye_frac <= 0.06, f"redPupilFrac={red_eye_frac:.3f}", "<= 0.060"))

        # 19. Blurred (face + dedicated eye band)
        fx0, fy0 = max(0, int(face_min_x)), max(0, int(eye_mid_y - ipd_px * 0.45))
        fx1, fy1 = min(w, int(face_max_x)), min(h, int(chin_y - ipd_px * 0.15))
        lap_var, tenengrad = self._measure_roi_sharpness(rgb, fx0, fy0, fx1, fy1, 256)
        eye_lap, _ = self._measure_roi_sharpness(
            rgb,
            max(0, int(le_x - ipd_px * 0.42)),
            max(0, int(eye_mid_y - ipd_px * 0.25)),
            min(w, int(re_x + ipd_px * 0.42)),
            min(h, int(eye_mid_y + ipd_px * 0.25)),
            192,
        )
        checks.append(
            CheckResult(
                "BLURRED",
                lap_var >= 55.0 and tenengrad >= 950.0 and eye_lap >= 38.0,
                f"lapVar={lap_var:.1f}, eyeLap={eye_lap:.1f}, ten={tenengrad:.0f}",
                "lapVar >= 55, eyeLap >= 38, ten >= 950",
            )
        )

        # Face-skin mask stats + OFIQ Shannon Entropy
        skin_mask = (cat_mask == 3)
        if np.sum(skin_mask) < 200:
            skin_mask = np.zeros((h, w), dtype=bool)
            skin_mask[fy0:fy1, fx0:fx1] = True
        skin_vals = gray_full[skin_mask]
        skin_mean = float(np.mean(skin_vals))
        skin_std = float(np.std(skin_vals))
        skin_clipped_hi = float(np.mean(skin_vals > 245.0))
        skin_clipped_lo = float(np.mean(skin_vals < 25.0))
        hist256, _ = np.histogram(skin_vals, bins=256, range=(0, 256))
        probs = hist256[hist256 > 0] / float(np.sum(hist256))
        shannon_h = float(-np.sum(probs * np.log2(probs)))

        # 9. Bad Exposure
        checks.append(
            CheckResult(
                "BAD_EXPOSURE",
                62.0 <= skin_mean <= 198.0 and skin_clipped_hi < 0.05 and skin_clipped_lo < 0.09,
                f"skinL={skin_mean:.1f}, hi={skin_clipped_hi:.3f}, lo={skin_clipped_lo:.3f}",
                "62 <= skinL <= 198",
            )
        )

        # 10. Bad Lighting (upper-mid cheeks + OFIQ histogram intersection + overhead raccoon-eye shadow check)
        left_mean = float(np.mean(lc_g)) if lc_g.size else skin_mean
        right_mean = float(np.mean(rc_g)) if rc_g.size else skin_mean
        lr_diff = abs(left_mean - right_mean)
        lr_asym = lr_diff / max(1.0, left_mean + right_mean)
        hl, _ = np.histogram(lc_g, bins=32, range=(0, 256))
        hr, _ = np.histogram(rc_g, bins=32, range=(0, 256))
        hist_int = float(np.minimum(hl / max(1, hl.sum()), hr / max(1, hr.sum())).sum())

        def _under_eye_mean(ex: float, low_lid_y: float) -> float:
            ux0 = max(0, min(w - 2, int(round(ex - ipd_px * 0.14))))
            ux1 = min(w, max(ux0 + 2, int(round(ex + ipd_px * 0.14))))
            uy0 = max(0, min(h - 2, int(round(low_lid_y + ipd_px * 0.05))))
            uy1 = min(h, max(uy0 + 2, int(round(low_lid_y + ipd_px * 0.19))))
            patch = gray_full[uy0:uy1, ux0:ux1]
            return float(np.mean(patch)) if patch.size else skin_mean

        under_eye_mean = 0.5 * (_under_eye_mean(le_x, lms[145].y * h) + _under_eye_mean(re_x, lms[374].y * h))
        cheek_avg_l = 0.5 * (left_mean + right_mean)
        overhead_shadow = (cheek_avg_l > 95.0) and (under_eye_mean < cheek_avg_l * 0.58) and ((cheek_avg_l - under_eye_mean) > 48.0)
        checks.append(
            CheckResult(
                "BAD_LIGHTING",
                lr_asym <= 0.16 and lr_diff <= 46.0 and (hist_int >= 0.20 or lr_asym <= 0.10) and not overhead_shadow,
                f"L={left_mean:.1f}, R={right_mean:.1f}, asym={lr_asym:.3f}, H={hist_int:.2f}, underEye={under_eye_mean:.1f}",
                "asym <= 0.16, diff <= 46, even eye sockets",
            )
        )

        # 11. Low Dynamic
        fg_vals = gray_full[cat_mask != 0] if np.sum(cat_mask != 0) > 200 else gray_full.ravel()
        fg_range = float(np.percentile(fg_vals, 95) - np.percentile(fg_vals, 5))
        checks.append(
            CheckResult(
                "LOW_DYNAMIC",
                fg_range >= 82.0 and skin_std >= 14.0 and shannon_h >= 5.4,
                f"fgRange={fg_range:.1f}, skinStd={skin_std:.1f}, H={shannon_h:.2f}b",
                "fgRange >= 82, skinStd >= 14, H >= 5.4b",
            )
        )

        # 12. Unnatural Color (Monochrome hard-block + OFIQ CIELAB + skin-luminance-fair RGB ratios)
        lab_px = cv2.cvtColor(np.uint8([[[int(round(ck_r)), int(round(ck_g)), int(round(ck_b))]]]), cv2.COLOR_RGB2LAB)[0, 0].astype(float)
        lab_a, lab_b = lab_px[1] - 128.0, lab_px[2] - 128.0
        skin_rgb = rgb[skin_mask].astype(np.float32)
        sr, sg, sb = float(np.mean(skin_rgb[:, 0])), float(np.mean(skin_rgb[:, 1])), float(np.mean(skin_rgb[:, 2]))
        rg_ratio, rb_ratio, gb_ratio = sr / max(1.0, sg), sr / max(1.0, sb), sg / max(1.0, sb)
        dark_boost = max(0.0, min(1.0, (108.0 - skin_mean) / 45.0))
        max_rg = 1.54 + dark_boost * 0.12
        max_rb = 2.20 + dark_boost * 0.35
        max_gb = 1.65 + dark_boost * 0.15
        lab_ok = (4.0 <= lab_a <= 28.0) and (4.0 <= lab_b <= 38.0)
        rgb_ok = (1.05 <= rg_ratio <= max_rg) and (1.14 <= rb_ratio <= max_rb) and (1.01 <= gb_ratio <= max_gb)
        color_ok = (not is_monochrome) and lab_ok and rgb_ok
        checks.append(
            CheckResult(
                "UNNATURAL_COLOR",
                color_ok,
                "MONOCHROME_BW" if is_monochrome else f"Lab=({lab_a:.1f},{lab_b:.1f}), R/G={rg_ratio:.2f}, R/B={rb_ratio:.2f}",
                "Color Lab a:4..28 b:4..38",
            )
        )

        # 13. Hot Spots
        hsv_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        skin_hsv = hsv_full[skin_mask]
        hotspot_frac = float(np.mean((skin_hsv[:, 2] > 238) & (skin_hsv[:, 1] < 38))) if len(skin_hsv) else 0.0
        checks.append(CheckResult("HOT_SPOTS", hotspot_frac <= 0.012, f"faceGlare={hotspot_frac*100:.2f}%", "<= 1.20%"))

        # Export-only strict Passport Seva + PhotoPass.ai Exact + OFIQ + Orthogonal CV gates
        bg_metrics: Dict[str, Any] = {}
        photopass_res: Dict[str, Any] = {}
        if mode == "export":
            # Layer 2: Exact PhotoPass.ai /check Mirror (ZERO WARN, ZERO FAIL!)
            photopass_res = self._photopass_exact_audit(rgb)
            checks.append(
                CheckResult(
                    "PHOTOPASS_EXACT_PASS",
                    photopass_res["passed"],
                    f"head={photopass_res['head_pct']}% ({photopass_res['head_status']}), bgY={photopass_res['bg_med_luma']}, std={photopass_res['bg_std']}",
                    "PhotoPass head 80-85% PASS (zero WARN) & pure white BG",
                )
            )

            # Layer 3: OFIQ InterEyeDistance >= 90px
            checks.append(CheckResult("OFIQ_IED_MIN", ipd_px >= 90.0, f"IED={ipd_px:.1f}px", ">= 90px (ISO 19794-5/29794-5)"))

            # 3. Face Length Ratio (exact 80-85% rounded)
            checks.append(
                CheckResult(
                    "FACE_LENGTH_RATIO",
                    (not photopass_res["cutoff"]) and (80 <= head_p10_round <= 85),
                    f"headP10={head_p10_pct:.1f}% (round={head_p10_round}%)",
                    "80-85% exact (PhotoPass + MEA)",
                )
            )
            # 4. Face Width Ratio + GPSP 2.0 Face Area Ratio (0.26..0.60)
            checks.append(
                CheckResult(
                    "FACE_WIDTH_RATIO",
                    0.42 <= face_width_ratio <= 0.68 and 0.26 <= face_area_ratio <= 0.60,
                    f"faceW={face_width_ratio*100:.1f}%, area={face_area_ratio:.2f}",
                    "W 42-68%, area 0.26-0.60",
                )
            )
            # 5. Horizontal Position
            checks.append(
                CheckResult("HORIZONTAL_POSITION", center_offset_pct <= 3.0, f"offset={center_offset_pct:.2f}%", "<= 3.0% from center")
            )
            # 6. Vertical Position + Layer 4 Bottom Torso Continuity Guard
            bottom_fg = float(np.mean(cat_mask[max(0, h - 6) : h, int(w * 0.2) : int(w * 0.8)] != 0))
            vert_ok = (46.0 <= eye_from_bottom_pct <= 66.0) and (14.0 <= crown_y <= 105.0) and (bottom_fg >= 0.18)
            checks.append(
                CheckResult(
                    "VERTICAL_POSITION",
                    vert_ok,
                    f"eyeBot={eye_from_bottom_pct:.1f}%, crownY={crown_y:.0f}px, botFG={bottom_fg*100:.0f}%",
                    "eye 46-66%, crown 14-105px, botFG>=18%",
                )
            )

            # 7. Non Uniform Background (+ close 1..5px chroma halo + OFIQ Scharr BG gradient + top border!)
            bg_raw = (cat_mask == 0).astype(np.uint8)
            bg_eroded = cv2.erode(bg_raw, np.ones((7, 7), np.uint8), iterations=1) > 0
            if np.sum(bg_eroded) > 100:
                bg_pixels = rgb[bg_eroded].astype(np.float32)
                mean_rgb = np.mean(bg_pixels, axis=0)
                min_ch = float(np.min(mean_rgb))
                tint_delta = float(np.max(mean_rgb) - np.min(mean_rgb))
                bg_lum = 0.299 * bg_pixels[:, 0] + 0.587 * bg_pixels[:, 1] + 0.114 * bg_pixels[:, 2]
                bg_std = float(np.std(bg_lum))
                pct_pure = float(np.mean(bg_lum >= 245.0)) * 100.0
                # OFIQ Scharr gradient on BG
                scharr_x = cv2.Scharr(gray_full, cv2.CV_32F, 1, 0)
                scharr_y = cv2.Scharr(gray_full, cv2.CV_32F, 0, 1)
                scharr_mag = np.sqrt(scharr_x * scharr_x + scharr_y * scharr_y)
                bg_scharr = float(np.mean(scharr_mag[bg_eroded]))
            else:
                mean_rgb = np.array([0.0, 0.0, 0.0])
                min_ch, tint_delta, bg_std, pct_pure, bg_scharr = 0.0, 255.0, 255.0, 0.0, 999.0

            fg_raw = (cat_mask != 0).astype(np.uint8)
            ring_outer = cv2.dilate(fg_raw, np.ones((11, 11), np.uint8), iterations=1)
            ring_inner = cv2.dilate(fg_raw, np.ones((3, 3), np.uint8), iterations=1)
            halo_ring = (ring_outer > 0) & (ring_inner == 0) & (bg_raw > 0)
            if np.sum(halo_ring) > 50:
                halo_lum = gray_full[halo_ring]
                halo_rgb = rgb[halo_ring].astype(np.float32)
                halo_mean, halo_p10 = float(np.mean(halo_lum)), float(np.percentile(halo_lum, 10))
                halo_chroma = float(np.mean(np.max(halo_rgb, axis=1) - np.min(halo_rgb, axis=1)))
            else:
                halo_mean, halo_p10, halo_chroma = 255.0, 255.0, 0.0

            bg_ok = (
                min_ch >= 246.0
                and tint_delta <= 4.0
                and bg_std <= 6.5
                and pct_pure >= 96.0
                and halo_mean >= 238.0
                and halo_p10 >= 210.0
                and halo_chroma <= 8.0
                and bg_scharr <= 25.0
            )
            checks.append(
                CheckResult(
                    "NON_UNIFORM_BG",
                    bg_ok,
                    f"RGB=({mean_rgb[0]:.0f},{mean_rgb[1]:.0f},{mean_rgb[2]:.0f}), std={bg_std:.1f}, halo={halo_mean:.0f}, scharr={bg_scharr:.1f}",
                    "RGB>=246, std<=6.5, halo>=238, scharr<=25",
                )
            )
            bg_metrics = {
                "mean_rgb": [round(float(x), 1) for x in mean_rgb],
                "bg_std": round(bg_std, 2),
                "pct_pure": round(pct_pure, 1),
                "halo_mean": round(halo_mean, 1),
                "halo_p10": round(halo_p10, 1),
                "halo_chroma": round(halo_chroma, 2),
                "bg_scharr": round(bg_scharr, 2),
            }

            # Layer 4: Orthogonal OpenCV Haar Cross-Check (independent non-MediaPipe detector!)
            if self.haar_face is not None:
                haar_faces = self.haar_face.detectMultiScale(gray_full.astype(np.uint8), scaleFactor=1.1, minNeighbors=5, minSize=(160, 160))
                haar_ok = len(haar_faces) == 1
                checks.append(
                    CheckResult(
                        "OPENCV_HAAR_CROSSCHECK",
                        haar_ok,
                        f"{len(haar_faces)} frontal face(s)",
                        "1 frontal face detected independently by OpenCV Haar",
                    )
                )

        metrics.update(
            {
                "crown_y": round(crown_y, 1),
                "crown_p10_y": round(crown_p10_y, 1),
                "chin_y": round(chin_y, 1),
                "eye_mid_y": round(eye_mid_y, 1),
                "head_height_pct": round(head_p10_pct, 2),
                "head_p10_round": head_p10_round,
                "ipd_px": round(ipd_px, 1),
                "eye_from_bottom_pct": round(eye_from_bottom_pct, 2),
                "face_area_ratio": round(face_area_ratio, 3),
                "face_width_ratio": round(face_width_ratio, 3),
                "center_offset_pct": round(center_offset_pct, 2),
                "eye_roll_deg": round(eye_roll_deg, 2),
                "yaw_deg": round(yaw_deg, 2),
                "pitch_deg": round(pitch_deg, 2),
                "gaze_max": round(gaze_max, 2),
                "lap_var": round(lap_var, 1),
                "eye_lap": round(eye_lap, 1),
                "tenengrad": round(tenengrad, 1),
                "skin_mean_l": round(skin_mean, 1),
                "skin_std": round(skin_std, 1),
                "shannon_h": round(shannon_h, 2),
                "fg_range": round(fg_range, 1),
                "lighting_lr_diff": round(lr_diff, 1),
                "lighting_asym": round(lr_asym, 3),
                "hist_int": round(hist_int, 2),
                "lab_a": round(lab_a, 1),
                "lab_b": round(lab_b, 1),
                "is_monochrome": is_monochrome,
                "hotspot_frac": round(hotspot_frac, 4),
                "red_eye_frac": red_eye_frac,
                "glasses": glasses_info,
                "background": bg_metrics,
                "photopass_exact": photopass_res,
            }
        )

        failed_hard = [c.code for c in checks if not c.passed and c.severity == "HARD"]
        passed = len(failed_hard) == 0

        if save_contact_sheet is not None:
            self._render_contact_sheet(
                rgb=rgb,
                cat_mask=cat_mask,
                crown_y=crown_y,
                chin_y=chin_y,
                eye_mid_y=eye_mid_y,
                eye_mid_x=eye_mid_x,
                checks=checks,
                passed=passed,
                out_path=save_contact_sheet,
                title=path.name,
            )

        return {
            "file": str(path),
            "mode": mode,
            "passed": passed,
            "failed_codes": failed_hard,
            "checks": [asdict(c) for c in checks],
            "metrics": metrics,
        }

    @staticmethod
    def _render_contact_sheet(
        rgb: np.ndarray,
        cat_mask: np.ndarray,
        crown_y: float,
        chin_y: float,
        eye_mid_y: float,
        eye_mid_x: float,
        checks: List[CheckResult],
        passed: bool,
        out_path: Path,
        title: str,
    ) -> None:
        target_h = 740
        h, w = rgb.shape[:2]
        scale = target_h / float(h)
        target_w = int(round(w * scale))

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        guide = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)

        cy, chy = int(round(crown_y * scale)), int(round(chin_y * scale))
        ey, ex = int(round(eye_mid_y * scale)), int(round(eye_mid_x * scale))
        cv2.line(guide, (0, cy), (target_w, cy), (0, 200, 0), 2)
        cv2.line(guide, (0, chy), (target_w, chy), (0, 200, 0), 2)
        cv2.line(guide, (0, ey), (target_w, ey), (255, 160, 0), 2)
        cv2.line(guide, (target_w // 2, 0), (target_w // 2, target_h), (200, 200, 200), 1)
        cv2.line(guide, (ex, 0), (ex, target_h), (0, 220, 220), 1)

        palette = np.array(
            [
                [245, 245, 245],
                [60, 40, 180],
                [200, 180, 140],
                [80, 200, 120],
                [180, 120, 60],
                [180, 60, 180],
            ],
            dtype=np.uint8,
        )
        seg_small = cv2.resize(palette[np.clip(cat_mask, 0, 5)], (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        seg_blend = cv2.addWeighted(cv2.resize(bgr, (target_w, target_h)), 0.45, seg_small, 0.55, 0)

        panel_w = 600
        ledger = np.full((target_h, panel_w, 3), 24, dtype=np.uint8)
        status_color = (60, 200, 90) if passed else (60, 70, 235)
        status_text = "PASS - 4-LAYER VERIFIED" if passed else "FAIL - BLOCKED"
        cv2.rectangle(ledger, (0, 0), (panel_w, 46), status_color, -1)
        cv2.putText(ledger, f"{status_text} | {title}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2)

        y = 66
        for c in checks:
            mark = "OK" if c.passed else "XX"
            col = (90, 225, 120) if c.passed else (90, 100, 255)
            line = f"[{mark}] {c.code:22s} {c.measured}"
            cv2.putText(ledger, line[:80], (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.39, col, 1, cv2.LINE_AA)
            y += 23
            if y > target_h - 8:
                break

        sheet = np.hstack([guide, seg_blend, ledger])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), sheet)


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent 4-Layer Passport Seva Binary + PhotoPass + OFIQ + OpenCV Oracle")
    parser.add_argument("image", type=Path)
    parser.add_argument("--mode", choices=["export", "source"], default="export")
    parser.add_argument("--profile", choices=["india_passport", "print4x6", "signature"], default="india_passport")
    parser.add_argument("--contact-sheet", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if args.profile in ("print4x6", "signature"):
        checks, binfo = audit_binary_jpeg(args.image, profile=args.profile)
        failed = [c.code for c in checks if not c.passed and c.severity == "HARD"]
        report = {
            "file": str(args.image),
            "profile": args.profile,
            "passed": len(failed) == 0,
            "failed_codes": failed,
            "checks": [asdict(c) for c in checks],
            "metrics": {"binary": binfo},
        }
    else:
        oracle = VisionOracle()
        report = oracle.audit_image(args.image, mode=args.mode, save_contact_sheet=args.contact_sheet)

    txt = json.dumps(report, indent=2)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(txt)
    print(txt)
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
