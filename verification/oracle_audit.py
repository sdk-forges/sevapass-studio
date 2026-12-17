#!/usr/bin/env python3
"""
Independent Binary JPEG Forensic + 19-Rule Passport Seva (GPSP 2.0) Vision Audit Oracle.

Maps 1-to-1 to all 19 official India Passport Seva automated validator rules:
  1. MIN_RESOLUTION       (630x810 exact, color baseline SOF0 JPEG, <=250 KB / 100-198 KB sweet spot, 457 DPI)
  2. IMAGE_RATIO          (exact 7:9 portrait ratio)
  3. FACE_LENGTH_RATIO    (crown-to-chin head height 76-86% of frame)
  4. FACE_WIDTH_RATIO     (face width ratio 42-70% of frame)
  5. HORIZONTAL_POSITION  (face/eye midpoint centered within +/-3.0%)
  6. VERTICAL_POSITION    (eye height 42-62% from bottom & crown inside 12-95px from top)
  7. NON_UNIFORM_BG       (pure neutral white RGB>=248, std<=6, zero hair edge halo)
  8. TILTED_FACE          (|eye_roll| <= 3.0 deg)
  9. BAD_EXPOSURE         (balanced skin luminance 68-220, low clipping)
 10. BAD_LIGHTING         (symmetric left/right cheek brightness asym <= 0.18, diff <= 52)
 11. LOW_DYNAMIC          (foreground dynamic range p95-p5 >= 85 & skin std >= 14)
 12. UNNATURAL_COLOR      (natural daylight skin R/G, R/B, G/B chromaticity)
 13. HOT_SPOTS            (no specular flash glare hot spots on face <= 1.2% & uniform bg)
 14. RED_EYES             (no red-eye pupil spikes inside iris landmarks)
 15. MOUTH_OPEN           (mouth closed, jawOpen <= 0.12, lipGap/IPD <= 0.085, neutral expression)
 16. EYE_CLOSED           (both eyes open, blink <= 0.45, EAR >= 0.16)
 17. NON_FRONTAL          (looking straight ahead, |yaw| <= 7 deg, |pitch| <= 8 deg)
 18. GLASSES_REFLECTION   (no eyeglasses / reflections, calibrated score < 0.45)
 19. BLURRED              (sharp eye + inner-face ROI lapVar >= 42, tenengrad >= 650)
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

MODELS_DIR = Path(__file__).resolve().parent.parent / "public" / "models"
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


# ---------------------------------------------------------------------------
# Gate 3: Raw Binary JPEG Forensic Parser (Zero Trust)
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
    orient_ok = orient in (None, 1)
    checks.append(CheckResult("EXIF_ORIENTATION_STRIPPED", orient_ok, str(orient), "None or 1 (upright pixels baked)"))

    w, h = binfo["sof_width"], binfo["sof_height"]
    xdpi, ydpi = binfo["jfif_x_dpi"], binfo["jfif_y_dpi"]

    if profile == "india_passport":
        dim_ok = (w == 630 and h == 810)
        checks.append(CheckResult("MIN_RESOLUTION", dim_ok, f"{w}x{h}", "630x810 exact"))

        ratio_ok = bool(w and h and abs((w / h) - (630.0 / 810.0)) < 1e-4)
        checks.append(CheckResult("IMAGE_RATIO", ratio_ok, f"{w}:{h}" if w and h else "invalid", "7:9 exact (630x810)"))

        dpi_ok = (binfo["jfif_found"] and xdpi == 457 and ydpi == 457)
        checks.append(CheckResult("JFIF_DPI_METADATA", dpi_ok, f"{xdpi}x{ydpi} DPI", "457x457 DPI (35x45mm)"))

        size_ok = (100.0 <= kb <= 198.0)
        checks.append(CheckResult("FILE_SIZE_SWEET_SPOT", size_ok, f"{kb:.1f} KB", "100.0-198.0 KB (strict inside 10-250 KB)"))

    elif profile == "print4x6":
        dim_ok = (w == 1800 and h == 1200)
        checks.append(CheckResult("EXACT_PIXEL_DIMENSIONS", dim_ok, f"{w}x{h}", "1800x1200 exact (6x4 in @ 300 DPI)"))
        dpi_ok = (binfo["jfif_found"] and xdpi == 300 and ydpi == 300)
        checks.append(CheckResult("JFIF_DPI_METADATA", dpi_ok, f"{xdpi}x{ydpi} DPI", "300x300 DPI"))
        size_ok = (50.0 <= kb <= 4096.0)
        checks.append(CheckResult("FILE_SIZE_SWEET_SPOT", size_ok, f"{kb:.1f} KB", "50-4096 KB"))

    elif profile == "signature":
        dim_ok = (w is not None and h is not None and 200 <= w <= 900 and 60 <= h <= 400 and w > h)
        checks.append(CheckResult("SIGNATURE_DIMENSIONS", dim_ok, f"{w}x{h}", "landscape 200-900 x 60-400"))
        size_ok = (5.0 <= kb <= 95.0)
        checks.append(CheckResult("SIGNATURE_FILE_SIZE", size_ok, f"{kb:.1f} KB", "5.0-95.0 KB (<100 KB GPSP 2.0)"))

    return checks, binfo


# ---------------------------------------------------------------------------
# Gate 4: Independent 19-Rule Biometric & Pixel Vision Oracle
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

    def _detect_glasses(self, rgb: np.ndarray, lms: List[Any]) -> Dict[str, float]:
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
            return {"bridge_grad": 0.0, "bridge_dark_drop": 0.0, "rim_grad": 0.0, "glare_ratio": 0.0, "score": 0.0}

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
        glare_ratio = float(max(glare_fracs)) if glare_fracs else 0.0

        score = 0.0
        if rim_grad > 115.0:
            score += min(1.0, (rim_grad - 115.0) / 80.0) * 0.70
        if rim_grad > 55.0 and bridge_grad > 68.0:
            score += 0.55
        if bridge_grad > 95.0 and bridge_dark_drop > 45.0:
            score += 0.45
        if glare_ratio > 0.018:
            score += 0.35

        return {
            "bridge_grad": round(bridge_grad, 2),
            "bridge_dark_drop": round(bridge_dark_drop, 2),
            "rim_grad": round(rim_grad, 2),
            "glare_ratio": round(glare_ratio, 4),
            "score": round(min(1.0, score), 3),
        }

    @staticmethod
    def _detect_red_eyes(rgb: np.ndarray, lms: List[Any], ipd_px: float) -> float:
        """Detect flash red-eye fraction strictly inside left/right iris circles (landmarks 468, 473)."""
        if len(lms) <= 473:
            return 0.0
        h, w = rgb.shape[:2]
        r = max(4, int(round(ipd_px * 0.085)))
        max_frac = 0.0
        for idx in (468, 473):
            cx, cy = int(round(lms[idx].x * w)), int(round(lms[idx].y * h))
            x0, x1 = max(0, cx - r), min(w, cx + r + 1)
            y0, y1 = max(0, cy - r), min(h, cy + r + 1)
            patch = rgb[y0:y1, x0:x1].astype(np.float32)
            if patch.size == 0:
                continue
            R, G, B = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
            gb_avg = 0.5 * (G + B)
            red_px = (R > 125.0) & (R > 1.70 * (gb_avg + 1.0)) & ((R - np.maximum(G, B)) > 45.0)
            max_frac = max(max_frac, float(np.mean(red_px)))
        return round(max_frac, 4)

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

        xs = np.array([lm.x * w for lm in lms])
        ys = np.array([lm.y * h for lm in lms])
        face_min_x, face_max_x = float(np.min(xs)), float(np.max(xs))
        face_min_y, face_max_y = float(np.min(ys)), float(np.max(ys))
        face_w = face_max_x - face_min_x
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
        pitch_deg, yaw_deg, mat_roll_deg = self._matrix_to_euler_deg(mat)

        # True crown of head (hair + face-skin mask in face horizontal band)
        head_mask = (cat_mask == 1) | (cat_mask == 3)
        band_x0 = max(0, int(face_min_x - face_w * 0.25))
        band_x1 = min(w, int(face_max_x + face_w * 0.25))
        row_counts = np.sum(head_mask[:, band_x0:band_x1], axis=1)
        min_row_px = max(6, int(face_w * 0.06))
        valid_rows = np.where(row_counts >= min_row_px)[0]
        crown_y = float(valid_rows[0]) if len(valid_rows) else max(0.0, forehead_y - (chin_y - forehead_y) * 0.25)
        head_h_px = max(1.0, chin_y - crown_y)
        head_height_pct = (head_h_px / h) * 100.0
        eye_from_bottom_pct = ((h - eye_mid_y) / h) * 100.0
        face_width_ratio = face_w / w
        face_area_ratio = (face_w * (face_max_y - face_min_y)) / (w * h)
        center_offset_pct = abs((eye_mid_x / w) - 0.5) * 100.0

        # 1. Source Minimum Resolution floor (allows 600x600 pharmacy photos, blocks tiny 240x320 upscale traps)
        if mode == "source":
            needed_crop_h = head_h_px / 0.80
            needed_crop_w = needed_crop_h * (630.0 / 810.0)
            res_ok = (needed_crop_h >= 380.0 and needed_crop_w >= 295.0 and min(w, h) >= 420)
            checks.append(
                CheckResult(
                    "MIN_RESOLUTION",
                    res_ok,
                    f"src={w}x{h}, crop_h={needed_crop_h:.0f}px",
                    "min(w,h) >= 420px & crop_h >= 380px",
                )
            )

        # 8. Tilted Face
        checks.append(
            CheckResult(
                "TILTED_FACE",
                abs(eye_roll_deg) <= 3.0,
                f"roll={eye_roll_deg:+.2f}°",
                "|roll| <= 3.0°",
            )
        )

        # 17. Non Frontal
        checks.append(
            CheckResult(
                "NON_FRONTAL",
                abs(yaw_deg) <= 7.0 and abs(pitch_deg) <= 8.0,
                f"yaw={yaw_deg:+.2f}°, pitch={pitch_deg:+.2f}°",
                "|yaw| <= 7.0°, |pitch| <= 8.0°",
            )
        )

        # 16. Eye Closed
        blink_l, blink_r = bs.get("eyeBlinkLeft", 0.0), bs.get("eyeBlinkRight", 0.0)
        ear_l, ear_r = self._eye_aspect_ratio(lms, w, h, True), self._eye_aspect_ratio(lms, w, h, False)
        eyes_ok = (blink_l <= 0.45 and blink_r <= 0.45 and min(ear_l, ear_r) >= 0.16)
        checks.append(
            CheckResult(
                "EYE_CLOSED",
                eyes_ok,
                f"blink=({blink_l:.2f},{blink_r:.2f}), EAR=({ear_l:.2f},{ear_r:.2f})",
                "blink <= 0.45, EAR >= 0.16",
            )
        )

        # 15. Mouth Open (+ neutral expression)
        jaw_open = bs.get("jawOpen", 0.0)
        smile_avg = 0.5 * (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0))
        lip_gap_norm = (abs(lms[14].y - lms[13].y) * h) / max(1.0, ipd_px)
        mouth_ok = (jaw_open <= 0.12 and lip_gap_norm <= 0.085 and smile_avg <= 0.35)
        checks.append(
            CheckResult(
                "MOUTH_OPEN",
                mouth_ok,
                f"jaw={jaw_open:.3f}, lip={lip_gap_norm:.3f}, smile={smile_avg:.2f}",
                "jaw <= 0.12, lip <= 0.085, smile <= 0.35",
            )
        )

        # 18. Glasses Reflection
        glasses_info = self._detect_glasses(rgb, lms)
        checks.append(
            CheckResult(
                "GLASSES_REFLECTION",
                glasses_info["score"] < 0.45,
                f"score={glasses_info['score']:.2f} (rim={glasses_info['rim_grad']:.1f}, bridge={glasses_info['bridge_grad']:.1f})",
                "score < 0.45 (no glasses)",
            )
        )

        # 14. Red Eyes
        red_eye_frac = self._detect_red_eyes(rgb, lms, ipd_px)
        checks.append(
            CheckResult(
                "RED_EYES",
                red_eye_frac <= 0.06,
                f"redPupilFrac={red_eye_frac:.3f}",
                "<= 0.060",
            )
        )

        # 19. Blurred (scale-normalized eye + inner face ROI)
        fx0, fy0 = max(0, int(face_min_x)), max(0, int(eye_mid_y - ipd_px * 0.45))
        fx1, fy1 = min(w, int(face_max_x)), min(h, int(chin_y - ipd_px * 0.15))
        face_roi = rgb[fy0:fy1, fx0:fx1]
        if face_roi.size > 0 and face_roi.shape[0] > 16 and face_roi.shape[1] > 16:
            scale = 256.0 / max(1.0, face_roi.shape[1])
            norm_roi = cv2.resize(
                face_roi,
                (256, max(16, int(round(face_roi.shape[0] * scale)))),
                interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
            )
            gray_roi = cv2.cvtColor(norm_roi, cv2.COLOR_RGB2GRAY).astype(np.float64)
            roi_std = float(np.std(gray_roi))
            # Contrast-normalize ROI to std=42 so blur measures true optical focus, not dimness/low contrast
            if roi_std > 3.0:
                norm_gray = (gray_roi - float(np.mean(gray_roi))) * (42.0 / roi_std) + 128.0
            else:
                norm_gray = gray_roi
            lap_var = float(cv2.Laplacian(norm_gray, cv2.CV_64F).var())
            gx = cv2.Sobel(norm_gray, cv2.CV_64F, 1, 0, ksize=3)
            gy = cv2.Sobel(norm_gray, cv2.CV_64F, 0, 1, ksize=3)
            tenengrad = float(np.mean(gx * gx + gy * gy))
        else:
            lap_var, tenengrad = 0.0, 0.0

        checks.append(
            CheckResult(
                "BLURRED",
                lap_var >= 55.0 and tenengrad >= 950.0,
                f"lapVar={lap_var:.1f}, tenengrad={tenengrad:.0f}",
                "lapVar >= 55.0, tenengrad >= 950",
            )
        )

        # Face-skin mask (class 3) for Exposure, Lighting, Color, Hot Spots, Dynamic Range
        gray_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        skin_mask = (cat_mask == 3)
        if np.sum(skin_mask) < 200:
            skin_mask = np.zeros((h, w), dtype=bool)
            skin_mask[fy0:fy1, fx0:fx1] = True

        skin_vals = gray_full[skin_mask]
        skin_mean = float(np.mean(skin_vals))
        skin_std = float(np.std(skin_vals))
        skin_clipped_hi = float(np.mean(skin_vals > 245.0))
        skin_clipped_lo = float(np.mean(skin_vals < 25.0))

        # 9. Bad Exposure
        exposure_ok = (68.0 <= skin_mean <= 220.0 and skin_clipped_hi < 0.05 and skin_clipped_lo < 0.08)
        checks.append(
            CheckResult(
                "BAD_EXPOSURE",
                exposure_ok,
                f"skinL={skin_mean:.1f}, hiClip={skin_clipped_hi:.3f}, loClip={skin_clipped_lo:.3f}",
                "68 <= skinL <= 220",
            )
        )

        # 10. Bad Lighting (symmetric cheek illumination)
        def _cheek_patch(idx: int) -> float:
            cx, cy = int(lms[idx].x * w), int(lms[idx].y * h)
            r = max(4, int(ipd_px * 0.08))
            patch = gray_full[max(0, cy - r) : min(h, cy + r), max(0, cx - r) : min(w, cx + r)]
            return float(np.mean(patch)) if patch.size else skin_mean

        left_mean = float(np.mean([_cheek_patch(50), _cheek_patch(101), _cheek_patch(205), _cheek_patch(118)]))
        right_mean = float(np.mean([_cheek_patch(280), _cheek_patch(330), _cheek_patch(425), _cheek_patch(347)]))
        lr_diff = abs(left_mean - right_mean)
        lr_asym = lr_diff / max(1.0, left_mean + right_mean)
        checks.append(
            CheckResult(
                "BAD_LIGHTING",
                lr_asym <= 0.18 and lr_diff <= 52.0,
                f"L={left_mean:.1f}, R={right_mean:.1f}, asym={lr_asym:.3f}",
                "asym <= 0.18, diff <= 52",
            )
        )

        # 11. Low Dynamic Range (foreground tonal spread + skin contrast)
        fg_mask = (cat_mask != 0)
        fg_vals = gray_full[fg_mask] if np.sum(fg_mask) > 200 else gray_full.ravel()
        fg_p5 = float(np.percentile(fg_vals, 5))
        fg_p95 = float(np.percentile(fg_vals, 95))
        fg_range = fg_p95 - fg_p5
        dyn_ok = (fg_range >= 82.0 and skin_std >= 14.0)
        checks.append(
            CheckResult(
                "LOW_DYNAMIC",
                dyn_ok,
                f"fgRange={fg_range:.1f}, skinStd={skin_std:.1f}",
                "fgRange >= 82, skinStd >= 14",
            )
        )

        # 12. Unnatural Color (natural daylight skin chromaticity ratios)
        skin_rgb = rgb[skin_mask].astype(np.float32)
        sr, sg, sb = float(np.mean(skin_rgb[:, 0])), float(np.mean(skin_rgb[:, 1])), float(np.mean(skin_rgb[:, 2]))
        rg_ratio = sr / max(1.0, sg)
        rb_ratio = sr / max(1.0, sb)
        gb_ratio = sg / max(1.0, sb)
        color_ok = (1.06 <= rg_ratio <= 1.52) and (1.15 <= rb_ratio <= 2.15) and (1.02 <= gb_ratio <= 1.62)
        checks.append(
            CheckResult(
                "UNNATURAL_COLOR",
                color_ok,
                f"R/G={rg_ratio:.2f}, R/B={rb_ratio:.2f}, G/B={gb_ratio:.2f}",
                "R/G 1.06-1.52, R/B 1.15-2.15, G/B 1.02-1.62",
            )
        )

        # 13. Hot Spots (specular glare blobs on face-skin: high brightness + low saturation)
        hsv_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        skin_hsv = hsv_full[skin_mask]
        hotspot_px = (skin_hsv[:, 2] > 238) & (skin_hsv[:, 1] < 38)
        hotspot_frac = float(np.mean(hotspot_px)) if len(skin_hsv) else 0.0
        checks.append(
            CheckResult(
                "HOT_SPOTS",
                hotspot_frac <= 0.012,
                f"faceGlare={hotspot_frac*100:.2f}%",
                "<= 1.20%",
            )
        )

        # Export-only strict Passport Seva framing & pure-white background rules
        bg_metrics: Dict[str, Any] = {}
        if mode == "export":
            # 3. Face Length Ratio
            checks.append(
                CheckResult(
                    "FACE_LENGTH_RATIO",
                    76.0 <= head_height_pct <= 86.0,
                    f"headHeight={head_height_pct:.1f}%",
                    "76.0-86.0% (ICAO 80-85% target)",
                )
            )
            # 4. Face Width Ratio
            checks.append(
                CheckResult(
                    "FACE_WIDTH_RATIO",
                    0.42 <= face_width_ratio <= 0.70,
                    f"faceWidth={face_width_ratio*100:.1f}% (area={face_area_ratio:.2f})",
                    "42-70% of frame width",
                )
            )
            # 5. Horizontal Position
            checks.append(
                CheckResult(
                    "HORIZONTAL_POSITION",
                    center_offset_pct <= 3.0,
                    f"offset={center_offset_pct:.2f}%",
                    "<= 3.0% from center",
                )
            )
            # 6. Vertical Position
            vert_ok = (42.0 <= eye_from_bottom_pct <= 62.0) and (12.0 <= crown_y <= 95.0)
            checks.append(
                CheckResult(
                    "VERTICAL_POSITION",
                    vert_ok,
                    f"eyeFromBot={eye_from_bottom_pct:.1f}%, crownY={crown_y:.0f}px",
                    "eye 42-62% from bottom, crown 12-95px",
                )
            )

            # 7. Non Uniform Background (+ zero hair halo)
            bg_raw = (cat_mask == 0).astype(np.uint8)
            bg_eroded = cv2.erode(bg_raw, np.ones((9, 9), np.uint8), iterations=1) > 0
            if np.sum(bg_eroded) > 100:
                bg_pixels = rgb[bg_eroded].astype(np.float32)
                mean_rgb = np.mean(bg_pixels, axis=0)
                min_ch = float(np.min(mean_rgb))
                tint_delta = float(np.max(mean_rgb) - np.min(mean_rgb))
                bg_lum = 0.299 * bg_pixels[:, 0] + 0.587 * bg_pixels[:, 1] + 0.114 * bg_pixels[:, 2]
                bg_std = float(np.std(bg_lum))
                pct_pure = float(np.mean(bg_lum >= 245.0)) * 100.0
            else:
                mean_rgb = np.array([0.0, 0.0, 0.0])
                min_ch, tint_delta, bg_std, pct_pure = 0.0, 255.0, 255.0, 0.0

            fg_raw = (cat_mask != 0).astype(np.uint8)
            ring_outer = cv2.dilate(fg_raw, np.ones((15, 15), np.uint8), iterations=1)
            ring_inner = cv2.dilate(fg_raw, np.ones((7, 7), np.uint8), iterations=1)
            halo_ring = (ring_outer > 0) & (ring_inner == 0) & (bg_raw > 0)
            if np.sum(halo_ring) > 50:
                halo_lum = gray_full[halo_ring]
                halo_mean, halo_p10 = float(np.mean(halo_lum)), float(np.percentile(halo_lum, 10))
            else:
                halo_mean, halo_p10 = 255.0, 255.0

            bg_ok = (min_ch >= 248.0 and tint_delta <= 3.5 and bg_std <= 6.0 and pct_pure >= 97.0 and halo_mean >= 242.0 and halo_p10 >= 225.0)
            checks.append(
                CheckResult(
                    "NON_UNIFORM_BG",
                    bg_ok,
                    f"RGB=({mean_rgb[0]:.0f},{mean_rgb[1]:.0f},{mean_rgb[2]:.0f}), std={bg_std:.1f}, halo={halo_mean:.0f}",
                    "RGB >= 248, std <= 6, halo >= 242",
                )
            )
            bg_metrics = {
                "mean_rgb": [round(float(x), 1) for x in mean_rgb],
                "bg_std": round(bg_std, 2),
                "pct_pure": round(pct_pure, 1),
                "halo_mean": round(halo_mean, 1),
                "halo_p10": round(halo_p10, 1),
            }

        metrics.update(
            {
                "crown_y": round(crown_y, 1),
                "chin_y": round(chin_y, 1),
                "eye_mid_y": round(eye_mid_y, 1),
                "head_height_pct": round(head_height_pct, 2),
                "eye_from_bottom_pct": round(eye_from_bottom_pct, 2),
                "face_area_ratio": round(face_area_ratio, 3),
                "face_width_ratio": round(face_width_ratio, 3),
                "center_offset_pct": round(center_offset_pct, 2),
                "eye_roll_deg": round(eye_roll_deg, 2),
                "yaw_deg": round(yaw_deg, 2),
                "pitch_deg": round(pitch_deg, 2),
                "lap_var": round(lap_var, 1),
                "tenengrad": round(tenengrad, 1),
                "skin_mean_l": round(skin_mean, 1),
                "skin_std": round(skin_std, 1),
                "fg_range": round(fg_range, 1),
                "lighting_lr_diff": round(lr_diff, 1),
                "lighting_asym": round(lr_asym, 3),
                "rg_ratio": round(rg_ratio, 2),
                "rb_ratio": round(rb_ratio, 2),
                "hotspot_frac": round(hotspot_frac, 4),
                "red_eye_frac": red_eye_frac,
                "glasses": glasses_info,
                "background": bg_metrics,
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
        target_h = 680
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

        panel_w = 560
        ledger = np.full((target_h, panel_w, 3), 24, dtype=np.uint8)
        status_color = (60, 200, 90) if passed else (60, 70, 235)
        status_text = "PASS - 19-RULE VERIFIED" if passed else "FAIL - BLOCKED"
        cv2.rectangle(ledger, (0, 0), (panel_w, 48), status_color, -1)
        cv2.putText(ledger, f"{status_text} | {title}", (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)

        y = 70
        for c in checks:
            mark = "OK" if c.passed else "XX"
            col = (90, 225, 120) if c.passed else (90, 100, 255)
            line = f"[{mark}] {c.code:22s} {c.measured}"
            cv2.putText(ledger, line[:76], (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            y += 26
            if y > target_h - 10:
                break

        sheet = np.hstack([guide, seg_blend, ledger])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), sheet)


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent 19-Rule Passport Seva Binary + Vision Audit Oracle")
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
