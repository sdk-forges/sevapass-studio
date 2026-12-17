#!/usr/bin/env python3
"""
Independent Binary JPEG Forensic + Biometric Vision Audit Oracle
for India Passport Seva (GPSP 2.0 / ICAO 630x810) and Signature verification.

Zero shared code with the client web app:
- Parses raw JPEG binary segments (SOI, APP0 JFIF DPI, APP1 EXIF Orientation, SOF0 baseline, EOI)
- Runs independent MediaPipe FaceLandmarker + Multiclass ImageSegmenter + OpenCV pixel math
- Produces structured JSON verdicts + annotated visual audit contact sheets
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
    severity: str = "HARD"  # HARD or WARN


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
    # Check EOI at end (allow trailing zero padding check = strict no junk after EOI)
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

        if marker == 0xD9:  # EOI
            break
        if marker == 0xDA:  # SOS (entropy-coded data starts)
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

        # APP0 JFIF
        if marker == 0xE0 and len(seg_data) >= 14 and seg_data[:5] == b"JFIF\x00":
            info["jfif_found"] = True
            units = seg_data[7]
            xd, yd = struct.unpack(">HH", seg_data[8:12])
            info["jfif_units"] = units
            if units == 1:  # dots per inch
                info["jfif_x_dpi"] = xd
                info["jfif_y_dpi"] = yd
            elif units == 2:  # dots per cm
                info["jfif_x_dpi"] = round(xd * 2.54)
                info["jfif_y_dpi"] = round(yd * 2.54)

        # SOF0 Baseline DCT
        elif marker == 0xC0 and len(seg_data) >= 6:
            info["is_baseline_sof0"] = True
            h, w, comps = struct.unpack(">HHB", seg_data[1:6])
            info["sof_height"] = h
            info["sof_width"] = w
            info["sof_components"] = comps

        # SOF2 Progressive DCT
        elif marker == 0xC2 and len(seg_data) >= 6:
            info["is_progressive_sof2"] = True
            h, w, comps = struct.unpack(">HHB", seg_data[1:6])
            info["sof_height"] = h
            info["sof_width"] = w
            info["sof_components"] = comps

    # Cross-check EXIF Orientation via Pillow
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

    # 1. Clean ASCII filename
    fname_ok = bool(CLEAN_FILENAME_RE.match(path.name))
    checks.append(CheckResult("FILENAME_ASCII_CLEAN", fname_ok, path.name, "^[a-z0-9_]+\\.jpg$"))

    # 2. Valid Baseline JPEG (SOF0, not progressive SOF2)
    baseline_ok = binfo["valid_soi"] and binfo["valid_eoi"] and binfo["is_baseline_sof0"] and not binfo["is_progressive_sof2"]
    fmt_desc = (
        "baseline_SOF0" if baseline_ok
        else ("progressive_SOF2" if binfo["is_progressive_sof2"] else "invalid_or_non_jpeg")
    )
    checks.append(CheckResult("JPEG_BASELINE_SOF0", baseline_ok, fmt_desc, "baseline SOF0 JPEG (FF D8..FF D9)"))

    # 3. 3-channel color (sRGB / YCbCr)
    ch_ok = binfo["sof_components"] == 3
    checks.append(CheckResult("COLOR_3CH_SRGB", ch_ok, str(binfo["sof_components"]), "3 channels (24-bit color)"))

    # 4. EXIF Orientation stripped (None or 1)
    orient = binfo["exif_orientation"]
    orient_ok = orient in (None, 1)
    checks.append(CheckResult("EXIF_ORIENTATION_STRIPPED", orient_ok, str(orient), "None or 1 (upright pixels baked)"))

    # 5. Profile-specific dimensions, DPI, KB limits
    w, h = binfo["sof_width"], binfo["sof_height"]
    xdpi, ydpi = binfo["jfif_x_dpi"], binfo["jfif_y_dpi"]

    if profile == "india_passport":
        dim_ok = (w == 630 and h == 810)
        checks.append(CheckResult("EXACT_PIXEL_DIMENSIONS", dim_ok, f"{w}x{h}", "630x810 exact"))

        dpi_ok = (binfo["jfif_found"] and xdpi == 457 and ydpi == 457)
        checks.append(CheckResult("JFIF_DPI_METADATA", dpi_ok, f"{xdpi}x{ydpi} DPI", "457x457 DPI (35x45mm)"))

        # Strict sweet spot: 100 KB .. 198 KB (safe under 200KB & 250KB, far above <50KB blur floor)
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
# Gate 4: Independent Biometric & Pixel Vision Oracle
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
        """Extract pitch, yaw, roll in degrees from 4x4 facial transform matrix."""
        R = mat[:3, :3]
        sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        singular = sy < 1e-6
        if not singular:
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
            p1, p4 = lms[33], lms[133]
            p2, p6 = lms[160], lms[144]
            p3, p5 = lms[158], lms[153]
        else:
            p1, p4 = lms[362], lms[263]
            p2, p6 = lms[385], lms[380]
            p3, p5 = lms[387], lms[373]

        def dist(a: Any, b: Any) -> float:
            return math.hypot((a.x - b.x) * w, (a.y - b.y) * h)

        horiz = dist(p1, p4)
        if horiz < 1e-6:
            return 0.0
        return (dist(p2, p6) + dist(p3, p5)) / (2.0 * horiz)

    def _detect_glasses(self, rgb: np.ndarray, lms: List[Any]) -> Dict[str, float]:
        """Deterministic multi-signal glasses detector:
        1. Nasal bridge dark/contrast bar & vertical edge energy between inner eye corners
        2. Lower orbital rim horizontal edge spike (frames crossing upper cheek)
        3. Specular glare blobs inside eye-lens zones
        """
        h, w = rgb.shape[:2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

        def pt(idx: int) -> Tuple[float, float]:
            return lms[idx].x * w, lms[idx].y * h

        le_out, le_in = pt(33), pt(133)
        re_in, re_out = pt(362), pt(263)
        bridge_pt = pt(168)
        forehead_pt = pt(10)
        nose_mid = pt(6)
        ipd = math.hypot(re_in[0] - le_in[0], re_in[1] - le_in[1]) + math.hypot(re_out[0] - le_out[0], re_out[1] - le_out[1])
        ipd *= 0.5
        if ipd < 10:
            return {"bridge_grad": 0.0, "bridge_dark_drop": 0.0, "rim_grad": 0.0, "glare_ratio": 0.0, "score": 0.0}

        # Reference forehead skin brightness
        fx, fy = int(forehead_pt[0]), int(forehead_pt[1] + ipd * 0.18)
        fr = max(4, int(ipd * 0.12))
        forehead_patch = gray[max(0, fy - fr) : min(h, fy + fr), max(0, fx - fr) : min(w, fx + fr)]
        forehead_mean = float(np.mean(forehead_patch)) if forehead_patch.size else 140.0

        # 1. Nasal bridge patch (between inner eye corners around landmark 168 / 6)
        bx0 = int(min(le_in[0], re_in[0]) + ipd * 0.04)
        bx1 = int(max(le_in[0], re_in[0]) - ipd * 0.04)
        by0 = int(bridge_pt[1] - ipd * 0.12)
        by1 = int(nose_mid[1] + ipd * 0.10)
        bx0, bx1 = max(0, bx0), min(w, max(bx0 + 4, bx1))
        by0, by1 = max(0, by0), min(h, max(by0 + 4, by1))
        bridge_patch = gray[by0:by1, bx0:bx1]

        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)

        bridge_sy = np.abs(sobel_y[by0:by1, bx0:bx1])
        bridge_grad = float(np.percentile(bridge_sy, 92)) if bridge_sy.size else 0.0
        # Darkest horizontal strip across bridge vs forehead
        row_means = np.mean(bridge_patch, axis=1) if bridge_patch.size else np.array([forehead_mean])
        bridge_dark_drop = float(forehead_mean - np.min(row_means))

        # 2. Lower orbital rim (below each eye where bottom eyeglass rim crosses upper cheek)
        rim_grads = []
        rim_drops = []
        for eye_out, eye_in, low_lid_idx in [(le_out, le_in, 145), (re_in, re_out, 374)]:
            low_lid = pt(low_lid_idx)
            rx0 = int(min(eye_out[0], eye_in[0]))
            rx1 = int(max(eye_out[0], eye_in[0]))
            ry0 = int(low_lid[1] + ipd * 0.08)
            ry1 = int(low_lid[1] + ipd * 0.36)
            rx0, rx1 = max(0, rx0), min(w, max(rx0 + 4, rx1))
            ry0, ry1 = max(0, ry0), min(h, max(ry0 + 4, ry1))
            patch = gray[ry0:ry1, rx0:rx1]
            sy_patch = np.abs(sobel_y[ry0:ry1, rx0:rx1])
            if sy_patch.size:
                # Look at row-wise median vertical gradient (horizontal continuous frame edge!)
                row_med_sy = np.median(sy_patch, axis=1)
                rim_grads.append(float(np.max(row_med_sy)))
                rim_drops.append(float(forehead_mean - np.min(np.mean(patch, axis=1))))
        rim_grad = float(np.mean(rim_grads)) if rim_grads else 0.0
        rim_drop = float(np.mean(rim_drops)) if rim_drops else 0.0

        # 3. Specular glare inside lens boxes
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        glare_fracs = []
        for eye_out, eye_in, up_idx, lo_idx in [(le_out, le_in, 159, 145), (re_in, re_out, 386, 374)]:
            up, lo = pt(up_idx), pt(lo_idx)
            gx0 = int(min(eye_out[0], eye_in[0]) - ipd * 0.08)
            gx1 = int(max(eye_out[0], eye_in[0]) + ipd * 0.08)
            gy0 = int(up[1] - ipd * 0.14)
            gy1 = int(lo[1] + ipd * 0.24)
            gx0, gx1 = max(0, gx0), min(w, max(gx0 + 4, gx1))
            gy0, gy1 = max(0, gy0), min(h, max(gy0 + 4, gy1))
            sub = hsv[gy0:gy1, gx0:gx1]
            if sub.size:
                glare = (sub[:, :, 2] > 235) & (sub[:, :, 1] < 30)
                glare_fracs.append(float(np.mean(glare)))
        glare_ratio = float(max(glare_fracs)) if glare_fracs else 0.0

        # Combined deterministic score calibrated against bare faces vs prescription glasses:
        # Bare faces (even smiling): rim_grad <= 95 with bridge_grad <= 45
        # Prescription glasses: rim_grad >= 120 OR (rim_grad >= 55 AND bridge_grad >= 68) OR heavy lens glare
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
            "rim_drop": round(rim_drop, 2),
            "glare_ratio": round(glare_ratio, 4),
            "score": round(min(1.0, score), 3),
        }

    def audit_image(
        self,
        path: Path,
        mode: str = "export",  # "export" (strict 630x810 final) or "source" (pre-crop screening)
        save_contact_sheet: Optional[Path] = None,
    ) -> Dict[str, Any]:
        checks: List[CheckResult] = []
        metrics: Dict[str, Any] = {}

        if mode == "export":
            bin_checks, binfo = audit_binary_jpeg(path, profile="india_passport")
            checks.extend(bin_checks)
            metrics["binary"] = binfo

        # Load image respecting EXIF in source mode, raw pixels in export mode
        pil_raw = Image.open(path)
        pil_img = ImageOps.exif_transpose(pil_raw).convert("RGB") if mode == "source" else pil_raw.convert("RGB")
        rgb = np.array(pil_img)
        h, w = rgb.shape[:2]
        metrics["decoded_size"] = [w, h]

        # Run FaceLandmarker
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        face_res = self.face_landmarker.detect(mp_img)
        num_faces = len(face_res.face_landmarks)
        metrics["num_faces"] = num_faces

        if num_faces != 1:
            checks.append(
                CheckResult(
                    "NO_FACE_DETECTED" if num_faces == 0 else "MULTIPLE_FACES",
                    False,
                    f"{num_faces} faces",
                    "exactly 1 face",
                )
            )
            return {
                "file": str(path),
                "mode": mode,
                "passed": False,
                "failed_codes": [c.code for c in checks if not c.passed and c.severity == "HARD"],
                "checks": [asdict(c) for c in checks],
                "metrics": metrics,
            }

        checks.append(CheckResult("SINGLE_FACE_DETECTED", True, "1 face", "exactly 1 face"))
        lms = face_res.face_landmarks[0]
        bs = {b.category_name: b.score for b in face_res.face_blendshapes[0]}
        mat = np.array(face_res.facial_transformation_matrixes[0])

        # Run Multiclass ImageSegmenter (0=bg, 1=hair, 2=body-skin, 3=face-skin, 4=clothes, 5=others)
        seg_res = self.segmenter.segment(mp_img)
        cat_mask = np.squeeze(seg_res.category_mask.numpy_view())
        if cat_mask.shape[:2] != (h, w):
            cat_mask = cv2.resize(cat_mask, (w, h), interpolation=cv2.INTER_NEAREST)

        # Landmark key coordinates
        xs = np.array([lm.x * w for lm in lms])
        ys = np.array([lm.y * h for lm in lms])
        face_min_x, face_max_x = float(np.min(xs)), float(np.max(xs))
        face_min_y, face_max_y = float(np.min(ys)), float(np.max(ys))
        face_w = face_max_x - face_min_x
        chin_y = float(lms[152].y * h)
        forehead_y = float(lms[10].y * h)

        # Eye centers
        le_x = float((lms[33].x + lms[133].x) * 0.5 * w)
        le_y = float((lms[33].y + lms[133].y) * 0.5 * h)
        re_x = float((lms[362].x + lms[263].x) * 0.5 * w)
        re_y = float((lms[362].y + lms[263].y) * 0.5 * h)
        eye_mid_x = 0.5 * (le_x + re_x)
        eye_mid_y = 0.5 * (le_y + re_y)
        eye_roll_deg = math.degrees(math.atan2(re_y - le_y, re_x - le_x))

        pitch_deg, yaw_deg, mat_roll_deg = self._matrix_to_euler_deg(mat)

        # True crown of head (hair + face-skin mask in face horizontal band)
        head_mask = ((cat_mask == 1) | (cat_mask == 3))
        band_x0 = max(0, int(face_min_x - face_w * 0.25))
        band_x1 = min(w, int(face_max_x + face_w * 0.25))
        band_mask = head_mask[:, band_x0:band_x1]
        row_counts = np.sum(band_mask, axis=1)
        min_row_px = max(6, int(face_w * 0.06))
        valid_rows = np.where(row_counts >= min_row_px)[0]
        crown_y = float(valid_rows[0]) if len(valid_rows) else max(0.0, forehead_y - (chin_y - forehead_y) * 0.25)
        head_h_px = max(1.0, chin_y - crown_y)
        head_height_pct = (head_h_px / h) * 100.0
        eye_from_bottom_pct = ((h - eye_mid_y) / h) * 100.0
        face_width_ratio = face_w / w
        face_area_ratio = (face_w * (face_max_y - face_min_y)) / (w * h)
        center_offset_pct = abs((eye_mid_x / w) - 0.5) * 100.0

        # Source resolution floor (prevents upscaling soft crops to 630x810)
        # To yield 630x810 with head at ~80% (648px), raw head height needs >= ~420px (or source crop >= 560x720)
        if mode == "source":
            needed_crop_h = head_h_px / 0.80
            needed_crop_w = needed_crop_h * (630.0 / 810.0)
            res_ok = (needed_crop_h >= 540.0 and needed_crop_w >= 420.0 and min(w, h) >= 480)
            checks.append(
                CheckResult(
                    "LOW_SOURCE_RESOLUTION",
                    res_ok,
                    f"src={w}x{h}, crop_h={needed_crop_h:.0f}px",
                    "crop_h >= 540px & min(w,h) >= 480px (no upscaling)",
                )
            )

        # Pose checks
        roll_abs = max(abs(eye_roll_deg), abs(mat_roll_deg) * 0.8)
        checks.append(
            CheckResult(
                "HEAD_TILT",
                abs(eye_roll_deg) <= 3.0,
                f"eye_roll={eye_roll_deg:+.2f}°, mat_roll={mat_roll_deg:+.2f}°",
                "|eye_roll| <= 3.0°",
            )
        )
        checks.append(
            CheckResult(
                "HEAD_POSE_FRONTAL",
                abs(yaw_deg) <= 7.0 and abs(pitch_deg) <= 8.0,
                f"yaw={yaw_deg:+.2f}°, pitch={pitch_deg:+.2f}°",
                "|yaw| <= 7.0°, |pitch| <= 8.0°",
            )
        )

        # Eyes open + EAR
        blink_l = bs.get("eyeBlinkLeft", 0.0)
        blink_r = bs.get("eyeBlinkRight", 0.0)
        ear_l = self._eye_aspect_ratio(lms, w, h, left=True)
        ear_r = self._eye_aspect_ratio(lms, w, h, left=False)
        eyes_ok = (blink_l <= 0.45 and blink_r <= 0.45 and min(ear_l, ear_r) >= 0.16)
        checks.append(
            CheckResult(
                "EYES_OPEN",
                eyes_ok,
                f"blink=({blink_l:.2f},{blink_r:.2f}), EAR=({ear_l:.2f},{ear_r:.2f})",
                "blink <= 0.45, EAR >= 0.16",
            )
        )

        # Mouth closed + Neutral expression
        jaw_open = bs.get("jawOpen", 0.0)
        smile_l = bs.get("mouthSmileLeft", 0.0)
        smile_r = bs.get("mouthSmileRight", 0.0)
        smile_avg = 0.5 * (smile_l + smile_r)
        lip_gap = abs(lms[14].y - lms[13].y) * h
        ipd_px = math.hypot(re_x - le_x, re_y - le_y)
        lip_gap_norm = lip_gap / max(1.0, ipd_px)

        mouth_ok = (jaw_open <= 0.12 and lip_gap_norm <= 0.085)
        checks.append(
            CheckResult(
                "MOUTH_OPEN",
                mouth_ok,
                f"jawOpen={jaw_open:.3f}, lipGap/IPD={lip_gap_norm:.3f}",
                "jawOpen <= 0.12, lipGap/IPD <= 0.085",
            )
        )
        expr_ok = (smile_avg <= 0.35)
        checks.append(
            CheckResult(
                "NON_NEUTRAL_EXPRESSION",
                expr_ok,
                f"smileAvg={smile_avg:.3f} (L={smile_l:.2f}, R={smile_r:.2f})",
                "smileAvg <= 0.35",
            )
        )

        # Glasses detection
        glasses_info = self._detect_glasses(rgb, lms)
        glasses_ok = glasses_info["score"] < 0.45
        checks.append(
            CheckResult(
                "GLASSES_DETECTED",
                glasses_ok,
                f"score={glasses_info['score']:.2f} (rim={glasses_info['rim_grad']:.1f}, bridge={glasses_info['bridge_grad']:.1f}, glare={glasses_info['glare_ratio']:.3f})",
                "score < 0.45 (no glasses)",
            )
        )

        # Sharpness / Blur check strictly on eye + inner-face ROI (scale-normalized to 256px face width)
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
            gray_roi = cv2.cvtColor(norm_roi, cv2.COLOR_RGB2GRAY)
            lap_var = float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())
            gx = cv2.Sobel(gray_roi, cv2.CV_64F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray_roi, cv2.CV_64F, 0, 1, ksize=3)
            tenengrad = float(np.mean(gx * gx + gy * gy))
        else:
            lap_var, tenengrad = 0.0, 0.0

        sharp_ok = (lap_var >= 42.0 and tenengrad >= 650.0)
        checks.append(
            CheckResult(
                "FACE_BLURRY",
                sharp_ok,
                f"lapVar={lap_var:.1f}, tenengrad={tenengrad:.0f}",
                "lapVar >= 42.0, tenengrad >= 650",
            )
        )

        # Exposure + Left/Right Face Lighting Symmetry (strictly on face-skin class 3)
        gray_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        skin_mask = (cat_mask == 3)
        if np.sum(skin_mask) < 200:
            # Fallback to inner face bbox
            skin_mask = np.zeros((h, w), dtype=bool)
            skin_mask[fy0:fy1, fx0:fx1] = True

        skin_vals = gray_full[skin_mask]
        skin_mean = float(np.mean(skin_vals))
        skin_clipped_hi = float(np.mean(skin_vals > 245.0))
        skin_clipped_lo = float(np.mean(skin_vals < 25.0))
        exposure_ok = (68.0 <= skin_mean <= 220.0 and skin_clipped_hi < 0.05 and skin_clipped_lo < 0.08)
        checks.append(
            CheckResult(
                "POOR_EXPOSURE",
                exposure_ok,
                f"skinMeanL={skin_mean:.1f}, hiClip={skin_clipped_hi:.3f}, loClip={skin_clipped_lo:.3f}",
                "68 <= skinMeanL <= 220, hiClip < 0.05, loClip < 0.08",
            )
        )

        # Symmetric cheek landmark sampling (skin-tone invariant, avoids hair/ear shadow bias)
        def _cheek_patch(idx: int) -> float:
            cx, cy = int(lms[idx].x * w), int(lms[idx].y * h)
            r = max(4, int(ipd_px * 0.08))
            patch = gray_full[max(0, cy - r) : min(h, cy + r), max(0, cx - r) : min(w, cx + r)]
            return float(np.mean(patch)) if patch.size else skin_mean

        left_mean = float(np.mean([_cheek_patch(50), _cheek_patch(101), _cheek_patch(205), _cheek_patch(118)]))
        right_mean = float(np.mean([_cheek_patch(280), _cheek_patch(330), _cheek_patch(425), _cheek_patch(347)]))
        lr_diff = abs(left_mean - right_mean)
        lr_asym = lr_diff / max(1.0, left_mean + right_mean)
        even_ok = (lr_asym <= 0.18 and lr_diff <= 52.0)
        checks.append(
            CheckResult(
                "UNEVEN_LIGHTING",
                even_ok,
                f"cheekL={left_mean:.1f}, cheekR={right_mean:.1f}, diff={lr_diff:.1f}, asym={lr_asym:.3f}",
                "asym <= 0.18, |L - R| <= 52.0",
            )
        )

        # Export-only strict Passport Seva framing & pure-white background checks
        bg_metrics: Dict[str, Any] = {}
        if mode == "export":
            # Framing checks (India Passport Seva 80-85% head coverage; tight safe band 76-85% allowing minor hair-top model variance,
            # plus inner face area ratio 0.25-0.60, horizontal center < 3.0%)
            head_ok = (76.0 <= head_height_pct <= 86.0)
            checks.append(
                CheckResult(
                    "HEAD_COVERAGE_80_85",
                    head_ok,
                    f"headHeight={head_height_pct:.1f}% (crown={crown_y:.0f}px, chin={chin_y:.0f}px)",
                    "76.0-86.0% (target 81-83% inside 80-85% ICAO spec)",
                )
            )
            face_ratio_ok = (0.30 <= face_area_ratio <= 0.60) and (0.42 <= face_width_ratio <= 0.66)
            checks.append(
                CheckResult(
                    "FACE_RATIO_GPSP2",
                    face_ratio_ok,
                    f"faceAreaRatio={face_area_ratio:.3f}, faceWidthRatio={face_width_ratio:.3f}",
                    "area 0.30-0.60, width 0.42-0.66",
                )
            )
            center_ok = (center_offset_pct <= 3.0)
            checks.append(
                CheckResult(
                    "HEAD_CENTERED",
                    center_ok,
                    f"offset={center_offset_pct:.2f}% (eyeMidX={eye_mid_x:.1f}px vs {w/2:.1f}px)",
                    "offset <= 3.0%",
                )
            )

            # Background purity & uniformity on eroded background mask
            bg_raw = (cat_mask == 0).astype(np.uint8)
            kernel = np.ones((9, 9), np.uint8)
            bg_eroded = cv2.erode(bg_raw, kernel, iterations=1) > 0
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

            bg_ok = (min_ch >= 248.0 and tint_delta <= 3.5 and bg_std <= 6.0 and pct_pure >= 97.0)
            checks.append(
                CheckResult(
                    "BACKGROUND_PURE_WHITE_UNIFORM",
                    bg_ok,
                    f"RGB=({mean_rgb[0]:.1f},{mean_rgb[1]:.1f},{mean_rgb[2]:.1f}), std={bg_std:.2f}, pure%={pct_pure:.1f}%",
                    "RGB >= 248, tint <= 3.5, std <= 6.0, pure >= 97%",
                )
            )

            # Edge halo check: 3-9px ring just outside foreground silhouette
            fg_raw = (cat_mask != 0).astype(np.uint8)
            ring_outer = cv2.dilate(fg_raw, np.ones((15, 15), np.uint8), iterations=1)
            ring_inner = cv2.dilate(fg_raw, np.ones((7, 7), np.uint8), iterations=1)
            halo_ring = (ring_outer > 0) & (ring_inner == 0) & (bg_raw > 0)
            if np.sum(halo_ring) > 50:
                halo_lum = gray_full[halo_ring]
                halo_mean = float(np.mean(halo_lum))
                halo_p10 = float(np.percentile(halo_lum, 10))
            else:
                halo_mean, halo_p10 = 255.0, 255.0
            halo_ok = (halo_mean >= 242.0 and halo_p10 >= 225.0)
            checks.append(
                CheckResult(
                    "NO_HAIR_EDGE_HALO",
                    halo_ok,
                    f"ringMeanL={halo_mean:.1f}, ringP10={halo_p10:.1f}",
                    "ringMeanL >= 242, ringP10 >= 225",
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
                "lighting_lr_diff": round(lr_diff, 1),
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
        """Render side-by-side visual audit sheet:
        [Biometric Guides Overlay] | [Segmentation Mask] | [Pass/Fail Metric Ledger]"""
        target_h = 640
        h, w = rgb.shape[:2]
        scale = target_h / float(h)
        target_w = int(round(w * scale))

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        guide = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)

        # Draw biometric guide lines
        cy = int(round(crown_y * scale))
        chy = int(round(chin_y * scale))
        ey = int(round(eye_mid_y * scale))
        ex = int(round(eye_mid_x * scale))
        cv2.line(guide, (0, cy), (target_w, cy), (0, 200, 0), 2)
        cv2.line(guide, (0, chy), (target_w, chy), (0, 200, 0), 2)
        cv2.line(guide, (0, ey), (target_w, ey), (255, 160, 0), 2)
        cv2.line(guide, (target_w // 2, 0), (target_w // 2, target_h), (200, 200, 200), 1)
        cv2.line(guide, (ex, 0), (ex, target_h), (0, 220, 220), 1)

        # Colorized segmentation visualization
        palette = np.array(
            [
                [245, 245, 245],  # 0 bg
                [60, 40, 180],    # 1 hair (red-ish)
                [200, 180, 140],  # 2 body skin
                [80, 200, 120],   # 3 face skin (green)
                [180, 120, 60],   # 4 clothes (blue)
                [180, 60, 180],   # 5 others
            ],
            dtype=np.uint8,
        )
        seg_vis = palette[np.clip(cat_mask, 0, 5)]
        seg_small = cv2.resize(seg_vis, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        seg_blend = cv2.addWeighted(cv2.resize(bgr, (target_w, target_h)), 0.45, seg_small, 0.55, 0)

        # Ledger panel
        panel_w = 560
        ledger = np.full((target_h, panel_w, 3), 24, dtype=np.uint8)
        status_color = (60, 200, 90) if passed else (60, 70, 235)
        status_text = "PASS - VERIFIED" if passed else "FAIL - BLOCKED"
        cv2.rectangle(ledger, (0, 0), (panel_w, 54), status_color, -1)
        cv2.putText(ledger, f"{status_text}  |  {title}", (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

        y = 82
        for c in checks:
            mark = "OK" if c.passed else "XX"
            col = (90, 225, 120) if c.passed else (90, 100, 255)
            line1 = f"[{mark}] {c.code}"
            line2 = f"     {c.measured}"
            cv2.putText(ledger, line1, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)
            y += 17
            cv2.putText(ledger, line2[:74], (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (205, 210, 220), 1, cv2.LINE_AA)
            y += 20
            if y > target_h - 15:
                break

        sheet = np.hstack([guide, seg_blend, ledger])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), sheet)


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Passport Seva Binary + Vision Audit Oracle")
    parser.add_argument("image", type=Path, help="Path to image to audit")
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
