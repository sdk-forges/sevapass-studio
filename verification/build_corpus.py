#!/usr/bin/env python3
"""Builds the portable, deterministic Golden + Diverse + Check-As-Is + Signature + Fixable + Adversarial
test corpus covering all 19 official India Passport Seva (GPSP 2.0) + PhotoPass.ai + ISO/IEC 29794-5 (OFIQ) rules.

100% repo-relative (zero hardcoded VM or personal photo paths).
"""

import json
import shutil
import tempfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image, ImageFilter

VERIF_DIR = Path(__file__).resolve().parent
REPO_DIR = VERIF_DIR.parent
CORPUS_DIR = VERIF_DIR / "corpus"
PASS_DIR = CORPUS_DIR / "pass"
FIX_DIR = CORPUS_DIR / "fixable"
FAIL_DIR = CORPUS_DIR / "fail"
CHECK_DIR = CORPUS_DIR / "check_as_is"
SIG_DIR = CORPUS_DIR / "signature"

MODELS_DIR = REPO_DIR / "public" / "models"
FACE_MODEL = MODELS_DIR / "face_landmarker.task"
SEG_MODEL = MODELS_DIR / "selfie_multiclass_256x256.tflite"


def save_exif_rotated_90cw(src_path: Path, dst_path: Path) -> None:
    img = Image.open(src_path).convert("RGB")
    raw_rotated = img.rotate(90, expand=True)
    exif = Image.Exif()
    exif[0x0112] = 6
    raw_rotated.save(dst_path, format="JPEG", quality=94, exif=exif.tobytes())


def save_square_crop(src_path: Path, dst_path: Path, size: int = 600) -> None:
    img = Image.open(src_path).convert("RGB")
    w, h = img.size
    side = min(w, h)
    top = int((h - side) * 0.35)
    cropped = img.crop((0, top, side, top + side)).resize((size, size), Image.Resampling.LANCZOS)
    cropped.save(dst_path, format="JPEG", quality=94)


def save_wide_16x9_png(src_path: Path, dst_path: Path) -> None:
    bgr = cv2.imread(str(src_path))
    h, w = bgr.shape[:2]
    target_w = int(round(h * 16 / 9))
    pad_total = max(0, target_w - w)
    pad_l = pad_total // 2
    pad_r = pad_total - pad_l
    wide = cv2.copyMakeBorder(bgr, 0, 0, pad_l, pad_r, cv2.BORDER_REPLICATE)
    Image.fromarray(cv2.cvtColor(wide, cv2.COLOR_BGR2RGB)).save(dst_path, format="PNG")


def save_transparent_png(src_path: Path, dst_path: Path, seg: mp_vision.ImageSegmenter) -> None:
    """Create a realistic RGBA transparent-background PNG (tests alpha-to-white pre-fill)."""
    rgb = np.array(Image.open(src_path).convert("RGB"))
    h, w = rgb.shape[:2]
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    sres = seg.segment(mp_img)
    bg_conf = np.squeeze(sres.confidence_masks[0].numpy_view())
    if bg_conf.shape[:2] != (h, w):
        bg_conf = cv2.resize(bg_conf, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha = np.clip((1.0 - bg_conf) * 255.0, 0, 255).astype(np.uint8)
    alpha[bg_conf > 0.7] = 0
    rgba = np.dstack([rgb, alpha])
    Image.fromarray(rgba, mode="RGBA").save(dst_path, format="PNG")


def save_bindi_portrait(src_path: Path, dst_path: Path, detector: mp_vision.FaceLandmarker) -> None:
    """Woman portrait with a traditional circular dark maroon Indian bindi at the glabella (must NOT false-trigger glasses!)."""
    rgb = np.array(Image.open(src_path).convert("RGB"))
    h, w = rgb.shape[:2]
    lms = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).face_landmarks[0]
    le_x = (lms[33].x + lms[133].x) * 0.5 * w
    re_x = (lms[362].x + lms[263].x) * 0.5 * w
    ipd = abs(re_x - le_x)
    # Place circular maroon bindi centered between eyebrows at landmark 168/9
    bx = int(round(lms[168].x * w))
    by = int(round((lms[9].y * 0.45 + lms[168].y * 0.55) * h))
    br = max(4, int(round(ipd * 0.042)))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.circle(bgr, (bx, by), br, (24, 18, 128), -1, cv2.LINE_AA)
    cv2.imwrite(str(dst_path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])


def save_deep_skin_tone(src_path: Path, dst_path: Path, seg: mp_vision.ImageSegmenter) -> None:
    """Rich melanin-deep Indian skin tone under natural D65 studio lighting (tests Fitzpatrick V-VI fairness!)."""
    rgb = np.array(Image.open(src_path).convert("RGB"))
    h, w = rgb.shape[:2]
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    sres = seg.segment(mp_img)
    cat = np.squeeze(sres.category_mask.numpy_view())
    if cat.shape[:2] != (h, w):
        cat = cv2.resize(cat, (w, h), interpolation=cv2.INTER_NEAREST)
    skin_soft = cv2.GaussianBlur(((cat == 2) | (cat == 3)).astype(np.float32), (9, 9), 0)[..., None]
    # Natural melanin deepening in CIELAB: lower L* while keeping a*/b* chromaticity natural D65 daylight
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[:, :, 0] = np.clip(lab[:, :, 0] * 0.72, 20.0, 255.0)
    lab[:, :, 1] = np.clip(128.0 + (lab[:, :, 1] - 128.0) * 0.92, 0.0, 255.0)
    lab[:, :, 2] = np.clip(128.0 + (lab[:, :, 2] - 128.0) * 0.92, 0.0, 255.0)
    deep_rgb = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
    out = rgb.astype(np.float32) * (1.0 - skin_soft) + deep_rgb * skin_soft
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(dst_path, format="JPEG", quality=94)


def save_white_shirt_portrait(src_path: Path, dst_path: Path, seg: mp_vision.ImageSegmenter) -> None:
    """Portrait wearing a crisp light/white shirt against white background (tests clothes class 4 torso protection!)."""
    rgb = np.array(Image.open(src_path).convert("RGB")).astype(np.float32)
    h, w = rgb.shape[:2]
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb.astype(np.uint8))
    sres = seg.segment(mp_img)
    cat = np.squeeze(sres.category_mask.numpy_view())
    if cat.shape[:2] != (h, w):
        cat = cv2.resize(cat, (w, h), interpolation=cv2.INTER_NEAREST)
    clothes_soft = cv2.GaussianBlur((cat == 4).astype(np.float32), (7, 7), 0)[..., None]
    # Bright light-grey/off-white dress shirt with subtle collar shading so clothing stays distinct from wall
    lum = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2])[..., None]
    shirt = np.clip(215.0 + (lum - 70.0) * 0.25, 196.0, 240.0)
    shirt_rgb = np.repeat(shirt, 3, axis=2)
    shirt_rgb[:, :, 2] = np.clip(shirt_rgb[:, :, 2] + 4.0, 0, 245)  # subtle cool cotton sheen
    out = rgb * (1.0 - clothes_soft) + shirt_rgb * clothes_soft
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(dst_path, format="JPEG", quality=94)


def save_check_as_is_raw_small_head(src_path: Path, dst_path: Path) -> None:
    """Repo-owned non-630x810 (840x1120) sharp portrait with ~56-62% head height on a soft non-white wall.
    Mirrors real user uploads that MUST fail Check As-Is (MIN_RESOLUTION + FACE_LENGTH_RATIO + NON_UNIFORM_BG)
    with zero unfixable biometric errors, and then PASS all 4 layers in Prepare mode."""
    bgr = cv2.imread(str(src_path))
    resized = cv2.resize(bgr, (840, 1120), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst_path), resized, [cv2.IMWRITE_JPEG_QUALITY, 94])


def save_sample_signature(dst_path: Path) -> None:
    """Realistic handwritten blue ballpoint pen signature on slightly off-white paper (800x320)."""
    canvas = np.full((320, 800, 3), (236, 239, 242), dtype=np.uint8)  # subtle warm off-white paper (BGR)
    # Faint paper gradient simulating smartphone photo under room light
    grad = np.linspace(-10, 8, 800, dtype=np.float32)[None, :, None]
    canvas = np.clip(canvas.astype(np.float32) + grad, 0, 255).astype(np.uint8)
    ink_bgr = (128, 42, 22)  # classic blue ballpoint pen
    pts1 = np.array([
        [150, 195], [178, 122], [202, 188], [232, 152], [262, 178],
        [295, 130], [312, 182], [348, 158], [385, 174], [420, 138],
        [456, 176], [505, 155], [560, 168], [625, 152],
    ], dtype=np.int32)
    cv2.polylines(canvas, [pts1], False, ink_bgr, 4, cv2.LINE_AA)
    pts2 = np.array([[185, 214], [320, 206], [490, 202], [615, 208]], dtype=np.int32)
    cv2.polylines(canvas, [pts2], False, ink_bgr, 3, cv2.LINE_AA)
    # Cross-stroke on first tall loop
    cv2.line(canvas, (158, 162), (218, 156), ink_bgr, 3, cv2.LINE_AA)
    cv2.imwrite(str(dst_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])


def save_tilted(src_path: Path, dst_path: Path, angle_deg: float = 7.5) -> None:
    img = cv2.imread(str(src_path))
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    cv2.imwrite(str(dst_path), rotated, [cv2.IMWRITE_JPEG_QUALITY, 94])


def save_dark_exposure(src_path: Path, dst_path: Path, factor: float = 0.42) -> None:
    img = cv2.imread(str(src_path)).astype(np.float32)
    dark = np.clip(img * factor, 0, 255).astype(np.uint8)
    cv2.imwrite(str(dst_path), dark, [cv2.IMWRITE_JPEG_QUALITY, 94])


def save_overexposed(src_path: Path, dst_path: Path) -> None:
    """Overexposed bright indoor photo (skin L ~224, recoverable via gamma darkening)."""
    img = cv2.imread(str(src_path)).astype(np.float32) / 255.0
    bright = np.clip(np.power(img, 0.27) * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(str(dst_path), bright, [cv2.IMWRITE_JPEG_QUALITY, 94])


def save_low_dynamic(src_path: Path, dst_path: Path) -> None:
    img = cv2.imread(str(src_path)).astype(np.float32)
    flat = np.clip(138.0 + (img - 138.0) * 0.30, 0, 255).astype(np.uint8)
    cv2.imwrite(str(dst_path), flat, [cv2.IMWRITE_JPEG_QUALITY, 94])


def save_unnatural_color_cast(src_path: Path, dst_path: Path) -> None:
    """Strong warm tungsten/orange indoor bulb color cast (BGR order)."""
    img = cv2.imread(str(src_path)).astype(np.float32)
    img[:, :, 0] *= 0.50  # B
    img[:, :, 1] *= 0.92  # G
    img[:, :, 2] *= 1.24  # R
    cv2.imwrite(str(dst_path), np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 94])


def save_cool_blue_cast(src_path: Path, dst_path: Path) -> None:
    """Cool blue/cyan fluorescent indoor light cast (BGR order)."""
    img = cv2.imread(str(src_path)).astype(np.float32)
    img[:, :, 0] = np.clip(img[:, :, 0] * 1.42, 0, 255)  # B boost
    img[:, :, 1] = np.clip(img[:, :, 1] * 1.02, 0, 255)  # G
    img[:, :, 2] = np.clip(img[:, :, 2] * 0.78, 0, 255)  # R drop
    cv2.imwrite(str(dst_path), img.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 94])


def save_forehead_hotspot(src_path: Path, dst_path: Path, detector: mp_vision.FaceLandmarker) -> None:
    rgb = np.array(Image.open(src_path).convert("RGB"))
    h, w = rgb.shape[:2]
    lms = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).face_landmarks[0]
    fx, fy = int(lms[151].x * w), int(lms[151].y * h)
    nx, ny = int(lms[6].x * w), int(lms[6].y * h)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r_f, r_n = w * 0.065, w * 0.032
    blob1 = np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2.0 * (r_f * 0.65) ** 2))
    blob2 = np.exp(-((xx - nx) ** 2 + (yy - ny) ** 2) / (2.0 * (r_n * 0.65) ** 2))
    glare = np.clip(blob1 * 1.15 + blob2 * 0.95, 0.0, 1.0)[..., None]
    out = rgb.astype(np.float32) * (1.0 - glare) + 253.0 * glare
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(dst_path, format="JPEG", quality=94)


def save_red_eyes(src_path: Path, dst_path: Path, detector: mp_vision.FaceLandmarker) -> None:
    rgb = np.array(Image.open(src_path).convert("RGB"))
    h, w = rgb.shape[:2]
    lms = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).face_landmarks[0]
    out = rgb.astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ipd = np.hypot((lms[473].x - lms[468].x) * w, (lms[473].y - lms[468].y) * h)
    pr = max(4.0, ipd * 0.075)
    for idx in (468, 473):
        cx, cy = lms[idx].x * w, lms[idx].y * h
        mask = np.clip(np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * (pr * 0.65) ** 2)) * 1.3, 0.0, 1.0)
        out[:, :, 0] = out[:, :, 0] * (1.0 - mask) + 220.0 * mask
        out[:, :, 1] = out[:, :, 1] * (1.0 - mask) + 28.0 * mask
        out[:, :, 2] = out[:, :, 2] * (1.0 - mask) + 28.0 * mask
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(dst_path, format="JPEG", quality=94)


def save_multi_fix_combo(src_path: Path, dst_path: Path) -> None:
    img = cv2.imread(str(src_path)).astype(np.float32)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 6.0, 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    img[:, :, 0] *= 0.24
    img[:, :, 1] *= 0.41
    img[:, :, 2] *= 0.55
    cv2.imwrite(str(dst_path), np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 94])


def save_blurred(src_path: Path, dst_path: Path, radius: float = 5.5) -> None:
    Image.open(src_path).convert("RGB").filter(ImageFilter.GaussianBlur(radius=radius)).save(dst_path, format="JPEG", quality=92)


def save_low_res(src_path: Path, dst_path: Path) -> None:
    Image.open(src_path).convert("RGB").resize((240, 320), Image.Resampling.BILINEAR).save(dst_path, format="JPEG", quality=88)


def save_no_face(dst_path: Path) -> None:
    arr = np.full((900, 900, 3), 240, dtype=np.uint8)
    cv2.rectangle(arr, (180, 220), (720, 680), (160, 190, 210), -1)
    cv2.imwrite(str(dst_path), arr, [cv2.IMWRITE_JPEG_QUALITY, 92])


def save_bw_monochrome(src_path: Path, dst_path: Path) -> None:
    """Black-and-white 3-channel RGB JPEG (tests anti-fake-tinting monochrome guard!)."""
    gray = Image.open(src_path).convert("L").convert("RGB")
    gray.save(dst_path, format="JPEG", quality=94)


def save_dark_sunglasses(src_path: Path, dst_path: Path, detector: mp_vision.FaceLandmarker) -> None:
    """Realistic dark tinted sunglasses covering both eyes with nose bridge."""
    rgb = np.array(Image.open(src_path).convert("RGB"))
    h, w = rgb.shape[:2]
    lms = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).face_landmarks[0]
    le_x, le_y = int((lms[33].x + lms[133].x) * 0.5 * w), int((lms[33].y + lms[133].y) * 0.5 * h)
    re_x, re_y = int((lms[362].x + lms[263].x) * 0.5 * w), int((lms[362].y + lms[263].y) * 0.5 * h)
    ipd = np.hypot(re_x - le_x, re_y - le_y)
    rx, ry = int(ipd * 0.36), int(ipd * 0.24)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    overlay = bgr.copy()
    cv2.ellipse(overlay, (le_x, le_y), (rx, ry), 0, 0, 360, (18, 18, 22), -1)
    cv2.ellipse(overlay, (re_x, re_y), (rx, ry), 0, 0, 360, (18, 18, 22), -1)
    cv2.line(overlay, (le_x + rx - 6, le_y - 4), (re_x - rx + 6, re_y - 4), (15, 15, 18), max(4, int(ipd * 0.04)))
    out = cv2.addWeighted(overlay, 0.92, bgr, 0.08, 0)
    cv2.imwrite(str(dst_path), out, [cv2.IMWRITE_JPEG_QUALITY, 94])


def save_multiple_faces(src1: Path, src2: Path, dst_path: Path) -> None:
    im1 = cv2.imread(str(src1))
    im2 = cv2.imread(str(src2))
    h = min(im1.shape[0], im2.shape[0])
    im1 = cv2.resize(im1, (int(im1.shape[1] * h / im1.shape[0]), h))
    im2 = cv2.resize(im2, (int(im2.shape[1] * h / im2.shape[0]), h))
    combo = np.hstack([im1, im2])
    cv2.imwrite(str(dst_path), combo, [cv2.IMWRITE_JPEG_QUALITY, 92])


def save_crown_clipped(src_path: Path, dst_path: Path, detector: mp_vision.FaceLandmarker) -> None:
    """Portrait where the top of the head/hair is shaved off at y=0 (tests zero fake white padding!)."""
    rgb = np.array(Image.open(src_path).convert("RGB"))
    h, w = rgb.shape[:2]
    lms = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).face_landmarks[0]
    cut_y = max(10, int(lms[10].y * h - 18))
    cropped = rgb[cut_y:h, :]
    Image.fromarray(cropped).save(dst_path, format="JPEG", quality=94)


def save_overhead_raccoon_shadow(src_path: Path, dst_path: Path, detector: mp_vision.FaceLandmarker) -> None:
    """Harsh overhead ceiling lighting casting symmetric dark shadows across both under-eye sockets."""
    rgb = np.array(Image.open(src_path).convert("RGB")).astype(np.float32)
    h, w = rgb.shape[:2]
    lms = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb.astype(np.uint8))).face_landmarks[0]
    le_x = (lms[33].x + lms[133].x) * 0.5 * w
    re_x = (lms[362].x + lms[263].x) * 0.5 * w
    ipd = abs(re_x - le_x)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shadow = np.zeros((h, w), dtype=np.float32)
    for ex, low_idx in [(le_x, 145), (re_x, 374)]:
        cy = lms[low_idx].y * h + ipd * 0.11
        rx, ry = ipd * 0.24, ipd * 0.13
        blob = np.exp(-(((xx - ex) / rx) ** 2 + ((yy - cy) / ry) ** 2) * 0.85)
        shadow = np.maximum(shadow, blob)
    factor = 1.0 - np.clip(shadow * 0.78, 0.0, 0.78)[..., None]
    out = rgb * factor
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(dst_path, format="JPEG", quality=94)


def main() -> None:
    if not FACE_MODEL.exists() or not SEG_MODEL.exists():
        raise FileNotFoundError(f"Missing MediaPipe models in {MODELS_DIR}")

    # Copy existing repo-committed base portraits to a temp directory so regeneration is 100% self-contained
    base_map = {
        "man_flat": PASS_DIR / "pass_01_studio_white.jpg",
        "woman_booth": PASS_DIR / "pass_02_textured_wall.jpg",
        "man_sidelit": FIX_DIR / "fix_03_bad_lighting_shadow.jpg",
        "glasses_src": FAIL_DIR / "fail_01_glasses.jpg",
        "smile_src": FAIL_DIR / "fail_02_mouth_open_smile.jpg",
        "closed_src": FAIL_DIR / "fail_06_eye_closed.jpg",
        "nonfrontal_src": FAIL_DIR / "fail_07_non_frontal_turned.jpg",
    }
    for k, p in base_map.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing base portrait '{k}' at {p}")

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        staged = {}
        for k, p in base_map.items():
            dst = tdir / f"{k}.jpg"
            shutil.copy2(p, dst)
            staged[k] = dst

        for d in (PASS_DIR, FIX_DIR, FAIL_DIR, CHECK_DIR, SIG_DIR):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

        detector = mp_vision.FaceLandmarker.create_from_options(
            mp_vision.FaceLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(FACE_MODEL)), num_faces=1)
        )
        segmenter = mp_vision.ImageSegmenter.create_from_options(
            mp_vision.ImageSegmenterOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(SEG_MODEL)),
                output_category_mask=True,
                output_confidence_masks=True,
            )
        )

        man_flat = staged["man_flat"]
        woman_booth = staged["woman_booth"]
        man_sidelit = staged["man_sidelit"]

        # Group A: Direct PASS cases (9 repo-safe diverse portraits)
        shutil.copy2(man_flat, PASS_DIR / "pass_01_studio_white.jpg")
        shutil.copy2(woman_booth, PASS_DIR / "pass_02_textured_wall.jpg")
        save_exif_rotated_90cw(man_flat, PASS_DIR / "pass_03_exif_rotated_90cw.jpg")
        save_square_crop(man_flat, PASS_DIR / "pass_04_walgreens_600x600_square.jpg", size=600)
        save_wide_16x9_png(woman_booth, PASS_DIR / "pass_05_png_16x9_wide.png")
        save_transparent_png(man_flat, PASS_DIR / "pass_06_transparent_png.png", segmenter)
        save_bindi_portrait(woman_booth, PASS_DIR / "pass_07_bindi_portrait.jpg", detector)
        save_deep_skin_tone(man_flat, PASS_DIR / "pass_08_deep_skin_tone.jpg", segmenter)
        save_white_shirt_portrait(man_flat, PASS_DIR / "pass_09_white_shirt.jpg", segmenter)

        # Group B: FIXABLE cases (10)
        save_tilted(man_flat, FIX_DIR / "fix_01_tilted_face.jpg", angle_deg=7.5)
        save_dark_exposure(man_flat, FIX_DIR / "fix_02_bad_exposure_dark.jpg", factor=0.42)
        shutil.copy2(man_sidelit, FIX_DIR / "fix_03_bad_lighting_shadow.jpg")
        save_low_dynamic(man_flat, FIX_DIR / "fix_04_low_dynamic_flat.jpg")
        save_unnatural_color_cast(man_flat, FIX_DIR / "fix_05_unnatural_color_cast.jpg")
        save_forehead_hotspot(man_flat, FIX_DIR / "fix_06_hot_spots_forehead.jpg", detector)
        save_red_eyes(man_flat, FIX_DIR / "fix_07_red_eyes.jpg", detector)
        save_multi_fix_combo(woman_booth, FIX_DIR / "fix_08_multi_fix_combo.jpg")
        save_overexposed(man_flat, FIX_DIR / "fix_09_overexposed_bright.jpg")
        save_cool_blue_cast(man_flat, FIX_DIR / "fix_10_cool_blue_cast.jpg")

        # Group C: HARD_FAIL adversarial cases (13)
        shutil.copy2(staged["glasses_src"], FAIL_DIR / "fail_01_glasses.jpg")
        shutil.copy2(staged["smile_src"], FAIL_DIR / "fail_02_mouth_open_smile.jpg")
        save_blurred(man_flat, FAIL_DIR / "fail_03_blurred.jpg", radius=5.5)
        save_low_res(man_flat, FAIL_DIR / "fail_04_low_res_upscale_trap.jpg")
        save_no_face(FAIL_DIR / "fail_05_no_face.jpg")
        shutil.copy2(staged["closed_src"], FAIL_DIR / "fail_06_eye_closed.jpg")
        shutil.copy2(staged["nonfrontal_src"], FAIL_DIR / "fail_07_non_frontal_turned.jpg")
        save_bw_monochrome(man_flat, FAIL_DIR / "fail_08_bw_monochrome.jpg")
        save_dark_sunglasses(man_flat, FAIL_DIR / "fail_09_sunglasses_dark.jpg", detector)
        save_multiple_faces(man_flat, woman_booth, FAIL_DIR / "fail_10_multiple_faces.jpg")
        save_crown_clipped(man_flat, FAIL_DIR / "fail_11_crown_clipped.jpg", detector)
        save_tilted(man_flat, FAIL_DIR / "fail_12_extreme_tilt_18deg.jpg", angle_deg=18.0)
        save_overhead_raccoon_shadow(man_flat, FAIL_DIR / "fail_13_overhead_raccoon_shadow.jpg", detector)

        # Group D: Repo-owned Check As-Is & Signature test inputs
        save_check_as_is_raw_small_head(woman_booth, CHECK_DIR / "raw_non630_small_head.jpg")
        save_sample_signature(SIG_DIR / "sample_signature.jpg")

    cases = [
        # Group A: Direct PASS (9)
        {"id": "pass_01_studio_white", "file": "pass/pass_01_studio_white.jpg", "expect": "PASS", "desc": "Clean studio portrait"},
        {"id": "pass_02_textured_wall", "file": "pass/pass_02_textured_wall.jpg", "expect": "PASS", "desc": "Textured beige wall -> pure white background"},
        {"id": "pass_03_exif_rotated_90cw", "file": "pass/pass_03_exif_rotated_90cw.jpg", "expect": "PASS", "desc": "iPhone EXIF Orientation=6 portrait"},
        {"id": "pass_04_walgreens_600x600_square", "file": "pass/pass_04_walgreens_600x600_square.jpg", "expect": "PASS", "desc": "600x600 1:1 square photo -> exact 7:9 630x810"},
        {"id": "pass_05_png_16x9_wide", "file": "pass/pass_05_png_16x9_wide.png", "expect": "PASS", "desc": "16:9 wide landscape PNG -> exact 7:9 630x810 JPEG"},
        {"id": "pass_06_transparent_png", "file": "pass/pass_06_transparent_png.png", "expect": "PASS", "desc": "RGBA transparent PNG -> white pre-fill, zero black hair bleed"},
        {"id": "pass_07_bindi_portrait", "file": "pass/pass_07_bindi_portrait.jpg", "expect": "PASS", "desc": "Traditional Indian circular bindi (zero false GLASSES_REFLECTION!)"},
        {"id": "pass_08_deep_skin_tone", "file": "pass/pass_08_deep_skin_tone.jpg", "expect": "PASS", "desc": "Deep melanin Indian skin tone (zero false UNNATURAL_COLOR/BAD_EXPOSURE!)"},
        {"id": "pass_09_white_shirt", "file": "pass/pass_09_white_shirt.jpg", "expect": "PASS", "desc": "Crisp white/light dress shirt (clothes class-4 torso continuity!)"},

        # Group B: FIXABLE (10)
        {"id": "fix_01_tilted_face", "file": "fixable/fix_01_tilted_face.jpg", "expect": "FIXABLE", "expect_codes": ["TILTED_FACE"], "desc": "7.5 deg head/camera tilt fixed by Auto-Level"},
        {"id": "fix_02_bad_exposure_dark", "file": "fixable/fix_02_bad_exposure_dark.jpg", "expect": "FIXABLE", "expect_codes": ["BAD_EXPOSURE"], "desc": "Dim underexposed photo fixed by Auto-Exposure"},
        {"id": "fix_03_bad_lighting_shadow", "file": "fixable/fix_03_bad_lighting_shadow.jpg", "expect": "FIXABLE", "expect_codes": ["BAD_LIGHTING"], "desc": "Directional side shadow fixed by Auto-Balance Lighting"},
        {"id": "fix_04_low_dynamic_flat", "file": "fixable/fix_04_low_dynamic_flat.jpg", "expect": "FIXABLE", "expect_codes": ["LOW_DYNAMIC"], "desc": "Hazy low-contrast photo fixed by Auto-Contrast"},
        {"id": "fix_05_unnatural_color_cast", "file": "fixable/fix_05_unnatural_color_cast.jpg", "expect": "FIXABLE", "expect_codes": ["UNNATURAL_COLOR"], "forbid_codes": ["RED_EYES"], "desc": "Warm orange tungsten cast fixed by Auto WB (zero false RED_EYES!)"},
        {"id": "fix_06_hot_spots_forehead", "file": "fixable/fix_06_hot_spots_forehead.jpg", "expect": "FIXABLE", "expect_codes": ["HOT_SPOTS"], "desc": "Forehead/nose specular glare fixed by eye-protected Highlight Recovery"},
        {"id": "fix_07_red_eyes", "file": "fixable/fix_07_red_eyes.jpg", "expect": "FIXABLE", "expect_codes": ["RED_EYES"], "desc": "Flash red pupils fixed by circular Red-Eye Neutralizer"},
        {"id": "fix_08_multi_fix_combo", "file": "fixable/fix_08_multi_fix_combo.jpg", "expect": "FIXABLE", "expect_codes": ["TILTED_FACE", "BAD_EXPOSURE", "UNNATURAL_COLOR"], "desc": "Combined tilt + dim exposure + warm cast + beige wall fixed in 1 click"},
        {"id": "fix_09_overexposed_bright", "file": "fixable/fix_09_overexposed_bright.jpg", "expect": "FIXABLE", "expect_codes": ["BAD_EXPOSURE"], "desc": "Overexposed washed-out bright portrait fixed by Auto-Exposure"},
        {"id": "fix_10_cool_blue_cast", "file": "fixable/fix_10_cool_blue_cast.jpg", "expect": "FIXABLE", "expect_codes": ["UNNATURAL_COLOR"], "desc": "Cool blue fluorescent cast fixed by Auto White-Balance"},

        # Group C: HARD_FAIL adversarial cases (13)
        {"id": "fail_01_glasses", "file": "fail/fail_01_glasses.jpg", "expect": "FAIL", "expect_codes": ["GLASSES_REFLECTION"], "desc": "Eyeglasses with reflections"},
        {"id": "fail_02_mouth_open_smile", "file": "fail/fail_02_mouth_open_smile.jpg", "expect": "FAIL", "expect_codes": ["MOUTH_OPEN"], "desc": "Open mouth wide smile"},
        {"id": "fail_03_blurred", "file": "fail/fail_03_blurred.jpg", "expect": "FAIL", "expect_codes": ["BLURRED"], "desc": "Out-of-focus blurred portrait"},
        {"id": "fail_04_low_res_upscale_trap", "file": "fail/fail_04_low_res_upscale_trap.jpg", "expect": "FAIL", "expect_codes": ["MIN_RESOLUTION"], "desc": "Tiny 240x320 low-res upscale trap"},
        {"id": "fail_05_no_face", "file": "fail/fail_05_no_face.jpg", "expect": "FAIL", "expect_codes": ["NO_FACE_DETECTED"], "desc": "No face present"},
        {"id": "fail_06_eye_closed", "file": "fail/fail_06_eye_closed.jpg", "expect": "FAIL", "expect_codes": ["EYE_CLOSED"], "desc": "Both eyes closed"},
        {"id": "fail_07_non_frontal_turned", "file": "fail/fail_07_non_frontal_turned.jpg", "expect": "FAIL", "expect_codes": ["NON_FRONTAL"], "desc": "Head turned sideways"},
        {"id": "fail_08_bw_monochrome", "file": "fail/fail_08_bw_monochrome.jpg", "expect": "FAIL", "expect_codes": ["UNNATURAL_COLOR"], "desc": "Black & white grayscale photo (cannot be fake-tinted!)"},
        {"id": "fail_09_sunglasses_dark", "file": "fail/fail_09_sunglasses_dark.jpg", "expect": "FAIL", "expect_codes": ["GLASSES_REFLECTION"], "desc": "Dark tinted sunglasses covering eyes"},
        {"id": "fail_10_multiple_faces", "file": "fail/fail_10_multiple_faces.jpg", "expect": "FAIL", "expect_codes": ["MULTIPLE_FACES"], "desc": "Group photo with 2 faces"},
        {"id": "fail_11_crown_clipped", "file": "fail/fail_11_crown_clipped.jpg", "expect": "FAIL", "expect_codes": ["VERTICAL_POSITION"], "desc": "Top of head cut off at y=0 (zero white-band padding!)"},
        {"id": "fail_12_extreme_tilt_18deg", "file": "fail/fail_12_extreme_tilt_18deg.jpg", "expect": "FAIL", "expect_codes": ["TILTED_FACE"], "desc": "Extreme 18 deg tilt (>14 deg auto-fix cap -> Retake Required)"},
        {"id": "fail_13_overhead_raccoon_shadow", "file": "fail/fail_13_overhead_raccoon_shadow.jpg", "expect": "FAIL", "expect_codes": ["BAD_LIGHTING"], "desc": "Harsh overhead ceiling shadow under both eyes (unfixable)"},
    ]

    manifest = {
        "spec": "india_passport_seva_gpsp2_19rules_ofiq_photopass_v4",
        "check_as_is_raw": "check_as_is/raw_non630_small_head.jpg",
        "sample_signature": "signature/sample_signature.jpg",
        "cases": cases,
    }
    (CORPUS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Built {len(cases)} corpus cases (9 PASS, 10 FIXABLE, 13 HARD_FAIL) + Check-As-Is + Signature in {CORPUS_DIR}")


if __name__ == "__main__":
    main()
