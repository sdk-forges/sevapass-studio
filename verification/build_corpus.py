#!/usr/bin/env python3
"""Builds the deterministic 13-case Golden + Adversarial real-photo test corpus
for verifying India Passport Seva (GPSP 2.0) compliance."""

import json
import math
import shutil
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageFilter

ART_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/f277bd5c-5c8a-4d9f-bec3-522326959ef6")
CORPUS_DIR = Path("/home/antigravity/verification/corpus")
PASS_DIR = CORPUS_DIR / "pass"
FAIL_DIR = CORPUS_DIR / "fail"

PASS_DIR.mkdir(parents=True, exist_ok=True)
FAIL_DIR.mkdir(parents=True, exist_ok=True)


def find_art(prefix: str) -> Path:
    matches = sorted(ART_DIR.glob(f"{prefix}*.jpg"))
    if not matches:
        raise FileNotFoundError(f"Missing generated corpus image matching {prefix}*")
    return matches[-1]


def save_exif_rotated_90cw(src_path: Path, dst_path: Path) -> None:
    """Physically rotate pixels 90 deg CCW and tag EXIF Orientation=6 (Rotate 90 CW)
    just like an iPhone portrait photo."""
    img = Image.open(src_path).convert("RGB")
    raw_rotated = img.rotate(90, expand=True)  # 90 CCW -> needs 90 CW to display upright
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation = Rotate 90 CW
    raw_rotated.save(dst_path, format="JPEG", quality=94, exif=exif.tobytes())


def save_square_crop(src_path: Path, dst_path: Path) -> None:
    """Create a 1:1 square high-res crop (like a Walgreens digital photo)."""
    img = Image.open(src_path).convert("RGB")
    w, h = img.size
    side = min(w, h)
    top = int((h - side) * 0.35)
    cropped = img.crop((0, top, side, top + side)).resize((1200, 1200), Image.Resampling.LANCZOS)
    cropped.save(dst_path, format="JPEG", quality=94)


def save_tilted(src_path: Path, dst_path: Path, angle_deg: float = 9.0) -> None:
    img = cv2.imread(str(src_path))
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    cv2.imwrite(str(dst_path), rotated, [cv2.IMWRITE_JPEG_QUALITY, 94])


def save_blurred(src_path: Path, dst_path: Path, radius: float = 5.5) -> None:
    img = Image.open(src_path).convert("RGB")
    blurred = img.filter(ImageFilter.GaussianBlur(radius=radius))
    blurred.save(dst_path, format="JPEG", quality=92)


def save_low_res(src_path: Path, dst_path: Path) -> None:
    img = Image.open(src_path).convert("RGB")
    tiny = img.resize((240, 320), Image.Resampling.BILINEAR)
    tiny.save(dst_path, format="JPEG", quality=88)


def save_uneven_shadow(src_path: Path, dst_path: Path) -> None:
    """Apply a realistic strong directional shadow across the right half of the image."""
    img = cv2.imread(str(src_path)).astype(np.float32)
    h, w = img.shape[:2]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)
    # Smooth step darkening right half down to ~38% brightness
    ramp = 1.0 - 0.62 * (1.0 / (1.0 + np.exp(-12.0 * (x - 0.50))))
    shaded = np.clip(img * ramp[None, :, None], 0, 255).astype(np.uint8)
    cv2.imwrite(str(dst_path), shaded, [cv2.IMWRITE_JPEG_QUALITY, 94])


def save_underexposed(src_path: Path, dst_path: Path) -> None:
    img = cv2.imread(str(src_path)).astype(np.float32)
    dark = np.clip(img * 0.28, 0, 255).astype(np.uint8)
    cv2.imwrite(str(dst_path), dark, [cv2.IMWRITE_JPEG_QUALITY, 94])


def save_no_face(dst_path: Path) -> None:
    arr = np.full((900, 900, 3), 240, dtype=np.uint8)
    cv2.rectangle(arr, (180, 220), (720, 680), (160, 190, 210), -1)
    cv2.imwrite(str(dst_path), arr, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main() -> None:
    man_src = find_art("corpus_pass_man_flat")
    woman_src = find_art("corpus_pass_woman_booth")
    man_sidelit_src = find_art("corpus_pass_man_white")
    glasses_src = find_art("corpus_fail_glasses")
    smile_src = find_art("corpus_fail_smile_open")

    # PASS cases (must produce a byte-verified & oracle-verified 630x810 JPEG)
    shutil.copy2(man_src, PASS_DIR / "pass_01_studio_white.jpg")
    shutil.copy2(woman_src, PASS_DIR / "pass_02_textured_wall.jpg")
    save_exif_rotated_90cw(man_src, PASS_DIR / "pass_03_exif_rotated_90cw.jpg")
    save_square_crop(man_src, PASS_DIR / "pass_04_walgreens_1x1_square.jpg")
    Image.open(woman_src).convert("RGB").save(PASS_DIR / "pass_05_png_input.png", format="PNG")

    # FAIL cases (must be hard-blocked with specific compliance failures; 0 false greens)
    shutil.copy2(glasses_src, FAIL_DIR / "fail_01_glasses.jpg")
    shutil.copy2(smile_src, FAIL_DIR / "fail_02_open_mouth_smile.jpg")
    save_tilted(man_src, FAIL_DIR / "fail_03_tilted_head.jpg", angle_deg=9.0)
    save_blurred(man_src, FAIL_DIR / "fail_04_blurred.jpg", radius=5.5)
    save_low_res(man_src, FAIL_DIR / "fail_05_low_res_upscale_trap.jpg")
    shutil.copy2(man_sidelit_src, FAIL_DIR / "fail_06_uneven_lighting_shadow.jpg")
    save_underexposed(man_src, FAIL_DIR / "fail_07_underexposed_dark.jpg")
    save_no_face(FAIL_DIR / "fail_08_no_face.jpg")

    manifest = {
        "spec": "india_passport_seva_gpsp2",
        "cases": [
            {"id": "pass_01_studio_white", "file": "pass/pass_01_studio_white.jpg", "expect": "PASS", "desc": "Clean studio portrait on near-white wall"},
            {"id": "pass_02_textured_wall", "file": "pass/pass_02_textured_wall.jpg", "expect": "PASS", "desc": "Portrait on beige textured wall requiring background whitening"},
            {"id": "pass_03_exif_rotated_90cw", "file": "pass/pass_03_exif_rotated_90cw.jpg", "expect": "PASS", "desc": "iPhone-style EXIF Orientation=6 rotated portrait"},
            {"id": "pass_04_walgreens_1x1_square", "file": "pass/pass_04_walgreens_1x1_square.jpg", "expect": "PASS", "desc": "1200x1200 1:1 square photo converted to 7:9 without stretching"},
            {"id": "pass_05_png_input", "file": "pass/pass_05_png_input.png", "expect": "PASS", "desc": "PNG upload converted to compliant baseline JPEG"},
            {"id": "fail_01_glasses", "file": "fail/fail_01_glasses.jpg", "expect": "FAIL", "expect_codes": ["GLASSES_DETECTED"], "desc": "Eyeglasses with reflections (banned under Sept 2025 ICAO)"},
            {"id": "fail_02_open_mouth_smile", "file": "fail/fail_02_open_mouth_smile.jpg", "expect": "FAIL", "expect_codes": ["MOUTH_OPEN", "NON_NEUTRAL_EXPRESSION"], "desc": "Wide open-mouth smile showing teeth"},
            {"id": "fail_03_tilted_head", "file": "fail/fail_03_tilted_head.jpg", "expect": "FAIL", "expect_codes": ["HEAD_TILT"], "desc": "Head tilted 9 degrees (exceeds 2.5 deg limit)"},
            {"id": "fail_04_blurred", "file": "fail/fail_04_blurred.jpg", "expect": "FAIL", "expect_codes": ["FACE_BLURRY"], "desc": "Out-of-focus blurred portrait"},
            {"id": "fail_05_low_res_upscale_trap", "file": "fail/fail_05_low_res_upscale_trap.jpg", "expect": "FAIL", "expect_codes": ["LOW_SOURCE_RESOLUTION"], "desc": "Tiny 240x320 source that would require upscaling"},
            {"id": "fail_06_uneven_lighting_shadow", "file": "fail/fail_06_uneven_lighting_shadow.jpg", "expect": "FAIL", "expect_codes": ["UNEVEN_LIGHTING"], "desc": "Harsh directional shadow across half the face"},
            {"id": "fail_07_underexposed_dark", "file": "fail/fail_07_underexposed_dark.jpg", "expect": "FAIL", "expect_codes": ["POOR_EXPOSURE"], "desc": "Severely underexposed dark portrait"},
            {"id": "fail_08_no_face", "file": "fail/fail_08_no_face.jpg", "expect": "FAIL", "expect_codes": ["NO_FACE_DETECTED"], "desc": "Image containing no human face"},
        ],
    }
    (CORPUS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Built {len(manifest['cases'])} corpus cases in {CORPUS_DIR}")


if __name__ == "__main__":
    main()
