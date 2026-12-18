# SevaPass Studio

**100% client-side, deterministic Indian Passport Seva (GPSP 2.0 / ICAO) `630×810` photo studio, raw-byte JPEG verifier, `4×6` print sheet generator, and handwritten signature formatter.**

No photos or signatures ever leave your browser. No generative AI ever alters facial pixels.

---

## Features

- **Dual Studio Modes (`Prepare & Auto-Fix` vs `Check As-Is`):**
  - **Prepare & Auto-Fix (`630×810`):** Accepts JPEG, PNG (including transparent RGBA), and WebP uploads; crops to exact `7:9` (`630×810`) using dual crown measurement (`80–85%` PhotoPass.ai 10th-percentile crown-to-chin parity); mats backgrounds cleanly to `#FFFFFF` with zero hair halo; and re-audits all **19 official GPSP 2.0 rules**, **ISO/IEC 29794-5 (OFIQ)** metrics, and **raw exported JPEG bytes** before unlocking downloads.
  - **Check As-Is (Zero Edits):** Inspects your unmodified uploaded file byte-for-byte against raw JPEG format (`SOF0` baseline), exact dimensions (`630×810`), file size (`10–250 KB`), EXIF orientation, clean ASCII filename, and all 19 biometric/photometric rules—never masking issues hidden behind auto-cropping.
  - **Original Upload Diagnosis Banner:** Transparently reports issues detected in your raw uploaded file even when Prepare mode auto-fixes them in the downloaded output.
- **Deterministic Auto-Fix & Manual Studio Sliders:**
  - 1-click **Auto-Fix All** and per-rule inline **Fix** buttons apply non-generative geometric and tonal corrections (head tilt leveling within ±14°, exposure gamma correction, shadow fill balance, dynamic contrast stretch, white balance, eye-protected highlight recovery, and circular pupil red-eye neutralization) and immediately re-verify on the final JPEG blob.
  - Unfixable biometric failures (eyeglasses/sunglasses, open mouth/smile, closed eyes, non-frontal gaze/head angle, blur, low source resolution, monochrome images, multiple/missing faces, clipped crown, or extreme tilt) remain strictly blocked with Download disabled to protect your 12-attempt Portal limit.
- **Closed-Loop Raw-Byte JPEG Encoder:**
  - Strips all `APP0..APP15` (`EXIF`/`XMP`/`ICC`/`Adobe`) and `COM` segments so stale rotation tags never leak.
  - Injects a clean 18-byte JFIF header (`457×457 DPI` for `35×45 mm` digital upload; `300×300 DPI` for `4×6` print sheets), guarantees Baseline DCT (`SOF0`), 3-channel sRGB, and binary-searches quality into the portal-safe KB window.
- **4×6 Print Sheet (`1800×1200 @ 300 DPI`):** Tiles 6× `35×45 mm` (`413×531` px) photos with corner cut marks ready for physical PSK / VFS printing at 100% scale.
- **Handwritten Signature Formatter (`600×200`, `10–95 KB` JPEG):** Auto-crops ink bounds, whitens paper to `#FFFFFF` with smooth anti-aliased strokes, deepens ink contrast, and outputs a verified `3:1` baseline JPEG cleanly inside the `10–100 KB` portal window.
- **Zero Third-Party Requests & Shared-Computer Privacy Wipe:** Self-hosted WOFF2 fonts, on-device MediaPipe WASM/models (Brotli/Gzip compressed), strict CSP & HTTP security headers, and 1-click **Clear Photo** / **Clear Signature** memory wipe buttons.
- **GPSP 2.0 Portal Guide & Error Decoder:** Step-by-step Desktop Chrome checklist and plain-English decoder for Passport Seva upload rejections.

---

## Quick Start

```bash
npm ci
npm start
# Open http://127.0.0.1:8080 in Desktop Chrome
```

---

## 6-Gate 4-Layer Portable Verification Harness

The `verification/` directory contains a zero-mock, 100% portable Playwright/Chromium + OpenCV + MediaPipe + raw-byte JPEG verification suite covering **40 portable checks** (runs cleanly on any fresh clone and in GitHub Actions CI):
- **9 `PASS` cases:** Studio portrait, textured beige wall, iPhone EXIF `Orientation=6`, `600×600` square photo, `16:9` wide PNG, RGBA transparent PNG, traditional Indian bindi portrait, deep melanin skin tone, and crisp white dress shirt (plus `4×6` `300 DPI` print sheet & bit-for-bit `SHA-256` determinism check).
- **10 `FIXABLE` cases:** Head tilt (`7.5°`), underexposure, side shadow, flat low dynamic range, warm tungsten cast (no false red-eye), forehead hot spots, red eyes, 4-way combo, overexposed bright photo, and cool fluorescent cast—verifying initial `FAIL`, `Auto-Fix All` convergence to `PASS`, and 4-layer oracle approval.
- **13 `HARD_FAIL` adversarial cases:** Eyeglasses, dark sunglasses, open mouth/smile, Gaussian blur, `240×320` upscale trap, missing face, closed eyes, turned head, B&W monochrome (blocks fake tinting), multiple faces, clipped crown (blocks fake white padding), `18°` extreme tilt, and harsh overhead eye-socket shadow.
- **Check As-Is & Round-Trip Gates:** Verifies unedited failure diagnosis on a repo-owned non-`630×810` portrait -> `Fix in Prepare` badges -> 1-click transition to Prepare mode -> 4-layer `PASS`, plus round-trip `Check As-Is` verification (`19/19` + `7/7`) on an exported JPEG.
- **Gate 6 Production Security, UI & Workflow Checks:** Verifies `/health`, `/favicon.svg`, real `404`s (zero `node_modules` leakage), strict CSP & HTTP security headers, Brotli/Gzip `.wasm` compression (`<4 MB`), zero external network requests, active button contrast, `16:9` Check As-Is aspect ratio preservation, DOM XSS filename safety, interactive sliders + inline framing `Fix` + `Clear Photo`, HEIC error messaging, and end-to-end `600×200` Signature Tab export auditing.

Run the suite:

```bash
pip install playwright opencv-python-headless numpy mediapipe pillow
python3 -u verification/verify_e2e.py --url http://127.0.0.1:8080 --start-cmd "PORT=8080 node server.js"
```

Outputs are written to `verification/out/report.json`, `verification/out/master_contact_sheet.png`, `verification/out/master_autofix_sheet.png`, and `verification/out/ui_v3_*.png`.

---

## Privacy & Independent Non-Affiliation Disclaimer

All photo processing runs 100% locally in your browser; zero images are uploaded to or stored on any server. **SevaPass Studio** is an independent compliance helper and is not affiliated with, endorsed by, or connected to the Ministry of External Affairs (MEA), Government of India, Passport Seva (GPSP 2.0), TCS, or VFS Global.
