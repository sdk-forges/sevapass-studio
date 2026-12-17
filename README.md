# SevaPass Studio

**100% client-side, deterministic Indian Passport Seva (GPSP 2.0 / ICAO) 630×810 photo studio, raw-byte JPEG verifier, 4×6 print sheet generator, and handwritten signature formatter.**

No photos ever leave your browser. No generative AI ever alters facial pixels.

## Features

- **Exact GPSP 2.0 / ICAO Passport Photo (`630×810` px):**
  - Strict fail-closed pre-crop screening: rejects eyeglasses, open mouth/smile, head tilt (`>3°`), yaw/pitch, blur/low-res upscaling, uneven cheek shadows, poor exposure, and missing/multiple faces—protecting your 12-attempt Passport Seva limit.
  - Exact `7:9` (`630×810`) crown-to-chin auto-cropping (`~81%` head coverage) using on-device 478-point `FaceLandmarker` + multiclass hair/skin/clothes segmentation.
  - Second-pass pure white (`#FFFFFF`) background cleanup with zero hair halo and `0%` alteration to facial pixels.
  - Pure-JS binary JPEG encoder (`SOF0` baseline DCT, EXIF orientation stripped, `457×457 DPI` JFIF header for `35×45 mm`, binary-searched `108–192 KB` sweet spot, clean ASCII `firstname_lastname.jpg` filename) with closed-loop post-export raw-byte verification.
  - Interactive **Biometric Guides**, **Before / After Split Slider**, and **4×6 Print Sheet (`1800×1200 @ 300 DPI`, 6× `35×45 mm` photos with cut marks)**.
- **Handwritten Signature Formatter (`<100 KB` JPEG):** Auto-crops ink bounds, whitens paper to `#FFFFFF`, boosts ink legibility, and exports a verified `420×180` baseline JPEG under `100 KB`.
- **GPSP 2.0 Portal Guide & Error Decoder:** Quick checklist and plain-English fixes for common Passport Seva upload errors.

## Quick Start

```bash
npm install
npm start
# Open http://localhost:8080 in Desktop Chrome
```

## 5-Gate Real-Browser Verification Harness

The `verification/` directory contains a zero-mock real-Chromium verification suite testing 13 golden + adversarial photos (`5 PASS`, `8 FAIL`), independent raw-byte JPEG forensic auditing, independent biometric vision auditing, `4×6` print sheet checks, `SHA-256` bit-for-bit determinism, and visual contact-sheet generation:

```bash
pip install playwright opencv-python-headless numpy mediapipe pillow
python3 verification/verify_e2e.py --url http://localhost:8080 --start-cmd "node server.js"
```

Outputs are written to `verification/out/report.json` and `verification/out/master_contact_sheet.png`.
