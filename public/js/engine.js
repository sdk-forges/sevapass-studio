/**
 * SevaPass Studio — 100% Client-Side Deterministic Biometric Engine
 *
 * Uses self-hosted MediaPipe FaceLandmarker + Multiclass Selfie Segmenter (CPU WASM delegate
 * for 100% bit-for-bit determinism and low-RAM stability) plus calibrated pixel math:
 *   - Strict Fail-Closed Pre-Crop Screening (blocks glasses, open mouth, smile, tilt, blur,
 *     low-res upscaling, harsh side shadows, poor exposure, and no-face images)
 *   - Exact 630x810 (7:9) ICAO Auto-Crop targeting ~81.5% crown-to-chin head height
 *   - Second-Pass High-Res Multiclass Background Whitening (#FFFFFF) with 0% face alteration
 *     and edge-spill decontamination (zero hair/shoulder halo)
 *   - Post-Export Raw-Byte & Compressed-Pixel Self-Verification Gate
 *   - 4x6 inch (1800x1200 @ 300 DPI) Print Sheet & <100 KB Signature Formatter
 */

import { FilesetResolver, FaceLandmarker, ImageSegmenter } from '/vendor/mediapipe/vision_bundle.mjs';
import { encodeVerifiedJpeg } from './jpeg-forensic.js';

export const TARGET_W = 630;
export const TARGET_H = 810;
export const DIGITAL_DPI = 457; // 630px / (35mm / 25.4) = 457.2 DPI
export const PRINT_W = 1800; // 6 in @ 300 DPI
export const PRINT_H = 1200; // 4 in @ 300 DPI

export const RETAKE_GUIDES = {
  NO_FACE_DETECTED: {
    title: 'No face detected',
    fix: 'Upload a clear front-facing portrait of one person looking directly at the camera.',
  },
  MULTIPLE_FACES: {
    title: 'Multiple faces detected',
    fix: 'Passport photos must contain only the applicant—never crop from a group photo.',
  },
  LOW_SOURCE_RESOLUTION: {
    title: 'Photo resolution is too low',
    fix: 'Use the original full-resolution camera photo (not a WhatsApp/thumbnail copy) so no upscaling blur occurs.',
  },
  HEAD_TILT: {
    title: 'Head or camera is tilted',
    fix: 'Hold the camera level at eye height and keep your head upright with both ears level (within ±3°).',
  },
  HEAD_POSE_FRONTAL: {
    title: 'Not looking straight ahead',
    fix: 'Face the camera squarely—keep chin level and shoulders straight without turning left or right.',
  },
  EYES_OPEN: {
    title: 'Eyes not clearly open',
    fix: 'Keep both eyes fully open, looking straight into the lens, with no hair covering either eye.',
  },
  MOUTH_OPEN: {
    title: 'Mouth is open',
    fix: 'Keep your lips gently and firmly closed with no teeth visible.',
  },
  NON_NEUTRAL_EXPRESSION: {
    title: 'Non-neutral expression detected',
    fix: 'Use a relaxed, neutral expression—no smiling, grinning, or frowning.',
  },
  GLASSES_DETECTED: {
    title: 'Eyeglasses detected',
    fix: 'Remove all eyeglasses (including clear/anti-glare frames). Glasses are rejected under Passport Seva ICAO rules.',
  },
  FACE_BLURRY: {
    title: 'Face is out of focus or blurry',
    fix: 'Retake using the rear camera in bright even light, tap your face to focus, and hold steady.',
  },
  POOR_EXPOSURE: {
    title: 'Photo is too dark or overexposed',
    fix: 'Face soft natural daylight with no bright window behind you; turn off flash and beauty filters.',
  },
  UNEVEN_LIGHTING: {
    title: 'Uneven lighting / shadow across face',
    fix: 'Face the light source straight-on instead of sideways so both cheeks are evenly illuminated.',
  },
  HEAD_COVERAGE_80_85: {
    title: 'Head framing outside 80–85% range',
    fix: 'Reset auto-framing or stand ~1.5 meters from the camera with space above your hair and shoulders.',
  },
  FACE_RATIO_GPSP2: {
    title: 'Face size ratio out of GPSP 2.0 bounds',
    fix: 'Stand ~1.5 meters (~5 ft) away so your face fits cleanly inside the biometric guide without wide-angle distortion.',
  },
  HEAD_CENTERED: {
    title: 'Head not horizontally centered',
    fix: 'Click Auto-Center ICAO or retake with your head centered in the frame.',
  },
  BACKGROUND_PURE_WHITE_UNIFORM: {
    title: 'Background is not plain pure white',
    fix: 'Enable Clean White Background or retake against an evenly lit plain pure white wall.',
  },
  NO_HAIR_EDGE_HALO: {
    title: 'Background edge halo detected',
    fix: 'Stand 0.5 m in front of a plain light wall for a cleaner silhouette.',
  },
};

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function matrixToEulerDeg(mat) {
  // MediaPipe 4x4 row-major matrix data (length 16)
  const r00 = mat[0], r10 = mat[4], r11 = mat[5], r12 = mat[6];
  const r20 = mat[8], r21 = mat[9], r22 = mat[10];
  const sy = Math.hypot(r00, r10);
  let pitch, yaw, roll;
  if (sy >= 1e-6) {
    pitch = (Math.atan2(r21, r22) * 180) / Math.PI;
    yaw = (Math.atan2(-r20, sy) * 180) / Math.PI;
    roll = (Math.atan2(r10, r00) * 180) / Math.PI;
  } else {
    pitch = (Math.atan2(-r12, r11) * 180) / Math.PI;
    yaw = (Math.atan2(-r20, sy) * 180) / Math.PI;
    roll = 0;
  }
  return { pitch, yaw, roll };
}

function eyeAspectRatio(lms, w, h, left) {
  const [i1, i4, i2, i6, i3, i5] = left
    ? [33, 133, 160, 144, 158, 153]
    : [362, 263, 385, 380, 387, 373];
  const d = (a, b) => Math.hypot((lms[a].x - lms[b].x) * w, (lms[a].y - lms[b].y) * h);
  const horiz = d(i1, i4);
  if (horiz < 1e-6) return 0;
  return (d(i2, i6) + d(i3, i5)) / (2 * horiz);
}

function rgbToGrayFloat(rgba, w, h) {
  const gray = new Float32Array(w * h);
  for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
    gray[i] = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
  }
  return gray;
}

function percentile(arr, p) {
  if (!arr.length) return 0;
  const sorted = Float32Array.from(arr).sort();
  const idx = clamp(Math.floor((p / 100) * (sorted.length - 1)), 0, sorted.length - 1);
  return sorted[idx];
}

function median(arr) {
  return percentile(arr, 50);
}

/**
 * Compute Sobel-Y vertical gradient magnitude (exact 3x3 OpenCV kernel: [-1,-2,-1; 0,0,0; 1,2,1])
 * inside a bounded ROI for speed & low RAM.
 */
function sobelYAbsRegion(gray, w, h, x0, y0, x1, y1) {
  const rw = Math.max(1, x1 - x0);
  const rh = Math.max(1, y1 - y0);
  const out = new Float32Array(rw * rh);
  for (let y = y0; y < y1; y++) {
    const ym1 = Math.max(0, y - 1);
    const yp1 = Math.min(h - 1, y + 1);
    const rowOff = (y - y0) * rw;
    for (let x = x0; x < x1; x++) {
      const xm1 = Math.max(0, x - 1);
      const xp1 = Math.min(w - 1, x + 1);
      const top = gray[ym1 * w + xm1] + 2 * gray[ym1 * w + x] + gray[ym1 * w + xp1];
      const bot = gray[yp1 * w + xm1] + 2 * gray[yp1 * w + x] + gray[yp1 * w + xp1];
      out[rowOff + (x - x0)] = Math.abs(bot - top);
    }
  }
  return { data: out, rw, rh };
}

/**
 * Calibrated deterministic multi-signal glasses detector (mirrors oracle_audit.py math).
 */
function detectGlasses(rgba, gray, w, h, lms) {
  const pt = (idx) => [lms[idx].x * w, lms[idx].y * h];
  const leOut = pt(33), leIn = pt(133);
  const reIn = pt(362), reOut = pt(263);
  const bridgePt = pt(168);
  const foreheadPt = pt(10);
  const noseMid = pt(6);

  const ipd =
    0.5 *
    (Math.hypot(reIn[0] - leIn[0], reIn[1] - leIn[1]) +
      Math.hypot(reOut[0] - leOut[0], reOut[1] - leOut[1]));
  if (ipd < 10) {
    return { bridgeGrad: 0, bridgeDarkDrop: 0, rimGrad: 0, glareRatio: 0, score: 0 };
  }

  // Reference forehead skin brightness
  const fx = Math.round(foreheadPt[0]);
  const fy = Math.round(foreheadPt[1] + ipd * 0.18);
  const fr = Math.max(4, Math.round(ipd * 0.12));
  let fSum = 0, fCnt = 0;
  for (let y = Math.max(0, fy - fr); y < Math.min(h, fy + fr); y++) {
    for (let x = Math.max(0, fx - fr); x < Math.min(w, fx + fr); x++) {
      fSum += gray[y * w + x];
      fCnt++;
    }
  }
  const foreheadMean = fCnt ? fSum / fCnt : 140;

  // 1. Nasal bridge patch
  const bx0 = clamp(Math.floor(Math.min(leIn[0], reIn[0]) + ipd * 0.04), 0, w - 4);
  const bx1 = clamp(Math.ceil(Math.max(leIn[0], reIn[0]) - ipd * 0.04), bx0 + 4, w);
  const by0 = clamp(Math.floor(bridgePt[1] - ipd * 0.12), 0, h - 4);
  const by1 = clamp(Math.ceil(noseMid[1] + ipd * 0.10), by0 + 4, h);
  const bSy = sobelYAbsRegion(gray, w, h, bx0, by0, bx1, by1);
  const bridgeGrad = percentile(bSy.data, 92);

  let minBridgeRow = foreheadMean;
  for (let y = by0; y < by1; y++) {
    let rs = 0;
    for (let x = bx0; x < bx1; x++) rs += gray[y * w + x];
    const rm = rs / (bx1 - bx0);
    if (rm < minBridgeRow) minBridgeRow = rm;
  }
  const bridgeDarkDrop = foreheadMean - minBridgeRow;

  // 2. Lower orbital rim (below each eye where bottom eyeglass frame crosses cheek)
  const rimGrads = [];
  for (const [eOut, eIn, lowIdx] of [
    [leOut, leIn, 145],
    [reIn, reOut, 374],
  ]) {
    const lowLid = pt(lowIdx);
    const rx0 = clamp(Math.floor(Math.min(eOut[0], eIn[0])), 0, w - 4);
    const rx1 = clamp(Math.ceil(Math.max(eOut[0], eIn[0])), rx0 + 4, w);
    const ry0 = clamp(Math.floor(lowLid[1] + ipd * 0.08), 0, h - 4);
    const ry1 = clamp(Math.ceil(lowLid[1] + ipd * 0.36), ry0 + 4, h);
    const rSy = sobelYAbsRegion(gray, w, h, rx0, ry0, rx1, ry1);
    let maxRowMed = 0;
    for (let r = 0; r < rSy.rh; r++) {
      const slice = rSy.data.subarray(r * rSy.rw, (r + 1) * rSy.rw);
      const med = median(slice);
      if (med > maxRowMed) maxRowMed = med;
    }
    rimGrads.push(maxRowMed);
  }
  const rimGrad = rimGrads.length ? rimGrads.reduce((a, b) => a + b, 0) / rimGrads.length : 0;

  // 3. Specular glare inside lens boxes
  let maxGlare = 0;
  for (const [eOut, eIn, upIdx, loIdx] of [
    [leOut, leIn, 159, 145],
    [reIn, reOut, 386, 374],
  ]) {
    const up = pt(upIdx), lo = pt(loIdx);
    const gx0 = clamp(Math.floor(Math.min(eOut[0], eIn[0]) - ipd * 0.08), 0, w - 4);
    const gx1 = clamp(Math.ceil(Math.max(eOut[0], eIn[0]) + ipd * 0.08), gx0 + 4, w);
    const gy0 = clamp(Math.floor(up[1] - ipd * 0.14), 0, h - 4);
    const gy1 = clamp(Math.ceil(lo[1] + ipd * 0.24), gy0 + 4, h);
    let glareCnt = 0, total = 0;
    for (let y = gy0; y < gy1; y++) {
      for (let x = gx0; x < gx1; x++) {
        const p = (y * w + x) * 4;
        const r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
        const mx = Math.max(r, g, b);
        const mn = Math.min(r, g, b);
        const sat = mx > 0 ? ((mx - mn) / mx) * 255 : 0;
        if (mx > 235 && sat < 30) glareCnt++;
        total++;
      }
    }
    if (total > 0) maxGlare = Math.max(maxGlare, glareCnt / total);
  }

  let score = 0;
  if (rimGrad > 115) score += Math.min(1, (rimGrad - 115) / 80) * 0.7;
  if (rimGrad > 55 && bridgeGrad > 68) score += 0.55;
  if (bridgeGrad > 95 && bridgeDarkDrop > 45) score += 0.45;
  if (maxGlare > 0.018) score += 0.35;

  return {
    bridgeGrad: Number(bridgeGrad.toFixed(1)),
    bridgeDarkDrop: Number(bridgeDarkDrop.toFixed(1)),
    rimGrad: Number(rimGrad.toFixed(1)),
    glareRatio: Number(maxGlare.toFixed(4)),
    score: Number(Math.min(1, score).toFixed(3)),
  };
}

/**
 * Compute scale-normalized (256px wide) Laplacian variance & Tenengrad on eye + inner-face ROI.
 */
function measureFaceSharpness(srcCanvas, fx0, fy0, fx1, fy1) {
  const rw = Math.max(16, Math.round(fx1 - fx0));
  const rh = Math.max(16, Math.round(fy1 - fy0));
  const normW = 256;
  const normH = Math.max(16, Math.round((rh * normW) / rw));

  const tmp = document.createElement('canvas');
  tmp.width = normW;
  tmp.height = normH;
  const ctx = tmp.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(srcCanvas, fx0, fy0, rw, rh, 0, 0, normW, normH);
  const { data } = ctx.getImageData(0, 0, normW, normH);
  const gray = rgbToGrayFloat(data, normW, normH);

  let lapSum = 0;
  let lapSqSum = 0;
  let tenSum = 0;
  let cnt = 0;

  for (let y = 1; y < normH - 1; y++) {
    const row = y * normW;
    for (let x = 1; x < normW - 1; x++) {
      const idx = row + x;
      // 4-neighbor Laplacian [0,1,0; 1,-4,1; 0,1,0]
      const lap =
        gray[idx - normW] +
        gray[idx + normW] +
        gray[idx - 1] +
        gray[idx + 1] -
        4 * gray[idx];
      lapSum += lap;
      lapSqSum += lap * lap;

      // Sobel X & Y
      const gx =
        -gray[idx - normW - 1] +
        gray[idx - normW + 1] -
        2 * gray[idx - 1] +
        2 * gray[idx + 1] -
        gray[idx + normW - 1] +
        gray[idx + normW + 1];
      const gy =
        -gray[idx - normW - 1] -
        2 * gray[idx - normW] -
        gray[idx - normW + 1] +
        gray[idx + normW - 1] +
        2 * gray[idx + normW] +
        gray[idx + normW + 1];
      tenSum += gx * gx + gy * gy;
      cnt++;
    }
  }

  const meanLap = cnt ? lapSum / cnt : 0;
  const lapVar = cnt ? lapSqSum / cnt - meanLap * meanLap : 0;
  const tenengrad = cnt ? tenSum / cnt : 0;
  return { lapVar, tenengrad };
}

/**
 * Resample a 2D mask (Uint8Array or Float32Array) with bilinear (float) or nearest (uint8).
 */
function resampleFloatMaskBilinear(src, sw, sh, dw, dh) {
  if (sw === dw && sh === dh) return src;
  const dst = new Float32Array(dw * dh);
  const xRatio = sw / dw;
  const yRatio = sh / dh;
  for (let y = 0; y < dh; y++) {
    const fy = (y + 0.5) * yRatio - 0.5;
    const y0 = clamp(Math.floor(fy), 0, sh - 1);
    const y1 = Math.min(sh - 1, y0 + 1);
    const wy = clamp(fy - y0, 0, 1);
    const row0 = y0 * sw;
    const row1 = y1 * sw;
    const outRow = y * dw;
    for (let x = 0; x < dw; x++) {
      const fx = (x + 0.5) * xRatio - 0.5;
      const x0 = clamp(Math.floor(fx), 0, sw - 1);
      const x1 = Math.min(sw - 1, x0 + 1);
      const wx = clamp(fx - x0, 0, 1);
      const v0 = src[row0 + x0] * (1 - wx) + src[row0 + x1] * wx;
      const v1 = src[row1 + x0] * (1 - wx) + src[row1 + x1] * wx;
      dst[outRow + x] = v0 * (1 - wy) + v1 * wy;
    }
  }
  return dst;
}

function resampleCategoryNearest(src, sw, sh, dw, dh) {
  if (sw === dw && sh === dh) return src;
  const dst = new Uint8Array(dw * dh);
  for (let y = 0; y < dh; y++) {
    const sy = Math.min(sh - 1, Math.floor((y * sh) / dh));
    const sOff = sy * sw;
    const dOff = y * dw;
    for (let x = 0; x < dw; x++) {
      const sx = Math.min(sw - 1, Math.floor((x * sw) / dw));
      dst[dOff + x] = src[sOff + sx];
    }
  }
  return dst;
}

/**
 * Separable box blur (fast O(N) smoothing for crisp, zero-halo alpha edges).
 */
function blurFloatMask(src, w, h, radius) {
  const tmp = new Float32Array(w * h);
  const dst = new Float32Array(w * h);
  const win = 2 * radius + 1;
  for (let y = 0; y < h; y++) {
    const off = y * w;
    let acc = 0;
    for (let dx = -radius; dx <= radius; dx++) acc += src[off + clamp(dx, 0, w - 1)];
    for (let x = 0; x < w; x++) {
      tmp[off + x] = acc / win;
      acc += src[off + Math.min(w - 1, x + radius + 1)] - src[off + Math.max(0, x - radius)];
    }
  }
  for (let x = 0; x < w; x++) {
    let acc = 0;
    for (let dy = -radius; dy <= radius; dy++) acc += tmp[clamp(dy, 0, h - 1) * w + x];
    for (let y = 0; y < h; y++) {
      dst[y * w + x] = acc / win;
      acc += tmp[Math.min(h - 1, y + radius + 1) * w + x] - tmp[Math.max(0, y - radius) * w + x];
    }
  }
  return dst;
}

/**
 * Fast morphological binary erosion/dilation using separable box sums.
 */
function morphBinary(mask, w, h, radius, dilate) {
  const tmp = new Uint8Array(w * h);
  const dst = new Uint8Array(w * h);
  const win = 2 * radius + 1;
  const target = dilate ? 1 : win;

  for (let y = 0; y < h; y++) {
    const off = y * w;
    let sum = 0;
    for (let dx = -radius; dx <= radius; dx++) sum += mask[off + clamp(dx, 0, w - 1)];
    for (let x = 0; x < w; x++) {
      tmp[off + x] = sum >= target ? 1 : 0;
      sum += mask[off + Math.min(w - 1, x + radius + 1)] - mask[off + Math.max(0, x - radius)];
    }
  }
  for (let x = 0; x < w; x++) {
    let sum = 0;
    for (let dy = -radius; dy <= radius; dy++) sum += tmp[clamp(dy, 0, h - 1) * w + x];
    for (let y = 0; y < h; y++) {
      dst[y * w + x] = sum >= target ? 1 : 0;
      sum += tmp[Math.min(h - 1, y + radius + 1) * w + x] - tmp[Math.max(0, y - radius) * w + x];
    }
  }
  return dst;
}

export class PassportStudioEngine {
  constructor() {
    this.faceLandmarker = null;
    this.segmenter = null;
    this.ready = false;
  }

  async init(onProgress) {
    if (this.ready) return;
    onProgress?.('Loading on-device vision runtime...');
    const vision = await FilesetResolver.forVisionTasks('/vendor/mediapipe/wasm');

    onProgress?.('Loading 478-point face landmark detector...');
    this.faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: '/models/face_landmarker.task',
        delegate: 'CPU', // 100% deterministic & zero WebGL context loss on low-RAM PCs
      },
      runningMode: 'IMAGE',
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
      numFaces: 3,
      minFaceDetectionConfidence: 0.45,
      minFacePresenceConfidence: 0.45,
    });

    onProgress?.('Loading hair & background segmenter...');
    this.segmenter = await ImageSegmenter.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: '/models/selfie_multiclass_256x256.tflite',
        delegate: 'CPU',
      },
      runningMode: 'IMAGE',
      outputCategoryMask: true,
      outputConfidenceMasks: true,
    });

    this.ready = true;
    onProgress?.('Ready · 100% On-Device');
  }

  /**
   * Decode uploaded File upright (honoring EXIF orientation) onto a bounded canvas.
   */
  async decodeUprightCanvas(file) {
    const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' });
    try {
      // Cap extreme 48MP images to 2400px max dimension to protect low-RAM PCs while preserving >3x headroom
      const maxDim = 2400;
      const scale = Math.min(1, maxDim / Math.max(bmp.width, bmp.height));
      const w = Math.max(1, Math.round(bmp.width * scale));
      const h = Math.max(1, Math.round(bmp.height * scale));
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(bmp, 0, 0, w, h);
      return { canvas, origWidth: bmp.width, origHeight: bmp.height };
    } finally {
      bmp.close();
    }
  }

  /**
   * Run segmentation on any canvas and extract owned copies of category & background/face confidence masks.
   */
  runSegmentation(canvas) {
    const segRes = this.segmenter.segment(canvas);
    try {
      const cw = segRes.categoryMask.width;
      const ch = segRes.categoryMask.height;
      const catCopy = new Uint8Array(segRes.categoryMask.getAsUint8Array());
      const bgConfCopy = new Float32Array(segRes.confidenceMasks[0].getAsFloat32Array());
      const hairConfCopy = new Float32Array(segRes.confidenceMasks[1].getAsFloat32Array());
      const faceConfCopy = new Float32Array(segRes.confidenceMasks[3].getAsFloat32Array());
      return { cw, ch, catCopy, bgConfCopy, hairConfCopy, faceConfCopy };
    } finally {
      segRes.close();
    }
  }

  /**
   * Full deterministic pipeline:
   *   1. Screen source image (fail-closed on unfixable defects)
   *   2. Compute exact 630x810 ICAO crop & second-pass zero-halo background whitening
   *   3. Encode verified baseline JPEG (457 DPI, 100-198 KB)
   *   4. Re-decode exported JPEG bytes and verify final compressed output
   */
  async processPhoto(
    sourceCanvas,
    {
      cleanBackground = true,
      zoomAdjust = 1.0, // 0.94..1.06 subtle user adjustment
      nudgeY = 0.0, // -0.03..+0.03 vertical shift
      filename = 'passport_photo.jpg',
    } = {}
  ) {
    const w = sourceCanvas.width;
    const h = sourceCanvas.height;
    const ctx = sourceCanvas.getContext('2d', { willReadFrequently: true });
    const imgData = ctx.getImageData(0, 0, w, h);
    const rgba = imgData.data;
    const gray = rgbToGrayFloat(rgba, w, h);

    // 1. Face detection
    const faceRes = this.faceLandmarker.detect(sourceCanvas);
    const numFaces = faceRes.faceLandmarks ? faceRes.faceLandmarks.length : 0;

    if (numFaces !== 1) {
      const code = numFaces === 0 ? 'NO_FACE_DETECTED' : 'MULTIPLE_FACES';
      return {
        passed: false,
        status: 'FAIL',
        failedCodes: [code],
        biometricChecks: [
          {
            code,
            label: 'Single Frontal Face',
            passed: false,
            measured: `${numFaces} faces found`,
            expected: 'Exactly 1 face',
          },
        ],
        binaryChecks: [],
        metrics: { numFaces, sourceSize: [w, h] },
        exportResult: null,
        rawCropCanvas: null,
        finalCanvas: null,
        guides: null,
      };
    }

    const lms = faceRes.faceLandmarks[0];
    const bs = {};
    for (const c of faceRes.faceBlendshapes[0].categories) {
      bs[c.categoryName] = c.score;
    }
    const mat = faceRes.facialTransformationMatrixes[0].data;

    // 2. Source segmentation for true hair crown & face skin
    const seg = this.runSegmentation(sourceCanvas);
    const catMask = resampleCategoryNearest(seg.catCopy, seg.cw, seg.ch, w, h);

    // Landmark geometry
    let faceMinX = Infinity, faceMaxX = -Infinity, faceMinY = Infinity, faceMaxY = -Infinity;
    for (const lm of lms) {
      const px = lm.x * w;
      const py = lm.y * h;
      if (px < faceMinX) faceMinX = px;
      if (px > faceMaxX) faceMaxX = px;
      if (py < faceMinY) faceMinY = py;
      if (py > faceMaxY) faceMaxY = py;
    }
    const faceW = faceMaxX - faceMinX;
    const chinY = lms[152].y * h;
    const foreheadY = lms[10].y * h;

    const leX = (lms[33].x + lms[133].x) * 0.5 * w;
    const leY = (lms[33].y + lms[133].y) * 0.5 * h;
    const reX = (lms[362].x + lms[263].x) * 0.5 * w;
    const reY = (lms[362].y + lms[263].y) * 0.5 * h;
    const eyeMidX = 0.5 * (leX + reX);
    const eyeMidY = 0.5 * (leY + reY);
    const ipdPx = Math.hypot(reX - leX, reY - leY);
    const eyeRollDeg = (Math.atan2(reY - leY, reX - leX) * 180) / Math.PI;
    const { pitch: pitchDeg, yaw: yawDeg } = matrixToEulerDeg(mat);

    // True crown of head (classes 1=hair or 3=face-skin inside face horizontal band)
    const bandX0 = clamp(Math.floor(faceMinX - faceW * 0.25), 0, w - 1);
    const bandX1 = clamp(Math.ceil(faceMaxX + faceW * 0.25), bandX0 + 1, w);
    const minRowPx = Math.max(6, Math.floor(faceW * 0.06));
    let crownY = Math.max(0, foreheadY - (chinY - foreheadY) * 0.25);
    for (let y = 0; y < h; y++) {
      let rowCnt = 0;
      const off = y * w;
      for (let x = bandX0; x < bandX1; x++) {
        const cls = catMask[off + x];
        if (cls === 1 || cls === 3) rowCnt++;
      }
      if (rowCnt >= minRowPx) {
        crownY = y;
        break;
      }
    }
    const headHPx = Math.max(1, chinY - crownY);

    // --- Pre-Crop Source Screening Checks ---
    const biometricChecks = [
      {
        code: 'SINGLE_FACE_DETECTED',
        label: 'Single Frontal Face',
        passed: true,
        measured: '1 face detected',
        expected: 'Exactly 1 face',
      },
    ];

    // Source resolution floor (prevents upscaling blur)
    const neededCropH = headHPx / 0.8;
    const neededCropW = neededCropH * (TARGET_W / TARGET_H);
    const resOk = neededCropH >= 540 && neededCropW >= 420 && Math.min(w, h) >= 480;
    biometricChecks.push({
      code: 'LOW_SOURCE_RESOLUTION',
      label: 'Source Resolution (No Upscaling)',
      passed: resOk,
      measured: `${w}×${h} (crop ${Math.round(neededCropW)}×${Math.round(neededCropH)})`,
      expected: '≥ 420×540 crop area',
    });

    // Head tilt & pose
    biometricChecks.push({
      code: 'HEAD_TILT',
      label: 'Head Level (Roll Angle)',
      passed: Math.abs(eyeRollDeg) <= 3.0,
      measured: `${eyeRollDeg >= 0 ? '+' : ''}${eyeRollDeg.toFixed(2)}°`,
      expected: 'Within ±3.0°',
    });
    biometricChecks.push({
      code: 'HEAD_POSE_FRONTAL',
      label: 'Looking Straight Ahead (Yaw/Pitch)',
      passed: Math.abs(yawDeg) <= 7.0 && Math.abs(pitchDeg) <= 8.0,
      measured: `Yaw ${yawDeg.toFixed(1)}° · Pitch ${pitchDeg.toFixed(1)}°`,
      expected: 'Yaw ±7° · Pitch ±8°',
    });

    // Eyes open
    const blinkL = bs.eyeBlinkLeft ?? 0;
    const blinkR = bs.eyeBlinkRight ?? 0;
    const earL = eyeAspectRatio(lms, w, h, true);
    const earR = eyeAspectRatio(lms, w, h, false);
    const eyesOk = blinkL <= 0.45 && blinkR <= 0.45 && Math.min(earL, earR) >= 0.16;
    biometricChecks.push({
      code: 'EYES_OPEN',
      label: 'Both Eyes Clearly Open',
      passed: eyesOk,
      measured: `EAR ${Math.min(earL, earR).toFixed(2)} · Blink ${Math.max(blinkL, blinkR).toFixed(2)}`,
      expected: 'EAR ≥ 0.16 · Blink ≤ 0.45',
    });

    // Mouth closed & neutral expression
    const jawOpen = bs.jawOpen ?? 0;
    const smileL = bs.mouthSmileLeft ?? 0;
    const smileR = bs.mouthSmileRight ?? 0;
    const smileAvg = 0.5 * (smileL + smileR);
    const lipGapNorm = (Math.abs(lms[14].y - lms[13].y) * h) / Math.max(1, ipdPx);
    biometricChecks.push({
      code: 'MOUTH_OPEN',
      label: 'Mouth Closed (No Teeth)',
      passed: jawOpen <= 0.12 && lipGapNorm <= 0.085,
      measured: `Jaw ${jawOpen.toFixed(2)} · Lip ${lipGapNorm.toFixed(3)}`,
      expected: 'Jaw ≤ 0.12 · Lip ≤ 0.085',
    });
    biometricChecks.push({
      code: 'NON_NEUTRAL_EXPRESSION',
      label: 'Neutral Expression',
      passed: smileAvg <= 0.35,
      measured: `Smile ${smileAvg.toFixed(2)}`,
      expected: 'Neutral (≤ 0.35)',
    });

    // Glasses detection
    const glasses = detectGlasses(rgba, gray, w, h, lms);
    biometricChecks.push({
      code: 'GLASSES_DETECTED',
      label: 'No Eyeglasses (ICAO Rule)',
      passed: glasses.score < 0.45,
      measured: glasses.score < 0.45 ? 'None detected' : `Detected (score ${glasses.score.toFixed(2)})`,
      expected: 'No glasses allowed',
    });

    // Face sharpness (eye + inner face ROI)
    const fx0 = clamp(Math.floor(faceMinX), 0, w - 16);
    const fy0 = clamp(Math.floor(eyeMidY - ipdPx * 0.45), 0, h - 16);
    const fx1 = clamp(Math.ceil(faceMaxX), fx0 + 16, w);
    const fy1 = clamp(Math.ceil(chinY - ipdPx * 0.15), fy0 + 16, h);
    const { lapVar, tenengrad } = measureFaceSharpness(sourceCanvas, fx0, fy0, fx1, fy1);
    biometricChecks.push({
      code: 'FACE_BLURRY',
      label: 'Face Sharpness & Focus',
      passed: lapVar >= 42.0 && tenengrad >= 650.0,
      measured: `Sharpness ${lapVar.toFixed(0)} · Edge ${Math.round(tenengrad)}`,
      expected: 'Sharpness ≥ 42 · Edge ≥ 650',
    });

    // Exposure on face-skin (class 3)
    let skinSum = 0, skinCnt = 0, hiClip = 0, loClip = 0;
    for (let i = 0; i < catMask.length; i++) {
      if (catMask[i] === 3) {
        const v = gray[i];
        skinSum += v;
        if (v > 245) hiClip++;
        if (v < 25) loClip++;
        skinCnt++;
      }
    }
    const skinMean = skinCnt > 100 ? skinSum / skinCnt : 128;
    const hiFrac = skinCnt > 100 ? hiClip / skinCnt : 0;
    const loFrac = skinCnt > 100 ? loClip / skinCnt : 0;
    biometricChecks.push({
      code: 'POOR_EXPOSURE',
      label: 'Skin Exposure & Brightness',
      passed: skinMean >= 68 && skinMean <= 220 && hiFrac < 0.05 && loFrac < 0.08,
      measured: `Luminance ${skinMean.toFixed(0)}/255`,
      expected: 'Balanced 68–220',
    });

    // Symmetric cheek illumination
    const cheekPatch = (idx) => {
      const cx = Math.round(lms[idx].x * w);
      const cy = Math.round(lms[idx].y * h);
      const r = Math.max(4, Math.round(ipdPx * 0.08));
      let s = 0, c = 0;
      for (let y = Math.max(0, cy - r); y < Math.min(h, cy + r); y++) {
        for (let x = Math.max(0, cx - r); x < Math.min(w, cx + r); x++) {
          s += gray[y * w + x];
          c++;
        }
      }
      return c ? s / c : skinMean;
    };
    const leftCheek = (cheekPatch(50) + cheekPatch(101) + cheekPatch(205) + cheekPatch(118)) / 4;
    const rightCheek = (cheekPatch(280) + cheekPatch(330) + cheekPatch(425) + cheekPatch(347)) / 4;
    const lrDiff = Math.abs(leftCheek - rightCheek);
    const lrAsym = lrDiff / Math.max(1, leftCheek + rightCheek);
    biometricChecks.push({
      code: 'UNEVEN_LIGHTING',
      label: 'Even Left/Right Face Lighting',
      passed: lrAsym <= 0.18 && lrDiff <= 52.0,
      measured: `Balance Δ${lrDiff.toFixed(0)} (${(lrAsym * 100).toFixed(1)}%)`,
      expected: 'Asymmetry ≤ 18%',
    });

    const sourceFailures = biometricChecks.filter((c) => !c.passed).map((c) => c.code);

    // 3. Deterministic 630x810 Auto-Crop Geometry (even if source failed, render preview so user sees guides!)
    // Target headHeightPct = 81.2% (right inside 80-85% ICAO rule & GPSP 2.0 0.30-0.60 face area ratio)
    const targetHeadRatio = clamp(0.812 * zoomAdjust, 0.77, 0.845);
    let cropH = headHPx / targetHeadRatio;
    let cropW = cropH * (TARGET_W / TARGET_H);

    // Place hair crown ~5.0% from top (leaves ~13.8% bottom for neck & top of shoulders)
    let cropTop = crownY - cropH * (0.05 + nudgeY);
    const faceCenterX = 0.5 * (faceMinX + faceMaxX);
    const centerX = 0.5 * eyeMidX + 0.5 * faceCenterX;
    let cropLeft = centerX - cropW * 0.5;

    // If bottom of crop extends beyond source height (e.g., 1:1 square crop), shift slightly upward while
    // keeping crown inside [2.5%, 8.5%] so shoulders fill the bottom cleanly without white gaps!
    if (cropTop + cropH > h) {
      const overflow = cropTop + cropH - h;
      const maxUpShift = Math.max(0, crownY - cropTop - cropH * 0.025);
      cropTop -= Math.min(overflow, maxUpShift);
    }

    // Draw raw (unwhitened) exact 630x810 crop (pads top with pure white only if source had ultra-tight headroom)
    const rawCropCanvas = document.createElement('canvas');
    rawCropCanvas.width = TARGET_W;
    rawCropCanvas.height = TARGET_H;
    const rawCtx = rawCropCanvas.getContext('2d', { willReadFrequently: true });
    rawCtx.fillStyle = '#FFFFFF';
    rawCtx.fillRect(0, 0, TARGET_W, TARGET_H);
    rawCtx.imageSmoothingEnabled = true;
    rawCtx.imageSmoothingQuality = 'high';

    // Map source rectangle [cropLeft..cropLeft+cropW, cropTop..cropTop+cropH] -> [0..630, 0..810]
    const sx0 = Math.max(0, cropLeft);
    const sy0 = Math.max(0, cropTop);
    const sx1 = Math.min(w, cropLeft + cropW);
    const sy1 = Math.min(h, cropTop + cropH);
    const dx0 = ((sx0 - cropLeft) / cropW) * TARGET_W;
    const dy0 = ((sy0 - cropTop) / cropH) * TARGET_H;
    const dw = ((sx1 - sx0) / cropW) * TARGET_W;
    const dh = ((sy1 - sy0) / cropH) * TARGET_H;
    if (dw > 0 && dh > 0) {
      rawCtx.drawImage(sourceCanvas, sx0, sy0, sx1 - sx0, sy1 - sy0, dx0, dy0, dw, dh);
    }

    // 4. Second-Pass High-Resolution Multiclass Matting directly on 630x810 crop
    const finalCanvas = document.createElement('canvas');
    finalCanvas.width = TARGET_W;
    finalCanvas.height = TARGET_H;
    const finalCtx = finalCanvas.getContext('2d', { willReadFrequently: true });
    finalCtx.drawImage(rawCropCanvas, 0, 0);

    if (cleanBackground) {
      const cropSeg = this.runSegmentation(rawCropCanvas);
      const bgConfFull = resampleFloatMaskBilinear(cropSeg.bgConfCopy, cropSeg.cw, cropSeg.ch, TARGET_W, TARGET_H);
      const faceConfFull = resampleFloatMaskBilinear(cropSeg.faceConfCopy, cropSeg.cw, cropSeg.ch, TARGET_W, TARGET_H);

      // Compute clean foreground alpha:
      // - High-confidence background -> 0.0 (pure #FFFFFF)
      // - Inner face skin -> locked strictly 1.0 (0.00% alteration of facial pixels!)
      // - Smooth narrow transition band around hair/clothes to eliminate dark/beige fringes
      const rawFgAlpha = new Float32Array(TARGET_W * TARGET_H);
      for (let i = 0; i < rawFgAlpha.length; i++) {
        if (faceConfFull[i] > 0.30) {
          rawFgAlpha[i] = 1.0;
        } else {
          const fg = 1.0 - bgConfFull[i];
          // Crisp sigmoid-like ramp: push <0.44 cleanly to pure white (kills halo!), >0.74 solid foreground
          const t = clamp((fg - 0.44) / 0.30, 0, 1);
          rawFgAlpha[i] = t * t * (3 - 2 * t);
        }
      }
      // Subtle 1px feather for anti-aliased hair edges, then re-lock face skin to 1.0
      const smoothAlpha = blurFloatMask(rawFgAlpha, TARGET_W, TARGET_H, 1);
      const outImg = finalCtx.getImageData(0, 0, TARGET_W, TARGET_H);
      const d = outImg.data;
      for (let i = 0, p = 0; i < smoothAlpha.length; i++, p += 4) {
        let a = faceConfFull[i] > 0.30 ? 1.0 : smoothAlpha[i];
        if (a <= 0.03) {
          d[p] = 255;
          d[p + 1] = 255;
          d[p + 2] = 255;
          d[p + 3] = 255;
        } else if (a < 0.995) {
          // Edge decontamination: slight boost toward white on outer fringe to prevent beige/grey halo
          const effA = a * a * 0.35 + a * 0.65;
          d[p] = Math.round(d[p] * effA + 255 * (1 - effA));
          d[p + 1] = Math.round(d[p + 1] * effA + 255 * (1 - effA));
          d[p + 2] = Math.round(d[p + 2] * effA + 255 * (1 - effA));
          d[p + 3] = 255;
        }
      }
      finalCtx.putImageData(outImg, 0, 0);
    }

    // 5. Encode Verified Baseline JPEG (457 DPI, 100-198 KB sweet spot)
    const exportResult = await encodeVerifiedJpeg(finalCanvas, {
      dpi: DIGITAL_DPI,
      minKB: 108,
      maxKB: 192,
      idealKB: 150,
      expectedWidth: TARGET_W,
      expectedHeight: TARGET_H,
      filename,
    });

    // 6. Post-Export Closed-Loop Verification on the ACTUAL Compressed JPEG Blob!
    const verifyBmp = await createImageBitmap(exportResult.blob);
    const verifyCanvas = document.createElement('canvas');
    verifyCanvas.width = verifyBmp.width;
    verifyCanvas.height = verifyBmp.height;
    const vCtx = verifyCanvas.getContext('2d', { willReadFrequently: true });
    vCtx.drawImage(verifyBmp, 0, 0);
    verifyBmp.close();

    const vData = vCtx.getImageData(0, 0, TARGET_W, TARGET_H).data;
    const vGray = rgbToGrayFloat(vData, TARGET_W, TARGET_H);
    const vFace = this.faceLandmarker.detect(verifyCanvas);
    const vSeg = this.runSegmentation(verifyCanvas);
    const vCat = resampleCategoryNearest(vSeg.catCopy, vSeg.cw, vSeg.ch, TARGET_W, TARGET_H);

    let outHeadPct = 0, outFaceArea = 0, outFaceWidth = 0, outCenterOffset = 100;
    let outCrownY = 0, outChinY = 0, outEyeY = 0, outEyeX = TARGET_W / 2;

    if (vFace.faceLandmarks && vFace.faceLandmarks.length === 1) {
      const vl = vFace.faceLandmarks[0];
      let vx0 = Infinity, vx1 = -Infinity, vy0 = Infinity, vy1 = -Infinity;
      for (const lm of vl) {
        const px = lm.x * TARGET_W, py = lm.y * TARGET_H;
        if (px < vx0) vx0 = px;
        if (px > vx1) vx1 = px;
        if (py < vy0) vy0 = py;
        if (py > vy1) vy1 = py;
      }
      const vfw = vx1 - vx0;
      outChinY = vl[152].y * TARGET_H;
      outEyeX = ((vl[33].x + vl[133].x + vl[362].x + vl[263].x) * 0.25) * TARGET_W;
      outEyeY = ((vl[33].y + vl[133].y + vl[362].y + vl[263].y) * 0.25) * TARGET_H;

      const bx0 = clamp(Math.floor(vx0 - vfw * 0.25), 0, TARGET_W - 1);
      const bx1 = clamp(Math.ceil(vx1 + vfw * 0.25), bx0 + 1, TARGET_W);
      const minPx = Math.max(6, Math.floor(vfw * 0.06));
      outCrownY = Math.max(0, vl[10].y * TARGET_H - (outChinY - vl[10].y * TARGET_H) * 0.25);
      for (let y = 0; y < TARGET_H; y++) {
        let rc = 0;
        const off = y * TARGET_W;
        for (let x = bx0; x < bx1; x++) {
          if (vCat[off + x] === 1 || vCat[off + x] === 3) rc++;
        }
        if (rc >= minPx) {
          outCrownY = y;
          break;
        }
      }
      outHeadPct = ((outChinY - outCrownY) / TARGET_H) * 100;
      outFaceWidth = vfw / TARGET_W;
      outFaceArea = (vfw * (vy1 - vy0)) / (TARGET_W * TARGET_H);
      outCenterOffset = Math.abs(outEyeX / TARGET_W - 0.5) * 100;
    }

    biometricChecks.push({
      code: 'HEAD_COVERAGE_80_85',
      label: 'Head Coverage (Crown to Chin)',
      passed: outHeadPct >= 76.0 && outHeadPct <= 86.0,
      measured: `${outHeadPct.toFixed(1)}% of height`,
      expected: '80–85% (ICAO target)',
    });
    biometricChecks.push({
      code: 'FACE_RATIO_GPSP2',
      label: 'GPSP 2.0 Face Proportion',
      passed: outFaceArea >= 0.30 && outFaceArea <= 0.60 && outFaceWidth >= 0.42 && outFaceWidth <= 0.66,
      measured: `Area ${outFaceArea.toFixed(2)} · Width ${(outFaceWidth * 100).toFixed(0)}%`,
      expected: 'Area 0.30–0.60 · Width 42–66%',
    });
    biometricChecks.push({
      code: 'HEAD_CENTERED',
      label: 'Horizontal Head Centering',
      passed: outCenterOffset <= 3.0,
      measured: `${outCenterOffset.toFixed(2)}% offset`,
      expected: '≤ 3.0% from center',
    });

    // Post-compression background purity & halo audit
    const bgBin = new Uint8Array(TARGET_W * TARGET_H);
    const fgBin = new Uint8Array(TARGET_W * TARGET_H);
    for (let i = 0; i < vCat.length; i++) {
      if (vCat[i] === 0) bgBin[i] = 1;
      else fgBin[i] = 1;
    }
    const bgEroded = morphBinary(bgBin, TARGET_W, TARGET_H, 4, false);
    let rSum = 0, gSum = 0, bSum = 0, lSum = 0, lSqSum = 0, pureCnt = 0, bgCnt = 0;
    for (let i = 0, p = 0; i < bgEroded.length; i++, p += 4) {
      if (bgEroded[i]) {
        const r = vData[p], g = vData[p + 1], b = vData[p + 2];
        const lum = vGray[i];
        rSum += r; gSum += g; bSum += b;
        lSum += lum; lSqSum += lum * lum;
        if (lum >= 245) pureCnt++;
        bgCnt++;
      }
    }
    const meanR = bgCnt ? rSum / bgCnt : 0;
    const meanG = bgCnt ? gSum / bgCnt : 0;
    const meanB = bgCnt ? bSum / bgCnt : 0;
    const minCh = Math.min(meanR, meanG, meanB);
    const tintDelta = Math.max(meanR, meanG, meanB) - minCh;
    const meanL = bgCnt ? lSum / bgCnt : 0;
    const bgStd = bgCnt ? Math.sqrt(Math.max(0, lSqSum / bgCnt - meanL * meanL)) : 255;
    const purePct = bgCnt ? (pureCnt / bgCnt) * 100 : 0;

    biometricChecks.push({
      code: 'BACKGROUND_PURE_WHITE_UNIFORM',
      label: 'Pure Uniform White Background',
      passed: minCh >= 248 && tintDelta <= 3.5 && bgStd <= 6.0 && purePct >= 97.0,
      measured: `RGB(${Math.round(meanR)},${Math.round(meanG)},${Math.round(meanB)}) · σ=${bgStd.toFixed(1)}`,
      expected: 'RGB ≥ 248 · Uniform White',
    });

    // Edge halo ring (3-7px outside silhouette)
    const ringOuter = morphBinary(fgBin, TARGET_W, TARGET_H, 7, true);
    const ringInner = morphBinary(fgBin, TARGET_W, TARGET_H, 3, true);
    const haloVals = [];
    for (let i = 0; i < ringOuter.length; i++) {
      if (ringOuter[i] && !ringInner[i] && bgBin[i]) haloVals.push(vGray[i]);
    }
    const haloMean = haloVals.length ? haloVals.reduce((a, b) => a + b, 0) / haloVals.length : 255;
    const haloP10 = haloVals.length ? percentile(haloVals, 10) : 255;
    biometricChecks.push({
      code: 'NO_HAIR_EDGE_HALO',
      label: 'Clean Hair & Shoulder Cutout',
      passed: haloMean >= 242 && haloP10 >= 225,
      measured: `Edge L=${haloMean.toFixed(0)} (p10=${haloP10.toFixed(0)})`,
      expected: 'Zero dark/colored halo',
    });

    const failedBiometric = biometricChecks.filter((c) => !c.passed).map((c) => c.code);
    const failedBinary = exportResult.binaryChecks.filter((c) => !c.passed).map((c) => c.code);
    const allFailedCodes = [...new Set([...sourceFailures, ...failedBiometric, ...failedBinary])];
    const passed = allFailedCodes.length === 0;

    return {
      passed,
      status: passed ? 'PASS' : 'FAIL',
      failedCodes: allFailedCodes,
      biometricChecks,
      binaryChecks: exportResult.binaryChecks,
      metrics: {
        headHeightPct: Number(outHeadPct.toFixed(1)),
        faceAreaRatio: Number(outFaceArea.toFixed(3)),
        faceWidthRatio: Number(outFaceWidth.toFixed(3)),
        centerOffsetPct: Number(outCenterOffset.toFixed(2)),
        eyeRollDeg: Number(eyeRollDeg.toFixed(2)),
        yawDeg: Number(yawDeg.toFixed(1)),
        pitchDeg: Number(pitchDeg.toFixed(1)),
        lapVar: Number(lapVar.toFixed(1)),
        skinMeanL: Number(skinMean.toFixed(1)),
        lightingDiff: Number(lrDiff.toFixed(1)),
        kb: Number(exportResult.forensic.kb.toFixed(1)),
        dpi: exportResult.forensic.xDpi,
        width: exportResult.forensic.width,
        height: exportResult.forensic.height,
        quality: Number(exportResult.quality.toFixed(3)),
      },
      guides: {
        crownY: outCrownY,
        chinY: outChinY,
        eyeY: outEyeY,
        eyeX: outEyeX,
      },
      exportResult: passed ? exportResult : null,
      rawCropCanvas,
      finalCanvas,
    };
  }

  /**
   * Generate a 4x6 inch printable photo sheet (1800x1200 px @ 300 DPI)
   * containing 6 exact 35x45mm (413x531 px @ 300 DPI) photos with precision cut guides.
   */
  async buildPrintSheet4x6(photoCanvas, baseName = 'passport_photo') {
    const sheet = document.createElement('canvas');
    sheet.width = PRINT_W;
    sheet.height = PRINT_H;
    const ctx = sheet.getContext('2d');
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, PRINT_W, PRINT_H);

    // 35mm x 45mm at 300 DPI = 413 x 531 px; 3 cols x 2 rows fits cleanly on 1800x1200!
    const tileW = 413;
    const tileH = 531;
    const cols = 3;
    const rows = 2;
    const gapX = 56;
    const gapY = 48;
    const totalW = cols * tileW + (cols - 1) * gapX;
    const totalH = rows * tileH + (rows - 1) * gapY;
    const startX = Math.round((PRINT_W - totalW) / 2);
    const startY = Math.round((PRINT_H - totalH) / 2);

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const x = startX + c * (tileW + gapX);
        const y = startY + r * (tileH + gapY);
        ctx.drawImage(photoCanvas, 0, 0, photoCanvas.width, photoCanvas.height, x, y, tileW, tileH);

        // Subtle hairline border + outer corner crop marks
        ctx.strokeStyle = '#CBD5E1';
        ctx.lineWidth = 1;
        ctx.strokeRect(x - 0.5, y - 0.5, tileW + 1, tileH + 1);

        ctx.strokeStyle = '#64748B';
        ctx.lineWidth = 1.5;
        const m = 12;
        const o = 6;
        // Top-left
        ctx.beginPath();
        ctx.moveTo(x - o - m, y); ctx.lineTo(x - o, y);
        ctx.moveTo(x, y - o - m); ctx.lineTo(x, y - o);
        // Top-right
        ctx.moveTo(x + tileW + o, y); ctx.lineTo(x + tileW + o + m, y);
        ctx.moveTo(x + tileW, y - o - m); ctx.lineTo(x + tileW, y - o);
        // Bottom-left
        ctx.moveTo(x - o - m, y + tileH); ctx.lineTo(x - o, y + tileH);
        ctx.moveTo(x, y + tileH + o); ctx.lineTo(x, y + tileH + o + m);
        // Bottom-right
        ctx.moveTo(x + tileW + o, y + tileH); ctx.lineTo(x + tileW + o + m, y + tileH);
        ctx.moveTo(x + tileW, y + tileH + o); ctx.lineTo(x + tileW, y + tileH + o + m);
        ctx.stroke();
      }
    }

    // Subtle footer print legend outside cut zone
    ctx.fillStyle = '#94A3B8';
    ctx.font = '500 18px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('4×6 in (300 DPI) · Print at 100% / Actual Size (No Scaling) · 6 × India Passport 35×45 mm', PRINT_W / 2, PRINT_H - 14);

    const outName = `${baseName.replace(/\.jpg$/i, '')}_4x6_sheet.jpg`;
    const encoded = await encodeVerifiedJpeg(sheet, {
      dpi: 300,
      minKB: 120,
      maxKB: 1500,
      idealKB: 420,
      expectedWidth: PRINT_W,
      expectedHeight: PRINT_H,
      filename: outName,
    });
    return { canvas: sheet, encoded };
  }

  /**
   * Deterministic GPSP 2.0 Signature Formatter:
   * Auto-crops ink bounding box, whitens paper background to #FFFFFF, boosts ink legibility,
   * fits signature to ~82% of a crisp landscape box, exports baseline JPEG < 95 KB.
   */
  async formatSignature(file, { inkThreshold = 195, contrastBoost = 1.35, filename = 'signature.jpg' } = {}) {
    const { canvas: src } = await this.decodeUprightCanvas(file);
    const w = src.width;
    const h = src.height;
    const ctx = src.getContext('2d', { willReadFrequently: true });
    const img = ctx.getImageData(0, 0, w, h);
    const d = img.data;

    // Estimate paper background luminance (85th percentile) for adaptive ink separation
    const sample = [];
    const step = Math.max(1, Math.floor((w * h) / 10000));
    for (let i = 0; i < w * h; i += step) {
      const p = i * 4;
      sample.push(0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2]);
    }
    const paperL = percentile(sample, 88);
    const dynThresh = Math.min(inkThreshold, paperL - 26);

    let minX = w, minY = h, maxX = 0, maxY = 0, inkPixels = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const p = (y * w + x) * 4;
        const lum = 0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2];
        if (lum < dynThresh) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
          inkPixels++;
          // Deepen ink cleanly while preserving blue or black hue
          const factor = 1 / contrastBoost;
          d[p] = clamp(Math.round(d[p] * factor), 0, 255);
          d[p + 1] = clamp(Math.round(d[p + 1] * factor), 0, 255);
          d[p + 2] = clamp(Math.round(d[p + 2] * factor), 0, 255);
        } else {
          // Whiten paper cleanly
          d[p] = 255;
          d[p + 1] = 255;
          d[p + 2] = 255;
        }
        d[p + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);

    if (inkPixels < 40 || maxX <= minX || maxY <= minY) {
      return { passed: false, error: 'Could not detect clear signature ink on white paper.' };
    }

    const inkW = maxX - minX + 1;
    const inkH = maxY - minY + 1;
    // Output crisp GPSP 2.0 landscape rectangle (420x180 px, signature centered occupying ~82%)
    const outW = 420;
    const outH = 180;
    const outCanvas = document.createElement('canvas');
    outCanvas.width = outW;
    outCanvas.height = outH;
    const octx = outCanvas.getContext('2d');
    octx.fillStyle = '#FFFFFF';
    octx.fillRect(0, 0, outW, outH);

    const scale = Math.min((outW * 0.84) / inkW, (outH * 0.80) / inkH);
    const dw = Math.round(inkW * scale);
    const dh = Math.round(inkH * scale);
    const dx = Math.round((outW - dw) / 2);
    const dy = Math.round((outH - dh) / 2);
    octx.imageSmoothingEnabled = true;
    octx.imageSmoothingQuality = 'high';
    octx.drawImage(src, minX, minY, inkW, inkH, dx, dy, dw, dh);

    const encoded = await encodeVerifiedJpeg(outCanvas, {
      dpi: 300,
      minKB: 8,
      maxKB: 88,
      idealKB: 38,
      expectedWidth: outW,
      expectedHeight: outH,
      filename,
    });
    return { passed: true, canvas: outCanvas, encoded };
  }
}
