/**
 * SevaPass Studio v3 — 100% Client-Side Dual-Stage Passport Seva (GPSP 2.0) Engine
 *
 * Implements:
 *  - Stage 0 Raw Upload Audit ("Check As-Is" — inspects exact uploaded bytes & pixels untouched)
 *  - Stage 1 Studio Prepare & Deterministic Auto-Fix (non-generative photographic adjustments)
 *  - Full 19-Rule Official Passport Seva + PhotoPass.ai Exact + ISO/IEC 29794-5 (OFIQ) Re-Audit
 *    on the FINAL compressed 630x810 JPEG blob (closed-loop zero-blind-spot verification)
 */

import { FilesetResolver, FaceLandmarker, ImageSegmenter } from '/vendor/mediapipe/vision_bundle.mjs';
import { encodeVerifiedJpeg, auditRawUploadedBytes, sniffFileFormat } from './jpeg-forensic.js';

export const TARGET_W = 630;
export const TARGET_H = 810;
export const DIGITAL_DPI = 457;
export const PRINT_W = 1800;
export const PRINT_H = 1200;

export const DEFAULT_ADJUSTMENTS = {
  cleanBackground: true,
  edgeTightness: 58,      // 0..100 (maps background cutoff smoothly)
  rotateDeg: 0,           // -14..+14 degrees
  zoomAdjust: 1.0,        // 0.85..1.15
  nudgeX: 0.0,            // -0.08..+0.08
  nudgeY: 0.0,            // -0.06..+0.06
  exposure: 0,            // -40..+60 (gamma exposure)
  shadowFill: 0,          // -60..+60 (+ lifts left side, - lifts right side)
  contrast: 0,            // -30..+60 (dynamic range stretch)
  warmth: 0,              // -50..+50 (manual temperature)
  wbGains: null,          // optional deterministic [rGain, gGain, bGain] from Auto White-Balance
  highlightRecovery: 0,   // 0..100 (tames specular hot spots on skin, eyes strictly excluded)
  fixRedEyes: false,      // boolean (neutralizes red pupils inside iris circles)
};

export const BASE_FIXABLE_CODES = new Set([
  'TILTED_FACE',
  'BAD_EXPOSURE',
  'BAD_LIGHTING',
  'LOW_DYNAMIC',
  'UNNATURAL_COLOR',
  'HOT_SPOTS',
  'RED_EYES',
  'NON_UNIFORM_BG',
  'FACE_LENGTH_RATIO',
  'FACE_WIDTH_RATIO',
  'HORIZONTAL_POSITION',
  'VERTICAL_POSITION',
  'IMAGE_RATIO',
]);

export const RULE_META = {
  MIN_RESOLUTION: {
    name: 'Photo Size & Format',
    fixable: false,
    fix: 'Formats output to 630×810 px color JPEG under 250 KB (low-res thumbnails require a sharp full-size photo).',
  },
  IMAGE_RATIO: {
    name: 'Portrait Proportions',
    fixable: true,
    fix: 'Reframes to exact 7:9 passport proportions (630×810 px) without stretching.',
  },
  FACE_LENGTH_RATIO: {
    name: 'Head Height',
    fixable: true,
    fix: 'Scales framing so full head (top of hair to chin) fills 80–85% of the photo height.',
  },
  FACE_WIDTH_RATIO: {
    name: 'Face Width & Distance',
    fixable: true,
    fix: 'Adjusts zoom so face fills 42–68% of frame width (retake from ~1.5 m if shot too close).',
  },
  HORIZONTAL_POSITION: {
    name: 'Horizontal Centering',
    fixable: true,
    fix: 'Centers your face horizontally within ±3% of the frame.',
  },
  VERTICAL_POSITION: {
    name: 'Headroom & Eye Level',
    fixable: true,
    fix: 'Positions full hair crown inside the frame with eyes in the biometric band.',
  },
  NON_UNIFORM_BG: {
    name: 'Pure White Background',
    fixable: true,
    fix: 'Replaces wall color, shadows, and edge tint with pure #FFFFFF white.',
  },
  TILTED_FACE: {
    name: 'Head Straightness',
    fixable: true,
    fix: 'Levels head tilt within ±3° (tilts over 14° require a new photo).',
  },
  BAD_EXPOSURE: {
    name: 'Brightness & Exposure',
    fixable: true,
    fix: 'Balances facial brightness without clipping highlights or shadows.',
  },
  BAD_LIGHTING: {
    name: 'Even Face Lighting',
    fixable: true,
    fix: 'Balances uneven left/right cheek lighting (harsh overhead eye shadows require a retake).',
  },
  LOW_DYNAMIC: {
    name: 'Contrast & Clarity',
    fixable: true,
    fix: 'Restores clear tonal contrast across facial features.',
  },
  UNNATURAL_COLOR: {
    name: 'Natural Skin Tone',
    fixable: true,
    fix: 'Neutralizes warm or cool lighting color casts (B&W photos require a color photo).',
  },
  HOT_SPOTS: {
    name: 'No Flash Glare',
    fixable: true,
    fix: 'Softens bright forehead or nose glare while keeping eyes untouched.',
  },
  RED_EYES: {
    name: 'No Red-Eye Effect',
    fixable: true,
    fix: 'Neutralizes flash red-eye inside pupils.',
  },
  MOUTH_OPEN: {
    name: 'Neutral Closed Mouth',
    fixable: false,
    fix: 'Keep lips gently closed with a neutral expression (no smiling or visible teeth).',
  },
  EYE_CLOSED: {
    name: 'Both Eyes Open',
    fixable: false,
    fix: 'Keep both eyes clearly open and looking directly into the camera.',
  },
  NON_FRONTAL: {
    name: 'Looking Straight Ahead',
    fixable: false,
    fix: 'Face the camera squarely and look straight into the lens.',
  },
  GLASSES_REFLECTION: {
    name: 'No Eyeglasses',
    fixable: false,
    fix: 'Remove all eyeglasses and sunglasses before taking the photo.',
  },
  BLURRED: {
    name: 'Sharp Focus',
    fixable: false,
    fix: 'Use a clean rear camera in bright light, tap face to focus, and hold steady.',
  },
  NO_FACE_DETECTED: {
    name: 'Single Person Visible',
    fixable: false,
    fix: 'Upload a clear front-facing portrait of one person.',
  },
  MULTIPLE_FACES: {
    name: 'Single Person Visible',
    fixable: false,
    fix: 'Passport photos must show only one person.',
  },
};

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function matrixToEulerDeg(mat) {
  const r00 = mat[0], r10 = mat[4], r11 = mat[5], r12 = mat[6];
  const r20 = mat[8], r21 = mat[9], r22 = mat[10];
  const sy = Math.hypot(r00, r10);
  if (sy >= 1e-6) {
    return {
      pitch: (Math.atan2(r21, r22) * 180) / Math.PI,
      yaw: (Math.atan2(-r20, sy) * 180) / Math.PI,
      roll: (Math.atan2(r10, r00) * 180) / Math.PI,
    };
  }
  return {
    pitch: (Math.atan2(-r12, r11) * 180) / Math.PI,
    yaw: (Math.atan2(-r20, sy) * 180) / Math.PI,
    roll: 0,
  };
}

function eyeAspectRatio(lms, w, h, left) {
  const [i1, i4, i2, i6, i3, i5] = left
    ? [33, 133, 160, 144, 158, 153]
    : [362, 263, 385, 380, 387, 373];
  const d = (a, b) => Math.hypot((lms[a].x - lms[b].x) * w, (lms[a].y - lms[b].y) * h);
  const horiz = d(i1, i4);
  return horiz < 1e-6 ? 0 : (d(i2, i6) + d(i3, i5)) / (2 * horiz);
}

/**
 * Convert sRGB (0..255) to CIE L*a*b* (D65) for OFIQ skin chromaticity assessment.
 */
function rgbToLab(R, G, B) {
  const lin = (c) => {
    const v = c / 255;
    return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
  };
  const r = lin(R), g = lin(G), b = lin(B);
  const x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047;
  const y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.00000;
  const z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883;
  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x), fy = f(y), fz = f(z);
  return {
    L: 116 * fy - 16,
    a: 500 * (fx - fy),
    b: 200 * (fy - fz),
  };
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
 * Multi-cue Eyeglasses & Sunglasses Detector:
 *  - Lower rim Sobel-Y horizontal edge
 *  - Nose bridge frame edge + dark drop
 *  - Specular lens glare
 *  - Dark/tinted sunglasses lens contrast detector (catches sunglasses with zero glare!)
 */
function detectGlasses(rgba, gray, w, h, lms) {
  const pt = (idx) => [lms[idx].x * w, lms[idx].y * h];
  const leOut = pt(33), leIn = pt(133), reIn = pt(362), reOut = pt(263);
  const bridgePt = pt(168), foreheadPt = pt(10), noseMid = pt(6);

  const ipd =
    0.5 *
    (Math.hypot(reIn[0] - leIn[0], reIn[1] - leIn[1]) +
      Math.hypot(reOut[0] - leOut[0], reOut[1] - leOut[1]));
  if (ipd < 10) {
    return { bridgeGrad: 0, bridgeDarkDrop: 0, rimGrad: 0, glareRatio: 0, darkLensScore: 0, score: 0 };
  }

  const patchMeanStd = (x0, y0, x1, y1) => {
    let s = 0, sq = 0, c = 0;
    for (let y = Math.max(0, y0); y < Math.min(h, y1); y++) {
      const off = y * w;
      for (let x = Math.max(0, x0); x < Math.min(w, x1); x++) {
        const v = gray[off + x];
        s += v; sq += v * v; c++;
      }
    }
    if (!c) return { mean: 140, std: 20 };
    const mean = s / c;
    return { mean, std: Math.sqrt(Math.max(0, sq / c - mean * mean)) };
  };

  const fx = Math.round(foreheadPt[0]);
  const fy = Math.round(foreheadPt[1] + ipd * 0.18);
  const fr = Math.max(4, Math.round(ipd * 0.12));
  const foreheadMean = patchMeanStd(fx - fr, fy - fr, fx + fr, fy + fr).mean;

  const bx0 = clamp(Math.floor(Math.min(leIn[0], reIn[0]) + ipd * 0.04), 0, w - 4);
  const bx1 = clamp(Math.ceil(Math.max(leIn[0], reIn[0]) - ipd * 0.04), bx0 + 4, w);
  const by0 = clamp(Math.floor(bridgePt[1] - ipd * 0.12), 0, h - 4);
  const by1 = clamp(Math.ceil(noseMid[1] + ipd * 0.10), by0 + 4, h);
  const bSy = sobelYAbsRegion(gray, w, h, bx0, by0, bx1, by1);
  const bridgeGrad = percentile(bSy.data, 92);

  let minBridgeRow = foreheadMean;
  let minBridgeEdgeRow = foreheadMean;
  const bw = Math.max(1, bx1 - bx0);
  const edgeSpan = Math.max(1, Math.floor(bw * 0.32));
  for (let y = by0; y < by1; y++) {
    const rowOff = y * w;
    let rs = 0, ls = 0, rts = 0;
    for (let x = bx0; x < bx1; x++) rs += gray[rowOff + x];
    for (let x = bx0; x < bx0 + edgeSpan; x++) ls += gray[rowOff + x];
    for (let x = bx1 - edgeSpan; x < bx1; x++) rts += gray[rowOff + x];
    const rm = rs / bw;
    if (rm < minBridgeRow) minBridgeRow = rm;
    // Continuous glasses bridge darkens BOTH outer thirds; an isolated circular bindi leaves outer thirds bright skin!
    const edgeMax = Math.max(ls / edgeSpan, rts / edgeSpan);
    if (edgeMax < minBridgeEdgeRow) minBridgeEdgeRow = edgeMax;
  }
  const bridgeDarkDrop = foreheadMean - minBridgeRow;
  const bridgeContinuousDarkDrop = foreheadMean - minBridgeEdgeRow;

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
      const med = median(rSy.data.subarray(r * rSy.rw, (r + 1) * rSy.rw));
      if (med > maxRowMed) maxRowMed = med;
    }
    rimGrads.push(maxRowMed);
  }
  const rimGrad = rimGrads.length ? rimGrads.reduce((a, b) => a + b, 0) / rimGrads.length : 0;

  let maxGlare = 0;
  let darkLensCnt = 0;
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
        const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
        const sat = mx > 0 ? ((mx - mn) / mx) * 255 : 0;
        if (mx > 235 && sat < 30) glareCnt++;
        total++;
      }
    }
    if (total > 0) maxGlare = Math.max(maxGlare, glareCnt / total);

    // Dark sunglasses detector: inner eye box is abnormally dark & flat compared to forehead
    const eyeStats = patchMeanStd(
      Math.floor(Math.min(eOut[0], eIn[0])),
      Math.floor(up[1] - ipd * 0.05),
      Math.ceil(Math.max(eOut[0], eIn[0])),
      Math.ceil(lo[1] + ipd * 0.05)
    );
    if (foreheadMean > 70 && eyeStats.mean < foreheadMean * 0.44 && eyeStats.mean < 58 && eyeStats.std < 28) {
      darkLensCnt++;
    }
  }

  let score = 0;
  if (rimGrad > 115) score += Math.min(1, (rimGrad - 115) / 80) * 0.7;
  if (rimGrad > 55 && bridgeGrad > 68) score += 0.55;
  if (bridgeGrad > 95 && bridgeDarkDrop > 45 && (bridgeContinuousDarkDrop > 22 || rimGrad > 38)) score += 0.45;
  if (maxGlare > 0.018) score += 0.35;
  if (darkLensCnt >= 2) score += 0.75;

  return {
    bridgeGrad: Number(bridgeGrad.toFixed(1)),
    bridgeDarkDrop: Number(bridgeDarkDrop.toFixed(1)),
    bridgeContinuousDarkDrop: Number(bridgeContinuousDarkDrop.toFixed(1)),
    rimGrad: Number(rimGrad.toFixed(1)),
    glareRatio: Number(maxGlare.toFixed(4)),
    darkLensCnt,
    score: Number(Math.min(1, score).toFixed(3)),
  };
}

/**
 * Circular pupil red-eye detector normalized against local skin R/G ratio
 * so warm tungsten lighting never falsely triggers red-eye.
 */
function detectRedEyes(rgba, w, h, lms, ipdPx, skinRgRatio = 1.25) {
  if (lms.length <= 473) return 0;
  const r = Math.max(3, Math.round(ipdPx * 0.058));
  // Require red dominance well above any ambient warm color cast on the face
  const castFactor = clamp(skinRgRatio / 1.25, 0.95, 1.45);
  let maxFrac = 0;
  for (const idx of [468, 473]) {
    const cx = Math.round(lms[idx].x * w);
    const cy = Math.round(lms[idx].y * h);
    const x0 = Math.max(0, cx - r), x1 = Math.min(w - 1, cx + r);
    const y0 = Math.max(0, cy - r), y1 = Math.min(h - 1, cy + r);
    let redCnt = 0, total = 0;
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        if (Math.hypot(x - cx, y - cy) > r + 0.5) continue;
        const p = (y * w + x) * 4;
        const R = rgba[p], G = rgba[p + 1], B = rgba[p + 2];
        const gbAvg = 0.5 * (G + B);
        if (R > 125 && R > 1.72 * castFactor * (gbAvg + 1) && R - Math.max(G, B) > 48 * castFactor) {
          redCnt++;
        }
        total++;
      }
    }
    if (total > 0) maxFrac = Math.max(maxFrac, redCnt / total);
  }
  return Number(maxFrac.toFixed(4));
}

/**
 * Check for monochrome / black-and-white / grayscale photos before any WB tinting.
 */
function detectMonochrome(rgba, catMask, w, h) {
  const rbDiffs = [];
  const rgDiffs = [];
  const step = Math.max(1, Math.floor((w * h) / 16000));
  for (let i = 0; i < w * h; i += step) {
    if (catMask[i] === 0) continue;
    const p = i * 4;
    rbDiffs.push(Math.abs(rgba[p] - rgba[p + 2]));
    rgDiffs.push(Math.abs(rgba[p] - rgba[p + 1]));
  }
  if (rbDiffs.length < 40) return { isMonochrome: false, p95RB: 30, p95RG: 20 };
  const p95RB = percentile(rbDiffs, 95);
  const p95RG = percentile(rgDiffs, 95);
  return {
    isMonochrome: p95RB < 11.0 && p95RG < 9.0,
    p95RB: Number(p95RB.toFixed(1)),
    p95RG: Number(p95RG.toFixed(1)),
  };
}

/**
 * Sharpness metric with CAPPED contrast-normalization gain (prevents flat noisy blur from inflating lapVar)
 * and separate eye-band sharpness check.
 */
function measureRoiSharpness(srcCanvas, fx0, fy0, fx1, fy1, normW = 256) {
  const rw = Math.max(16, Math.round(fx1 - fx0));
  const rh = Math.max(16, Math.round(fy1 - fy0));
  const normH = Math.max(16, Math.round((rh * normW) / rw));

  const tmp = document.createElement('canvas');
  tmp.width = normW;
  tmp.height = normH;
  const ctx = tmp.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(srcCanvas, fx0, fy0, rw, rh, 0, 0, normW, normH);
  const { data } = ctx.getImageData(0, 0, normW, normH);
  const rawGray = rgbToGrayFloat(data, normW, normH);

  let sum = 0, sqSum = 0;
  for (let i = 0; i < rawGray.length; i++) {
    sum += rawGray[i];
    sqSum += rawGray[i] * rawGray[i];
  }
  const mean = sum / rawGray.length;
  const std = Math.sqrt(Math.max(0, sqSum / rawGray.length - mean * mean));
  const gray = new Float32Array(rawGray.length);
  if (std > 3.0) {
    // Cap gain at 2.2x so sensor noise on blurry low-contrast photos cannot falsely pass
    const k = clamp(42.0 / std, 0.7, 2.2);
    for (let i = 0; i < rawGray.length; i++) gray[i] = (rawGray[i] - mean) * k + 128.0;
  } else {
    gray.set(rawGray);
  }

  let lapSum = 0, lapSqSum = 0, tenSum = 0, cnt = 0;
  for (let y = 1; y < normH - 1; y++) {
    const row = y * normW;
    for (let x = 1; x < normW - 1; x++) {
      const idx = row + x;
      const lap = gray[idx - normW] + gray[idx + normW] + gray[idx - 1] + gray[idx + 1] - 4 * gray[idx];
      lapSum += lap;
      lapSqSum += lap * lap;
      const gx =
        -gray[idx - normW - 1] + gray[idx - normW + 1] -
        2 * gray[idx - 1] + 2 * gray[idx + 1] -
        gray[idx + normW - 1] + gray[idx + normW + 1];
      const gy =
        -gray[idx - normW - 1] - 2 * gray[idx - normW] - gray[idx - normW + 1] +
        gray[idx + normW - 1] + 2 * gray[idx + normW] + gray[idx + normW + 1];
      tenSum += gx * gx + gy * gy;
      cnt++;
    }
  }
  const meanLap = cnt ? lapSum / cnt : 0;
  return {
    lapVar: cnt ? lapSqSum / cnt - meanLap * meanLap : 0,
    tenengrad: cnt ? tenSum / cnt : 0,
  };
}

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
    const row0 = y0 * sw, row1 = y1 * sw, outRow = y * dw;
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
    const sOff = sy * sw, dOff = y * dw;
    for (let x = 0; x < dw; x++) {
      dst[dOff + x] = src[sOff + Math.min(sw - 1, Math.floor((x * sw) / dw))];
    }
  }
  return dst;
}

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

/**
 * Compute BOTH topmost hair+face row (crownTopY) AND PhotoPass.ai's exact 10th-percentile
 * top foreground y across [floor(faceMinX), ceil(faceMaxX)] (crownP10Y).
 */
function measureDualCrown(catMask, bgConfFull, w, h, faceMinX, faceMaxX, foreheadY, chinY) {
  const faceW = Math.max(10, faceMaxX - faceMinX);
  const bandX0 = clamp(Math.floor(faceMinX - faceW * 0.22), 0, w - 1);
  const bandX1 = clamp(Math.ceil(faceMaxX + faceW * 0.22), bandX0 + 1, w);
  const minRowPx = Math.max(6, Math.floor(faceW * 0.06));
  const fallbackCrown = Math.max(0, foreheadY - (chinY - foreheadY) * 0.25);

  // Include hair (1), face-skin (3), and contiguous head-top accessory/turban (5) above forehead
  let crownTopY = fallbackCrown;
  for (let y = 0; y < h; y++) {
    let rowCnt = 0;
    const off = y * w;
    for (let x = bandX0; x < bandX1; x++) {
      const cls = catMask[off + x];
      if (cls === 1 || cls === 3 || (cls === 5 && y < foreheadY + faceW * 0.15)) rowCnt++;
    }
    if (rowCnt >= minRowPx) {
      crownTopY = y;
      break;
    }
  }

  // Exact PhotoPass.ai 10th-percentile foreground top-y across [floor(faceMinX), ceil(faceMaxX)]
  const pX0 = clamp(Math.floor(faceMinX), 0, w - 1);
  const pX1 = clamp(Math.ceil(faceMaxX), pX0, w - 1);
  const topYs = [];
  for (let x = pX0; x <= pX1; x++) {
    for (let y = 0; y < h; y++) {
      if (1.0 - bgConfFull[y * w + x] >= 0.5) {
        topYs.push(y);
        break;
      }
    }
  }
  let crownP10Y = crownTopY;
  if (topYs.length >= 6) {
    topYs.sort((a, b) => a - b);
    crownP10Y = topYs[Math.floor(0.1 * (topYs.length - 1))];
  }
  return { crownTopY, crownP10Y };
}

/**
 * Rotate a canvas cleanly around its center with exact inscribed scale (zero dark corner triangles).
 */
function rotateCanvasClean(srcCanvas, angleDeg) {
  if (Math.abs(angleDeg) < 0.05) return srcCanvas;
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const out = document.createElement('canvas');
  out.width = w;
  out.height = h;
  const ctx = out.getContext('2d', { willReadFrequently: true });

  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(0, 0, w, h);

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.translate(w / 2, h / 2);
  ctx.rotate((angleDeg * Math.PI) / 180);
  const rad = Math.abs((angleDeg * Math.PI) / 180);
  const scaleUp = Math.min(1.38, Math.max(
    Math.cos(rad) + (h / w) * Math.sin(rad),
    Math.cos(rad) + (w / h) * Math.sin(rad)
  ));
  ctx.scale(scaleUp, scaleUp);
  ctx.drawImage(srcCanvas, -w / 2, -h / 2);
  return out;
}

/**
 * Apply deterministic, non-generative photographic tone & color adjustments strictly to the canvas.
 *  - Eyes & mouth are explicitly masked OUT of highlightRecovery (sclera/catchlights never tinted!)
 *  - skinRefRgb is passed through the same WB/exposure/contrast pipeline before highlight blending
 *  - Contrast pivots around the image's own foreground median (skin-tone fair across Fitzpatrick I-VI)
 */
function applyPhotographicAdjustments(canvas, adj, hints) {
  const hasToneWork =
    adj.wbGains ||
    Math.abs(adj.warmth) > 0.5 ||
    Math.abs(adj.exposure) > 0.5 ||
    Math.abs(adj.shadowFill) > 0.5 ||
    Math.abs(adj.contrast) > 0.5 ||
    adj.highlightRecovery > 0.5 ||
    adj.fixRedEyes;

  if (!hasToneWork) return canvas;

  const w = canvas.width;
  const h = canvas.height;
  const out = document.createElement('canvas');
  out.width = w;
  out.height = h;
  const ctx = out.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(canvas, 0, 0);
  const img = ctx.getImageData(0, 0, w, h);
  const d = img.data;

  // 1. White-balance RGB gains + manual warmth
  let rGain = adj.wbGains ? adj.wbGains[0] : 1.0;
  let gGain = adj.wbGains ? adj.wbGains[1] : 1.0;
  let bGain = adj.wbGains ? adj.wbGains[2] : 1.0;
  if (Math.abs(adj.warmth) > 0.5) {
    const t = adj.warmth / 100;
    rGain *= 1 + t * 0.36;
    bGain *= 1 - t * 0.42;
  }

  // 2. Smooth photographic gamma LUT for exposure
  const gamma = Math.pow(2, -adj.exposure / 42);
  const gammaLut = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    gammaLut[i] = 255 * Math.pow(i / 255, gamma);
  }

  // 3. Contrast stretch factor around adaptive pivot
  const contrastFactor = adj.contrast >= 0 ? 1 + (adj.contrast / 100) * 2.1 : 1 + (adj.contrast / 100) * 0.7;
  const contrastPivot = hints?.skinPivot ?? 132;

  // 4. Horizontal shadow-fill reflector curve centered on nose axis
  const useShadowFill = Math.abs(adj.shadowFill) > 0.5;
  const noseX = hints?.noseX ?? w * 0.5;
  const faceW = Math.max(40, hints?.faceW ?? w * 0.35);
  const colFill = new Float32Array(w);
  if (useShadowFill) {
    const strength = Math.abs(adj.shadowFill) / 60;
    const liftLeft = adj.shadowFill > 0;
    for (let x = 0; x < w; x++) {
      const dx = (x - noseX) / (faceW * 0.26);
      const sideWeight = liftLeft ? 1 / (1 + Math.exp(dx)) : 1 / (1 + Math.exp(-dx));
      colFill[x] = 1 + sideWeight * strength * 0.96;
    }
  } else {
    colFill.fill(1.0);
  }

  // 5. Highlight recovery — transform skinRefRgb through the EXACT same tone pipeline first!
  const hiStrength = clamp(adj.highlightRecovery / 100, 0, 1);
  const rawSkin = hints?.skinRefRgb ?? [172, 138, 110];
  let skinTargetR = clamp(rawSkin[0] * rGain, 0, 255);
  let skinTargetG = clamp(rawSkin[1] * gGain, 0, 255);
  let skinTargetB = clamp(rawSkin[2] * bGain, 0, 255);
  if (Math.abs(adj.exposure) > 0.5) {
    skinTargetR = gammaLut[Math.round(skinTargetR)];
    skinTargetG = gammaLut[Math.round(skinTargetG)];
    skinTargetB = gammaLut[Math.round(skinTargetB)];
  }
  if (Math.abs(adj.contrast) > 0.5) {
    skinTargetR = clamp(contrastPivot + (skinTargetR - contrastPivot) * contrastFactor, 0, 255);
    skinTargetG = clamp(contrastPivot + (skinTargetG - contrastPivot) * contrastFactor, 0, 255);
    skinTargetB = clamp(contrastPivot + (skinTargetB - contrastPivot) * contrastFactor, 0, 255);
  }

  const faceBounds = hints?.faceBounds ?? null;
  const protectedOvals = hints?.protectedOvals ?? []; // eyes + mouth strictly excluded from highlight recovery

  const inProtectedOval = (x, y) => {
    for (let k = 0; k < protectedOvals.length; k++) {
      const o = protectedOvals[k];
      const nx = (x - o.cx) / o.rx;
      const ny = (y - o.cy) / o.ry;
      if (nx * nx + ny * ny <= 1.0) return true;
    }
    return false;
  };

  for (let y = 0; y < h; y++) {
    const rowOff = y * w;
    const inFaceY = faceBounds ? y >= faceBounds.y0 && y <= faceBounds.y1 : true;
    for (let x = 0; x < w; x++) {
      const p = (rowOff + x) * 4;
      let R = d[p];
      let G = d[p + 1];
      let B = d[p + 2];

      R = clamp(R * rGain, 0, 255);
      G = clamp(G * gGain, 0, 255);
      B = clamp(B * bGain, 0, 255);

      if (Math.abs(adj.exposure) > 0.5) {
        R = gammaLut[Math.round(R)];
        G = gammaLut[Math.round(G)];
        B = gammaLut[Math.round(B)];
      }

      if (useShadowFill) {
        const mult = colFill[x];
        if (mult > 1.001) {
          const lum = 0.299 * R + 0.587 * G + 0.114 * B;
          const protect = clamp((240 - lum) / 110, 0, 1);
          const eff = 1 + (mult - 1) * protect;
          R = clamp(R * eff, 0, 255);
          G = clamp(G * eff, 0, 255);
          B = clamp(B * eff, 0, 255);
        }
      }

      if (Math.abs(adj.contrast) > 0.5) {
        R = clamp(contrastPivot + (R - contrastPivot) * contrastFactor, 0, 255);
        G = clamp(contrastPivot + (G - contrastPivot) * contrastFactor, 0, 255);
        B = clamp(contrastPivot + (B - contrastPivot) * contrastFactor, 0, 255);
      }

      if (
        hiStrength > 0.01 &&
        inFaceY &&
        (!faceBounds || (x >= faceBounds.x0 && x <= faceBounds.x1)) &&
        !inProtectedOval(x, y)
      ) {
        const mx = Math.max(R, G, B);
        const mn = Math.min(R, G, B);
        const sat = mx > 0 ? ((mx - mn) / mx) * 255 : 0;
        const lum = 0.299 * R + 0.587 * G + 0.114 * B;
        if (lum > 205 && sat < 65) {
          const t = clamp((lum - 205) / 42, 0, 1) * hiStrength * 0.85;
          R = R * (1 - t) + skinTargetR * t;
          G = G * (1 - t) + skinTargetG * t;
          B = B * (1 - t) + skinTargetB * t;
        }
      }

      d[p] = Math.round(clamp(R, 0, 255));
      d[p + 1] = Math.round(clamp(G, 0, 255));
      d[p + 2] = Math.round(clamp(B, 0, 255));
    }
  }

  // 6. Targeted Red-Eye Neutralizer strictly inside iris circles
  if (adj.fixRedEyes && hints?.irisCenters?.length) {
    const pr = Math.max(4, Math.round((hints.ipdPx || 60) * 0.085));
    for (const [cx, cy] of hints.irisCenters) {
      const x0 = Math.max(0, Math.round(cx - pr));
      const x1 = Math.min(w - 1, Math.round(cx + pr));
      const y0 = Math.max(0, Math.round(cy - pr));
      const y1 = Math.min(h - 1, Math.round(cy + pr));
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          if (Math.hypot(x - cx, y - cy) > pr) continue;
          const p = (y * w + x) * 4;
          const R = d[p], G = d[p + 1], B = d[p + 2];
          const gbAvg = 0.5 * (G + B);
          if (R > 105 && R > 1.45 * (gbAvg + 1) && R - Math.max(G, B) > 28) {
            const dark = Math.round(clamp(Math.min(G, B) * 0.85, 16, 65));
            d[p] = dark;
            d[p + 1] = dark;
            d[p + 2] = dark;
          }
        }
      }
    }
  }

  ctx.putImageData(img, 0, 0);
  return out;
}

export class PassportStudioEngine {
  constructor() {
    this.faceLandmarker = null;
    this.segmenter = null;
    this.ready = false;
    this._sourceCache = new WeakMap();
  }

  async init(onProgress) {
    if (this.ready) return;
    onProgress?.('Loading on-device vision runtime...');
    const vision = await FilesetResolver.forVisionTasks('/vendor/mediapipe/wasm');

    onProgress?.('Loading 478-point face landmark detector...');
    this.faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: '/models/face_landmarker.task',
        delegate: 'CPU',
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
   * Decode uploaded file to upright canvas, pre-filling #FFFFFF so transparent PNGs never turn black!
   * Enforces a 25 MB low-RAM OOM guard and gives actionable iPhone HEIC guidance.
   */
  async decodeUploadedFile(file) {
    const MAX_BYTES = 25 * 1024 * 1024;
    if (file.size > MAX_BYTES) {
      throw new Error(
        `File is too large (${(file.size / 1024 / 1024).toFixed(1)} MB). Please upload a JPEG, PNG, or WebP photo under 25 MB.`
      );
    }
    const ab = await file.arrayBuffer();
    const rawBytes = new Uint8Array(ab);
    const fmt = sniffFileFormat(rawBytes);
    const looksHeic = fmt === 'HEIF' || /\.heic$|\.heif$/i.test(file.name || '');

    let bmp;
    try {
      bmp = await createImageBitmap(file, { imageOrientation: 'from-image' });
    } catch {
      if (looksHeic) {
        throw new Error(
          'iPhone HEIC/HEIF photos are not supported directly in this browser. Convert to JPEG first (iPhone: Settings → Camera → Formats → Most Compatible, or Share → Save as JPEG).'
        );
      }
      throw new Error('Unsupported or corrupted image file. Please upload a standard JPEG, PNG, or WebP photo.');
    }
    try {
      const maxDim = 2400;
      const scale = Math.min(1, maxDim / Math.max(bmp.width, bmp.height));
      const w = Math.max(1, Math.round(bmp.width * scale));
      const h = Math.max(1, Math.round(bmp.height * scale));
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      // Pre-fill pure white so transparent PNG backgrounds never become (0,0,0) black!
      ctx.fillStyle = '#FFFFFF';
      ctx.fillRect(0, 0, w, h);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(bmp, 0, 0, w, h);
      return {
        canvas,
        rawBytes,
        origWidth: bmp.width,
        origHeight: bmp.height,
        origFilename: file.name || 'uploaded_photo.jpg',
      };
    } finally {
      bmp.close();
    }
  }

  runSegmentation(canvas) {
    const segRes = this.segmenter.segment(canvas);
    try {
      const cw = segRes.categoryMask.width;
      const ch = segRes.categoryMask.height;
      return {
        cw,
        ch,
        catCopy: new Uint8Array(segRes.categoryMask.getAsUint8Array()),
        bgConfCopy: new Float32Array(segRes.confidenceMasks[0].getAsFloat32Array()),
        hairConfCopy: new Float32Array(segRes.confidenceMasks[1].getAsFloat32Array()),
        faceConfCopy: new Float32Array(segRes.confidenceMasks[3].getAsFloat32Array()),
      };
    } finally {
      segRes.close();
    }
  }

  /**
   * Full 19-Rule + PhotoPass.ai Exact + ISO/IEC 29794-5 (OFIQ) Auditor on ANY canvas.
   * Used BOTH for Stage 0 Raw Upload Audit ("Check As-Is") AND Stage 1 Post-Export Final Audit!
   */
  evaluateCanvas(canvas, {
    fileMeta = null,          // { width, height, kb, baselineOk, chOk, orientOk, format }
    srcResOk = true,          // source resolution floor from original upload
    checkMinIed = false,      // enforce ISO/IEC 29794-5 IED >= 90px directly in Check As-Is mode
    sourceMonochrome = false, // true if original upload was B&W / grayscale
    sourceCrownClipped = false,
    cropOutOfBounds = false,
    strictExportBg = true,
  } = {}) {
    const w = canvas.width;
    const h = canvas.height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    const rgba = ctx.getImageData(0, 0, w, h).data;
    const gray = rgbToGrayFloat(rgba, w, h);

    const faceRes = this.faceLandmarker.detect(canvas);
    const numFaces = faceRes.faceLandmarks ? faceRes.faceLandmarks.length : 0;
    if (numFaces !== 1) {
      const code = numFaces === 0 ? 'NO_FACE_DETECTED' : 'MULTIPLE_FACES';
      return {
        numFaces,
        ruleChecks: [{
          code,
          label: RULE_META[code].name,
          fixable: false,
          passed: false,
          measured: `${numFaces} faces found`,
          expected: 'Exactly 1 frontal face',
        }],
        metrics: { numFaces, width: fileMeta?.width ?? w, height: fileMeta?.height ?? h },
        guides: null,
        monoInfo: { isMonochrome: sourceMonochrome },
      };
    }

    const lms = faceRes.faceLandmarks[0];
    const bs = {};
    for (const c of faceRes.faceBlendshapes[0].categories) bs[c.categoryName] = c.score;
    const mat = faceRes.facialTransformationMatrixes[0].data;

    const seg = this.runSegmentation(canvas);
    const catMask = resampleCategoryNearest(seg.catCopy, seg.cw, seg.ch, w, h);
    const bgConfFull = resampleFloatMaskBilinear(seg.bgConfCopy, seg.cw, seg.ch, w, h);

    let faceMinX = Infinity, faceMaxX = -Infinity, faceMinY = Infinity, faceMaxY = -Infinity;
    for (const lm of lms) {
      const px = lm.x * w, py = lm.y * h;
      if (px < faceMinX) faceMinX = px; if (px > faceMaxX) faceMaxX = px;
      if (py < faceMinY) faceMinY = py; if (py > faceMaxY) faceMaxY = py;
    }
    const faceW = faceMaxX - faceMinX;
    const faceH = faceMaxY - faceMinY;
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

    const { crownTopY, crownP10Y } = measureDualCrown(catMask, bgConfFull, w, h, faceMinX, faceMaxX, foreheadY, chinY);
    const headHeightP10Pct = ((chinY - crownP10Y) / h) * 100;
    const headHeightTopPct = ((chinY - crownTopY) / h) * 100;
    const headPctRounded = Math.round(headHeightP10Pct);
    const crownCutoff = crownP10Y <= h * 0.01 || crownTopY <= 2;
    const faceWidthRatio = faceW / w;
    const faceAreaRatio = (faceW * faceH) / (w * h);
    const centerOffsetSignedPct = ((eyeMidX / w) - 0.5) * 100;
    const centerOffsetPct = Math.abs(centerOffsetSignedPct);
    const eyeFromBotPct = ((h - eyeMidY) / h) * 100;
    const ofiqTH = (chinY - eyeMidY) / h;

    const monoInfo = sourceMonochrome ? { isMonochrome: true, p95RB: 0, p95RG: 0 } : detectMonochrome(rgba, catMask, w, h);

    // --- Biometric & Photometric Rules ---
    const ruleChecks = [];
    const addRule = (code, passed, measured, expected, fixableOverride = null) => {
      ruleChecks.push({
        code,
        label: RULE_META[code]?.name || code,
        fixable: fixableOverride !== null ? fixableOverride : Boolean(RULE_META[code]?.fixable),
        passed,
        measured,
        expected,
      });
    };

    // 1. Minimum Resolution & Format (+ ISO/IEC 29794-5 IED >= 90px check on untouched photos)
    const fW = fileMeta?.width ?? w;
    const fH = fileMeta?.height ?? h;
    const dimExact = fW === TARGET_W && fH === TARGET_H;
    const kb = fileMeta?.kb ?? 140;
    const sizeOk = kb >= 10 && kb <= 250;
    const fmtOk = fileMeta ? (fileMeta.baselineOk && fileMeta.chOk && fileMeta.orientOk) : true;
    const iedOk = !checkMinIed || ipdPx >= 90;

    const headHP10 = Math.max(1, chinY - crownP10Y);
    const neededCropH = headHP10 / 0.824;
    const neededCropW = neededCropH * (TARGET_W / TARGET_H);
    const rawResFloorOk = !checkMinIed || (neededCropH >= 410 && neededCropW >= 315 && Math.min(w, h) >= 420 && ipdPx >= 82);
    const effectiveSrcResOk = srcResOk && rawResFloorOk;

    const rawSourceCrownClipped = sourceCrownClipped || crownTopY <= Math.max(2, h * 0.005);
    let effectiveCropOob = cropOutOfBounds;
    if (checkMinIed) {
      let cTop = Math.min(crownP10Y - neededCropH * 0.062, crownTopY - neededCropH * 0.032);
      if (cTop + neededCropH > h) {
        const ov = cTop + neededCropH - h;
        const maxUp = Math.max(0, crownTopY - cTop - neededCropH * 0.025);
        cTop -= Math.min(ov, maxUp);
      }
      let botFg = false;
      for (let x = Math.floor(w * 0.25); x < Math.ceil(w * 0.75); x++) {
        if (catMask[(h - 1) * w + x] !== 0) { botFg = true; break; }
      }
      const botOob = (cTop + neededCropH - h) / neededCropH;
      const topOob = -cTop / neededCropH;
      const maxTightH = h - Math.max(0, crownTopY - h * 0.025);
      const tightRatio = headHP10 / Math.max(1, maxTightH);
      const canTighten = tightRatio >= 0.805 && tightRatio <= 0.848;
      effectiveCropOob = (!canTighten && botFg && botOob > 0.025) || (rawSourceCrownClipped && topOob > 0.01);
    }

    const minResPass = effectiveSrcResOk && dimExact && sizeOk && fmtOk && iedOk;
    addRule(
      'MIN_RESOLUTION',
      minResPass,
      !effectiveSrcResOk
        ? `Low resolution (${fW}×${fH}, eye span ${Math.round(ipdPx)}px)`
        : !iedOk && dimExact
        ? `Eye span too small (${Math.round(ipdPx)}px < 90px)`
        : !dimExact
        ? `${fW}×${fH} px (needs 630×810)`
        : !sizeOk
        ? `${kb.toFixed(1)} KB (needs 10–250 KB)`
        : !fmtOk
        ? `${fileMeta.format || 'Non-standard'} (needs baseline JPG)`
        : `${fW}×${fH} · ${kb.toFixed(1)} KB`,
      '630×810 color baseline JPG · ≤250 KB',
      !effectiveSrcResOk || (!iedOk && dimExact) ? false : (!dimExact || !fmtOk || !sizeOk || !iedOk)
    );

    // 2. Image Ratio (7:9 exact)
    const arErr = fH > 0 ? Math.abs(fW / fH - TARGET_W / TARGET_H) / (TARGET_W / TARGET_H) : 1;
    const ratioOk = dimExact || arErr < 0.01;
    addRule(
      'IMAGE_RATIO',
      ratioOk && dimExact,
      `${fW}:${fH} (${(fW / Math.max(1, fH)).toFixed(3)})`,
      'Exact 7:9 (630×810)'
    );

    // 3. Face Length Ratio (PhotoPass exact 80-85% rounded on 10th-percentile crown -> chin!)
    const headLenOk = !crownCutoff && !effectiveCropOob && headPctRounded >= 80 && headPctRounded <= 85;
    addRule(
      'FACE_LENGTH_RATIO',
      headLenOk,
      crownCutoff
        ? `Top of head cut off (${headHeightP10Pct.toFixed(0)}%)`
        : `${headHeightP10Pct.toFixed(1)}% (target 80–85%)`,
      '80–85% chin-to-crown',
      !crownCutoff && !rawSourceCrownClipped && !effectiveCropOob
    );

    // 4. Face Width Ratio + GPSP 2.0 Face Ratio (0.26..0.60)
    const widthOk = faceWidthRatio >= 0.42 && faceWidthRatio <= 0.68 && faceAreaRatio >= 0.26 && faceAreaRatio <= 0.60;
    const unfixableCloseDistortion =
      !widthOk &&
      (faceWidthRatio > 0.68 || faceAreaRatio > 0.60) &&
      headHeightP10Pct * (0.68 / Math.max(0.68, faceWidthRatio)) < 79.5;
    addRule(
      'FACE_WIDTH_RATIO',
      widthOk,
      `W ${(faceWidthRatio * 100).toFixed(1)}% · Area ${faceAreaRatio.toFixed(2)}`,
      'W 42–68% · Area 0.26–0.60',
      !unfixableCloseDistortion
    );

    // 5. Horizontal Position
    addRule(
      'HORIZONTAL_POSITION',
      centerOffsetPct <= 3.0,
      `${centerOffsetPct.toFixed(2)}% offset`,
      'Centered ≤ 3.0%'
    );

    // 6. Vertical Position + Bottom Torso Continuity Guard (catches white-band padding / floating head!)
    let bottomFg = 0, bottomTotal = 0;
    const byStart = Math.max(0, h - 6);
    const bxStart = Math.floor(w * 0.2), bxEnd = Math.ceil(w * 0.8);
    for (let y = byStart; y < h; y++) {
      const off = y * w;
      for (let x = bxStart; x < bxEnd; x++) {
        if (catMask[off + x] !== 0) bottomFg++;
        bottomTotal++;
      }
    }
    const bottomContinuity = bottomTotal > 0 ? bottomFg / bottomTotal : 1;
    const crownMarginMin = Math.max(14, Math.round(h * 0.02));
    const crownMarginMax = Math.round(h * 0.13);
    const vertOk =
      !rawSourceCrownClipped &&
      !effectiveCropOob &&
      !crownCutoff &&
      eyeFromBotPct >= 46.0 &&
      eyeFromBotPct <= 66.0 &&
      crownTopY >= crownMarginMin &&
      crownTopY <= crownMarginMax &&
      bottomContinuity >= 0.18;
    addRule(
      'VERTICAL_POSITION',
      vertOk,
      crownCutoff || rawSourceCrownClipped
        ? 'Top of hair cut off at edge'
        : bottomContinuity < 0.18
        ? `Torso cut off (${Math.round(bottomContinuity * 100)}%)`
        : `Eyes ${eyeFromBotPct.toFixed(0)}% · Crown ${Math.round(crownTopY)}px`,
      `Eyes 46–66% · Crown ${crownMarginMin}–${crownMarginMax}px`,
      !crownCutoff && !rawSourceCrownClipped && !effectiveCropOob
    );

    // 7. Non Uniform Background (Dual Check: PhotoPass eroded check + strict un-eroded border & 1-4px halo chroma!)
    const bgBin = new Uint8Array(w * h);
    const fgBin = new Uint8Array(w * h);
    for (let i = 0; i < catMask.length; i++) {
      if (catMask[i] === 0) bgBin[i] = 1; else fgBin[i] = 1;
    }
    const bgEroded = morphBinary(bgBin, w, h, Math.max(3, Math.round(w * 0.008)), false);
    let rSum = 0, gSum = 0, bSum = 0, lSum = 0, lSqSum = 0, pureCnt = 0, bgCnt = 0;
    for (let i = 0, p = 0; i < bgEroded.length; i++, p += 4) {
      if (bgEroded[i]) {
        const r = rgba[p], g = rgba[p + 1], b = rgba[p + 2], lum = gray[i];
        rSum += r; gSum += g; bSum += b; lSum += lum; lSqSum += lum * lum;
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

    // Close-range hair-boundary halo check (1..5px outside foreground, catches dark AND colored halos!)
    const ringOuter = morphBinary(fgBin, w, h, 5, true);
    const ringInner = morphBinary(fgBin, w, h, 1, true);
    const haloVals = [];
    let haloChromaSum = 0;
    for (let i = 0, p = 0; i < ringOuter.length; i++, p += 4) {
      if (ringOuter[i] && !ringInner[i] && bgBin[i]) {
        haloVals.push(gray[i]);
        haloChromaSum += Math.max(rgba[p], rgba[p + 1], rgba[p + 2]) - Math.min(rgba[p], rgba[p + 1], rgba[p + 2]);
      }
    }
    const haloMean = haloVals.length ? haloVals.reduce((a, b) => a + b, 0) / haloVals.length : 255;
    const haloP10 = haloVals.length ? percentile(haloVals, 10) : 255;
    const haloChroma = haloVals.length ? haloChromaSum / haloVals.length : 0;

    // Independent upper-border strip check (does not trust segmentation alone!)
    let borderSum = 0, borderSq = 0, borderCnt = 0;
    const topStripH = Math.max(6, Math.round(h * 0.025));
    for (let y = 0; y < topStripH; y++) {
      for (let x = 0; x < w; x++) {
        if (bgBin[y * w + x]) {
          const lum = gray[y * w + x];
          borderSum += lum; borderSq += lum * lum; borderCnt++;
        }
      }
    }
    const borderMean = borderCnt > 20 ? borderSum / borderCnt : meanL;
    const borderStd = borderCnt > 20 ? Math.sqrt(Math.max(0, borderSq / borderCnt - borderMean * borderMean)) : bgStd;

    const bgOk = strictExportBg
      ? minCh >= 246 && tintDelta <= 4.0 && bgStd <= 6.5 && purePct >= 96.0 && haloMean >= 238 && haloP10 >= 210 && haloChroma <= 8.0 && borderMean >= 246 && borderStd <= 6.5
      : minCh >= 240 && tintDelta <= 8.0 && bgStd <= 10.0 && purePct >= 92.0;
    addRule(
      'NON_UNIFORM_BG',
      bgOk,
      `RGB(${Math.round(meanR)},${Math.round(meanG)},${Math.round(meanB)}) · σ=${bgStd.toFixed(1)} · halo=${Math.round(haloMean)}`,
      'Pure uniform #FFFFFF · zero halo'
    );

    // 8. Tilted Face (only marked fixable if |roll| <= 14°)
    const canFixTilt = Math.abs(eyeRollDeg) <= 14.0;
    addRule(
      'TILTED_FACE',
      Math.abs(eyeRollDeg) <= 3.0,
      `${eyeRollDeg >= 0 ? '+' : ''}${eyeRollDeg.toFixed(2)}°`,
      'Within ±3.0°',
      canFixTilt
    );

    // 17. Non Frontal + Eye Gaze Check!
    const gazeMax = Math.max(
      bs.eyeLookInLeft ?? 0, bs.eyeLookOutLeft ?? 0,
      bs.eyeLookInRight ?? 0, bs.eyeLookOutRight ?? 0,
      bs.eyeLookUpLeft ?? 0, bs.eyeLookUpRight ?? 0,
      bs.eyeLookDownLeft ?? 0, bs.eyeLookDownRight ?? 0
    );
    let irisOffMax = 0;
    if (lms.length > 473) {
      const lSpan = Math.max(1e-4, Math.abs(lms[133].x - lms[33].x));
      const rSpan = Math.max(1e-4, Math.abs(lms[263].x - lms[362].x));
      const lOff = Math.abs((lms[468].x - 0.5 * (lms[33].x + lms[133].x)) / lSpan);
      const rOff = Math.abs((lms[473].x - 0.5 * (lms[362].x + lms[263].x)) / rSpan);
      irisOffMax = Math.max(lOff, rOff);
    }
    const gazeOk = gazeMax <= 0.55 && irisOffMax <= 0.30;
    const frontalOk = Math.abs(yawDeg) <= 6.5 && Math.abs(pitchDeg) <= 7.5 && gazeOk;
    addRule(
      'NON_FRONTAL',
      frontalOk,
      !gazeOk
        ? `Gaze off-center (${gazeMax.toFixed(2)})`
        : `Yaw ${yawDeg.toFixed(1)}° · Pitch ${pitchDeg.toFixed(1)}°`,
      'Yaw ±6.5° · Pitch ±7.5° · Looking at lens'
    );

    // 16. Eye Closed
    const blinkL = bs.eyeBlinkLeft ?? 0, blinkR = bs.eyeBlinkRight ?? 0;
    const earL = eyeAspectRatio(lms, w, h, true), earR = eyeAspectRatio(lms, w, h, false);
    const eyesOk = blinkL <= 0.45 && blinkR <= 0.45 && Math.min(earL, earR) >= 0.16;
    addRule(
      'EYE_CLOSED',
      eyesOk,
      `EAR ${Math.min(earL, earR).toFixed(2)} · Blink ${Math.max(blinkL, blinkR).toFixed(2)}`,
      'Both eyes open'
    );

    // 15. Mouth Open (+ neutral expression & inner-lip visible teeth detector)
    const jawOpen = bs.jawOpen ?? 0;
    const smileAvg = 0.5 * ((bs.mouthSmileLeft ?? 0) + (bs.mouthSmileRight ?? 0));
    const lipGapNorm = (Math.abs(lms[14].y - lms[13].y) * h) / Math.max(1, ipdPx);
    let teethFrac = 0;
    if (lipGapNorm >= 0.032) {
      const mLeft = Math.min(lms[78].x, lms[308].x) * w;
      const mRight = Math.max(lms[78].x, lms[308].x) * w;
      const mSpan = Math.max(4, mRight - mLeft);
      const mx0 = clamp(Math.floor(mLeft + mSpan * 0.15), 0, w - 2);
      const mx1 = clamp(Math.ceil(mRight - mSpan * 0.15), mx0 + 2, w);
      const my0 = clamp(Math.floor(Math.min(lms[13].y, lms[14].y) * h), 0, h - 2);
      const my1 = clamp(Math.ceil(Math.max(lms[13].y, lms[14].y) * h), my0 + 1, h);
      const upLipY = clamp(Math.round(lms[0].y * h), 0, h - 1);
      const loLipY = clamp(Math.round(lms[17].y * h), 0, h - 1);
      const lipCx = clamp(Math.round(0.5 * (mx0 + mx1)), 0, w - 1);
      const refLipLum = 0.5 * (gray[upLipY * w + lipCx] + gray[loLipY * w + lipCx]);
      let whiteCnt = 0, tot = 0;
      for (let y = my0; y < my1; y++) {
        for (let x = mx0; x < mx1; x++) {
          const p = (y * w + x) * 4;
          const R = rgba[p], G = rgba[p + 1], B = rgba[p + 2];
          const mx = Math.max(R, G, B), mn = Math.min(R, G, B);
          const sat = mx > 0 ? ((mx - mn) / mx) * 255 : 0;
          const lum = gray[y * w + x];
          if (lum > 185 && sat < 44 && lum > refLipLum + 38) whiteCnt++;
          tot++;
        }
      }
      teethFrac = tot > 0 ? whiteCnt / tot : 0;
    }
    const teethVisible = teethFrac >= 0.14;
    const mouthOk = jawOpen <= 0.12 && lipGapNorm <= 0.085 && smileAvg <= 0.30 && !teethVisible;
    addRule(
      'MOUTH_OPEN',
      mouthOk,
      teethVisible
        ? `Teeth visible (${Math.round(teethFrac * 100)}%)`
        : `Jaw ${jawOpen.toFixed(2)} · Smile ${smileAvg.toFixed(2)}`,
      'Closed & neutral'
    );

    // 18. Glasses Reflection (+ Dark Sunglasses, bindi-safe)
    const glasses = detectGlasses(rgba, gray, w, h, lms);
    addRule(
      'GLASSES_REFLECTION',
      glasses.score < 0.45,
      glasses.score < 0.45
        ? 'No glasses'
        : glasses.darkLensCnt >= 2
        ? 'Sunglasses detected'
        : `Frames/glare (${glasses.score.toFixed(2)})`,
      'No glasses allowed'
    );

    // Skin pixel stats (face-skin class 3) + OFIQ luminance Shannon entropy
    let skinSum = 0, skinSqSum = 0, skinR = 0, skinG = 0, skinB = 0;
    let skinCnt = 0, hiClip = 0, loClip = 0, hotCnt = 0;
    const skinHist = new Uint32Array(256);
    const fgSample = [];
    const fgStep = Math.max(1, Math.floor((w * h) / 20000));
    for (let i = 0; i < catMask.length; i++) {
      if (catMask[i] !== 0 && i % fgStep === 0) fgSample.push(gray[i]);
      if (catMask[i] === 3) {
        const v = gray[i];
        const p = i * 4;
        const R = rgba[p], G = rgba[p + 1], B = rgba[p + 2];
        skinSum += v; skinSqSum += v * v;
        skinR += R; skinG += G; skinB += B;
        skinHist[clamp(Math.round(v), 0, 255)]++;
        if (v > 245) hiClip++;
        if (v < 25) loClip++;
        const mx = Math.max(R, G, B), mn = Math.min(R, G, B);
        const sat = mx > 0 ? ((mx - mn) / mx) * 255 : 0;
        if (mx > 238 && sat < 38) hotCnt++;
        skinCnt++;
      }
    }
    const skinMean = skinCnt > 100 ? skinSum / skinCnt : 128;
    const skinStd = skinCnt > 100 ? Math.sqrt(Math.max(0, skinSqSum / skinCnt - skinMean * skinMean)) : 25;
    const hiFrac = skinCnt > 100 ? hiClip / skinCnt : 0;
    const loFrac = skinCnt > 100 ? loClip / skinCnt : 0;
    const hotFrac = skinCnt > 100 ? hotCnt / skinCnt : 0;
    const meanSR = skinCnt > 100 ? skinR / skinCnt : 150;
    const meanSG = skinCnt > 100 ? skinG / skinCnt : 120;
    const meanSB = skinCnt > 100 ? skinB / skinCnt : 95;

    let shannonEntropy = 0;
    if (skinCnt > 100) {
      for (let b = 0; b < 256; b++) {
        if (skinHist[b] > 0) {
          const prob = skinHist[b] / skinCnt;
          shannonEntropy -= prob * Math.log2(prob);
        }
      }
    } else {
      shannonEntropy = 7.0;
    }

    // Upper-mid cheek ROIs (OFIQ: strictly above beard line!) for Lighting & Natural Color
    const mouthY = 0.5 * (lms[13].y + lms[14].y) * h;
    const emd = Math.max(ipdPx * 0.6, mouthY - eyeMidY);
    const side = Math.max(8, Math.round(0.30 * ipdPx));
    const sampleCheekBox = (cx, cy) => {
      const x0 = clamp(Math.round(cx - side * 0.5), 0, w - 2);
      const y0 = clamp(Math.round(cy + 0.44 * emd), 0, h - 2);
      const x1 = clamp(x0 + side, x0 + 1, w);
      const y1 = clamp(y0 + side, y0 + 1, h);
      const hist = new Float32Array(32);
      let sL = 0, sR = 0, sG = 0, sB = 0, c = 0;
      for (let y = y0; y < y1; y++) {
        const off = y * w;
        for (let x = x0; x < x1; x++) {
          const idx = off + x;
          const v = gray[idx];
          const p = idx * 4;
          sL += v; sR += rgba[p]; sG += rgba[p + 1]; sB += rgba[p + 2];
          hist[clamp(Math.floor(v / 8), 0, 31)]++;
          c++;
        }
      }
      if (c > 0) for (let b = 0; b < 32; b++) hist[b] /= c;
      return c > 0
        ? { meanL: sL / c, r: sR / c, g: sG / c, b: sB / c, hist }
        : { meanL: skinMean, r: meanSR, g: meanSG, b: meanSB, hist };
    };
    const leftCheekBox = sampleCheekBox(leX, leY);
    const rightCheekBox = sampleCheekBox(reX, reY);
    let histInt = 0;
    for (let b = 0; b < 32; b++) histInt += Math.min(leftCheekBox.hist[b], rightCheekBox.hist[b]);

    // 14. Red Eyes (normalized against local cheek R/G so warm light casts don't false-trigger!)
    const cheekRg = (leftCheekBox.r + rightCheekBox.r) / Math.max(1, leftCheekBox.g + rightCheekBox.g);
    const redEyeFrac = detectRedEyes(rgba, w, h, lms, ipdPx, cheekRg);
    addRule('RED_EYES', redEyeFrac <= 0.06, `${(redEyeFrac * 100).toFixed(1)}% red pupil`, '≤ 6.0%');

    // 19. Blurred (inner face + dedicated eye-band sharpness)
    const fx0 = clamp(Math.floor(faceMinX), 0, w - 16);
    const fy0 = clamp(Math.floor(eyeMidY - ipdPx * 0.45), 0, h - 16);
    const fx1 = clamp(Math.ceil(faceMaxX), fx0 + 16, w);
    const fy1 = clamp(Math.ceil(chinY - ipdPx * 0.15), fy0 + 16, h);
    const { lapVar, tenengrad } = measureRoiSharpness(canvas, fx0, fy0, fx1, fy1, 256);
    const eyeSharp = measureRoiSharpness(
      canvas,
      clamp(Math.floor(leX - ipdPx * 0.42), 0, w - 16),
      clamp(Math.floor(eyeMidY - ipdPx * 0.25), 0, h - 16),
      clamp(Math.ceil(reX + ipdPx * 0.42), 16, w),
      clamp(Math.ceil(eyeMidY + ipdPx * 0.25), 16, h),
      192
    );
    const sharpOk = lapVar >= 55.0 && tenengrad >= 950.0 && eyeSharp.lapVar >= 38.0;
    addRule('BLURRED', sharpOk, `Sharpness ${lapVar.toFixed(0)} · Eyes ${eyeSharp.lapVar.toFixed(0)}`, 'Sharpness ≥ 55 · Eyes ≥ 38');

    // 9. Bad Exposure (skin-tone-fair floor 62..198 per OFIQ LuminanceMean + clipping check)
    const expOk = skinMean >= 62 && skinMean <= 198 && hiFrac < 0.05 && loFrac < 0.09;
    addRule('BAD_EXPOSURE', expOk, `Skin L ${skinMean.toFixed(0)}/255 · hi ${(hiFrac * 100).toFixed(1)}%`, 'Balanced 62–198');

    // 10. Bad Lighting (upper-mid cheek asymmetry + OFIQ histogram intersection + harsh overhead raccoon-eye shadow check)
    const lrDiff = Math.abs(leftCheekBox.meanL - rightCheekBox.meanL);
    const lrAsym = lrDiff / Math.max(1, leftCheekBox.meanL + rightCheekBox.meanL);
    const sampleUnderEye = (ex, lowLidY) => {
      const ux0 = clamp(Math.round(ex - ipdPx * 0.14), 0, w - 2);
      const ux1 = clamp(Math.round(ex + ipdPx * 0.14), ux0 + 2, w);
      const uy0 = clamp(Math.round(lowLidY + ipdPx * 0.05), 0, h - 2);
      const uy1 = clamp(Math.round(lowLidY + ipdPx * 0.19), uy0 + 2, h);
      let s = 0, c = 0;
      for (let y = uy0; y < uy1; y++) {
        const off = y * w;
        for (let x = ux0; x < ux1; x++) { s += gray[off + x]; c++; }
      }
      return c > 0 ? s / c : skinMean;
    };
    const underEyeMean = 0.5 * (sampleUnderEye(leX, lms[145].y * h) + sampleUnderEye(reX, lms[374].y * h));
    const cheekAvgL = 0.5 * (leftCheekBox.meanL + rightCheekBox.meanL);
    const overheadShadow = cheekAvgL > 95 && underEyeMean < cheekAvgL * 0.58 && cheekAvgL - underEyeMean > 48;
    const sideLightOk = lrAsym <= 0.16 && lrDiff <= 46.0 && (histInt >= 0.20 || lrAsym <= 0.10);
    const lightOk = sideLightOk && !overheadShadow;
    addRule(
      'BAD_LIGHTING',
      lightOk,
      overheadShadow
        ? `Overhead eye-socket shadow (Δ${Math.round(cheekAvgL - underEyeMean)})`
        : `Δ${lrDiff.toFixed(0)} (${(lrAsym * 100).toFixed(1)}%) · H=${histInt.toFixed(2)}`,
      'Asymmetry ≤ 16% · Even eye sockets',
      !overheadShadow
    );

    // 11. Low Dynamic (foreground tonal range + skin std + OFIQ Shannon entropy)
    const fgRange = fgSample.length > 50 ? percentile(fgSample, 95) - percentile(fgSample, 5) : 140;
    const dynOk = fgRange >= 82 && skinStd >= 14 && shannonEntropy >= 5.4;
    addRule('LOW_DYNAMIC', dynOk, `Range ${fgRange.toFixed(0)} · H=${shannonEntropy.toFixed(1)}b`, 'Range ≥ 82 · H ≥ 5.4 bits');

    // 12. Unnatural Color (Monochrome hard-block + OFIQ CIELAB natural cheek color + skin-luminance-fair RGB ratios)
    const cheekR = 0.5 * (leftCheekBox.r + rightCheekBox.r);
    const cheekG = 0.5 * (leftCheekBox.g + rightCheekBox.g);
    const cheekB = 0.5 * (leftCheekBox.b + rightCheekBox.b);
    const cheekLab = rgbToLab(cheekR, cheekG, cheekB);
    const rgRatio = meanSR / Math.max(1, meanSG);
    const rbRatio = meanSR / Math.max(1, meanSB);
    const gbRatio = meanSG / Math.max(1, meanSB);
    const darkBoost = clamp((108 - skinMean) / 45, 0, 1);
    const maxRG = 1.54 + darkBoost * 0.12;
    const maxRB = 2.20 + darkBoost * 0.35;
    const maxGB = 1.65 + darkBoost * 0.15;
    const labOk = cheekLab.a >= 4.0 && cheekLab.a <= 28.0 && cheekLab.b >= 4.0 && cheekLab.b <= 38.0;
    const rgbRatioOk = rgRatio >= 1.05 && rgRatio <= maxRG && rbRatio >= 1.14 && rbRatio <= maxRB && gbRatio >= 1.01 && gbRatio <= maxGB;
    const colorOk = !monoInfo.isMonochrome && labOk && rgbRatioOk;
    addRule(
      'UNNATURAL_COLOR',
      colorOk,
      monoInfo.isMonochrome
        ? 'Black & White / Grayscale'
        : `Lab(${cheekLab.a.toFixed(0)},${cheekLab.b.toFixed(0)}) · R/B ${rbRatio.toFixed(2)}`,
      'Natural color (Lab a:4–28, b:4–38)',
      !monoInfo.isMonochrome
    );

    // 13. Hot Spots
    addRule('HOT_SPOTS', hotFrac <= 0.012, `${(hotFrac * 100).toFixed(2)}% glare`, '≤ 1.20%');

    // Canonical 1..19 official Passport Seva order
    const ORDER = [
      'MIN_RESOLUTION', 'IMAGE_RATIO', 'FACE_LENGTH_RATIO', 'FACE_WIDTH_RATIO',
      'HORIZONTAL_POSITION', 'VERTICAL_POSITION', 'NON_UNIFORM_BG', 'TILTED_FACE',
      'BAD_EXPOSURE', 'BAD_LIGHTING', 'LOW_DYNAMIC', 'UNNATURAL_COLOR',
      'HOT_SPOTS', 'RED_EYES', 'MOUTH_OPEN', 'EYE_CLOSED',
      'NON_FRONTAL', 'GLASSES_REFLECTION', 'BLURRED',
    ];
    ruleChecks.sort((a, b) => ORDER.indexOf(a.code) - ORDER.indexOf(b.code));

    return {
      numFaces: 1,
      ruleChecks,
      monoInfo,
      lms,
      catMask,
      bgConfFull,
      guides: { crownY: crownTopY, crownP10Y, chinY, eyeY: eyeMidY, eyeX: eyeMidX },
      metrics: {
        headHeightPct: Number(headHeightP10Pct.toFixed(1)),
        headHeightTopPct: Number(headHeightTopPct.toFixed(1)),
        headPctRounded,
        ofiqTH: Number(ofiqTH.toFixed(3)),
        faceWidthPct: Number((faceWidthRatio * 100).toFixed(1)),
        faceAreaRatio: Number(faceAreaRatio.toFixed(3)),
        centerOffsetPct: Number(centerOffsetPct.toFixed(2)),
        centerOffsetSignedPct: Number(centerOffsetSignedPct.toFixed(2)),
        eyeFromBotPct: Number(eyeFromBotPct.toFixed(1)),
        crownTopY: Math.round(crownTopY),
        crownP10Y: Math.round(crownP10Y),
        eyeRollDeg: Number(eyeRollDeg.toFixed(2)),
        yawDeg: Number(yawDeg.toFixed(1)),
        pitchDeg: Number(pitchDeg.toFixed(1)),
        gazeMax: Number(gazeMax.toFixed(2)),
        ipdPx: Number(ipdPx.toFixed(1)),
        lapVar: Number(lapVar.toFixed(1)),
        eyeLapVar: Number(eyeSharp.lapVar.toFixed(1)),
        skinMeanL: Number(skinMean.toFixed(1)),
        skinStd: Number(skinStd.toFixed(1)),
        shannonEntropy: Number(shannonEntropy.toFixed(2)),
        fgRange: Number(fgRange.toFixed(1)),
        leftCheek: Number(leftCheekBox.meanL.toFixed(1)),
        rightCheek: Number(rightCheekBox.meanL.toFixed(1)),
        histIntersection: Number(histInt.toFixed(2)),
        skinMeanRgb: [cheekR, cheekG, cheekB],
        cheekLabA: Number(cheekLab.a.toFixed(1)),
        cheekLabB: Number(cheekLab.b.toFixed(1)),
        rgRatio: Number(rgRatio.toFixed(2)),
        rbRatio: Number(rbRatio.toFixed(2)),
        hotspotPct: Number((hotFrac * 100).toFixed(2)),
        redEyeFrac,
        bgMeanRgb: [Math.round(meanR), Math.round(meanG), Math.round(meanB)],
        bgStd: Number(bgStd.toFixed(1)),
        haloMean: Math.round(haloMean),
        bottomContinuity: Number(bottomContinuity.toFixed(2)),
        kb: Number(kb.toFixed(1)),
        width: fW,
        height: fH,
      },
    };
  }

  /**
   * Stage 0 Raw Upload Audit ("Check As-Is" mode) — NEVER crops, resizes, whitens, or re-encodes!
   * Mirrors photopass.ai/check PLUS all 19 official Passport Seva + OFIQ rules on the exact uploaded file.
   */
  async auditUploadedAsIs(sourceCanvas, rawBytes, origFilename, origWidth, origHeight) {
    const rawAudit = auditRawUploadedBytes(rawBytes, origFilename, origWidth, origHeight);
    const evalRes = this.evaluateCanvas(sourceCanvas, {
      fileMeta: {
        width: rawAudit.width,
        height: rawAudit.height,
        kb: rawAudit.kb,
        baselineOk: rawAudit.baselineOk,
        chOk: rawAudit.chOk,
        orientOk: rawAudit.orientOk,
        format: rawAudit.forensic.format,
      },
      srcResOk: true, // checked via exact 630x810 dims + IED >= 90px in As-Is mode
      checkMinIed: true,
      strictExportBg: true,
    });

    const failedRuleCodes = evalRes.ruleChecks.filter((c) => !c.passed).map((c) => c.code);
    const failedBinaryCodes = rawAudit.checks.filter((c) => !c.passed).map((c) => c.code);
    const allFailedCodes = [...new Set([...failedRuleCodes, ...failedBinaryCodes])];
    const fixableFailedCodes = [
      ...new Set([
        ...evalRes.ruleChecks.filter((c) => !c.passed && c.fixable).map((c) => c.code),
        ...rawAudit.checks.filter((c) => !c.passed && c.fixable).map((c) => c.code),
      ]),
    ];
    const unfixableFailedCodes = evalRes.ruleChecks.filter((c) => !c.passed && !c.fixable).map((c) => c.code);
    const passed = allFailedCodes.length === 0;

    return {
      mode: 'check',
      passed,
      status: passed ? 'PASS' : 'FAIL',
      failedCodes: allFailedCodes,
      failedRuleCodes,
      fixableFailedCodes,
      unfixableFailedCodes,
      ruleChecks: evalRes.ruleChecks,
      binaryChecks: rawAudit.checks,
      metrics: { ...evalRes.metrics, dpi: rawAudit.forensic.xDpi ?? 0 },
      guides: evalRes.guides,
      rawSummary: {
        failedCount: failedRuleCodes.length,
        failedLabels: evalRes.ruleChecks.filter((c) => !c.passed).map((c) => `${c.label} (${c.measured})`),
      },
      exportResult: passed
        ? {
            blob: new Blob([rawBytes], { type: 'image/jpeg' }),
            bytes: rawBytes,
            forensic: rawAudit.forensic,
            binaryChecks: rawAudit.checks,
            allBinaryPassed: true,
            filename: origFilename,
          }
        : null,
      rawCropCanvas: sourceCanvas,
      finalCanvas: sourceCanvas,
      adjustments: { ...DEFAULT_ADJUSTMENTS, cleanBackground: false },
    };
  }

  /**
   * Compute deterministic Auto-Fix adjustments from a failed analysis result.
   * Uses real measured deltas (never no-op resets) and dampens pass-2 shadowFill to prevent overshoot.
   */
  computeAutoFix(lastResult, currentAdj, targetCode = null) {
    const next = { ...DEFAULT_ADJUSTMENTS, ...currentAdj };
    if (!lastResult || !lastResult.metrics) return next;
    const m = lastResult.metrics;
    const failed = new Set(lastResult.failedCodes || []);
    const shouldFix = (code) => (targetCode ? targetCode === code : failed.has(code));

    // 1. Tilted Face (only if <= 14 deg)
    if (shouldFix('TILTED_FACE') && Math.abs(m.eyeRollDeg) <= 14.0) {
      next.rotateDeg = Number(clamp((currentAdj.rotateDeg || 0) - m.eyeRollDeg, -14, 14).toFixed(1));
    }

    // 2. Unnatural Color (skin-luminance-aware auto white-balance preserving natural Fitzpatrick I-VI undertones)
    if (shouldFix('UNNATURAL_COLOR') && m.skinMeanRgb) {
      const [sr, sg, sb] = m.skinMeanRgb;
      const prevGains = currentAdj.wbGains || [1, 1, 1];
      const darkFactor = clamp((125 - (m.skinMeanL || 128)) / 60, 0, 1);
      const targetR = sg * (1.25 + darkFactor * 0.10);
      const targetB = sg * (0.75 - darkFactor * 0.07);
      const rg = clamp(targetR / Math.max(1, sr), 0.65, 1.85);
      const gg = 1.0;
      const bg = clamp(targetB / Math.max(1, sb), 0.60, 2.35);
      const lumBefore = 0.299 * sr + 0.587 * sg + 0.114 * sb;
      const lumAfter = 0.299 * sr * rg + 0.587 * sg * gg + 0.114 * sb * bg;
      const norm = lumBefore / Math.max(1, lumAfter);
      next.wbGains = [
        Number((prevGains[0] * rg * norm).toFixed(4)),
        Number((prevGains[1] * gg * norm).toFixed(4)),
        Number((prevGains[2] * bg * norm).toFixed(4)),
      ];
      next.warmth = 0;
    }

    // 3. Bad Exposure (gentle bounded gamma lift/drop so darker skin is never bleached)
    if (shouldFix('BAD_EXPOSURE')) {
      const curL = Math.max(18, m.skinMeanL || 128);
      const targetL = curL < 95 ? 128 : curL > 185 ? 152 : 134;
      const reqGamma = Math.log(targetL / 255) / Math.log(curL / 255);
      const deltaExp = -42 * Math.log2(clamp(reqGamma, 0.35, 2.3));
      next.exposure = Math.round(clamp((currentAdj.exposure || 0) + deltaExp, -40, 60));
    }

    // 4. Bad Lighting (dampened bounce-reflector fill on darker cheek)
    if (shouldFix('BAD_LIGHTING') && m.leftCheek && m.rightCheek) {
      const leftDarker = m.leftCheek < m.rightCheek;
      const ratio = Math.max(m.leftCheek, m.rightCheek) / Math.max(15, Math.min(m.leftCheek, m.rightCheek));
      const damp = Math.abs(currentAdj.shadowFill || 0) > 1 ? 0.75 : 1.0;
      const delta = clamp(((ratio - 1) / 0.65) * 60 * damp, 14, 60);
      next.shadowFill = Math.round(clamp((currentAdj.shadowFill || 0) + (leftDarker ? delta : -delta), -60, 60));
    }

    // 5. Low Dynamic (stretch contrast into healthy fgRange >= 135)
    if (shouldFix('LOW_DYNAMIC')) {
      const curRange = Math.max(20, m.fgRange || 80);
      const neededMult = clamp(150 / curRange, 1.25, 2.2);
      const deltaContrast = ((neededMult - 1) / 2.1) * 100;
      next.contrast = Math.round(clamp((currentAdj.contrast || 0) + deltaContrast, -30, 60));
    }

    // 6. Hot Spots (smooth eye-protected highlight recovery)
    if (shouldFix('HOT_SPOTS')) {
      next.highlightRecovery = Math.max(currentAdj.highlightRecovery || 0, 88);
    }

    // 7. Red Eyes (targeted iris pupil neutralizer)
    if (shouldFix('RED_EYES')) {
      next.fixRedEyes = true;
    }

    // 8. Non Uniform Background
    if (shouldFix('NON_UNIFORM_BG')) {
      if (!currentAdj.cleanBackground) {
        next.cleanBackground = true;
      } else {
        next.edgeTightness = Math.max(currentAdj.edgeTightness ?? 58, 66);
      }
    }

    // 9. Framing / Ratio / Position rules -> real measured deltas (never dead resets!)
    if (shouldFix('FACE_LENGTH_RATIO') && m.headHeightPct > 10) {
      const ratio = 82.4 / m.headHeightPct;
      next.zoomAdjust = Number(clamp((currentAdj.zoomAdjust || 1.0) * ratio, 0.85, 1.15).toFixed(3));
    } else if (shouldFix('FACE_WIDTH_RATIO')) {
      const curZoom = currentAdj.zoomAdjust || 1.0;
      if (m.faceWidthPct > 68 || m.faceAreaRatio > 0.60) {
        next.zoomAdjust = Number(clamp(curZoom * 0.94, 0.85, 1.15).toFixed(3));
      } else if (m.faceWidthPct < 42 || m.faceAreaRatio < 0.26) {
        next.zoomAdjust = Number(clamp(curZoom * 1.06, 0.85, 1.15).toFixed(3));
      } else if (curZoom !== 1.0) {
        next.zoomAdjust = 1.0;
      }
    } else if (shouldFix('IMAGE_RATIO')) {
      next.zoomAdjust = 1.0;
    }

    if (shouldFix('HORIZONTAL_POSITION')) {
      const signedShift = (m.centerOffsetSignedPct || 0) / 100;
      if (Math.abs(signedShift) > 0.005) {
        next.nudgeX = Number(clamp((currentAdj.nudgeX || 0) + signedShift, -0.08, 0.08).toFixed(4));
      } else if (currentAdj.nudgeX) {
        next.nudgeX = 0.0;
      }
    }

    if (shouldFix('VERTICAL_POSITION')) {
      const curY = currentAdj.nudgeY || 0;
      if (m.eyeFromBotPct < 46.0 || m.crownTopY > 102) {
        next.nudgeY = Number(clamp(curY - 0.025, -0.06, 0.06).toFixed(4));
      } else if (m.eyeFromBotPct > 66.0 || m.crownTopY < 16) {
        next.nudgeY = Number(clamp(curY + 0.025, -0.06, 0.06).toFixed(4));
      } else if (curY !== 0) {
        next.nudgeY = 0.0;
      }
    }

    return next;
  }

  /**
   * Cache Stage-0 untouched source analysis per uploaded sourceCanvas via WeakMap
   * so slider drags and multi-pass Auto-Fix skip redundant source ML inference (~40% faster, 100% deterministic).
   */
  _getStage0SourceInfo(sourceCanvas) {
    const cached = this._sourceCache.get(sourceCanvas);
    if (cached) return cached;

    const ow = sourceCanvas.width;
    const oh = sourceCanvas.height;
    const origCtx = sourceCanvas.getContext('2d', { willReadFrequently: true });
    const origRgba = origCtx.getImageData(0, 0, ow, oh).data;
    const origSeg = this.runSegmentation(sourceCanvas);
    const origCat = resampleCategoryNearest(origSeg.catCopy, origSeg.cw, origSeg.ch, ow, oh);
    const origMono = detectMonochrome(origRgba, origCat, ow, oh);

    // Quick untouched background whiteness & uniformity check
    let bgR = 0, bgG = 0, bgB = 0, bgL = 0, bgL2 = 0, bgCnt = 0;
    const bgStep = Math.max(1, Math.floor((ow * oh) / 25000));
    for (let i = 0; i < ow * oh; i += bgStep) {
      if (origCat[i] !== 0) continue;
      const p = i * 4;
      const r = origRgba[p], g = origRgba[p + 1], b = origRgba[p + 2];
      const l = 0.299 * r + 0.587 * g + 0.114 * b;
      bgR += r; bgG += g; bgB += b; bgL += l; bgL2 += l * l; bgCnt++;
    }
    let rawBgFailed = false;
    if (bgCnt > 40) {
      const mr = bgR / bgCnt, mg = bgG / bgCnt, mb = bgB / bgCnt;
      const ml = bgL / bgCnt;
      const std = Math.sqrt(Math.max(0, bgL2 / bgCnt - ml * ml));
      const minCh = Math.min(mr, mg, mb);
      const tint = Math.max(mr, mg, mb) - minCh;
      rawBgFailed = minCh < 240 || tint > 8.0 || std > 10.0;
    }

    let rawHeadPct = null;
    const origFace = this.faceLandmarker.detect(sourceCanvas);
    if (origFace.faceLandmarks && origFace.faceLandmarks.length === 1) {
      const ol = origFace.faceLandmarks[0];
      let ox0 = Infinity, ox1 = -Infinity;
      for (const lm of ol) {
        const px = lm.x * ow;
        if (px < ox0) ox0 = px; if (px > ox1) ox1 = px;
      }
      const origBgConf = resampleFloatMaskBilinear(origSeg.bgConfCopy, origSeg.cw, origSeg.ch, ow, oh);
      const { crownP10Y } = measureDualCrown(origCat, origBgConf, ow, oh, ox0, ox1, ol[10].y * oh, ol[152].y * oh);
      rawHeadPct = Math.round(((ol[152].y * oh - crownP10Y) / oh) * 100);
    }

    const info = { origMono, rawHeadPct, rawBgFailed };
    this._sourceCache.set(sourceCanvas, info);
    return info;
  }

  /**
   * Full Deterministic Stage-0 + Stage-1 Prepare & Closed-Loop 19-Rule Verification Pipeline.
   */
  async processPhoto(sourceCanvas, options = {}) {
    const adj = { ...DEFAULT_ADJUSTMENTS, ...options };
    const filename = options.filename || 'passport_photo.jpg';
    const rawBytes = options.rawBytes || null;
    const origFilename = options.origFilename || filename;
    const origWidth = options.origWidth || sourceCanvas.width;
    const origHeight = options.origHeight || sourceCanvas.height;

    // Stage 0 cached untouched source analysis (monochrome guard, raw head size, raw BG)
    const stage0 = this._getStage0SourceInfo(sourceCanvas);
    const origMono = stage0.origMono;

    // Stage 0 quick summary of the untouched uploaded photo (so UI NEVER hides what was wrong with the upload!)
    let rawDiagnosis = null;
    if (rawBytes) {
      const rawAudit = auditRawUploadedBytes(rawBytes, origFilename, origWidth, origHeight);
      const rawIssues = [];
      if (!rawAudit.dimExact) rawIssues.push(`Dimensions ${rawAudit.width}×${rawAudit.height} (expected 630×810)`);
      if (!rawAudit.baselineOk) rawIssues.push(`Format ${rawAudit.forensic.format} (expected baseline JPG)`);
      if (!rawAudit.sizeOk) rawIssues.push(`File size ${rawAudit.kb.toFixed(1)} KB (expected 10–250 KB)`);
      if (!rawAudit.orientOk) rawIssues.push(`EXIF orientation tag=${rawAudit.forensic.exifOrientation}`);
      if (stage0.rawHeadPct !== null && (stage0.rawHeadPct < 80 || stage0.rawHeadPct > 85)) {
        rawIssues.push(`Head size ${stage0.rawHeadPct}% (expected 80–85%)`);
      }
      if (stage0.rawBgFailed) {
        rawIssues.push('Non-white or uneven background');
      }
      rawDiagnosis = { rawAudit, rawIssues, rawHeadPct: stage0.rawHeadPct, rawBgFailed: stage0.rawBgFailed };
    }

    // Step A: Apply rotation first if requested (straightens horizon before landmarks/crop)
    let workCanvas = Math.abs(adj.rotateDeg) >= 0.05 ? rotateCanvasClean(sourceCanvas, adj.rotateDeg) : sourceCanvas;

    // Step B: Geometry hints for shadowFill / highlightRecovery / contrast / fixRedEyes
    let preHints = null;
    if (
      Math.abs(adj.shadowFill) > 0.5 ||
      adj.highlightRecovery > 0.5 ||
      Math.abs(adj.contrast) > 0.5 ||
      adj.fixRedEyes
    ) {
      const preFace = this.faceLandmarker.detect(workCanvas);
      if (preFace.faceLandmarks && preFace.faceLandmarks.length === 1) {
        const pl = preFace.faceLandmarks[0];
        const pw = workCanvas.width, ph = workCanvas.height;
        let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
        for (const lm of pl) {
          const px = lm.x * pw, py = lm.y * ph;
          if (px < x0) x0 = px; if (px > x1) x1 = px;
          if (py < y0) y0 = py; if (py > y1) y1 = py;
        }
        const pctx = workCanvas.getContext('2d', { willReadFrequently: true });
        const samplePt = (idx) => {
          const cx = clamp(Math.round(pl[idx].x * pw), 4, pw - 5);
          const cy = clamp(Math.round(pl[idx].y * ph), 4, ph - 5);
          const d = pctx.getImageData(cx - 4, cy - 4, 9, 9).data;
          let rr = 0, gg = 0, bb = 0, c = 0;
          for (let i = 0; i < d.length; i += 4) { rr += d[i]; gg += d[i + 1]; bb += d[i + 2]; c++; }
          return [rr / c, gg / c, bb / c];
        };
        const c1 = samplePt(50), c2 = samplePt(280);
        const leX = (pl[33].x + pl[133].x) * 0.5 * pw;
        const leY = (pl[33].y + pl[133].y) * 0.5 * ph;
        const reX = (pl[362].x + pl[263].x) * 0.5 * pw;
        const reY = (pl[362].y + pl[263].y) * 0.5 * ph;
        const ipdPx = Math.hypot(reX - leX, reY - leY);
        const mouthX = 0.5 * (pl[61].x + pl[291].x) * pw;
        const mouthY = 0.5 * (pl[13].y + pl[14].y) * ph;
        const skinRefRgb = [(c1[0] + c2[0]) * 0.5, (c1[1] + c2[1]) * 0.5, (c1[2] + c2[2]) * 0.5];
        const skinPivot = clamp(0.299 * skinRefRgb[0] + 0.587 * skinRefRgb[1] + 0.114 * skinRefRgb[2], 96, 156);

        preHints = {
          noseX: pl[1].x * pw,
          faceW: x1 - x0,
          ipdPx,
          skinPivot,
          faceBounds: { x0: Math.max(0, x0), y0: Math.max(0, y0 - (y1 - y0) * 0.12), x1: Math.min(pw, x1), y1: Math.min(ph, y1) },
          // Strictly protect BOTH eyes & mouth from highlight recovery so sclera is NEVER tinted!
          protectedOvals: [
            { cx: leX, cy: leY, rx: ipdPx * 0.30, ry: ipdPx * 0.20 },
            { cx: reX, cy: reY, rx: ipdPx * 0.30, ry: ipdPx * 0.20 },
            { cx: mouthX, cy: mouthY, rx: ipdPx * 0.42, ry: ipdPx * 0.20 },
          ],
          skinRefRgb,
          irisCenters: pl.length > 473 ? [[pl[468].x * pw, pl[468].y * ph], [pl[473].x * pw, pl[473].y * ph]] : [],
        };
      }
    }

    // Apply deterministic non-generative photographic adjustments
    workCanvas = applyPhotographicAdjustments(workCanvas, adj, preHints);

    const w = workCanvas.width;
    const h = workCanvas.height;

    // Step C: Detect Face & Landmarks on adjusted source for exact 82.5% Dual-Crown Crop
    const faceRes = this.faceLandmarker.detect(workCanvas);
    const numFaces = faceRes.faceLandmarks ? faceRes.faceLandmarks.length : 0;

    if (numFaces !== 1) {
      const code = numFaces === 0 ? 'NO_FACE_DETECTED' : 'MULTIPLE_FACES';
      return {
        mode: 'prepare',
        passed: false,
        status: 'FAIL',
        failedCodes: [code],
        fixableFailedCodes: [],
        unfixableFailedCodes: [code],
        ruleChecks: [
          {
            code,
            label: RULE_META[code].name,
            fixable: false,
            passed: false,
            measured: `${numFaces} faces found`,
            expected: 'Exactly 1 frontal face',
          },
        ],
        binaryChecks: [],
        metrics: { numFaces, sourceSize: [w, h] },
        rawDiagnosis,
        exportResult: null,
        rawCropCanvas: null,
        finalCanvas: null,
        guides: null,
        adjustments: adj,
      };
    }

    const lms = faceRes.faceLandmarks[0];
    const seg = this.runSegmentation(workCanvas);
    const catMask = resampleCategoryNearest(seg.catCopy, seg.cw, seg.ch, w, h);
    const bgConfFull = resampleFloatMaskBilinear(seg.bgConfCopy, seg.cw, seg.ch, w, h);

    let faceMinX = Infinity, faceMaxX = -Infinity, faceMinY = Infinity, faceMaxY = -Infinity;
    for (const lm of lms) {
      const px = lm.x * w, py = lm.y * h;
      if (px < faceMinX) faceMinX = px; if (px > faceMaxX) faceMaxX = px;
      if (py < faceMinY) faceMinY = py; if (py > faceMaxY) faceMaxY = py;
    }
    const chinY = lms[152].y * h;
    const foreheadY = lms[10].y * h;
    const leX = (lms[33].x + lms[133].x) * 0.5 * w;
    const leY = (lms[33].y + lms[133].y) * 0.5 * h;
    const reX = (lms[362].x + lms[263].x) * 0.5 * w;
    const reY = (lms[362].y + lms[263].y) * 0.5 * h;
    const eyeMidX = 0.5 * (leX + reX);
    const ipdPx = Math.hypot(reX - leX, reY - leY);

    const { crownTopY, crownP10Y } = measureDualCrown(catMask, bgConfFull, w, h, faceMinX, faceMaxX, foreheadY, chinY);
    const headHP10 = Math.max(1, chinY - crownP10Y);
    const sourceCrownClipped = crownTopY <= Math.max(2, h * 0.005);

    // Source Resolution Floor (allows 600x600 pharmacy photos with IED ~105px, blocks tiny 240x320 upscale traps!)
    const neededCropH = headHP10 / 0.824;
    const neededCropW = neededCropH * (TARGET_W / TARGET_H);
    const srcResOk = neededCropH >= 410 && neededCropW >= 315 && Math.min(w, h) >= 420 && ipdPx >= 82;

    // Step D: Exact 630x810 Dual-Crown Auto-Crop targeting 82.4% (dead-center of 80-85% for BOTH Passport Seva & PhotoPass!)
    let targetHeadRatio = clamp(0.824 * adj.zoomAdjust, 0.74, 0.88);
    let cropH = headHP10 / targetHeadRatio;
    let cropW = cropH * (TARGET_W / TARGET_H);

    // Place crownP10Y at ~6.2% from top, while guaranteeing topmost hair curl stays >= 3.0% from top!
    let cropTop = Math.min(crownP10Y - cropH * (0.062 + adj.nudgeY), crownTopY - cropH * (0.032 + adj.nudgeY));
    const centerX = 0.5 * eyeMidX + 0.5 * (0.5 * (faceMinX + faceMaxX));
    let cropLeft = centerX - cropW * (0.5 - adj.nudgeX);

    // Prevent bottom white-band padding: if crop extends past bottom edge, shift up safely or tighten slightly inside 80-85%
    if (cropTop + cropH > h) {
      const overflow = cropTop + cropH - h;
      const maxUpShift = Math.max(0, crownTopY - cropTop - cropH * 0.025);
      cropTop -= Math.min(overflow, maxUpShift);
    }
    if (cropTop + cropH > h && adj.zoomAdjust === 1.0) {
      // Try tightening slightly up to 84.5% to stay inside source pixels without inventing white padding
      const maxTightH = h - Math.max(0, crownTopY - h * 0.025);
      const tightRatio = headHP10 / Math.max(1, maxTightH);
      if (tightRatio >= 0.805 && tightRatio <= 0.848) {
        targetHeadRatio = tightRatio;
        cropH = headHP10 / targetHeadRatio;
        cropW = cropH * (TARGET_W / TARGET_H);
        cropTop = Math.max(0, h - cropH);
        cropLeft = centerX - cropW * (0.5 - adj.nudgeX);
      }
    }

    // Detect if source is STILL too tightly cropped (would paste stark white bands over foreground torso/hair!)
    let bottomHasFg = false;
    for (let x = Math.floor(w * 0.25); x < Math.ceil(w * 0.75); x++) {
      if (catMask[(h - 1) * w + x] !== 0) { bottomHasFg = true; break; }
    }
    const bottomOobPad = (cropTop + cropH - h) / cropH;
    const topOobPad = -cropTop / cropH;
    const cropOutOfBounds = (bottomHasFg && bottomOobPad > 0.025) || (sourceCrownClipped && topOobPad > 0.01);

    const rawCropCanvas = document.createElement('canvas');
    rawCropCanvas.width = TARGET_W;
    rawCropCanvas.height = TARGET_H;
    const rawCtx = rawCropCanvas.getContext('2d', { willReadFrequently: true });
    rawCtx.fillStyle = '#FFFFFF';
    rawCtx.fillRect(0, 0, TARGET_W, TARGET_H);
    rawCtx.imageSmoothingEnabled = true;
    rawCtx.imageSmoothingQuality = 'high';

    const sx0 = Math.max(0, cropLeft), sy0 = Math.max(0, cropTop);
    const sx1 = Math.min(w, cropLeft + cropW), sy1 = Math.min(h, cropTop + cropH);
    const dx0 = ((sx0 - cropLeft) / cropW) * TARGET_W;
    const dy0 = ((sy0 - cropTop) / cropH) * TARGET_H;
    const dw = ((sx1 - sx0) / cropW) * TARGET_W;
    const dh = ((sy1 - sy0) / cropH) * TARGET_H;
    if (dw > 0 && dh > 0) {
      rawCtx.drawImage(workCanvas, sx0, sy0, sx1 - sx0, sy1 - sy0, dx0, dy0, dw, dh);
    }

    // Step E: Second-Pass High-Res Multiclass Pure White Background Matting
    //  - 0% alteration to facial skin pixels
    //  - Protects bald scalp dome & lower-center torso/white shirt from floating-head erasure
    //  - Clean hair-edge decontamination so un-eroded border & 1..5px halo stay spotless!
    const finalCanvas = document.createElement('canvas');
    finalCanvas.width = TARGET_W;
    finalCanvas.height = TARGET_H;
    const finalCtx = finalCanvas.getContext('2d', { willReadFrequently: true });
    finalCtx.drawImage(rawCropCanvas, 0, 0);

    if (adj.cleanBackground) {
      const cropSeg = this.runSegmentation(rawCropCanvas);
      const bgConfCrop = resampleFloatMaskBilinear(cropSeg.bgConfCopy, cropSeg.cw, cropSeg.ch, TARGET_W, TARGET_H);
      const faceConfCrop = resampleFloatMaskBilinear(cropSeg.faceConfCopy, cropSeg.cw, cropSeg.ch, TARGET_W, TARGET_H);
      const cropCat = resampleCategoryNearest(cropSeg.catCopy, cropSeg.cw, cropSeg.ch, TARGET_W, TARGET_H);

      // Protect face + interior of torso (clothes class 4) from being eaten on light/white shirts
      const lowCut = 0.36 + (clamp(adj.edgeTightness ?? 58, 0, 100) / 100) * 0.18;
      const span = 0.28;
      const rawFgAlpha = new Float32Array(TARGET_W * TARGET_H);
      for (let i = 0; i < rawFgAlpha.length; i++) {
        if (faceConfCrop[i] > 0.28 || (cropCat[i] === 4 && bgConfCrop[i] < 0.62)) {
          rawFgAlpha[i] = 1.0;
        } else {
          const fg = 1.0 - bgConfCrop[i];
          const t = clamp((fg - lowCut) / span, 0, 1);
          rawFgAlpha[i] = t * t * (3 - 2 * t);
        }
      }
      const smoothAlpha = blurFloatMask(rawFgAlpha, TARGET_W, TARGET_H, 1);
      const outImg = finalCtx.getImageData(0, 0, TARGET_W, TARGET_H);
      const d = outImg.data;
      for (let i = 0, p = 0; i < smoothAlpha.length; i++, p += 4) {
        const a = faceConfCrop[i] > 0.28 || (cropCat[i] === 4 && bgConfCrop[i] < 0.50) ? 1.0 : smoothAlpha[i];
        if (a <= 0.05) {
          d[p] = 255; d[p + 1] = 255; d[p + 2] = 255; d[p + 3] = 255;
        } else if (a < 0.995) {
          // Slight power curve cleans semi-transparent wall fringe around curly hair cleanly to white
          const effA = cropCat[i] === 0 ? a * a * 0.65 + a * 0.35 : a * a * 0.35 + a * 0.65;
          d[p] = Math.round(d[p] * effA + 255 * (1 - effA));
          d[p + 1] = Math.round(d[p + 1] * effA + 255 * (1 - effA));
          d[p + 2] = Math.round(d[p + 2] * effA + 255 * (1 - effA));
          d[p + 3] = 255;
        }
      }
      finalCtx.putImageData(outImg, 0, 0);
    }

    // Step F: Encode Verified Baseline JPEG (457 DPI, crisp KB sweet spot <= 198 KB)
    const exportResult = await encodeVerifiedJpeg(finalCanvas, {
      dpi: DIGITAL_DPI,
      minKB: 105,
      hardMinKB: 35,
      maxKB: 192,
      hardMaxKB: 240,
      idealKB: 148,
      expectedWidth: TARGET_W,
      expectedHeight: TARGET_H,
      filename,
    });

    // Step G: FULL CLOSED-LOOP RE-AUDIT OF ALL 19 RULES ON THE ACTUAL FINAL COMPRESSED 630×810 JPEG BLOB!
    const verifyBmp = await createImageBitmap(exportResult.blob);
    const verifyCanvas = document.createElement('canvas');
    verifyCanvas.width = verifyBmp.width;
    verifyCanvas.height = verifyBmp.height;
    const vCtx = verifyCanvas.getContext('2d', { willReadFrequently: true });
    vCtx.drawImage(verifyBmp, 0, 0);
    verifyBmp.close();

    const finalAudit = this.evaluateCanvas(verifyCanvas, {
      fileMeta: {
        width: exportResult.forensic.width,
        height: exportResult.forensic.height,
        kb: exportResult.forensic.kb,
        baselineOk: exportResult.forensic.isBaselineSof0 && !exportResult.forensic.isProgressiveSof2 && exportResult.forensic.validSoi && exportResult.forensic.validEoi,
        chOk: exportResult.forensic.components === 3,
        orientOk: !exportResult.forensic.hasExifApp1,
        format: 'JPEG',
      },
      srcResOk,
      sourceMonochrome: origMono.isMonochrome,
      sourceCrownClipped,
      cropOutOfBounds,
      strictExportBg: true,
    });

    const failedRuleCodes = finalAudit.ruleChecks.filter((c) => !c.passed).map((c) => c.code);
    const failedBinaryCodes = exportResult.binaryChecks.filter((c) => !c.passed).map((c) => c.code);
    const allFailedCodes = [...new Set([...failedRuleCodes, ...failedBinaryCodes])];
    const fixableFailedCodes = finalAudit.ruleChecks.filter((c) => !c.passed && c.fixable).map((c) => c.code);
    const unfixableFailedCodes = allFailedCodes.filter((c) => !fixableFailedCodes.includes(c));
    const passed = allFailedCodes.length === 0;

    return {
      mode: 'prepare',
      passed,
      status: passed ? 'PASS' : 'FAIL',
      failedCodes: allFailedCodes,
      fixableFailedCodes,
      unfixableFailedCodes,
      ruleChecks: finalAudit.ruleChecks,
      binaryChecks: exportResult.binaryChecks,
      metrics: {
        ...finalAudit.metrics,
        dpi: exportResult.forensic.xDpi,
      },
      guides: finalAudit.guides,
      rawDiagnosis,
      exportResult: passed ? exportResult : null,
      rawCropCanvas,
      finalCanvas,
      adjustments: adj,
    };
  }

  async buildPrintSheet4x6(photoCanvas, baseName = 'passport_photo') {
    const sheet = document.createElement('canvas');
    sheet.width = PRINT_W;
    sheet.height = PRINT_H;
    const ctx = sheet.getContext('2d');
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, PRINT_W, PRINT_H);

    const tileW = 413, tileH = 531, cols = 3, rows = 2, gapX = 56, gapY = 48;
    const startX = Math.round((PRINT_W - (cols * tileW + (cols - 1) * gapX)) / 2);
    const startY = Math.round((PRINT_H - (rows * tileH + (rows - 1) * gapY)) / 2);

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const x = startX + c * (tileW + gapX);
        const y = startY + r * (tileH + gapY);
        ctx.drawImage(photoCanvas, 0, 0, photoCanvas.width, photoCanvas.height, x, y, tileW, tileH);

        ctx.strokeStyle = '#CBD5E1';
        ctx.lineWidth = 1;
        ctx.strokeRect(x - 0.5, y - 0.5, tileW + 1, tileH + 1);

        ctx.strokeStyle = '#64748B';
        ctx.lineWidth = 1.5;
        const m = 12, o = 6;
        ctx.beginPath();
        ctx.moveTo(x - o - m, y); ctx.lineTo(x - o, y);
        ctx.moveTo(x, y - o - m); ctx.lineTo(x, y - o);
        ctx.moveTo(x + tileW + o, y); ctx.lineTo(x + tileW + o + m, y);
        ctx.moveTo(x + tileW, y - o - m); ctx.lineTo(x + tileW, y - o);
        ctx.moveTo(x - o - m, y + tileH); ctx.lineTo(x - o, y + tileH);
        ctx.moveTo(x, y + tileH + o); ctx.lineTo(x, y + tileH + o + m);
        ctx.moveTo(x + tileW + o, y + tileH); ctx.lineTo(x + tileW + o + m, y + tileH);
        ctx.moveTo(x + tileW, y + tileH + o); ctx.lineTo(x + tileW, y + tileH + o + m);
        ctx.stroke();
      }
    }

    ctx.fillStyle = '#94A3B8';
    ctx.font = '500 18px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('4×6 in (300 DPI) · Print at 100% / Actual Size (No Scaling) · 6 × India Passport 35×45 mm', PRINT_W / 2, PRINT_H - 14);

    const outName = `${baseName.replace(/\.jpg$/i, '')}_4x6_sheet.jpg`;
    const encoded = await encodeVerifiedJpeg(sheet, {
      dpi: 300,
      minKB: 120,
      hardMinKB: 50,
      maxKB: 1500,
      hardMaxKB: 3500,
      idealKB: 420,
      expectedWidth: PRINT_W,
      expectedHeight: PRINT_H,
      filename: outName,
    });
    return { canvas: sheet, encoded };
  }

  /**
   * Robust Signature Formatter (600×200 3:1 GPSP 2.0, 10–95 KB):
   * - Full-range responsive paper whitening cutoff with smooth 28-level anti-aliased transition
   * - 0.5th/99.5th percentile ink bounding box so isolated dust specks never shrink the signature
   * - Targets 10–95 KB baseline JPEG (never drops below 10 KB portal floor)
   */
  async formatSignature(file, { inkThreshold = 190, contrastBoost = 1.35, filename = 'signature.jpg' } = {}) {
    const { canvas: src } = await this.decodeUploadedFile(file);
    const w = src.width, h = src.height;
    const ctx = src.getContext('2d', { willReadFrequently: true });
    const img = ctx.getImageData(0, 0, w, h);
    const d = img.data;

    // Respect the full slider range (110..240) directly while guarding extreme dark paper
    const cutoff = clamp(Number(inkThreshold) || 190, 90, 248);
    const feather = 28;
    const inkCoreCutoff = Math.max(20, cutoff - feather);
    const invBoost = 1 / clamp(Number(contrastBoost) || 1.35, 1.0, 2.5);

    const inkXs = [];
    const inkYs = [];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const p = (y * w + x) * 4;
        const r = d[p], g = d[p + 1], b = d[p + 2];
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        if (lum < cutoff) {
          // Track core ink pixels for tight bounding box
          if (lum < cutoff - 8) {
            inkXs.push(x);
            inkYs.push(y);
          }
          // Smooth anti-aliased ink blend (eliminates jagged 1-bit stair-stepping)
          const t = clamp((cutoff - lum) / feather, 0, 1);
          const inkAlpha = t * t * (3 - 2 * t);
          const dr = clamp(r * invBoost, 0, 255);
          const dg = clamp(g * invBoost, 0, 255);
          const db = clamp(b * invBoost, 0, 255);
          d[p] = Math.round(dr * inkAlpha + 255 * (1 - inkAlpha));
          d[p + 1] = Math.round(dg * inkAlpha + 255 * (1 - inkAlpha));
          d[p + 2] = Math.round(db * inkAlpha + 255 * (1 - inkAlpha));
        } else {
          d[p] = 255; d[p + 1] = 255; d[p + 2] = 255;
        }
        d[p + 3] = 255;
      }
    }
    void inkCoreCutoff;
    ctx.putImageData(img, 0, 0);
    if (inkXs.length < 40) {
      return { passed: false, error: 'Could not detect clear signature ink on white paper. Try raising Paper Whitening Cutoff.' };
    }

    // 0.5th/99.5th percentile bounds ignore isolated dust specks near borders
    const minX = Math.max(0, Math.floor(percentile(inkXs, 0.5)) - 6);
    const maxX = Math.min(w - 1, Math.ceil(percentile(inkXs, 99.5)) + 6);
    const minY = Math.max(0, Math.floor(percentile(inkYs, 0.5)) - 6);
    const maxY = Math.min(h - 1, Math.ceil(percentile(inkYs, 99.5)) + 6);
    if (maxX <= minX || maxY <= minY) {
      return { passed: false, error: 'Signature ink area was too small.' };
    }

    const inkW = maxX - minX + 1, inkH = maxY - minY + 1;
    const outW = 600, outH = 200;
    const outCanvas = document.createElement('canvas');
    outCanvas.width = outW; outCanvas.height = outH;
    const octx = outCanvas.getContext('2d');
    octx.fillStyle = '#FFFFFF';
    octx.fillRect(0, 0, outW, outH);
    const scale = Math.min((outW * 0.86) / inkW, (outH * 0.80) / inkH);
    const dw = Math.round(inkW * scale), dh = Math.round(inkH * scale);
    octx.imageSmoothingEnabled = true;
    octx.imageSmoothingQuality = 'high';
    octx.drawImage(src, minX, minY, inkW, inkH, Math.round((outW - dw) / 2), Math.round((outH - dh) / 2), dw, dh);

    const encoded = await encodeVerifiedJpeg(outCanvas, {
      dpi: 300,
      minKB: 16,
      hardMinKB: 10,
      maxKB: 85,
      hardMaxKB: 95,
      idealKB: 36,
      expectedWidth: outW,
      expectedHeight: outH,
      filename,
    });
    return {
      passed: encoded.allBinaryPassed,
      error: encoded.allBinaryPassed ? null : `Formatted signature (${encoded.forensic.kb.toFixed(1)} KB) fell outside the 10–95 KB JPEG window.`,
      canvas: outCanvas,
      encoded,
    };
  }
}
