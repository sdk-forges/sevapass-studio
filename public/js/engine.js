/**
 * SevaPass Studio v2 — 100% Client-Side 19-Rule Passport Seva (GPSP 2.0) Engine
 *
 * Implements 1-to-1 verification against all 19 official India Passport Seva rules,
 * deterministic photographic Auto-Fix + manual adjustments for all 14 fixable rules
 * (zero generative AI), and closed-loop post-export raw-byte JPEG verification.
 */

import { FilesetResolver, FaceLandmarker, ImageSegmenter } from '/vendor/mediapipe/vision_bundle.mjs';
import { encodeVerifiedJpeg } from './jpeg-forensic.js';

export const TARGET_W = 630;
export const TARGET_H = 810;
export const DIGITAL_DPI = 457;
export const PRINT_W = 1800;
export const PRINT_H = 1200;

export const DEFAULT_ADJUSTMENTS = {
  cleanBackground: true,
  edgeTightness: 50,      // 0..100 (maps background cutoff smoothly)
  rotateDeg: 0,           // -14..+14 degrees
  zoomAdjust: 1.0,        // 0.85..1.15
  nudgeX: 0.0,            // -0.08..+0.08
  nudgeY: 0.0,            // -0.06..+0.06
  exposure: 0,            // -40..+60 (gamma exposure)
  shadowFill: 0,          // -60..+60 (+ lifts left side, - lifts right side)
  contrast: 0,            // -30..+60 (dynamic range stretch)
  warmth: 0,              // -50..+50 (manual temperature)
  wbGains: null,          // optional deterministic [rGain, gGain, bGain] from Auto White-Balance
  highlightRecovery: 0,   // 0..100 (tames specular hot spots on face)
  fixRedEyes: false,      // boolean (neutralizes red pupils inside iris landmarks)
};

export const FIXABLE_CODES = new Set([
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
    name: 'Minimum Resolution',
    fixable: false,
    fix: 'Use an original full-resolution camera photo (not a tiny thumbnail). Output is locked to 630×810 color JPEG ≤250 KB.',
  },
  IMAGE_RATIO: {
    name: 'Image Ratio',
    fixable: true,
    fix: 'Auto-reframe converts any 1:1, 4:3, or 16:9 image to exact 7:9 (630×810) without stretching.',
  },
  FACE_LENGTH_RATIO: {
    name: 'Face Length Ratio',
    fixable: true,
    fix: 'Click Auto-Fix or adjust Zoom so full head (top of hair to chin) fills 80–85% of frame height.',
  },
  FACE_WIDTH_RATIO: {
    name: 'Face Width Ratio',
    fixable: true,
    fix: 'Click Auto-Fix or zoom out slightly (or retake from 1.5 m away if taken too close).',
  },
  HORIZONTAL_POSITION: {
    name: 'Horizontal Position',
    fixable: true,
    fix: 'Click Auto-Fix or adjust Horizontal Pan to center your face in the frame.',
  },
  VERTICAL_POSITION: {
    name: 'Vertical Position',
    fixable: true,
    fix: 'Click Auto-Fix or adjust Vertical Headroom so eyes and crown sit inside the biometric zone.',
  },
  NON_UNIFORM_BG: {
    name: 'Non Uniform Background',
    fixable: true,
    fix: 'Enable Pure White Background (#FFFFFF) or raise Hair Edge Tightness to remove wall shadows/patterns.',
  },
  TILTED_FACE: {
    name: 'Tilted Face',
    fixable: true,
    fix: 'Click Fix (Auto-Level) or use the Rotate slider to level your eyes horizontally.',
  },
  BAD_EXPOSURE: {
    name: 'Bad Exposure',
    fixable: true,
    fix: 'Click Fix (Auto-Exposure) or adjust the Exposure slider for natural, balanced skin brightness.',
  },
  BAD_LIGHTING: {
    name: 'Bad Lighting',
    fixable: true,
    fix: 'Click Fix (Balance Lighting) or adjust Side Shadow Fill to even out left and right cheek lighting.',
  },
  LOW_DYNAMIC: {
    name: 'Low Dynamic',
    fixable: true,
    fix: 'Click Fix (Auto-Contrast) or raise the Contrast slider to restore crisp tonal separation.',
  },
  UNNATURAL_COLOR: {
    name: 'Unnatural Color',
    fixable: true,
    fix: 'Click Fix (Auto White-Balance) or adjust Color Warmth to remove yellow/blue room light casts.',
  },
  HOT_SPOTS: {
    name: 'Hot Spots',
    fixable: true,
    fix: 'Click Fix (Highlight Recovery) to soften forehead/cheek glare, or retake without flash.',
  },
  RED_EYES: {
    name: 'Red Eyes',
    fixable: true,
    fix: 'Click Fix (Red-Eye Neutralizer) to clear flash red-eye inside pupils.',
  },
  MOUTH_OPEN: {
    name: 'Mouth Open',
    fixable: false,
    fix: 'Retake Required: keep lips firmly closed with a relaxed neutral expression (no smiling or teeth).',
  },
  EYE_CLOSED: {
    name: 'Eye Closed',
    fixable: false,
    fix: 'Retake Required: keep both eyes fully open looking directly at the camera.',
  },
  NON_FRONTAL: {
    name: 'Non Frontal',
    fixable: false,
    fix: 'Retake Required: face the camera squarely without turning your head or looking away.',
  },
  GLASSES_REFLECTION: {
    name: 'Glasses Reflection',
    fixable: false,
    fix: 'Retake Required: remove all eyeglasses (including clear/anti-glare frames) per ICAO rules.',
  },
  BLURRED: {
    name: 'Blurred',
    fixable: false,
    fix: 'Retake Required: clean lens, use rear camera in good light, tap face to focus, and hold steady.',
  },
  NO_FACE_DETECTED: {
    name: 'Single Face Present',
    fixable: false,
    fix: 'Retake Required: upload a clear front-facing portrait of one person.',
  },
  MULTIPLE_FACES: {
    name: 'Single Face Present',
    fixable: false,
    fix: 'Retake Required: passport photos must show only the applicant (never a group photo).',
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

function detectGlasses(rgba, gray, w, h, lms) {
  const pt = (idx) => [lms[idx].x * w, lms[idx].y * h];
  const leOut = pt(33), leIn = pt(133), reIn = pt(362), reOut = pt(263);
  const bridgePt = pt(168), foreheadPt = pt(10), noseMid = pt(6);

  const ipd =
    0.5 *
    (Math.hypot(reIn[0] - leIn[0], reIn[1] - leIn[1]) +
      Math.hypot(reOut[0] - leOut[0], reOut[1] - leOut[1]));
  if (ipd < 10) return { bridgeGrad: 0, bridgeDarkDrop: 0, rimGrad: 0, glareRatio: 0, score: 0 };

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

function detectRedEyes(rgba, w, h, lms, ipdPx) {
  if (lms.length <= 473) return 0;
  const r = Math.max(4, Math.round(ipdPx * 0.085));
  let maxFrac = 0;
  for (const idx of [468, 473]) {
    const cx = Math.round(lms[idx].x * w);
    const cy = Math.round(lms[idx].y * h);
    const x0 = Math.max(0, cx - r), x1 = Math.min(w - 1, cx + r);
    const y0 = Math.max(0, cy - r), y1 = Math.min(h - 1, cy + r);
    let redCnt = 0, total = 0;
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const p = (y * w + x) * 4;
        const R = rgba[p], G = rgba[p + 1], B = rgba[p + 2];
        const gbAvg = 0.5 * (G + B);
        if (R > 125 && R > 1.7 * (gbAvg + 1) && R - Math.max(G, B) > 45) redCnt++;
        total++;
      }
    }
    if (total > 0) maxFrac = Math.max(maxFrac, redCnt / total);
  }
  return Number(maxFrac.toFixed(4));
}

/**
 * Contrast-normalized sharpness metric (separates real focus blur from low contrast/dimness).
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
  const rawGray = rgbToGrayFloat(data, normW, normH);

  // Normalize ROI contrast to std=42 so dim/hazy sharp photos are not falsely flagged as BLURRED
  let sum = 0, sqSum = 0;
  for (let i = 0; i < rawGray.length; i++) {
    sum += rawGray[i];
    sqSum += rawGray[i] * rawGray[i];
  }
  const mean = sum / rawGray.length;
  const std = Math.sqrt(Math.max(0, sqSum / rawGray.length - mean * mean));
  const gray = new Float32Array(rawGray.length);
  if (std > 3.0) {
    const k = 42.0 / std;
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
 * Rotate a canvas cleanly around its center without dark corner triangles.
 */
function rotateCanvasClean(srcCanvas, angleDeg) {
  if (Math.abs(angleDeg) < 0.05) return srcCanvas;
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const out = document.createElement('canvas');
  out.width = w;
  out.height = h;
  const ctx = out.getContext('2d', { willReadFrequently: true });

  // Sample average top border color for clean edge fill (white-matted later anyway)
  const sctx = srcCanvas.getContext('2d', { willReadFrequently: true });
  const topRow = sctx.getImageData(0, 0, w, 1).data;
  let r = 0, g = 0, b = 0;
  for (let i = 0; i < topRow.length; i += 4) {
    r += topRow[i]; g += topRow[i + 1]; b += topRow[i + 2];
  }
  const n = w;
  ctx.fillStyle = `rgb(${Math.round(r / n)}, ${Math.round(g / n)}, ${Math.round(b / n)})`;
  ctx.fillRect(0, 0, w, h);

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.translate(w / 2, h / 2);
  ctx.rotate((angleDeg * Math.PI) / 180);
  // Slight scale-up (1 + |sin(theta)| * 0.4) keeps bottom shoulders filled cleanly
  const rad = Math.abs((angleDeg * Math.PI) / 180);
  const scaleUp = 1 + Math.sin(rad) * 0.35;
  ctx.scale(scaleUp, scaleUp);
  ctx.drawImage(srcCanvas, -w / 2, -h / 2);
  return out;
}

/**
 * Apply deterministic, non-generative photographic tone & color adjustments strictly to the canvas:
 *   - White-balance gains + manual warmth
 *   - Smooth gamma exposure
 *   - Left/right bounce-reflector shadow fill along nose axis
 *   - Dynamic range contrast stretch
 *   - Face specular highlight recovery (tames forehead/nose hot spots)
 *   - Targeted pupil red-eye neutralizer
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
    const t = adj.warmth / 100; // -0.5..+0.5
    rGain *= 1 + t * 0.36;
    bGain *= 1 - t * 0.42;
  }

  // 2. Smooth photographic gamma LUT for exposure
  // exposure > 0 brightens (gamma < 1), exposure < 0 darkens (gamma > 1)
  const gamma = Math.pow(2, -adj.exposure / 42);
  const gammaLut = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    gammaLut[i] = 255 * Math.pow(i / 255, gamma);
  }

  // 3. Contrast stretch factor around mid-point (132)
  const contrastFactor = adj.contrast >= 0 ? 1 + (adj.contrast / 100) * 2.1 : 1 + (adj.contrast / 100) * 0.7;

  // 4. Horizontal shadow-fill reflector curve centered on nose axis
  const useShadowFill = Math.abs(adj.shadowFill) > 0.5;
  const noseX = hints?.noseX ?? w * 0.5;
  const faceW = Math.max(40, hints?.faceW ?? w * 0.35);
  // Precompute per-column fill multiplier
  const colFill = new Float32Array(w);
  if (useShadowFill) {
    const strength = Math.abs(adj.shadowFill) / 60; // 0..1 -> up to ~1.75x lift on darker side
    const liftLeft = adj.shadowFill > 0;
    for (let x = 0; x < w; x++) {
      // Smooth sigmoid across nose bridge (width ~0.26 * faceW)
      const dx = (x - noseX) / (faceW * 0.26);
      const sideWeight = liftLeft ? 1 / (1 + Math.exp(dx)) : 1 / (1 + Math.exp(-dx));
      colFill[x] = 1 + sideWeight * strength * 0.72;
    }
  } else {
    colFill.fill(1.0);
  }

  // 5. Highlight recovery (tames bright specular hot spots on skin)
  const hiStrength = clamp(adj.highlightRecovery / 100, 0, 1);
  const skinTargetR = hints?.skinRefRgb?.[0] ?? 172;
  const skinTargetG = hints?.skinRefRgb?.[1] ?? 138;
  const skinTargetB = hints?.skinRefRgb?.[2] ?? 110;
  const faceBounds = hints?.faceBounds ?? null;

  for (let y = 0; y < h; y++) {
    const rowOff = y * w;
    const inFaceY = faceBounds ? y >= faceBounds.y0 && y <= faceBounds.y1 : true;
    for (let x = 0; x < w; x++) {
      const p = (rowOff + x) * 4;
      let R = d[p];
      let G = d[p + 1];
      let B = d[p + 2];

      // White balance
      R = clamp(R * rGain, 0, 255);
      G = clamp(G * gGain, 0, 255);
      B = clamp(B * bGain, 0, 255);

      // Smooth gamma exposure
      if (Math.abs(adj.exposure) > 0.5) {
        R = gammaLut[Math.round(R)];
        G = gammaLut[Math.round(G)];
        B = gammaLut[Math.round(B)];
      }

      // Bounce-reflector horizontal shadow fill (gentle highlight-preserving lift: lifts shadows without blowing out bright areas)
      if (useShadowFill) {
        const mult = colFill[x];
        if (mult > 1.001) {
          const lum = 0.299 * R + 0.587 * G + 0.114 * B;
          // Roll off lift above lum 195 so highlights & white background stay natural
          const protect = clamp((240 - lum) / 110, 0, 1);
          const eff = 1 + (mult - 1) * protect;
          R = clamp(R * eff, 0, 255);
          G = clamp(G * eff, 0, 255);
          B = clamp(B * eff, 0, 255);
        }
      }

      // Contrast (dynamic range) stretch
      if (Math.abs(adj.contrast) > 0.5) {
        const pivot = 132;
        R = clamp(pivot + (R - pivot) * contrastFactor, 0, 255);
        G = clamp(pivot + (G - pivot) * contrastFactor, 0, 255);
        B = clamp(pivot + (B - pivot) * contrastFactor, 0, 255);
      }

      // Highlight recovery for specular hot spots inside face bounds
      if (hiStrength > 0.01 && inFaceY && (!faceBounds || (x >= faceBounds.x0 && x <= faceBounds.x1))) {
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
    const pr = Math.max(5, Math.round((hints.ipdPx || 60) * 0.105));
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

  async decodeUprightCanvas(file) {
    const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' });
    try {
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
   * Compute deterministic Auto-Fix adjustments from a failed analysis result.
   * Can target ALL fixable failures or a single specific ruleCode.
   */
  computeAutoFix(lastResult, currentAdj, targetCode = null) {
    const next = { ...DEFAULT_ADJUSTMENTS, ...currentAdj };
    if (!lastResult || !lastResult.metrics) return next;
    const m = lastResult.metrics;
    const failed = new Set(lastResult.failedCodes || []);
    const shouldFix = (code) => (targetCode ? targetCode === code : failed.has(code));

    // 1. Tilted Face (auto-level horizon)
    if (shouldFix('TILTED_FACE') && Math.abs(m.eyeRollDeg) <= 14.0) {
      next.rotateDeg = Number(clamp((currentAdj.rotateDeg || 0) - m.eyeRollDeg, -14, 14).toFixed(1));
    }

    // 2. Unnatural Color (auto white-balance targeting natural daylight skin ratios R/G~1.24, R/B~1.68)
    if (shouldFix('UNNATURAL_COLOR') && m.skinMeanRgb) {
      const [sr, sg, sb] = m.skinMeanRgb;
      const prevGains = currentAdj.wbGains || [1, 1, 1];
      // Desired ratios relative to G: R/G = 1.24, B/G = 0.74 (so R/B = 1.675, G/B = 1.35)
      const targetR = sg * 1.24;
      const targetB = sg * 0.74;
      let rg = clamp(targetR / Math.max(1, sr), 0.65, 1.85);
      let gg = 1.0;
      let bg = clamp(targetB / Math.max(1, sb), 0.65, 2.35);
      // Normalize gains to preserve overall luminance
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

    // 3. Bad Exposure (smooth gamma lift/drop targeting skinMeanL ~ 132)
    if (shouldFix('BAD_EXPOSURE')) {
      const targetL = 134;
      const curL = Math.max(18, m.skinMeanL || 128);
      // Since gamma = 2^(-exp/42) and (curL/255)^gamma = targetL/255:
      const reqGamma = Math.log(targetL / 255) / Math.log(curL / 255);
      const deltaExp = -42 * Math.log2(clamp(reqGamma, 0.35, 2.2));
      next.exposure = Math.round(clamp((currentAdj.exposure || 0) + deltaExp, -40, 60));
    }

    // 4. Bad Lighting (bounce-reflector fill on darker cheek)
    if (shouldFix('BAD_LIGHTING') && m.leftCheek && m.rightCheek) {
      const leftDarker = m.leftCheek < m.rightCheek;
      const ratio = Math.max(m.leftCheek, m.rightCheek) / Math.max(15, Math.min(m.leftCheek, m.rightCheek));
      // Solve 1 + strength * 0.72 ≈ ratio -> strength = (ratio - 1) / 0.72
      const delta = clamp(((ratio - 1) / 0.68) * 60, 12, 58);
      next.shadowFill = Math.round(clamp((currentAdj.shadowFill || 0) + (leftDarker ? delta : -delta), -60, 60));
    }

    // 5. Low Dynamic (stretch contrast into healthy fgRange >= 135)
    if (shouldFix('LOW_DYNAMIC')) {
      const curRange = Math.max(20, m.fgRange || 80);
      const neededMult = clamp(148 / curRange, 1.25, 2.2);
      const deltaContrast = ((neededMult - 1) / 2.1) * 100;
      next.contrast = Math.round(clamp((currentAdj.contrast || 0) + deltaContrast, -30, 60));
    }

    // 6. Hot Spots (smooth highlight recovery)
    if (shouldFix('HOT_SPOTS')) {
      next.highlightRecovery = Math.max(currentAdj.highlightRecovery || 0, 88);
    }

    // 7. Red Eyes (targeted iris pupil neutralizer)
    if (shouldFix('RED_EYES')) {
      next.fixRedEyes = true;
    }

    // 8. Non Uniform Background
    if (shouldFix('NON_UNIFORM_BG')) {
      next.cleanBackground = true;
      next.edgeTightness = Math.max(currentAdj.edgeTightness ?? 50, 62);
    }

    // 9. Framing / Ratio / Position rules -> reset cleanly to ICAO Auto-Center
    if (
      shouldFix('FACE_LENGTH_RATIO') ||
      shouldFix('FACE_WIDTH_RATIO') ||
      shouldFix('HORIZONTAL_POSITION') ||
      shouldFix('VERTICAL_POSITION') ||
      shouldFix('IMAGE_RATIO')
    ) {
      next.zoomAdjust = 1.0;
      next.nudgeX = 0.0;
      next.nudgeY = 0.0;
    }

    return next;
  }

  /**
   * Full deterministic 19-rule Passport Seva pipeline.
   */
  async processPhoto(sourceCanvas, options = {}) {
    const adj = { ...DEFAULT_ADJUSTMENTS, ...options };
    const filename = options.filename || 'passport_photo.jpg';

    // Step A: Apply rotation first if requested (straightens horizon before landmarks/crop)
    let workCanvas = Math.abs(adj.rotateDeg) >= 0.05 ? rotateCanvasClean(sourceCanvas, adj.rotateDeg) : sourceCanvas;

    // Quick geometry hint pass if shadowFill / highlightRecovery / fixRedEyes need nose/face/iris coordinates
    let preHints = null;
    if (Math.abs(adj.shadowFill) > 0.5 || adj.highlightRecovery > 0.5 || adj.fixRedEyes) {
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
        // Sample clean cheek skin RGB reference (away from forehead hot spot)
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
        preHints = {
          noseX: pl[1].x * pw,
          faceW: x1 - x0,
          ipdPx: Math.hypot(reX - leX, reY - leY),
          faceBounds: { x0: Math.max(0, x0), y0: Math.max(0, y0 - (y1 - y0) * 0.12), x1: Math.min(pw, x1), y1: Math.min(ph, y1) },
          skinRefRgb: [(c1[0] + c2[0]) * 0.5, (c1[1] + c2[1]) * 0.5, (c1[2] + c2[2]) * 0.5],
          irisCenters: pl.length > 473 ? [[pl[468].x * pw, pl[468].y * ph], [pl[473].x * pw, pl[473].y * ph]] : [],
        };
      }
    }

    // Step B: Apply deterministic non-generative photographic adjustments
    workCanvas = applyPhotographicAdjustments(workCanvas, adj, preHints);

    const w = workCanvas.width;
    const h = workCanvas.height;
    const ctx = workCanvas.getContext('2d', { willReadFrequently: true });
    const rgba = ctx.getImageData(0, 0, w, h).data;
    const gray = rgbToGrayFloat(rgba, w, h);

    // Step C: Detect Face & Landmarks on adjusted source
    const faceRes = this.faceLandmarker.detect(workCanvas);
    const numFaces = faceRes.faceLandmarks ? faceRes.faceLandmarks.length : 0;

    if (numFaces !== 1) {
      const code = numFaces === 0 ? 'NO_FACE_DETECTED' : 'MULTIPLE_FACES';
      return {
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
        exportResult: null,
        rawCropCanvas: null,
        finalCanvas: null,
        guides: null,
        adjustments: adj,
      };
    }

    const lms = faceRes.faceLandmarks[0];
    const bs = {};
    for (const c of faceRes.faceBlendshapes[0].categories) bs[c.categoryName] = c.score;
    const mat = faceRes.facialTransformationMatrixes[0].data;

    const seg = this.runSegmentation(workCanvas);
    const catMask = resampleCategoryNearest(seg.catCopy, seg.cw, seg.ch, w, h);

    let faceMinX = Infinity, faceMaxX = -Infinity, faceMinY = Infinity, faceMaxY = -Infinity;
    for (const lm of lms) {
      const px = lm.x * w, py = lm.y * h;
      if (px < faceMinX) faceMinX = px; if (px > faceMaxX) faceMaxX = px;
      if (py < faceMinY) faceMinY = py; if (py > faceMaxY) faceMaxY = py;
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
      if (rowCnt >= minRowPx) { crownY = y; break; }
    }
    const headHPx = Math.max(1, chinY - crownY);

    // --- Evaluate Source Rules (all 19 official Passport Seva rules) ---
    const ruleChecks = [];
    const addRule = (code, passed, measured, expected) => {
      ruleChecks.push({
        code,
        label: RULE_META[code]?.name || code,
        fixable: Boolean(RULE_META[code]?.fixable),
        passed,
        measured,
        expected,
      });
    };

    // 1. Minimum Resolution (source floor: allows 600x600 pharmacy photos, blocks tiny 240x320 upscale traps)
    const neededCropH = headHPx / 0.8;
    const neededCropW = neededCropH * (TARGET_W / TARGET_H);
    const srcResOk = neededCropH >= 380 && neededCropW >= 295 && Math.min(w, h) >= 420;

    // 8. Tilted Face
    addRule('TILTED_FACE', Math.abs(eyeRollDeg) <= 3.0, `${eyeRollDeg >= 0 ? '+' : ''}${eyeRollDeg.toFixed(2)}°`, 'Within ±3.0°');

    // 17. Non Frontal
    addRule('NON_FRONTAL', Math.abs(yawDeg) <= 7.0 && Math.abs(pitchDeg) <= 8.0, `Yaw ${yawDeg.toFixed(1)}° · Pitch ${pitchDeg.toFixed(1)}°`, 'Yaw ±7° · Pitch ±8°');

    // 16. Eye Closed
    const blinkL = bs.eyeBlinkLeft ?? 0, blinkR = bs.eyeBlinkRight ?? 0;
    const earL = eyeAspectRatio(lms, w, h, true), earR = eyeAspectRatio(lms, w, h, false);
    addRule('EYE_CLOSED', blinkL <= 0.45 && blinkR <= 0.45 && Math.min(earL, earR) >= 0.16, `EAR ${Math.min(earL, earR).toFixed(2)} · Blink ${Math.max(blinkL, blinkR).toFixed(2)}`, 'Both eyes open');

    // 15. Mouth Open
    const jawOpen = bs.jawOpen ?? 0;
    const smileAvg = 0.5 * ((bs.mouthSmileLeft ?? 0) + (bs.mouthSmileRight ?? 0));
    const lipGapNorm = (Math.abs(lms[14].y - lms[13].y) * h) / Math.max(1, ipdPx);
    addRule('MOUTH_OPEN', jawOpen <= 0.12 && lipGapNorm <= 0.085 && smileAvg <= 0.35, `Jaw ${jawOpen.toFixed(2)} · Smile ${smileAvg.toFixed(2)}`, 'Closed & neutral');

    // 18. Glasses Reflection
    const glasses = detectGlasses(rgba, gray, w, h, lms);
    addRule('GLASSES_REFLECTION', glasses.score < 0.45, glasses.score < 0.45 ? 'No glasses' : `Detected (${glasses.score.toFixed(2)})`, 'No glasses allowed');

    // 14. Red Eyes
    const redEyeFrac = detectRedEyes(rgba, w, h, lms, ipdPx);
    addRule('RED_EYES', redEyeFrac <= 0.06, `${(redEyeFrac * 100).toFixed(1)}% red pupil`, '≤ 6.0%');

    // 19. Blurred (contrast-normalized sharpness)
    const fx0 = clamp(Math.floor(faceMinX), 0, w - 16);
    const fy0 = clamp(Math.floor(eyeMidY - ipdPx * 0.45), 0, h - 16);
    const fx1 = clamp(Math.ceil(faceMaxX), fx0 + 16, w);
    const fy1 = clamp(Math.ceil(chinY - ipdPx * 0.15), fy0 + 16, h);
    const { lapVar, tenengrad } = measureFaceSharpness(workCanvas, fx0, fy0, fx1, fy1);
    addRule('BLURRED', lapVar >= 55.0 && tenengrad >= 950.0, `Sharpness ${lapVar.toFixed(0)}`, 'Sharpness ≥ 55');

    // Skin pixel stats for Exposure, Lighting, Dynamic Range, Color, Hot Spots
    let skinSum = 0, skinSqSum = 0, skinR = 0, skinG = 0, skinB = 0;
    let skinCnt = 0, hiClip = 0, loClip = 0, hotCnt = 0;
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

    // 9. Bad Exposure
    addRule('BAD_EXPOSURE', skinMean >= 68 && skinMean <= 220 && hiFrac < 0.05 && loFrac < 0.08, `Skin L ${skinMean.toFixed(0)}/255`, 'Balanced 68–220');

    // 10. Bad Lighting (symmetric cheeks)
    const cheekPatch = (idx) => {
      const cx = Math.round(lms[idx].x * w), cy = Math.round(lms[idx].y * h);
      const r = Math.max(4, Math.round(ipdPx * 0.08));
      let s = 0, c = 0;
      for (let y = Math.max(0, cy - r); y < Math.min(h, cy + r); y++) {
        for (let x = Math.max(0, cx - r); x < Math.min(w, cx + r); x++) {
          s += gray[y * w + x]; c++;
        }
      }
      return c ? s / c : skinMean;
    };
    const leftCheek = (cheekPatch(50) + cheekPatch(101) + cheekPatch(205) + cheekPatch(118)) / 4;
    const rightCheek = (cheekPatch(280) + cheekPatch(330) + cheekPatch(425) + cheekPatch(347)) / 4;
    const lrDiff = Math.abs(leftCheek - rightCheek);
    const lrAsym = lrDiff / Math.max(1, leftCheek + rightCheek);
    addRule('BAD_LIGHTING', lrAsym <= 0.18 && lrDiff <= 52.0, `Δ${lrDiff.toFixed(0)} (${(lrAsym * 100).toFixed(1)}%)`, 'Asymmetry ≤ 18%');

    // 11. Low Dynamic
    const fgRange = fgSample.length > 50 ? percentile(fgSample, 95) - percentile(fgSample, 5) : 140;
    addRule('LOW_DYNAMIC', fgRange >= 82 && skinStd >= 14, `Range ${fgRange.toFixed(0)} · σ=${skinStd.toFixed(0)}`, 'Range ≥ 82 · σ ≥ 14');

    // 12. Unnatural Color
    const rgRatio = meanSR / Math.max(1, meanSG);
    const rbRatio = meanSR / Math.max(1, meanSB);
    const gbRatio = meanSG / Math.max(1, meanSB);
    const colorOk = rgRatio >= 1.06 && rgRatio <= 1.52 && rbRatio >= 1.15 && rbRatio <= 2.15 && gbRatio >= 1.02 && gbRatio <= 1.62;
    addRule('UNNATURAL_COLOR', colorOk, `R/G ${rgRatio.toFixed(2)} · R/B ${rbRatio.toFixed(2)}`, 'Natural daylight skin');

    // 13. Hot Spots
    addRule('HOT_SPOTS', hotFrac <= 0.012, `${(hotFrac * 100).toFixed(2)}% glare`, '≤ 1.20%');

    // Step D: Exact 630x810 Auto-Crop (handles 1:1, 4:3, 16:9, 3:4 cleanly without stretching!)
    const targetHeadRatio = clamp(0.812 * adj.zoomAdjust, 0.72, 0.88);
    let cropH = headHPx / targetHeadRatio;
    let cropW = cropH * (TARGET_W / TARGET_H);
    let cropTop = crownY - cropH * (0.05 + adj.nudgeY);
    const centerX = 0.5 * eyeMidX + 0.5 * (0.5 * (faceMinX + faceMaxX));
    let cropLeft = centerX - cropW * (0.5 - adj.nudgeX);

    if (cropTop + cropH > h) {
      const overflow = cropTop + cropH - h;
      const maxUpShift = Math.max(0, crownY - cropTop - cropH * 0.025);
      cropTop -= Math.min(overflow, maxUpShift);
    }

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

    // Step E: Second-Pass High-Res Multiclass Pure White Background Matting (0% face alteration!)
    const finalCanvas = document.createElement('canvas');
    finalCanvas.width = TARGET_W;
    finalCanvas.height = TARGET_H;
    const finalCtx = finalCanvas.getContext('2d', { willReadFrequently: true });
    finalCtx.drawImage(rawCropCanvas, 0, 0);

    if (adj.cleanBackground) {
      const cropSeg = this.runSegmentation(rawCropCanvas);
      const bgConfFull = resampleFloatMaskBilinear(cropSeg.bgConfCopy, cropSeg.cw, cropSeg.ch, TARGET_W, TARGET_H);
      const faceConfFull = resampleFloatMaskBilinear(cropSeg.faceConfCopy, cropSeg.cw, cropSeg.ch, TARGET_W, TARGET_H);

      // edgeTightness 0..100 maps low cutoff from 0.36 to 0.56
      const lowCut = 0.36 + (clamp(adj.edgeTightness ?? 50, 0, 100) / 100) * 0.16;
      const span = 0.30;
      const rawFgAlpha = new Float32Array(TARGET_W * TARGET_H);
      for (let i = 0; i < rawFgAlpha.length; i++) {
        if (faceConfFull[i] > 0.30) {
          rawFgAlpha[i] = 1.0;
        } else {
          const fg = 1.0 - bgConfFull[i];
          const t = clamp((fg - lowCut) / span, 0, 1);
          rawFgAlpha[i] = t * t * (3 - 2 * t);
        }
      }
      const smoothAlpha = blurFloatMask(rawFgAlpha, TARGET_W, TARGET_H, 1);
      const outImg = finalCtx.getImageData(0, 0, TARGET_W, TARGET_H);
      const d = outImg.data;
      for (let i = 0, p = 0; i < smoothAlpha.length; i++, p += 4) {
        const a = faceConfFull[i] > 0.30 ? 1.0 : smoothAlpha[i];
        if (a <= 0.03) {
          d[p] = 255; d[p + 1] = 255; d[p + 2] = 255; d[p + 3] = 255;
        } else if (a < 0.995) {
          const effA = a * a * 0.35 + a * 0.65;
          d[p] = Math.round(d[p] * effA + 255 * (1 - effA));
          d[p + 1] = Math.round(d[p + 1] * effA + 255 * (1 - effA));
          d[p + 2] = Math.round(d[p + 2] * effA + 255 * (1 - effA));
          d[p + 3] = 255;
        }
      }
      finalCtx.putImageData(outImg, 0, 0);
    }

    // Step F: Encode Verified Baseline JPEG (457 DPI, 108-192 KB)
    const exportResult = await encodeVerifiedJpeg(finalCanvas, {
      dpi: DIGITAL_DPI,
      minKB: 108,
      maxKB: 192,
      idealKB: 150,
      expectedWidth: TARGET_W,
      expectedHeight: TARGET_H,
      filename,
    });

    // Step G: Post-Export Closed-Loop Audit on ACTUAL Compressed JPEG Blob!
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

    let outHeadPct = 0, outFaceWidth = 0, outCenterOffset = 100, outEyeFromBotPct = 0;
    let outCrownY = 0, outChinY = 0, outEyeY = 0, outEyeX = TARGET_W / 2;

    if (vFace.faceLandmarks && vFace.faceLandmarks.length === 1) {
      const vl = vFace.faceLandmarks[0];
      let vx0 = Infinity, vx1 = -Infinity;
      for (const lm of vl) {
        const px = lm.x * TARGET_W;
        if (px < vx0) vx0 = px; if (px > vx1) vx1 = px;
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
        if (rc >= minPx) { outCrownY = y; break; }
      }
      outHeadPct = ((outChinY - outCrownY) / TARGET_H) * 100;
      outFaceWidth = vfw / TARGET_W;
      outCenterOffset = Math.abs(outEyeX / TARGET_W - 0.5) * 100;
      outEyeFromBotPct = ((TARGET_H - outEyeY) / TARGET_H) * 100;
    }

    // Complete remaining 7 of the 19 official rules on final compressed output!
    const dimExact = exportResult.forensic.width === TARGET_W && exportResult.forensic.height === TARGET_H;
    const sizeOk = exportResult.forensic.kb >= 100 && exportResult.forensic.kb <= 198;
    addRule(
      'MIN_RESOLUTION',
      srcResOk && dimExact && sizeOk && exportResult.forensic.components === 3,
      srcResOk ? `${exportResult.forensic.width}×${exportResult.forensic.height} · ${exportResult.forensic.kb.toFixed(1)} KB` : `Source too small (${w}×${h})`,
      '630×810 color JPG · 100–198 KB'
    );
    addRule('IMAGE_RATIO', dimExact, `${exportResult.forensic.width}:${exportResult.forensic.height} (7:9)`, 'Exact 7:9 portrait');
    addRule('FACE_LENGTH_RATIO', outHeadPct >= 76.0 && outHeadPct <= 86.0, `${outHeadPct.toFixed(1)}% of height`, '80–85% (ICAO target)');
    addRule('FACE_WIDTH_RATIO', outFaceWidth >= 0.42 && outFaceWidth <= 0.70, `${(outFaceWidth * 100).toFixed(1)}% of width`, '42–70% of width');
    addRule('HORIZONTAL_POSITION', outCenterOffset <= 3.0, `${outCenterOffset.toFixed(2)}% offset`, 'Centered ≤ 3.0%');
    addRule(
      'VERTICAL_POSITION',
      outEyeFromBotPct >= 42.0 && outEyeFromBotPct <= 62.0 && outCrownY >= 12 && outCrownY <= 95,
      `Eyes ${outEyeFromBotPct.toFixed(0)}% · Crown ${Math.round(outCrownY)}px`,
      'Eyes 42–62% · Crown 12–95px'
    );

    // 7. Non Uniform Background (+ zero hair halo)
    const bgBin = new Uint8Array(TARGET_W * TARGET_H);
    const fgBin = new Uint8Array(TARGET_W * TARGET_H);
    for (let i = 0; i < vCat.length; i++) {
      if (vCat[i] === 0) bgBin[i] = 1; else fgBin[i] = 1;
    }
    const bgEroded = morphBinary(bgBin, TARGET_W, TARGET_H, 4, false);
    let rSum = 0, gSum = 0, bSum = 0, lSum = 0, lSqSum = 0, pureCnt = 0, bgCnt = 0;
    for (let i = 0, p = 0; i < bgEroded.length; i++, p += 4) {
      if (bgEroded[i]) {
        const r = vData[p], g = vData[p + 1], b = vData[p + 2], lum = vGray[i];
        rSum += r; gSum += g; bSum += b; lSum += lum; lSqSum += lum * lum;
        if (lum >= 245) pureCnt++;
        bgCnt++;
      }
    }
    const meanR = bgCnt ? rSum / bgCnt : 0, meanG = bgCnt ? gSum / bgCnt : 0, meanB = bgCnt ? bSum / bgCnt : 0;
    const minCh = Math.min(meanR, meanG, meanB);
    const tintDelta = Math.max(meanR, meanG, meanB) - minCh;
    const meanL = bgCnt ? lSum / bgCnt : 0;
    const bgStd = bgCnt ? Math.sqrt(Math.max(0, lSqSum / bgCnt - meanL * meanL)) : 255;
    const purePct = bgCnt ? (pureCnt / bgCnt) * 100 : 0;

    const ringOuter = morphBinary(fgBin, TARGET_W, TARGET_H, 7, true);
    const ringInner = morphBinary(fgBin, TARGET_W, TARGET_H, 3, true);
    const haloVals = [];
    for (let i = 0; i < ringOuter.length; i++) {
      if (ringOuter[i] && !ringInner[i] && bgBin[i]) haloVals.push(vGray[i]);
    }
    const haloMean = haloVals.length ? haloVals.reduce((a, b) => a + b, 0) / haloVals.length : 255;
    const haloP10 = haloVals.length ? percentile(haloVals, 10) : 255;
    const bgOk = minCh >= 248 && tintDelta <= 3.5 && bgStd <= 6.0 && purePct >= 97.0 && haloMean >= 242 && haloP10 >= 225;
    addRule('NON_UNIFORM_BG', bgOk, `RGB(${Math.round(meanR)},${Math.round(meanG)},${Math.round(meanB)}) · σ=${bgStd.toFixed(1)}`, 'Pure uniform #FFFFFF');

    // Reorder rules cleanly into canonical 1..19 official order
    const ORDER = [
      'MIN_RESOLUTION', 'IMAGE_RATIO', 'FACE_LENGTH_RATIO', 'FACE_WIDTH_RATIO',
      'HORIZONTAL_POSITION', 'VERTICAL_POSITION', 'NON_UNIFORM_BG', 'TILTED_FACE',
      'BAD_EXPOSURE', 'BAD_LIGHTING', 'LOW_DYNAMIC', 'UNNATURAL_COLOR',
      'HOT_SPOTS', 'RED_EYES', 'MOUTH_OPEN', 'EYE_CLOSED',
      'NON_FRONTAL', 'GLASSES_REFLECTION', 'BLURRED',
    ];
    ruleChecks.sort((a, b) => ORDER.indexOf(a.code) - ORDER.indexOf(b.code));

    const failedRuleCodes = ruleChecks.filter((c) => !c.passed).map((c) => c.code);
    const failedBinaryCodes = exportResult.binaryChecks.filter((c) => !c.passed).map((c) => c.code);
    const allFailedCodes = [...new Set([...failedRuleCodes, ...failedBinaryCodes])];
    const fixableFailedCodes = failedRuleCodes.filter((c) => FIXABLE_CODES.has(c));
    const unfixableFailedCodes = allFailedCodes.filter((c) => !FIXABLE_CODES.has(c));
    const passed = allFailedCodes.length === 0;

    return {
      passed,
      status: passed ? 'PASS' : 'FAIL',
      failedCodes: allFailedCodes,
      fixableFailedCodes,
      unfixableFailedCodes,
      ruleChecks,
      binaryChecks: exportResult.binaryChecks,
      metrics: {
        headHeightPct: Number(outHeadPct.toFixed(1)),
        faceWidthPct: Number((outFaceWidth * 100).toFixed(1)),
        centerOffsetPct: Number(outCenterOffset.toFixed(2)),
        eyeFromBotPct: Number(outEyeFromBotPct.toFixed(1)),
        eyeRollDeg: Number(eyeRollDeg.toFixed(2)),
        yawDeg: Number(yawDeg.toFixed(1)),
        pitchDeg: Number(pitchDeg.toFixed(1)),
        lapVar: Number(lapVar.toFixed(1)),
        skinMeanL: Number(skinMean.toFixed(1)),
        skinStd: Number(skinStd.toFixed(1)),
        fgRange: Number(fgRange.toFixed(1)),
        leftCheek: Number(leftCheek.toFixed(1)),
        rightCheek: Number(rightCheek.toFixed(1)),
        skinMeanRgb: [meanSR, meanSG, meanSB],
        rgRatio: Number(rgRatio.toFixed(2)),
        rbRatio: Number(rbRatio.toFixed(2)),
        hotspotPct: Number((hotFrac * 100).toFixed(2)),
        redEyeFrac,
        kb: Number(exportResult.forensic.kb.toFixed(1)),
        dpi: exportResult.forensic.xDpi,
        width: exportResult.forensic.width,
        height: exportResult.forensic.height,
      },
      guides: { crownY: outCrownY, chinY: outChinY, eyeY: outEyeY, eyeX: outEyeX },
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
      maxKB: 1500,
      idealKB: 420,
      expectedWidth: PRINT_W,
      expectedHeight: PRINT_H,
      filename: outName,
    });
    return { canvas: sheet, encoded };
  }

  async formatSignature(file, { inkThreshold = 195, contrastBoost = 1.35, filename = 'signature.jpg' } = {}) {
    const { canvas: src } = await this.decodeUprightCanvas(file);
    const w = src.width, h = src.height;
    const ctx = src.getContext('2d', { willReadFrequently: true });
    const img = ctx.getImageData(0, 0, w, h);
    const d = img.data;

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
          if (x < minX) minX = x; if (x > maxX) maxX = x;
          if (y < minY) minY = y; if (y > maxY) maxY = y;
          inkPixels++;
          const factor = 1 / contrastBoost;
          d[p] = clamp(Math.round(d[p] * factor), 0, 255);
          d[p + 1] = clamp(Math.round(d[p + 1] * factor), 0, 255);
          d[p + 2] = clamp(Math.round(d[p + 2] * factor), 0, 255);
        } else {
          d[p] = 255; d[p + 1] = 255; d[p + 2] = 255;
        }
        d[p + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    if (inkPixels < 40 || maxX <= minX || maxY <= minY) {
      return { passed: false, error: 'Could not detect clear signature ink on white paper.' };
    }

    const inkW = maxX - minX + 1, inkH = maxY - minY + 1;
    const outW = 420, outH = 180;
    const outCanvas = document.createElement('canvas');
    outCanvas.width = outW; outCanvas.height = outH;
    const octx = outCanvas.getContext('2d');
    octx.fillStyle = '#FFFFFF';
    octx.fillRect(0, 0, outW, outH);
    const scale = Math.min((outW * 0.84) / inkW, (outH * 0.80) / inkH);
    const dw = Math.round(inkW * scale), dh = Math.round(inkH * scale);
    octx.imageSmoothingEnabled = true;
    octx.imageSmoothingQuality = 'high';
    octx.drawImage(src, minX, minY, inkW, inkH, Math.round((outW - dw) / 2), Math.round((outH - dh) / 2), dw, dh);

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
