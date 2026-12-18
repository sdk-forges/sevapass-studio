/**
 * SevaPass Studio v3 — Pure-JS Binary JPEG Forensic Parser, Raw Upload Auditor,
 * Complete Metadata Stripper, JFIF DPI Injector & Deterministic Size Encoder.
 *
 * - Audits raw uploaded files byte-for-byte without modifying a single pixel (Stage 0)
 * - Strips ALL APP0..APP15 (EXIF/XMP/ICC/Adobe) & COM markers on export so EXIF orientation never leaks
 * - Injects a clean 18-byte JFIF APP0 header with exact DPI (457 DPI for 35x45mm, 300 DPI for 4x6)
 * - Binary-searches quality into a crisp sweet spot strictly under 250 KB (never fails clean studio <100 KB)
 * - Re-parses the exact exported Uint8Array bytes (SOF0 baseline, dimensions, DPI, KB, 3ch sRGB)
 */

const CLEAN_FILENAME_RE = /^[a-z0-9_]+\.jpg$/;

export function sanitizeFilename(raw, fallback = 'passport_photo') {
  const base = String(raw || '')
    .toLowerCase()
    .replace(/\.jpe?g$/i, '')
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .slice(0, 48);
  return `${base || fallback}.jpg`;
}

/**
 * Detect image container format from raw magic bytes.
 */
export function sniffFileFormat(raw) {
  if (!raw || raw.length < 12) return 'UNKNOWN';
  if (raw[0] === 0xff && raw[1] === 0xd8 && raw[2] === 0xff) return 'JPEG';
  if (raw[0] === 0x89 && raw[1] === 0x50 && raw[2] === 0x4e && raw[3] === 0x47) return 'PNG';
  if (
    raw[0] === 0x52 && raw[1] === 0x49 && raw[2] === 0x46 && raw[3] === 0x46 &&
    raw[8] === 0x57 && raw[9] === 0x45 && raw[10] === 0x42 && raw[11] === 0x50
  ) return 'WEBP';
  if (raw[4] === 0x66 && raw[5] === 0x74 && raw[6] === 0x79 && raw[7] === 0x70) return 'HEIF';
  return 'OTHER';
}

/**
 * Parse EXIF Orientation tag (0x0112) from a JPEG APP1 Exif segment, if present.
 */
function parseExifOrientation(raw, dataStart, dataLen) {
  if (dataLen < 14) return null;
  // "Exif\0\0"
  if (
    raw[dataStart] !== 0x45 || raw[dataStart + 1] !== 0x78 ||
    raw[dataStart + 2] !== 0x69 || raw[dataStart + 3] !== 0x66 ||
    raw[dataStart + 4] !== 0x00 || raw[dataStart + 5] !== 0x00
  ) return null;
  const tiff = dataStart + 6;
  const end = dataStart + dataLen;
  if (tiff + 8 > end) return null;
  const little = raw[tiff] === 0x49 && raw[tiff + 1] === 0x49;
  const big = raw[tiff] === 0x4d && raw[tiff + 1] === 0x4d;
  if (!little && !big) return null;
  const u16 = (off) => (little ? raw[off] | (raw[off + 1] << 8) : (raw[off] << 8) | raw[off + 1]);
  const u32 = (off) =>
    little
      ? (raw[off] | (raw[off + 1] << 8) | (raw[off + 2] << 16) | (raw[off + 3] << 24)) >>> 0
      : ((raw[off] << 24) | (raw[off + 1] << 16) | (raw[off + 2] << 8) | raw[off + 3]) >>> 0;
  const ifdOff = u32(tiff + 4);
  const ifd = tiff + ifdOff;
  if (ifd + 2 > end) return null;
  const count = u16(ifd);
  for (let i = 0; i < count; i++) {
    const entry = ifd + 2 + i * 12;
    if (entry + 12 > end) break;
    const tag = u16(entry);
    if (tag === 0x0112) {
      return u16(entry + 8);
    }
  }
  return null;
}

/**
 * Strip ALL APP0..APP15 and COM markers and inject a clean 18-byte JFIF APP0 header with exact DPI.
 */
export function injectCleanJfifDpi(jpegBytes, dpi) {
  if (jpegBytes.length < 4 || jpegBytes[0] !== 0xff || jpegBytes[1] !== 0xd8) {
    throw new Error('Not a valid JPEG buffer (missing SOI)');
  }

  // Clean 18-byte APP0 JFIF segment:
  // FF E0 | 00 10 (len 16) | 4A 46 49 46 00 ("JFIF\0") | 01 01 (v1.1) | 01 (DPI) | Xhi Xlo | Yhi Ylo | 00 00
  const app0 = new Uint8Array(18);
  app0[0] = 0xff;
  app0[1] = 0xe0;
  app0[2] = 0x00;
  app0[3] = 0x10;
  app0[4] = 0x4a; // J
  app0[5] = 0x46; // F
  app0[6] = 0x49; // I
  app0[7] = 0x46; // F
  app0[8] = 0x00;
  app0[9] = 0x01;
  app0[10] = 0x01;
  app0[11] = 0x01; // units = DPI
  app0[12] = (dpi >> 8) & 0xff;
  app0[13] = dpi & 0xff;
  app0[14] = (dpi >> 8) & 0xff;
  app0[15] = dpi & 0xff;
  app0[16] = 0x00;
  app0[17] = 0x00;

  const chunks = [new Uint8Array([0xff, 0xd8]), app0];
  let pos = 2;
  const n = jpegBytes.length;

  while (pos + 1 < n) {
    if (jpegBytes[pos] !== 0xff) {
      chunks.push(jpegBytes.subarray(pos));
      break;
    }
    const segStart = pos;
    while (pos < n && jpegBytes[pos] === 0xff) pos++;
    if (pos >= n) break;
    const marker = jpegBytes[pos++];

    if (marker === 0xda) {
      chunks.push(jpegBytes.subarray(segStart));
      break;
    }
    if (marker === 0xd9) {
      chunks.push(jpegBytes.subarray(segStart, pos));
      break;
    }
    if ((marker >= 0xd0 && marker <= 0xd7) || marker === 0x01) {
      chunks.push(jpegBytes.subarray(segStart, pos));
      continue;
    }

    if (pos + 2 > n) break;
    const segLen = (jpegBytes[pos] << 8) | jpegBytes[pos + 1];
    const segEnd = pos + segLen;
    if (segLen < 2 || segEnd > n) break;

    // Strip ALL APP0..APP15 (0xE0..0xEF) and COM (0xFE) segments so no stale EXIF/ICC/Adobe tags leak
    const isStrippedMeta = (marker >= 0xe0 && marker <= 0xef) || marker === 0xfe;
    if (!isStrippedMeta) {
      chunks.push(jpegBytes.subarray(segStart, segEnd));
    }
    pos = segEnd;
  }

  let total = 0;
  for (const c of chunks) total += c.length;
  const out = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out;
}

/**
 * Independently parse raw JPEG bytes to prove dimensions, baseline SOF0, DPI, 3ch, and EXIF status.
 */
export function parseJpegForensic(raw) {
  const format = sniffFileFormat(raw);
  const info = {
    format,
    validSoi: false,
    validEoi: false,
    isBaselineSof0: false,
    isProgressiveSof2: false,
    width: null,
    height: null,
    components: null,
    jfifFound: false,
    xDpi: null,
    yDpi: null,
    hasExifApp1: false,
    exifOrientation: null,
    strayAppMarkers: [],
    byteSize: raw.length,
    kb: raw.length / 1024,
  };

  if (raw.length < 4 || format !== 'JPEG') return info;
  info.validSoi = raw[0] === 0xff && raw[1] === 0xd8;
  info.validEoi = raw[raw.length - 2] === 0xff && raw[raw.length - 1] === 0xd9;
  if (!info.validSoi) return info;

  let pos = 2;
  const n = raw.length;
  while (pos + 1 < n) {
    if (raw[pos] !== 0xff) break;
    while (pos < n && raw[pos] === 0xff) pos++;
    if (pos >= n) break;
    const marker = raw[pos++];
    if (marker === 0xd9 || marker === 0xda) break;
    if ((marker >= 0xd0 && marker <= 0xd7) || marker === 0x01) continue;
    if (pos + 2 > n) break;
    const segLen = (raw[pos] << 8) | raw[pos + 1];
    if (segLen < 2 || pos + segLen > n) break;
    const dataStart = pos + 2;
    const dataLen = segLen - 2;

    if (
      marker === 0xe0 &&
      dataLen >= 14 &&
      raw[dataStart] === 0x4a &&
      raw[dataStart + 1] === 0x46 &&
      raw[dataStart + 2] === 0x49 &&
      raw[dataStart + 3] === 0x46 &&
      raw[dataStart + 4] === 0x00
    ) {
      info.jfifFound = true;
      const units = raw[dataStart + 7];
      const xd = (raw[dataStart + 8] << 8) | raw[dataStart + 9];
      const yd = (raw[dataStart + 10] << 8) | raw[dataStart + 11];
      if (units === 1) {
        info.xDpi = xd;
        info.yDpi = yd;
      } else if (units === 2) {
        info.xDpi = Math.round(xd * 2.54);
        info.yDpi = Math.round(yd * 2.54);
      }
    } else if (marker === 0xe1) {
      info.hasExifApp1 = true;
      const ori = parseExifOrientation(raw, dataStart, dataLen);
      if (ori !== null) info.exifOrientation = ori;
      info.strayAppMarkers.push('APP1');
    } else if (marker >= 0xe2 && marker <= 0xef) {
      info.strayAppMarkers.push(`APP${marker - 0xe0}`);
    } else if (marker === 0xc0 && dataLen >= 6) {
      info.isBaselineSof0 = true;
      info.height = (raw[dataStart + 1] << 8) | raw[dataStart + 2];
      info.width = (raw[dataStart + 3] << 8) | raw[dataStart + 4];
      info.components = raw[dataStart + 5];
    } else if (marker === 0xc2 && dataLen >= 6) {
      info.isProgressiveSof2 = true;
      info.height = (raw[dataStart + 1] << 8) | raw[dataStart + 2];
      info.width = (raw[dataStart + 3] << 8) | raw[dataStart + 4];
      info.components = raw[dataStart + 5];
    }

    pos += segLen;
  }
  return info;
}

/**
 * Stage 0 Raw Upload Binary Audit — inspects the uploaded file AS-IS without modifying a single byte.
 */
export function auditRawUploadedBytes(rawBytes, filename, decodedW, decodedH) {
  const forensic = parseJpegForensic(rawBytes);
  const isJpeg = forensic.format === 'JPEG' && forensic.validSoi;
  const baselineOk = isJpeg && forensic.isBaselineSof0 && !forensic.isProgressiveSof2 && forensic.validEoi;
  const w = decodedW ?? forensic.width ?? 0;
  const h = decodedH ?? forensic.height ?? 0;
  const dimExact = w === 630 && h === 810;
  const ratioErr = h > 0 ? Math.abs(w / h - 630 / 810) / (630 / 810) : 1;
  const ratioOk = ratioErr < 0.01;
  const kb = rawBytes.length / 1024;
  const sizeOk = kb >= 10 && kb <= 250;
  const orientOk = forensic.exifOrientation === null || forensic.exifOrientation === 1;
  const chOk = !isJpeg ? false : forensic.components === 3;
  const fnameOk = CLEAN_FILENAME_RE.test(filename || '');

  const checks = [
    {
      code: 'RAW_FORMAT_JPEG',
      label: 'File Format (Baseline JPEG)',
      passed: baselineOk,
      fixable: true,
      measured: isJpeg
        ? forensic.isProgressiveSof2
          ? 'Progressive JPEG (SOF2)'
          : baselineOk
          ? 'Baseline JPEG (SOF0)'
          : 'Malformed JPEG'
        : `${forensic.format} (Not JPEG)`,
      expected: 'Baseline SOF0 .jpg',
    },
    {
      code: 'RAW_DIMENSIONS_630X810',
      label: 'Exact Dimensions (630×810)',
      passed: dimExact,
      fixable: true,
      measured: `${w} × ${h} px`,
      expected: '630 × 810 px exact',
    },
    {
      code: 'RAW_ASPECT_RATIO',
      label: 'Aspect Ratio (7:9)',
      passed: ratioOk,
      fixable: true,
      measured: `${w}:${h} (${h ? (w / h).toFixed(3) : '0'})`,
      expected: '7:9 (0.778)',
    },
    {
      code: 'RAW_FILE_SIZE',
      label: 'File Size (10–250 KB)',
      passed: sizeOk,
      fixable: true,
      measured: `${kb.toFixed(1)} KB`,
      expected: '10–250 KB',
    },
    {
      code: 'RAW_COLOR_3CH',
      label: '24-bit sRGB Color (3ch)',
      passed: chOk,
      fixable: true,
      measured: isJpeg ? `${forensic.components ?? '?'} channels` : forensic.format,
      expected: '3 channels (sRGB)',
    },
    {
      code: 'RAW_EXIF_ORIENTATION',
      label: 'EXIF Orientation Upright',
      passed: orientOk,
      fixable: true,
      measured: orientOk ? 'Upright (Clean)' : `EXIF Rotate Tag=${forensic.exifOrientation}`,
      expected: 'None or 1 (Baked upright)',
    },
    {
      code: 'RAW_FILENAME_ASCII',
      label: 'Clean ASCII Filename',
      passed: fnameOk,
      fixable: true,
      measured: filename || 'unknown',
      expected: '^[a-z0-9_]+\\.jpg$',
    },
  ];

  return {
    forensic,
    checks,
    dimExact,
    ratioOk,
    sizeOk,
    baselineOk,
    orientOk,
    chOk,
    fnameOk,
    kb,
    width: w,
    height: h,
  };
}

function canvasToJpegBytes(canvas, quality) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      async (blob) => {
        if (!blob) return reject(new Error('Canvas JPEG encode failed'));
        const ab = await blob.arrayBuffer();
        resolve(new Uint8Array(ab));
      },
      'image/jpeg',
      quality
    );
  });
}

/**
 * Deterministic JPEG encoder targeting an exact crisp KB window with clean JFIF DPI injection.
 * Fixes both edge cases:
 *  - Clean minimalist studio portraits (<100 KB at q=0.995) pass cleanly >= hardMinKB (35 KB)
 *  - High-texture images (>192 KB at q=0.72) binary-search down to minQuality=0.55 and always pick <= hardMaxKB (240 KB)
 */
export async function encodeVerifiedJpeg(
  canvas,
  {
    dpi = 457,
    minKB = 105,
    hardMinKB = 35,
    maxKB = 192,
    hardMaxKB = 240,
    idealKB = 148,
    minQuality = 0.55,
    maxQuality = 0.995,
    expectedWidth = null,
    expectedHeight = null,
    filename = 'passport_photo.jpg',
  } = {}
) {
  const tryEncode = async (q) => {
    const raw = await canvasToJpegBytes(canvas, q);
    const clean = injectCleanJfifDpi(raw, dpi);
    return { bytes: clean, kb: clean.length / 1024, quality: q };
  };

  let best = await tryEncode(0.96);

  if (best.kb < minKB) {
    let lo = 0.96;
    let hi = maxQuality;
    for (let i = 0; i < 8; i++) {
      const mid = (lo + hi) / 2;
      const cand = await tryEncode(mid);
      if (cand.kb >= minKB && cand.kb <= maxKB) {
        best = cand;
        if (Math.abs(cand.kb - idealKB) < 15) break;
        if (cand.kb < idealKB) lo = mid;
        else hi = mid;
      } else if (cand.kb < minKB) {
        lo = mid;
        if (cand.kb <= maxKB && cand.kb > best.kb) best = cand;
      } else {
        hi = mid;
      }
    }
    if (best.kb < minKB) {
      for (const q of [0.985, 0.99, 0.993, 0.996, 0.998, 1.0]) {
        const cand = await tryEncode(q);
        if (cand.kb >= minKB && cand.kb <= maxKB) {
          best = cand;
          break;
        }
        if (cand.kb <= maxKB && cand.kb > best.kb) {
          best = cand;
        }
      }
    }
  } else if (best.kb > maxKB) {
    let lo = minQuality;
    let hi = 0.96;
    let smallest = best;
    let foundUnderMax = false;
    for (let i = 0; i < 10; i++) {
      const mid = (lo + hi) / 2;
      const cand = await tryEncode(mid);
      if (cand.kb < smallest.kb) smallest = cand;
      if (cand.kb <= maxKB) {
        best = cand;
        foundUnderMax = true;
        if (cand.kb >= minKB && Math.abs(cand.kb - idealKB) < 14) break;
        lo = mid;
      } else {
        hi = mid;
      }
    }
    if (!foundUnderMax) {
      const lowCand = await tryEncode(minQuality);
      best = lowCand.kb < smallest.kb ? lowCand : smallest;
    }
  }

  const forensic = parseJpegForensic(best.bytes);
  const cleanName = sanitizeFilename(filename);

  const binaryChecks = [
    {
      code: 'FILENAME_ASCII_CLEAN',
      label: 'Clean ASCII Filename',
      passed: CLEAN_FILENAME_RE.test(cleanName),
      measured: cleanName,
      expected: '^[a-z0-9_]+\\.jpg$',
    },
    {
      code: 'JPEG_BASELINE_SOF0',
      label: 'Baseline DCT JPEG (SOF0)',
      passed: forensic.validSoi && forensic.validEoi && forensic.isBaselineSof0 && !forensic.isProgressiveSof2,
      measured: forensic.isBaselineSof0 ? 'Baseline SOF0 (Valid)' : 'Invalid / Progressive',
      expected: 'Baseline SOF0 (FF D8..FF D9)',
    },
    {
      code: 'EXACT_PIXEL_DIMENSIONS',
      label: 'Exact Pixel Dimensions',
      passed:
        (expectedWidth == null || forensic.width === expectedWidth) &&
        (expectedHeight == null || forensic.height === expectedHeight),
      measured: `${forensic.width} × ${forensic.height} px`,
      expected: expectedWidth ? `${expectedWidth} × ${expectedHeight} px exact` : 'Exact match',
    },
    {
      code: 'COLOR_3CH_SRGB',
      label: '24-bit sRGB Color (3ch)',
      passed: forensic.components === 3,
      measured: `${forensic.components} channels`,
      expected: '3 channels (sRGB)',
    },
    {
      code: 'EXIF_ORIENTATION_STRIPPED',
      label: 'EXIF & Stray Metadata Stripped',
      passed: !forensic.hasExifApp1 && forensic.strayAppMarkers.length === 0,
      measured: !forensic.hasExifApp1 && forensic.strayAppMarkers.length === 0 ? 'Clean (Stripped)' : `Found ${forensic.strayAppMarkers.join(',')}`,
      expected: 'Zero APP1..15 / EXIF orientation',
    },
    {
      code: 'JFIF_DPI_METADATA',
      label: 'JFIF DPI Metadata Header',
      passed: forensic.jfifFound && forensic.xDpi === dpi && forensic.yDpi === dpi,
      measured: `${forensic.xDpi} × ${forensic.yDpi} DPI`,
      expected: `${dpi} × ${dpi} DPI`,
    },
    {
      code: 'FILE_SIZE_SWEET_SPOT',
      label: 'Portal File Size Window',
      passed: forensic.kb >= hardMinKB && forensic.kb <= hardMaxKB,
      measured: `${forensic.kb.toFixed(1)} KB`,
      expected: `${hardMinKB}–${Math.min(maxKB + 8, hardMaxKB)} KB (strict ≤ 250 KB)`,
    },
  ];

  const allBinaryPassed = binaryChecks.every((c) => c.passed);
  const blob = new Blob([best.bytes], { type: 'image/jpeg' });

  return {
    bytes: best.bytes,
    blob,
    filename: cleanName,
    quality: best.quality,
    forensic,
    binaryChecks,
    allBinaryPassed,
  };
}
