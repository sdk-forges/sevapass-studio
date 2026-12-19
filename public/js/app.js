/**
 * SevaPass Studio — Unified Step-by-Step UI Controller
 * Flow:
 *  1. Upload photo -> displays untouched original photo at true aspect ratio + enables "Verify Photo"
 *  2. Click "Verify Photo" -> animated rule-by-rule verification across all 19 official rules
 *  3. Inspect issues -> click per-issue "Fix" or "Auto-Fix All" -> animated processing & re-verification -> Ready to Download
 */

import {
  PassportStudioEngine,
  DEFAULT_ADJUSTMENTS,
  RULE_META,
  TARGET_W,
  TARGET_H,
} from './engine.js';
import { sanitizeFilename } from './jpeg-forensic.js';
import { telemetry } from './telemetry.js';

const engine = new PassportStudioEngine();

const CANONICAL_RULES = [
  { code: 'MIN_RESOLUTION', expected: '630×810 px · color JPG ≤250 KB' },
  { code: 'IMAGE_RATIO', expected: 'Exact 7:9 portrait proportions' },
  { code: 'FACE_LENGTH_RATIO', expected: '80–85% chin-to-crown height' },
  { code: 'FACE_WIDTH_RATIO', expected: '42–68% frame width' },
  { code: 'HORIZONTAL_POSITION', expected: 'Centered within ±3%' },
  { code: 'VERTICAL_POSITION', expected: 'Full crown visible · balanced eye level' },
  { code: 'NON_UNIFORM_BG', expected: 'Plain pure white (#FFFFFF)' },
  { code: 'TILTED_FACE', expected: 'Level within ±3.0°' },
  { code: 'BAD_EXPOSURE', expected: 'Balanced facial brightness' },
  { code: 'BAD_LIGHTING', expected: 'Even lighting · no harsh shadows' },
  { code: 'LOW_DYNAMIC', expected: 'Clear tonal contrast' },
  { code: 'UNNATURAL_COLOR', expected: 'True natural skin color' },
  { code: 'HOT_SPOTS', expected: 'No bright flash glare' },
  { code: 'RED_EYES', expected: 'Clear natural pupils' },
  { code: 'MOUTH_OPEN', expected: 'Lips closed · neutral expression' },
  { code: 'EYE_CLOSED', expected: 'Both eyes clearly open' },
  { code: 'NON_FRONTAL', expected: 'Facing & looking straight ahead' },
  { code: 'GLASSES_REFLECTION', expected: 'No eyeglasses or sunglasses' },
  { code: 'BLURRED', expected: 'Sharp eyes and facial detail' },
];

const FRAMING_FORMAT_CODES = new Set([
  'MIN_RESOLUTION',
  'IMAGE_RATIO',
  'FACE_LENGTH_RATIO',
  'FACE_WIDTH_RATIO',
  'HORIZONTAL_POSITION',
  'VERTICAL_POSITION',
  'RAW_FORMAT_JPEG',
  'RAW_DIMENSIONS_630X810',
  'RAW_ASPECT_RATIO',
  'RAW_FILE_SIZE',
  'RAW_COLOR_3CH',
  'RAW_EXIF_ORIENTATION',
  'RAW_FILENAME_ASCII',
]);

const OVERLAPPING_BINARY_CODES = new Set([
  'RAW_FORMAT_JPEG',
  'RAW_DIMENSIONS_630X810',
  'RAW_ASPECT_RATIO',
  'RAW_FILE_SIZE',
  'RAW_COLOR_3CH',
  'RAW_EXIF_ORIENTATION',
  'JPEG_BASELINE_SOF0',
  'EXACT_DIMENSIONS',
  'FILE_SIZE_BOUNDS',
  'COLOR_3CH_SRGB',
  'EXIF_STRIPPED',
  'JFIF_DPI_INJECTED',
]);

const BINARY_META = {
  RAW_FILENAME_ASCII: {
    name: 'Clean File Name',
    fixable: true,
    fix: 'Renames output to clean lowercase ASCII letters, numbers, and underscores (.jpg).',
  },
  FILENAME_ASCII_CLEAN: {
    name: 'Clean File Name',
    fixable: true,
    fix: 'Renames output to clean lowercase ASCII letters, numbers, and underscores (.jpg).',
  },
};

const state = {
  isFormatted: false,      // false while displaying untouched uploaded file; true after Fix / Auto-Fix / manual adjustment
  rawBgFailed: null,       // remembers whether untouched background failed NON_UNIFORM_BG
  sourceCanvas: null,
  rawBytes: null,
  origWidth: 0,
  origHeight: 0,
  origFilename: 'passport_photo.jpg',
  lastResult: null,
  printSheetResult: null,
  viewMode: 'digital',
  adj: { ...DEFAULT_ADJUSTMENTS, cleanBackground: false },
  sigFile: null,
  sigResult: null,
  busy: false,
  opToken: 0,
  runSeq: 0,
  pendingRunLabel: null,
  pendingFile: null,
};

let sliderTimer = null;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function escapeHtml(val) {
  return String(val ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function getCheckMeta(code, fallbackObj = null) {
  if (RULE_META[code]) return RULE_META[code];
  if (BINARY_META[code]) return BINARY_META[code];
  return {
    name: fallbackObj?.label || code.replace(/_/g, ' '),
    fixable: Boolean(fallbackObj?.fixable),
    fix: fallbackObj ? `Measured ${fallbackObj.measured}; expected ${fallbackObj.expected}.` : 'Adjust or retake photo.',
  };
}

const $ = (id) => document.getElementById(id);

const els = {
  enginePill: $('engine-status-pill'),
  engineText: $('engine-status-text'),
  photoInput: $('photo-input'),
  dropzone: $('photo-dropzone'),
  previewWrap: $('preview-frame-wrap'),
  photoFrame: $('photo-frame'),
  previewCanvas: $('preview-canvas'),
  beforeCanvas: $('before-canvas'),
  scanBeam: $('scan-beam'),
  guidesOverlay: $('guides-overlay'),
  splitLayer: $('split-layer'),
  splitBeforeWrap: $('split-before-wrap'),
  splitDivider: $('split-divider'),
  splitRange: $('split-range'),
  processingScrim: $('processing-scrim'),
  processingLabel: $('processing-label'),
  captionDims: $('caption-dims'),
  captionLatency: $('caption-latency'),
  lblReplacePhoto: $('lbl-replace-photo'),
  btnClearPhoto: $('btn-clear-photo'),
  bioSectionTitle: $('bio-section-title'),

  // Adjustments
  toggleCleanBg: $('toggle-clean-bg'),
  sliderRotate: $('slider-rotate'),
  rotateVal: $('rotate-val'),
  sliderZoom: $('slider-zoom'),
  zoomVal: $('zoom-val'),
  sliderNudgeX: $('slider-nudge-x'),
  nudgeXVal: $('nudge-x-val'),
  sliderNudgeY: $('slider-nudge-y'),
  nudgeYVal: $('nudge-y-val'),
  sliderExposure: $('slider-exposure'),
  exposureVal: $('exposure-val'),
  sliderShadowFill: $('slider-shadow-fill'),
  shadowFillVal: $('shadow-fill-val'),
  sliderContrast: $('slider-contrast'),
  contrastVal: $('contrast-val'),
  sliderWarmth: $('slider-warmth'),
  warmthVal: $('warmth-val'),
  sliderHighlights: $('slider-highlights'),
  highlightsVal: $('highlights-val'),
  sliderEdge: $('slider-edge'),
  edgeVal: $('edge-val'),
  toggleRedEye: $('toggle-redeye'),
  btnResetAll: $('btn-reset-all'),
  filenameInput: $('filename-input'),
  filenamePreview: $('filename-preview'),

  // Audit panel
  auditStatus: $('audit-status'),
  verdictIcon: $('verdict-icon'),
  verdictTitle: $('verdict-title'),
  verdictSub: $('verdict-sub'),
  verdictScore: $('verdict-score'),
  verifyCtaWrap: $('verify-cta-wrap'),
  btnVerifyPhoto: $('btn-verify-photo'),
  btnVerifyLabel: $('btn-verify-label'),
  auditProgressWrap: $('audit-progress-wrap'),
  auditProgressFill: $('audit-progress-fill'),
  telemetryPills: $('telemetry-pills'),
  autofixBar: $('autofix-bar'),
  autofixLabel: $('autofix-label'),
  btnAutofixAll: $('btn-autofix-all'),
  checklistBody: $('checklist-body'),
  biometricList: $('biometric-checklist'),
  bioCount: $('bio-count'),
  btnDownloadDigital: $('download-digital'),
  btnDownloadPrint: $('download-print4x6'),
  shaPill: $('sha-pill'),

  // Signature
  sigInput: $('sig-input'),
  sigCanvas: $('sig-canvas'),
  sigCaption: $('sig-caption'),
  sigThresh: $('sig-thresh'),
  sigThreshVal: $('sig-thresh-val'),
  sigContrast: $('sig-contrast'),
  sigContrastVal: $('sig-contrast-val'),
  sigFilename: $('sig-filename'),
  sigFilenamePreview: $('sig-filename-preview'),
  btnDownloadSig: $('btn-download-sig'),
  btnClearSig: $('btn-clear-sig'),
  sigStatusMsg: $('sig-status-msg'),
};

const viewButtons = Array.from(document.querySelectorAll('.view-pill'));
const allAdjustmentControls = [
  els.toggleCleanBg,
  els.sliderRotate,
  els.sliderZoom,
  els.sliderNudgeX,
  els.sliderNudgeY,
  els.sliderExposure,
  els.sliderShadowFill,
  els.sliderContrast,
  els.sliderWarmth,
  els.sliderHighlights,
  els.sliderEdge,
  els.toggleRedEye,
  els.btnResetAll,
];

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

async function shortSha256(bytes) {
  if (!crypto?.subtle) return '';
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest))
    .slice(0, 6)
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

function syncSlidersFromState() {
  const a = state.adj;
  els.toggleCleanBg.checked = Boolean(a.cleanBackground);
  els.sliderRotate.value = String(a.rotateDeg);
  els.rotateVal.textContent = `${a.rotateDeg > 0 ? '+' : ''}${Number(a.rotateDeg).toFixed(1)}°`;
  const zPct = Math.round(a.zoomAdjust * 100);
  els.sliderZoom.value = String(zPct);
  els.zoomVal.textContent = `${zPct}%`;
  const nx = Math.round(a.nudgeX * 1000) / 10;
  els.sliderNudgeX.value = String(nx);
  els.nudgeXVal.textContent = `${nx > 0 ? '+' : ''}${nx}%`;
  const ny = Math.round(a.nudgeY * 1000) / 10;
  els.sliderNudgeY.value = String(ny);
  els.nudgeYVal.textContent = `${ny > 0 ? '+' : ''}${ny}%`;
  els.sliderExposure.value = String(a.exposure);
  els.exposureVal.textContent = `${a.exposure > 0 ? '+' : ''}${a.exposure}`;
  els.sliderShadowFill.value = String(a.shadowFill);
  els.shadowFillVal.textContent = `${a.shadowFill > 0 ? '+' : ''}${a.shadowFill}`;
  els.sliderContrast.value = String(a.contrast);
  els.contrastVal.textContent = `${a.contrast > 0 ? '+' : ''}${a.contrast}`;
  els.sliderWarmth.value = String(a.warmth);
  els.warmthVal.textContent = a.wbGains ? 'Auto' : `${a.warmth > 0 ? '+' : ''}${a.warmth}`;
  els.sliderHighlights.value = String(a.highlightRecovery);
  els.highlightsVal.textContent = `${a.highlightRecovery}%`;
  els.sliderEdge.value = String(a.edgeTightness);
  els.edgeVal.textContent = `${a.edgeTightness}%`;
  els.toggleRedEye.checked = Boolean(a.fixRedEyes);
}

/**
 * Render all 19 rules in calm neutral pending state (before Verify Photo is clicked).
 */
function renderPendingChecklist() {
  els.biometricList.innerHTML = '';
  for (const r of CANONICAL_RULES) {
    const meta = getCheckMeta(r.code);
    const row = document.createElement('div');
    row.className = 'check-row pending';
    row.dataset.ruleCode = r.code;
    row.innerHTML = `
      <div class="check-left">
        <span class="check-badge" aria-hidden="true">○</span>
        <div>
          <span class="check-name">${escapeHtml(meta.name)}</span>
          <span class="check-expected">${escapeHtml(r.expected)}</span>
        </div>
      </div>
      <div class="check-right">
        <span class="check-measured">Pending</span>
      </div>
    `;
    els.biometricList.appendChild(row);
  }
}

/**
 * Merge 19 official rules with any non-overlapping file-level failures (e.g. non-ASCII filename)
 * so there is ONE clean, deduplicated checklist with zero contradictory scores.
 */
function buildUnifiedChecks(res) {
  const list = res.ruleChecks.map((c) => {
    const meta = getCheckMeta(c.code, c);
    return {
      code: c.code,
      label: meta.name,
      expected: c.expected,
      measured: c.measured,
      passed: Boolean(c.passed),
      fixable: Boolean(c.fixable),
      guidance: meta.fix,
    };
  });

  const failedRuleSet = new Set(res.ruleChecks.filter((c) => !c.passed).map((c) => c.code));
  for (const b of res.binaryChecks || []) {
    if (b.passed) continue;
    if (OVERLAPPING_BINARY_CODES.has(b.code) && (failedRuleSet.has('MIN_RESOLUTION') || failedRuleSet.has('IMAGE_RATIO'))) {
      continue;
    }
    const meta = getCheckMeta(b.code, b);
    list.push({
      code: b.code,
      label: meta.name,
      expected: b.expected,
      measured: b.measured,
      passed: false,
      fixable: Boolean(b.fixable),
      guidance: meta.fix,
    });
  }
  return list;
}

function createCheckRowElement(item, { stateMode = 'final', showActions = true } = {}) {
  const row = document.createElement('div');
  row.dataset.ruleCode = item.code;

  if (stateMode === 'pending') {
    row.className = 'check-row pending';
    row.innerHTML = `
      <div class="check-left">
        <span class="check-badge" aria-hidden="true">○</span>
        <div>
          <span class="check-name">${escapeHtml(item.label)}</span>
          <span class="check-expected">${escapeHtml(item.expected)}</span>
        </div>
      </div>
      <div class="check-right">
        <span class="check-measured">Waiting</span>
      </div>
    `;
    return row;
  }

  if (stateMode === 'checking') {
    row.className = 'check-row checking';
    row.innerHTML = `
      <div class="check-left">
        <span class="check-badge" aria-hidden="true"></span>
        <div>
          <span class="check-name">${escapeHtml(item.label)}</span>
          <span class="check-expected">${escapeHtml(item.expected)}</span>
        </div>
      </div>
      <div class="check-right">
        <span class="check-measured">Checking…</span>
      </div>
    `;
    return row;
  }

  if (item.passed) {
    row.className = 'check-row pass';
    row.innerHTML = `
      <div class="check-left">
        <span class="check-badge" aria-hidden="true">✓</span>
        <div>
          <span class="check-name">${escapeHtml(item.label)}</span>
          <span class="check-expected">${escapeHtml(item.expected)}</span>
        </div>
      </div>
      <div class="check-right">
        <span class="check-measured">${escapeHtml(item.measured)}</span>
      </div>
    `;
    return row;
  }

  row.className = `check-row fail ${item.fixable ? 'fixable' : ''}`;
  const actionHtml = !showActions
    ? ''
    : item.fixable
    ? `<button class="btn-inline-fix" type="button" data-fix-code="${escapeHtml(item.code)}">Fix</button>`
    : `<span class="tag-retake">Retake photo</span>`;

  row.innerHTML = `
    <div class="check-left">
      <span class="check-badge" aria-hidden="true">${item.fixable ? '!' : '✕'}</span>
      <div>
        <span class="check-name">${escapeHtml(item.label)}</span>
        <span class="check-guidance">${escapeHtml(item.measured)} — ${escapeHtml(item.guidance)}</span>
      </div>
    </div>
    <div class="check-right">
      ${actionHtml}
    </div>
  `;
  return row;
}

function updateGuidesOverlay(guides, canvasW, canvasH, isRaw = false) {
  if (!guides) return;
  const vbW = isRaw ? Math.max(1, canvasW) : TARGET_W;
  const vbH = isRaw ? Math.max(1, canvasH) : TARGET_H;
  els.guidesOverlay.setAttribute('viewBox', `0 0 ${vbW} ${vbH}`);

  const sy = vbH / Math.max(1, canvasH);
  const cy = guides.crownY * sy;
  const ey = guides.eyeY * sy;
  const chy = guides.chinY * sy;
  const fontScale = Math.max(vbW, vbH) / 810;
  const fontSize = Math.max(12, Math.round(16 * fontScale));
  const strokeW = Math.max(1.5, Number((2.5 * fontScale).toFixed(1)));
  const lblX = Math.max(10, Math.round(14 * fontScale));
  const lblPad = Math.max(6, Math.round(7 * fontScale));

  const centerLine = $('guide-center-x');
  if (centerLine) {
    const midX = String(Math.round(vbW / 2));
    centerLine.setAttribute('x1', midX);
    centerLine.setAttribute('x2', midX);
    centerLine.setAttribute('y2', String(vbH));
    centerLine.setAttribute('stroke-width', String(Math.max(1.2, Number((2 * fontScale).toFixed(1)))));
  }

  const setLine = (id, y) => {
    const el = $(id);
    if (el) {
      el.setAttribute('x2', String(vbW));
      el.setAttribute('y1', String(Math.round(y)));
      el.setAttribute('y2', String(Math.round(y)));
      el.setAttribute('stroke-width', String(strokeW));
    }
  };
  const setLbl = (id, y, text) => {
    const el = $(id);
    if (el) {
      el.setAttribute('x', String(lblX));
      el.setAttribute('y', String(Math.max(fontSize + 4, Math.round(y - lblPad))));
      el.setAttribute('font-size', String(fontSize));
      el.textContent = text;
    }
  };
  setLine('guide-crown', cy);
  setLine('guide-eye', ey);
  setLine('guide-chin', chy);
  setLbl('guide-crown-lbl', cy, `CROWN ${Math.round(guides.crownY)}px`);
  setLbl('guide-eye-lbl', ey, `EYES ${Math.round(guides.eyeY)}px`);
  setLbl('guide-chin-lbl', chy, `CHIN ${Math.round(guides.chinY)}px`);
  const zone = $('guide-zone-rect');
  if (zone) {
    zone.setAttribute('width', String(vbW));
    zone.setAttribute('y', String(Math.round(cy)));
    zone.setAttribute('height', String(Math.max(10, Math.round(chy - cy))));
  }
}

function drawUntouchedSourcePreview() {
  if (!state.sourceCanvas) return;
  const cw = Math.max(1, state.sourceCanvas.width);
  const ch = Math.max(1, state.sourceCanvas.height);
  const maxW = 480;
  const maxH = 441;
  const fitScale = Math.min(maxW / cw, maxH / ch);
  els.photoFrame.classList.remove('print-mode');
  els.photoFrame.style.width = `${Math.max(120, Math.round(cw * fitScale))}px`;
  els.photoFrame.style.height = `${Math.max(120, Math.round(ch * fitScale))}px`;
  els.previewCanvas.width = cw;
  els.previewCanvas.height = ch;
  const pctx = els.previewCanvas.getContext('2d');
  pctx.drawImage(state.sourceCanvas, 0, 0);
  const kb = state.rawBytes ? (state.rawBytes.length / 1024).toFixed(1) : '0';
  els.captionDims.textContent = `Uploaded photo · ${state.origWidth} × ${state.origHeight} px · ${kb} KB`;
}

async function applyViewMode(mode) {
  state.viewMode = mode;
  for (const btn of viewButtons) btn.classList.toggle('active', btn.dataset.view === mode);
  const res = state.lastResult;
  if (!res || !res.finalCanvas) {
    if (state.sourceCanvas) drawUntouchedSourcePreview();
    return;
  }

  const isRaw = res.mode === 'check';
  const isPrint = mode === 'print' && res.passed;
  els.photoFrame.classList.toggle('print-mode', isPrint);
  els.guidesOverlay.classList.toggle('visible', mode === 'guides' && Boolean(res.guides));
  els.splitLayer.classList.toggle('visible', !isRaw && mode === 'split');

  const pctx = els.previewCanvas.getContext('2d');
  if (isPrint) {
    els.photoFrame.style.width = '';
    els.photoFrame.style.height = '';
    if (!state.printSheetResult) {
      state.printSheetResult = await engine.buildPrintSheet4x6(res.finalCanvas, sanitizeFilename(els.filenameInput.value));
    }
    els.previewCanvas.width = state.printSheetResult.canvas.width;
    els.previewCanvas.height = state.printSheetResult.canvas.height;
    pctx.drawImage(state.printSheetResult.canvas, 0, 0);
    els.captionDims.textContent = `1800 × 1200 px · 4×6 in @ 300 DPI (${state.printSheetResult.encoded.forensic.kb.toFixed(0)} KB)`;
  } else if (isRaw) {
    drawUntouchedSourcePreview();
  } else {
    els.photoFrame.style.width = '';
    els.photoFrame.style.height = '';
    els.previewCanvas.width = TARGET_W;
    els.previewCanvas.height = TARGET_H;
    pctx.drawImage(res.finalCanvas, 0, 0);
    if (mode === 'split' && res.rawCropCanvas) {
      const bctx = els.beforeCanvas.getContext('2d');
      els.beforeCanvas.width = TARGET_W;
      els.beforeCanvas.height = TARGET_H;
      bctx.drawImage(res.rawCropCanvas, 0, 0);
    }
    els.captionDims.textContent = `630 × 810 px · 35×45 mm @ 457 DPI`;
  }
}

async function renderSettledResult(res, elapsedSec) {
  state.lastResult = res;
  state.printSheetResult = null;
  state.runSeq += 1;
  syncSlidersFromState();

  const isRaw = res.mode === 'check';
  const hasPreview = Boolean(res.finalCanvas || state.sourceCanvas);
  els.dropzone.style.display = hasPreview ? 'none' : 'block';
  els.previewWrap.classList.toggle('visible', hasPreview);
  els.btnClearPhoto.hidden = !hasPreview;
  els.lblReplacePhoto.textContent = hasPreview ? 'Replace' : 'Upload';

  const hasGuides = Boolean(res.guides);
  for (const btn of viewButtons) {
    const v = btn.dataset.view;
    if (v === 'digital') btn.disabled = !hasPreview;
    else if (v === 'guides') btn.disabled = !hasPreview || !hasGuides;
    else if (v === 'split') btn.disabled = !hasPreview || isRaw;
    else if (v === 'print') btn.disabled = !hasPreview || !res.passed;
  }

  const singleFaceOk = !res.failedCodes.includes('NO_FACE_DETECTED') && !res.failedCodes.includes('MULTIPLE_FACES');
  for (const ctrl of allAdjustmentControls) ctrl.disabled = !hasPreview || !singleFaceOk;

  if (hasPreview && res.finalCanvas) {
    updateGuidesOverlay(res.guides, res.finalCanvas.width, res.finalCanvas.height, isRaw);
    const desiredView =
      (isRaw && state.viewMode === 'split') || (!res.passed && state.viewMode === 'print')
        ? 'digital'
        : state.viewMode;
    await applyViewMode(desiredView);
    if (typeof elapsedSec === 'number') {
      els.captionLatency.textContent = `Checked in ${elapsedSec.toFixed(1)}s`;
    }
  } else {
    els.guidesOverlay.classList.remove('visible');
    els.splitLayer.classList.remove('visible');
  }

  const unifiedChecks = buildUnifiedChecks(res);
  const totalChecks = unifiedChecks.length;
  const passCount = unifiedChecks.filter((c) => c.passed).length;
  const fixableItems = unifiedChecks.filter((c) => !c.passed && c.fixable);
  const unfixableItems = unifiedChecks.filter((c) => !c.passed && !c.fixable);
  const fixableCount = fixableItems.length;
  const unfixableCount = unfixableItems.length;
  const fixableOnly = !res.passed && fixableCount > 0 && unfixableCount === 0;

  els.auditStatus.dataset.stage = isRaw ? 'verified' : 'formatted';
  els.auditStatus.dataset.status = res.status;
  els.auditStatus.dataset.failedCodes = res.failedCodes.join(',');
  els.auditStatus.dataset.fixableOnly = String(fixableOnly);
  els.auditStatus.dataset.runSeq = String(state.runSeq);

  els.verifyCtaWrap.hidden = true;
  els.auditProgressWrap.classList.remove('visible');
  els.verdictScore.textContent = `${passCount} / ${totalChecks}`;
  els.bioSectionTitle.textContent = res.passed
    ? '19 Official Passport Rules'
    : `${totalChecks - passCount} Issue${totalChecks - passCount === 1 ? '' : 's'} Found · ${passCount} Passed`;
  els.bioCount.textContent = `${passCount}/${totalChecks} passed`;

  // Sort unfixable (retake) failures first, then fixable failures, then passed rules
  const rankCheck = (item) => (item.passed ? 2 : item.fixable ? 1 : 0);
  const sortedChecks = [...unifiedChecks].sort((a, b) => rankCheck(a) - rankCheck(b));
  els.biometricList.innerHTML = '';
  for (const item of sortedChecks) {
    els.biometricList.appendChild(createCheckRowElement(item, { stateMode: 'final', showActions: true }));
  }
  els.checklistBody?.scrollTo?.({ top: 0 });

  if (res.passed) {
    els.verdictIcon.textContent = '✓';
    els.verdictTitle.textContent = 'Verified & Ready to Upload';
    els.verdictSub.textContent = 'All 19 official Indian Passport rules passed.';
    els.autofixBar.classList.remove('visible');
    els.btnAutofixAll.disabled = true;

    const m = res.metrics;
    els.telemetryPills.innerHTML = `
      <span class="t-pill">${m.width}×${m.height} px</span>
      <span class="t-pill">${m.kb.toFixed(1)} KB</span>
      <span class="t-pill">Head ${m.headPctRounded ?? Math.round(m.headHeightPct)}%</span>
      <span class="t-pill">Tilt ${m.eyeRollDeg >= 0 ? '+' : ''}${m.eyeRollDeg}°</span>
      <span class="t-pill">Pure White #FFFFFF</span>
    `;

    els.btnDownloadDigital.disabled = !res.exportResult;
    els.btnDownloadPrint.disabled = false;
    if (res.exportResult?.bytes) {
      const hash = await shortSha256(res.exportResult.bytes);
      els.shaPill.textContent = hash ? `SHA-256: ${hash}…` : '';
    } else {
      els.shaPill.textContent = '';
    }
  } else {
    els.telemetryPills.innerHTML = '';
    els.shaPill.textContent = '';
    els.btnDownloadDigital.disabled = true;
    els.btnDownloadPrint.disabled = true;

    if (fixableOnly) {
      els.verdictIcon.textContent = '!';
      els.verdictTitle.textContent = `${fixableCount} Issue${fixableCount === 1 ? '' : 's'} Found`;
      els.verdictSub.textContent = 'Fix individual items below or click Auto-Fix All.';
      els.autofixLabel.textContent = `Fix ${fixableCount === 1 ? 'this issue' : `all ${fixableCount} issues`} automatically`;
      els.btnAutofixAll.textContent = fixableCount === 1 ? 'Auto-Fix Issue' : `Auto-Fix All (${fixableCount})`;
      els.autofixBar.classList.add('visible');
      els.btnAutofixAll.disabled = false;
    } else {
      els.verdictIcon.textContent = '✕';
      els.verdictTitle.textContent = 'New Photo Needed';
      els.verdictSub.textContent =
        unfixableCount === 1
          ? '1 requirement cannot be fixed by editing and requires a retake.'
          : `${unfixableCount} requirements cannot be fixed by editing and require a retake.`;
      els.autofixBar.classList.remove('visible');
      els.btnAutofixAll.disabled = true;
    }
  }
}

function drainPendingWork() {
  if (state.pendingFile) {
    const nextFile = state.pendingFile;
    state.pendingFile = null;
    state.pendingRunLabel = null;
    handlePhotoFile(nextFile);
    return;
  }
  if (state.pendingRunLabel) {
    const nextLabel = state.pendingRunLabel;
    state.pendingRunLabel = null;
    runManualPipeline(nextLabel);
  }
}

/**
 * Step 1 -> Step 2: User clicks "Verify Photo".
 * Audits the uploaded photo untouched and plays a smooth rule-by-rule verification sweep.
 */
async function verifyUploadedPhoto() {
  if (!state.sourceCanvas || state.busy) return;
  clearTimeout(sliderTimer);
  const myToken = ++state.opToken;
  state.busy = true;
  const t0 = performance.now();

  els.auditStatus.dataset.status = 'PROCESSING';
  els.auditStatus.dataset.failedCodes = '';
  els.btnVerifyPhoto.disabled = true;
  els.verifyCtaWrap.hidden = true;
  els.autofixBar.classList.remove('visible');
  els.telemetryPills.innerHTML = '';
  els.btnDownloadDigital.disabled = true;
  els.btnDownloadPrint.disabled = true;

  els.verdictIcon.textContent = '◎';
  els.verdictTitle.textContent = 'Starting verification…';
  els.verdictSub.textContent = 'Checking photo geometry, lighting, and file format…';
  els.verdictScore.textContent = '0 / 19';
  els.auditProgressFill.style.width = '4%';
  els.auditProgressWrap.classList.add('visible');
  els.scanBeam.classList.add('active');

  try {
    if (!engine.ready) {
      await engine.init((msg) => { els.engineText.textContent = msg; });
    }
    await new Promise((r) => requestAnimationFrame(r));

    const res = await engine.auditUploadedAsIs(
      state.sourceCanvas,
      state.rawBytes,
      state.origFilename,
      state.origWidth,
      state.origHeight
    );
    if (myToken !== state.opToken || state.pendingFile) return;

    state.rawBgFailed = res.failedCodes.includes('NON_UNIFORM_BG');
    const unifiedChecks = buildUnifiedChecks(res);
    const total = unifiedChecks.length;

    // Render rows in canonical order for top-to-bottom sequential rule scan
    els.biometricList.innerHTML = '';
    const rowEls = unifiedChecks.map((item) => {
      const el = createCheckRowElement(item, { stateMode: 'pending', showActions: false });
      els.biometricList.appendChild(el);
      return el;
    });
    els.checklistBody?.scrollTo?.({ top: 0 });

    const stepDelayMs = total <= 2 ? 260 : 46;
    let passedSoFar = 0;

    for (let i = 0; i < total; i++) {
      if (myToken !== state.opToken || state.pendingFile) return;
      const item = unifiedChecks[i];
      const checkingEl = createCheckRowElement(item, { stateMode: 'checking', showActions: false });
      rowEls[i].replaceWith(checkingEl);
      rowEls[i] = checkingEl;

      els.verdictTitle.textContent = `Checking rule ${i + 1} of ${total}…`;
      els.verdictSub.textContent = item.label;
      els.bioCount.textContent = `Checking ${i + 1}/${total}`;
      els.auditProgressFill.style.width = `${Math.round(((i + 0.5) / total) * 100)}%`;

      await sleep(stepDelayMs);
      if (myToken !== state.opToken || state.pendingFile) return;

      if (item.passed) passedSoFar += 1;
      const doneEl = createCheckRowElement(item, { stateMode: 'final', showActions: false });
      rowEls[i].replaceWith(doneEl);
      rowEls[i] = doneEl;
      els.verdictScore.textContent = `${passedSoFar} / ${total}`;
      els.auditProgressFill.style.width = `${Math.round(((i + 1) / total) * 100)}%`;
    }

    await sleep(160);
    if (myToken !== state.opToken || state.pendingFile) return;

    const elapsed = (performance.now() - t0) / 1000;
    await renderSettledResult(res, elapsed);
    telemetry.trackVerifyCompleted({
      status: res.status,
      fixableOnly: els.auditStatus.dataset.fixableOnly === 'true',
      failedCodes: res.failedCodes,
      durationMs: elapsed * 1000,
    });
  } catch (err) {
    console.error('Verification error:', err);
    telemetry.trackError('verify_error', err, 'verify');
    if (myToken === state.opToken && !state.pendingFile) {
      state.runSeq += 1;
      els.auditStatus.dataset.status = 'FAIL';
      els.auditStatus.dataset.failedCodes = 'PROCESSING_ERROR';
      els.auditStatus.dataset.runSeq = String(state.runSeq);
      els.verdictIcon.textContent = '!';
      els.verdictTitle.textContent = 'Could not verify photo';
      els.verdictSub.textContent = err?.message || 'Please try a standard JPEG or PNG portrait.';
    }
  } finally {
    els.scanBeam.classList.remove('active');
    els.auditProgressWrap.classList.remove('visible');
    if (myToken === state.opToken) {
      state.busy = false;
      drainPendingWork();
    }
  }
}

/**
 * Step 2 -> Step 3: User clicks per-issue "Fix" or "Auto-Fix All".
 * Shows smooth Processing -> Re-verifying -> Completed transition.
 */
async function runAutoFix(targetCode = null) {
  if (!state.sourceCanvas || !state.lastResult || state.busy) return;
  clearTimeout(sliderTimer);
  state.pendingRunLabel = null;
  const myToken = ++state.opToken;
  state.busy = true;
  const t0 = performance.now();

  const targetLabel = targetCode ? getCheckMeta(targetCode).name : null;
  telemetry.trackFixClicked(targetCode ? 'single' : 'all', targetCode || '');
  els.auditStatus.dataset.status = 'PROCESSING';
  els.auditStatus.dataset.failedCodes = '';
  els.btnAutofixAll.disabled = true;
  els.btnDownloadDigital.disabled = true;
  els.btnDownloadPrint.disabled = true;

  // Highlight targeted failed rows as actively fixing
  const previouslyFailedCodes = new Set(state.lastResult.failedCodes || []);
  document.querySelectorAll('#biometric-checklist .check-row.fail').forEach((row) => {
    const rCode = row.dataset.ruleCode;
    if (!targetCode || rCode === targetCode || (FRAMING_FORMAT_CODES.has(targetCode) && FRAMING_FORMAT_CODES.has(rCode))) {
      row.className = 'check-row checking';
      const badge = row.querySelector('.check-badge');
      if (badge) badge.textContent = '';
      const right = row.querySelector('.check-right');
      if (right) right.innerHTML = '<span class="check-measured">Fixing…</span>';
    }
  });

  // Beat 1: Applying Studio Fixes
  els.processingLabel.textContent = targetLabel ? `Fixing ${targetLabel}…` : 'Applying studio fixes…';
  els.processingScrim.classList.add('active');
  els.verdictIcon.textContent = '◎';
  els.verdictTitle.textContent = targetLabel ? `Fixing ${targetLabel}…` : 'Applying Fixes…';
  els.verdictSub.textContent = 'Formatting photo and adjusting pixels locally…';
  els.auditProgressFill.style.width = '42%';
  els.auditProgressWrap.classList.add('visible');

  try {
    await new Promise((r) => requestAnimationFrame(r));

    const computeFixes = async () => {
      let res = state.lastResult;
      const wasUnformatted = !state.isFormatted;

      if (wasUnformatted) {
        state.isFormatted = true;
        if (!targetCode || targetCode === 'NON_UNIFORM_BG' || state.rawBgFailed === false) {
          state.adj.cleanBackground = true;
        }
        res = await engine.processPhoto(state.sourceCanvas, {
          ...state.adj,
          filename: sanitizeFilename(els.filenameInput.value),
          rawBytes: state.rawBytes,
          origFilename: state.origFilename,
          origWidth: state.origWidth,
          origHeight: state.origHeight,
        });
      }

      if (!wasUnformatted || !targetCode || !FRAMING_FORMAT_CODES.has(targetCode) || res.failedCodes.includes(targetCode)) {
        const maxPasses = targetCode ? 2 : 3;
        for (let pass = 0; pass < maxPasses; pass++) {
          if (myToken !== state.opToken || state.pendingFile) break;
          const fixableLeft = targetCode
            ? (res.failedCodes.includes(targetCode) ? [targetCode] : [])
            : (res.fixableFailedCodes || []);
          if (!fixableLeft.length) break;
          const prevJson = JSON.stringify(state.adj);
          const nextAdj = engine.computeAutoFix(res, state.adj, targetCode);
          if (JSON.stringify(nextAdj) === prevJson) break;
          state.adj = nextAdj;
          res = await engine.processPhoto(state.sourceCanvas, {
            ...state.adj,
            filename: sanitizeFilename(els.filenameInput.value),
            rawBytes: state.rawBytes,
            origFilename: state.origFilename,
            origWidth: state.origWidth,
            origHeight: state.origHeight,
          });
          if (res.passed) break;
        }
      }
      return res;
    };

    const [res] = await Promise.all([computeFixes(), sleep(420)]);
    if (myToken !== state.opToken || state.pendingFile) return;

    // Beat 2: Reveal updated canvas & animate re-verification sweep to Completed
    els.processingScrim.classList.remove('active');
    state.lastResult = res;
    await applyViewMode(state.viewMode === 'print' && !res.passed ? 'digital' : state.viewMode);

    els.verdictTitle.textContent = 'Re-verifying updated photo…';
    els.verdictSub.textContent = 'Confirming all 19 official compliance checks…';
    els.auditProgressFill.style.width = '78%';

    const unifiedAfter = buildUnifiedChecks(res);
    const newlyFixed = unifiedAfter.filter((c) => c.passed && previouslyFailedCodes.has(c.code));
    const perRowDelay = newlyFixed.length > 0 ? Math.min(90, Math.max(45, Math.round(360 / newlyFixed.length))) : 240;

    if (newlyFixed.length > 0) {
      for (let i = 0; i < newlyFixed.length; i++) {
        if (myToken !== state.opToken || state.pendingFile) return;
        const fixedItem = newlyFixed[i];
        const existingRow = els.biometricList.querySelector(`[data-rule-code="${CSS.escape(fixedItem.code)}"]`);
        if (existingRow) {
          existingRow.replaceWith(createCheckRowElement(fixedItem, { stateMode: 'final', showActions: false }));
        }
        els.auditProgressFill.style.width = `${Math.round(78 + ((i + 1) / newlyFixed.length) * 22)}%`;
        await sleep(perRowDelay);
      }
    } else {
      els.auditProgressFill.style.width = '100%';
      await sleep(perRowDelay);
    }

    await sleep(140);
    if (myToken !== state.opToken || state.pendingFile) return;

    const elapsed = (performance.now() - t0) / 1000;
    await renderSettledResult(res, elapsed);
    telemetry.trackFixCompleted({
      status: res.status,
      failedCodes: res.failedCodes,
      durationMs: elapsed * 1000,
    });
  } catch (err) {
    console.error('Auto-Fix error:', err);
    telemetry.trackError('autofix_error', err, 'autofix');
    if (myToken === state.opToken && !state.pendingFile) {
      state.runSeq += 1;
      els.auditStatus.dataset.status = 'FAIL';
      els.auditStatus.dataset.failedCodes = 'AUTOFIX_ERROR';
      els.auditStatus.dataset.runSeq = String(state.runSeq);
      els.verdictTitle.textContent = 'Could not apply adjustment';
      els.verdictSub.textContent = err?.message || 'Unexpected adjustment error.';
    }
  } finally {
    els.processingScrim.classList.remove('active');
    els.auditProgressWrap.classList.remove('visible');
    if (myToken === state.opToken) {
      state.busy = false;
      drainPendingWork();
    }
  }
}

/**
 * Fast responsive re-audit when user drags manual fine-tuning sliders or clicks Reset.
 */
async function runManualPipeline(label = 'Updating preview & re-checking…') {
  if (!state.sourceCanvas || !engine.ready) return null;
  if (state.busy) {
    state.pendingRunLabel = label;
    return null;
  }
  const myToken = ++state.opToken;
  state.busy = true;
  state.isFormatted = true;
  const t0 = performance.now();

  els.processingLabel.textContent = label;
  els.processingScrim.classList.add('active');
  els.auditStatus.dataset.status = 'PROCESSING';
  els.auditStatus.dataset.failedCodes = '';
  els.btnDownloadDigital.disabled = true;
  els.btnDownloadPrint.disabled = true;
  els.btnAutofixAll.disabled = true;

  try {
    await new Promise((r) => requestAnimationFrame(r));
    const res = await engine.processPhoto(state.sourceCanvas, {
      ...state.adj,
      filename: sanitizeFilename(els.filenameInput.value),
      rawBytes: state.rawBytes,
      origFilename: state.origFilename,
      origWidth: state.origWidth,
      origHeight: state.origHeight,
    });
    if (myToken !== state.opToken || state.pendingFile) return null;
    const elapsed = (performance.now() - t0) / 1000;
    await renderSettledResult(res, elapsed);
    return res;
  } catch (err) {
    console.error('Pipeline error:', err);
    telemetry.trackError('pipeline_error', err, 'manual_adjust');
    if (myToken === state.opToken && !state.pendingFile) {
      state.runSeq += 1;
      els.auditStatus.dataset.status = 'FAIL';
      els.auditStatus.dataset.failedCodes = 'PROCESSING_ERROR';
      els.auditStatus.dataset.runSeq = String(state.runSeq);
      els.verdictIcon.textContent = '!';
      els.verdictTitle.textContent = 'Could not process image';
      els.verdictSub.textContent = err?.message || 'Please try a standard JPEG or PNG portrait.';
    }
    return null;
  } finally {
    els.processingScrim.classList.remove('active');
    if (myToken === state.opToken) {
      state.busy = false;
      drainPendingWork();
    }
  }
}

async function handlePhotoFile(file) {
  if (!file) return;
  clearTimeout(sliderTimer);
  if (state.busy) {
    state.pendingFile = file;
    state.pendingRunLabel = null;
    return;
  }
  const myToken = ++state.opToken;
  state.busy = true;

  if (!engine.ready) {
    await engine.init((msg) => { els.engineText.textContent = msg; });
  }
  els.processingLabel.textContent = 'Loading photo…';
  els.processingScrim.classList.add('active');

  try {
    const decoded = await engine.decodeUploadedFile(file);
    if (myToken !== state.opToken) return;

    state.sourceCanvas = decoded.canvas;
    state.rawBytes = decoded.rawBytes;
    state.origWidth = decoded.origWidth;
    state.origHeight = decoded.origHeight;
    state.origFilename = decoded.origFilename;
    state.isFormatted = false;
    state.rawBgFailed = null;
    state.lastResult = null;
    state.printSheetResult = null;
    state.viewMode = 'digital';
    state.adj = { ...DEFAULT_ADJUSTMENTS, cleanBackground: false };
    syncSlidersFromState();

    // Display exact uploaded photo untouched at its real aspect ratio
    els.dropzone.style.display = 'none';
    els.previewWrap.classList.add('visible');
    els.btnClearPhoto.hidden = false;
    els.lblReplacePhoto.textContent = 'Replace';
    els.guidesOverlay.classList.remove('visible');
    els.splitLayer.classList.remove('visible');
    drawUntouchedSourcePreview();
    els.captionLatency.textContent = '';

    for (const btn of viewButtons) {
      btn.classList.toggle('active', btn.dataset.view === 'digital');
      btn.disabled = btn.dataset.view !== 'digital';
    }
    for (const ctrl of allAdjustmentControls) ctrl.disabled = true;

    // Ready for Step 1: Click "Verify Photo"
    state.runSeq += 1;
    els.auditStatus.dataset.stage = 'ready';
    els.auditStatus.dataset.status = 'READY';
    els.auditStatus.dataset.failedCodes = '';
    els.auditStatus.dataset.fixableOnly = 'false';
    els.auditStatus.dataset.runSeq = String(state.runSeq);

    els.verdictIcon.textContent = '◎';
    els.verdictTitle.textContent = 'Ready to Verify';
    els.verdictSub.textContent = 'Click Verify Photo below to check all 19 official Indian Passport rules.';
    els.verdictScore.textContent = '0 / 19';
    els.bioSectionTitle.textContent = '19 Official Passport Rules';
    els.bioCount.textContent = 'Waiting to check';

    els.verifyCtaWrap.hidden = false;
    els.btnVerifyPhoto.disabled = false;
    els.btnVerifyLabel.textContent = 'Verify Photo';
    els.auditProgressWrap.classList.remove('visible');
    els.autofixBar.classList.remove('visible');
    els.btnAutofixAll.disabled = true;
    els.telemetryPills.innerHTML = '';
    els.shaPill.textContent = '';
    els.btnDownloadDigital.disabled = true;
    els.btnDownloadPrint.disabled = true;

    renderPendingChecklist();
    telemetry.trackPhotoUploaded();
  } catch (err) {
    console.error('Image decode error:', err);
    telemetry.trackError('decode_error', err, 'upload');
    if (myToken === state.opToken) {
      state.runSeq += 1;
      els.auditStatus.dataset.stage = 'error';
      els.auditStatus.dataset.status = 'FAIL';
      els.auditStatus.dataset.failedCodes = 'DECODE_ERROR';
      els.auditStatus.dataset.fixableOnly = 'false';
      els.auditStatus.dataset.runSeq = String(state.runSeq);
      els.verifyCtaWrap.hidden = true;
      els.autofixBar.classList.remove('visible');
      els.verdictIcon.textContent = '!';
      els.verdictTitle.textContent = 'Unsupported or unreadable file';
      els.verdictSub.textContent = err?.message || 'Please upload a valid JPEG, PNG, or WebP photograph.';
      els.btnDownloadDigital.disabled = true;
      els.btnDownloadPrint.disabled = true;
    }
  } finally {
    els.processingScrim.classList.remove('active');
    if (myToken === state.opToken) {
      state.busy = false;
      drainPendingWork();
    }
  }
}

function clearPhotoSession() {
  clearTimeout(sliderTimer);
  state.opToken += 1;
  state.busy = false;

  const pctx = els.previewCanvas.getContext('2d');
  pctx.clearRect(0, 0, els.previewCanvas.width, els.previewCanvas.height);
  els.previewCanvas.width = TARGET_W;
  els.previewCanvas.height = TARGET_H;

  const bctx = els.beforeCanvas.getContext('2d');
  bctx.clearRect(0, 0, els.beforeCanvas.width, els.beforeCanvas.height);
  els.beforeCanvas.width = TARGET_W;
  els.beforeCanvas.height = TARGET_H;

  if (state.sourceCanvas) {
    state.sourceCanvas.width = 0;
    state.sourceCanvas.height = 0;
  }
  if (state.rawBytes) {
    state.rawBytes.fill(0);
  }

  state.sourceCanvas = null;
  state.rawBytes = null;
  state.origWidth = 0;
  state.origHeight = 0;
  state.origFilename = 'passport_photo.jpg';
  state.isFormatted = false;
  state.rawBgFailed = null;
  state.lastResult = null;
  state.printSheetResult = null;
  state.viewMode = 'digital';
  state.adj = { ...DEFAULT_ADJUSTMENTS, cleanBackground: false };
  state.pendingRunLabel = null;
  state.pendingFile = null;
  state.runSeq += 1;

  els.photoInput.value = '';
  els.btnClearPhoto.hidden = true;
  els.lblReplacePhoto.textContent = 'Upload';
  els.dropzone.style.display = '';
  els.previewWrap.classList.remove('visible');
  els.photoFrame.classList.remove('print-mode');
  els.photoFrame.style.width = '';
  els.photoFrame.style.height = '';
  els.scanBeam.classList.remove('active');
  els.processingScrim.classList.remove('active');
  els.guidesOverlay.setAttribute('viewBox', `0 0 ${TARGET_W} ${TARGET_H}`);
  els.guidesOverlay.classList.remove('visible');
  els.splitLayer.classList.remove('visible');

  for (const btn of viewButtons) {
    btn.classList.toggle('active', btn.dataset.view === 'digital');
    btn.disabled = true;
  }
  for (const ctrl of allAdjustmentControls) ctrl.disabled = true;
  syncSlidersFromState();

  els.auditStatus.dataset.stage = 'idle';
  els.auditStatus.dataset.status = 'IDLE';
  els.auditStatus.dataset.failedCodes = '';
  els.auditStatus.dataset.fixableOnly = 'false';
  els.auditStatus.dataset.runSeq = String(state.runSeq);

  els.verdictIcon.textContent = '○';
  els.verdictTitle.textContent = 'Photo Verification';
  els.verdictSub.textContent = 'Upload a photo on the left, then click Verify Photo.';
  els.verdictScore.textContent = '0 / 19';
  els.bioSectionTitle.textContent = '19 Official Passport Rules';
  els.bioCount.textContent = 'Not checked';
  els.verifyCtaWrap.hidden = false;
  els.btnVerifyPhoto.disabled = true;
  els.btnVerifyLabel.textContent = 'Verify Photo';
  els.auditProgressWrap.classList.remove('visible');
  els.autofixBar.classList.remove('visible');
  els.btnAutofixAll.disabled = true;
  els.telemetryPills.innerHTML = '';
  els.shaPill.textContent = '';
  els.captionLatency.textContent = '';
  els.captionDims.textContent = '630 × 810 px · 35×45 mm';
  els.btnDownloadDigital.disabled = true;
  els.btnDownloadPrint.disabled = true;

  renderPendingChecklist();
}

function wireAriaTabs(tabsSelector, activateFn) {
  const tabs = Array.from(document.querySelectorAll(tabsSelector));
  const selectTab = (tab, moveFocus = false) => {
    tabs.forEach((t) => {
      const active = t === tab;
      t.classList.toggle('active', active);
      t.setAttribute('aria-selected', String(active));
      t.tabIndex = active ? 0 : -1;
    });
    activateFn(tab);
    if (moveFocus) tab.focus();
  };
  tabs.forEach((tab, idx) => {
    tab.addEventListener('click', () => selectTab(tab, false));
    tab.addEventListener('keydown', (e) => {
      let nextIdx = null;
      if (e.key === 'ArrowRight') nextIdx = (idx + 1) % tabs.length;
      else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === 'Home') nextIdx = 0;
      else if (e.key === 'End') nextIdx = tabs.length - 1;
      if (nextIdx !== null) {
        e.preventDefault();
        selectTab(tabs[nextIdx], true);
      }
    });
  });
}

// ==========================================================================
// Event Bindings
// ==========================================================================

els.btnVerifyPhoto.addEventListener('click', verifyUploadedPhoto);
els.btnClearPhoto.addEventListener('click', clearPhotoSession);

// Top Navigation Tabs (Passport Photo & Signature)
wireAriaTabs('.mode-tab', (tab) => {
  const target = tab.dataset.tab;
  document.querySelectorAll('.tab-panel').forEach((p) => p.classList.toggle('active', p.id === `panel-${target}`));
});

// Fine-Tuning Adjustment Sub-Tabs
wireAriaTabs('.adj-tab', (tab) => {
  const target = tab.dataset.adjTab;
  document.querySelectorAll('.adj-pane').forEach((p) => p.classList.toggle('active', p.id === `adj-pane-${target}`));
});

// Upload triggers
$('btn-choose-file').addEventListener('click', (e) => { e.stopPropagation(); els.photoInput.click(); });
$('btn-replace-photo').addEventListener('click', () => els.photoInput.click());
els.dropzone.addEventListener('click', () => els.photoInput.click());
els.dropzone.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); els.photoInput.click(); } });
els.photoInput.addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  if (file) handlePhotoFile(file);
  e.target.value = '';
});

$('stage-viewport').addEventListener('dragover', (e) => { e.preventDefault(); els.dropzone.classList.add('drag-over'); });
$('stage-viewport').addEventListener('dragleave', () => els.dropzone.classList.remove('drag-over'));
$('stage-viewport').addEventListener('drop', (e) => {
  e.preventDefault();
  els.dropzone.classList.remove('drag-over');
  const file = e.dataTransfer?.files?.[0];
  if (file) handlePhotoFile(file);
});

$('btn-try-sample').addEventListener('click', async (e) => {
  e.stopPropagation();
  const resp = await fetch('/samples/demo_portrait.jpg');
  const blob = await resp.blob();
  await handlePhotoFile(new File([blob], 'sample_portrait.jpg', { type: 'image/jpeg' }));
});

// View Mode Pills & Before/After Split Slider
viewButtons.forEach((btn) => btn.addEventListener('click', () => { if (!btn.disabled) applyViewMode(btn.dataset.view); }));
els.splitRange.addEventListener('input', (e) => {
  const pct = Number(e.target.value);
  els.splitBeforeWrap.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
  els.splitDivider.style.left = `${pct}%`;
});

// Auto-Fix All + Delegated Per-Issue Fix buttons
els.btnAutofixAll.addEventListener('click', () => runAutoFix(null));
document.addEventListener('click', (e) => {
  const btn = e.target.closest?.('[data-fix-code]');
  if (btn) runAutoFix(btn.getAttribute('data-fix-code'));
});

// Debounced Manual Fine-Tuning Sliders
const scheduleReprocess = () => {
  clearTimeout(sliderTimer);
  sliderTimer = setTimeout(() => runManualPipeline('Updating preview & re-checking…'), 150);
};

els.toggleCleanBg.addEventListener('change', () => { clearTimeout(sliderTimer); state.adj.cleanBackground = els.toggleCleanBg.checked; runManualPipeline(); });
els.toggleRedEye.addEventListener('change', () => { clearTimeout(sliderTimer); state.adj.fixRedEyes = els.toggleRedEye.checked; runManualPipeline(); });

els.sliderRotate.addEventListener('input', () => {
  state.adj.rotateDeg = Number(els.sliderRotate.value);
  els.rotateVal.textContent = `${state.adj.rotateDeg > 0 ? '+' : ''}${state.adj.rotateDeg.toFixed(1)}°`;
  scheduleReprocess();
});
els.sliderZoom.addEventListener('input', () => {
  const pct = Number(els.sliderZoom.value);
  state.adj.zoomAdjust = pct / 100;
  els.zoomVal.textContent = `${pct}%`;
  scheduleReprocess();
});
els.sliderNudgeX.addEventListener('input', () => {
  const v = Number(els.sliderNudgeX.value);
  state.adj.nudgeX = v / 100;
  els.nudgeXVal.textContent = `${v > 0 ? '+' : ''}${v}%`;
  scheduleReprocess();
});
els.sliderNudgeY.addEventListener('input', () => {
  const v = Number(els.sliderNudgeY.value);
  state.adj.nudgeY = v / 100;
  els.nudgeYVal.textContent = `${v > 0 ? '+' : ''}${v}%`;
  scheduleReprocess();
});
els.sliderExposure.addEventListener('input', () => {
  state.adj.exposure = Number(els.sliderExposure.value);
  els.exposureVal.textContent = `${state.adj.exposure > 0 ? '+' : ''}${state.adj.exposure}`;
  scheduleReprocess();
});
els.sliderShadowFill.addEventListener('input', () => {
  state.adj.shadowFill = Number(els.sliderShadowFill.value);
  els.shadowFillVal.textContent = `${state.adj.shadowFill > 0 ? '+' : ''}${state.adj.shadowFill}`;
  scheduleReprocess();
});
els.sliderContrast.addEventListener('input', () => {
  state.adj.contrast = Number(els.sliderContrast.value);
  els.contrastVal.textContent = `${state.adj.contrast > 0 ? '+' : ''}${state.adj.contrast}`;
  scheduleReprocess();
});
els.sliderWarmth.addEventListener('input', () => {
  state.adj.wbGains = null;
  state.adj.warmth = Number(els.sliderWarmth.value);
  els.warmthVal.textContent = `${state.adj.warmth > 0 ? '+' : ''}${state.adj.warmth}`;
  scheduleReprocess();
});
els.sliderHighlights.addEventListener('input', () => {
  state.adj.highlightRecovery = Number(els.sliderHighlights.value);
  els.highlightsVal.textContent = `${state.adj.highlightRecovery}%`;
  scheduleReprocess();
});
els.sliderEdge.addEventListener('input', () => {
  state.adj.edgeTightness = Number(els.sliderEdge.value);
  els.edgeVal.textContent = `${state.adj.edgeTightness}%`;
  scheduleReprocess();
});

els.btnResetAll.addEventListener('click', () => {
  clearTimeout(sliderTimer);
  state.adj = { ...DEFAULT_ADJUSTMENTS };
  syncSlidersFromState();
  runManualPipeline('Resetting adjustments…');
});

els.filenameInput.addEventListener('input', () => {
  els.filenamePreview.textContent = sanitizeFilename(els.filenameInput.value);
  state.printSheetResult = null;
});

// Strict Fail-Closed Downloads
els.btnDownloadDigital.addEventListener('click', () => {
  if (!state.lastResult?.passed || !state.lastResult.exportResult) return;
  telemetry.trackDownload('digital');
  triggerDownload(state.lastResult.exportResult.blob, sanitizeFilename(els.filenameInput.value));
});

els.btnDownloadPrint.addEventListener('click', async () => {
  if (!state.lastResult?.passed || !state.lastResult.finalCanvas) return;
  const cleanName = sanitizeFilename(els.filenameInput.value);
  if (!state.printSheetResult) {
    state.printSheetResult = await engine.buildPrintSheet4x6(state.lastResult.finalCanvas, cleanName);
  }
  telemetry.trackDownload('print4x6');
  triggerDownload(state.printSheetResult.encoded.blob, state.printSheetResult.encoded.filename);
});

// Signature Tab
let sigTimer = null;
let sigGen = 0;

function clearSignatureSession() {
  clearTimeout(sigTimer);
  sigGen += 1;
  const sctx = els.sigCanvas.getContext('2d');
  sctx.clearRect(0, 0, els.sigCanvas.width, els.sigCanvas.height);
  state.sigFile = null;
  state.sigResult = null;
  els.sigInput.value = '';
  els.btnDownloadSig.disabled = true;
  els.sigCaption.textContent = 'Sign with blue or black ballpoint pen on plain white paper, then click or drop a photo here.';
  els.sigStatusMsg.textContent = '';
  els.btnClearSig.hidden = true;
}

async function reprocessSignature() {
  if (!state.sigFile) return;
  const myGen = ++sigGen;
  const targetFile = state.sigFile;
  try {
    const res = await engine.formatSignature(targetFile, {
      inkThreshold: Number(els.sigThresh.value),
      contrastBoost: Number(els.sigContrast.value),
      filename: sanitizeFilename(els.sigFilename.value, 'applicant_signature'),
    });
    if (myGen !== sigGen) return;
    state.sigResult = res;
    els.btnClearSig.hidden = false;
    if (!res.passed) {
      els.sigStatusMsg.textContent = res.error || 'Could not format signature.';
      els.btnDownloadSig.disabled = true;
      return;
    }
    const sctx = els.sigCanvas.getContext('2d');
    els.sigCanvas.width = res.canvas.width;
    els.sigCanvas.height = res.canvas.height;
    sctx.clearRect(0, 0, els.sigCanvas.width, els.sigCanvas.height);
    sctx.drawImage(res.canvas, 0, 0);
    const kb = res.encoded.forensic.kb.toFixed(1);
    els.sigCaption.textContent = `${res.canvas.width} × ${res.canvas.height} px · ${kb} KB Baseline JPEG · Pure #FFFFFF Background`;
    els.sigStatusMsg.textContent = `Verified ready for Passport Seva (${kb} KB — inside 10–100 KB limit).`;
    els.btnDownloadSig.disabled = false;
  } catch (err) {
    if (myGen !== sigGen) return;
    console.error('Signature format error:', err);
    telemetry.trackError('signature_error', err, 'signature');
    state.sigResult = null;
    els.btnClearSig.hidden = false;
    els.btnDownloadSig.disabled = true;
    els.sigStatusMsg.textContent = err?.message || 'Could not read signature image. Please upload a valid JPEG, PNG, or WebP.';
  }
}

const scheduleSignatureReprocess = () => {
  clearTimeout(sigTimer);
  sigTimer = setTimeout(() => reprocessSignature(), 150);
};

$('btn-upload-sig').addEventListener('click', () => els.sigInput.click());
els.btnClearSig.addEventListener('click', clearSignatureSession);

const sigDropBox = $('sig-drop-box');
const sigStage = $('sig-stage');
if (sigDropBox) {
  sigDropBox.addEventListener('click', () => els.sigInput.click());
  sigDropBox.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); els.sigInput.click(); }
  });
}
if (sigStage) {
  sigStage.addEventListener('dragover', (e) => { e.preventDefault(); sigStage.classList.add('drag-over'); });
  sigStage.addEventListener('dragleave', () => sigStage.classList.remove('drag-over'));
  sigStage.addEventListener('drop', (e) => {
    e.preventDefault();
    sigStage.classList.remove('drag-over');
    const f = e.dataTransfer?.files?.[0];
    if (f) { state.sigFile = f; telemetry.trackSignatureUploaded(); reprocessSignature(); }
  });
}

els.sigInput.addEventListener('change', (e) => {
  const f = e.target.files?.[0];
  if (f) { state.sigFile = f; telemetry.trackSignatureUploaded(); reprocessSignature(); }
  e.target.value = '';
});
els.sigThresh.addEventListener('input', () => { els.sigThreshVal.textContent = els.sigThresh.value; scheduleSignatureReprocess(); });
els.sigContrast.addEventListener('input', () => { els.sigContrastVal.textContent = `${Number(els.sigContrast.value).toFixed(2)}×`; scheduleSignatureReprocess(); });
els.sigFilename.addEventListener('input', () => { els.sigFilenamePreview.textContent = sanitizeFilename(els.sigFilename.value, 'applicant_signature'); });
els.btnDownloadSig.addEventListener('click', () => {
  if (!state.sigResult?.passed) return;
  telemetry.trackDownload('signature');
  triggerDownload(state.sigResult.encoded.blob, sanitizeFilename(els.sigFilename.value, 'applicant_signature'));
});

// Initialize pending 19-rule list immediately & boot on-device runtime
renderPendingChecklist();

(async function boot() {
  try {
    await engine.init((msg) => { els.engineText.textContent = msg; });
    els.engineText.textContent = 'Private · On-device';
    els.enginePill.classList.add('ready');
    els.enginePill.setAttribute('data-testid', 'models-ready');
  } catch (err) {
    console.error('Model init failed:', err);
    telemetry.trackError('model_init', err, 'boot');
    els.engineText.textContent = 'Verifier failed — refresh';
  }
})();
