/**
 * SevaPass Studio v2 UI Controller
 * Wires all 19 official Passport Seva rules, 1-click Auto-Fix All, per-rule inline Fix buttons,
 * tabbed Studio Adjustment sliders, and strict fail-closed download gating.
 */

import {
  PassportStudioEngine,
  DEFAULT_ADJUSTMENTS,
  RULE_META,
  TARGET_W,
  TARGET_H,
} from './engine.js';
import { sanitizeFilename } from './jpeg-forensic.js';

const engine = new PassportStudioEngine();

const state = {
  sourceCanvas: null,
  lastResult: null,
  printSheetResult: null,
  viewMode: 'digital',
  adj: { ...DEFAULT_ADJUSTMENTS },
  sigFile: null,
  sigResult: null,
  busy: false,
};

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
  guidesOverlay: $('guides-overlay'),
  splitLayer: $('split-layer'),
  splitBeforeWrap: $('split-before-wrap'),
  splitDivider: $('split-divider'),
  splitRange: $('split-range'),
  processingScrim: $('processing-scrim'),
  processingLabel: $('processing-label'),
  captionDims: $('caption-dims'),
  captionLatency: $('caption-latency'),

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
  telemetryPills: $('telemetry-pills'),
  autofixBar: $('autofix-bar'),
  autofixLabel: $('autofix-label'),
  btnAutofixAll: $('btn-autofix-all'),
  retakeBox: $('retake-box'),
  retakeHeading: $('retake-heading'),
  retakeList: $('retake-list'),
  biometricList: $('biometric-checklist'),
  binaryList: $('binary-checklist'),
  bioCount: $('bio-count'),
  binCount: $('bin-count'),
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
  sigStatusMsg: $('sig-status-msg'),
};

const viewButtons = Array.from(document.querySelectorAll('.view-pill'));
const allAdjustmentControls = [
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
  els.warmthVal.textContent = a.wbGains ? 'Auto WB' : `${a.warmth > 0 ? '+' : ''}${a.warmth}`;
  els.sliderHighlights.value = String(a.highlightRecovery);
  els.highlightsVal.textContent = `${a.highlightRecovery}%`;
  els.sliderEdge.value = String(a.edgeTightness);
  els.edgeVal.textContent = `${a.edgeTightness}%`;
  els.toggleRedEye.checked = Boolean(a.fixRedEyes);
}

function setProcessing(active, label = 'Auditing all 19 Passport Seva rules & JPEG bytes...') {
  state.busy = active;
  els.processingLabel.textContent = label;
  els.processingScrim.classList.toggle('active', active);
  if (active) {
    els.auditStatus.dataset.status = 'PROCESSING';
    els.auditStatus.dataset.failedCodes = '';
    els.btnDownloadDigital.disabled = true;
    els.btnDownloadPrint.disabled = true;
    els.btnAutofixAll.disabled = true;
  }
}

function renderCheckList(container, checks, allowInlineFix = false) {
  container.innerHTML = '';
  for (const c of checks) {
    const row = document.createElement('div');
    row.className = `check-row ${c.passed ? 'pass' : 'fail'}`;
    const fixBtnHtml =
      !c.passed && allowInlineFix && c.fixable
        ? `<button class="btn-inline-fix" type="button" data-fix-code="${c.code}">Fix</button>`
        : !c.passed && allowInlineFix
        ? `<span class="tag-retake">Retake</span>`
        : '';

    row.innerHTML = `
      <div class="check-left">
        <span class="check-badge" aria-hidden="true">${c.passed ? '✓' : '✕'}</span>
        <div>
          <span class="check-name">${c.label}</span>
          <span class="check-expected">${c.expected}</span>
        </div>
      </div>
      <div class="check-right">
        <span class="check-measured">${c.measured}</span>
        ${fixBtnHtml}
      </div>
    `;
    container.appendChild(row);
  }
}

function updateGuidesOverlay(guides) {
  if (!guides) return;
  const setLine = (id, y) => {
    const el = $(id);
    if (el) { el.setAttribute('y1', String(Math.round(y))); el.setAttribute('y2', String(Math.round(y))); }
  };
  const setLbl = (id, y, text) => {
    const el = $(id);
    if (el) { el.setAttribute('y', String(Math.max(18, Math.round(y - 7)))); el.textContent = text; }
  };
  setLine('guide-crown', guides.crownY);
  setLine('guide-eye', guides.eyeY);
  setLine('guide-chin', guides.chinY);
  setLbl('guide-crown-lbl', guides.crownY, `CROWN ${Math.round(guides.crownY)}px`);
  setLbl('guide-eye-lbl', guides.eyeY, `EYES ${Math.round(guides.eyeY)}px`);
  setLbl('guide-chin-lbl', guides.chinY, `CHIN ${Math.round(guides.chinY)}px`);
  const zone = $('guide-zone-rect');
  if (zone) {
    zone.setAttribute('y', String(Math.round(guides.crownY)));
    zone.setAttribute('height', String(Math.max(10, Math.round(guides.chinY - guides.crownY))));
  }
}

async function applyViewMode(mode) {
  state.viewMode = mode;
  for (const btn of viewButtons) btn.classList.toggle('active', btn.dataset.view === mode);
  const res = state.lastResult;
  if (!res || !res.finalCanvas) return;

  const isPrint = mode === 'print';
  els.photoFrame.classList.toggle('print-mode', isPrint);
  els.guidesOverlay.classList.toggle('visible', mode === 'guides');
  els.splitLayer.classList.toggle('visible', mode === 'split');

  const pctx = els.previewCanvas.getContext('2d');
  if (isPrint) {
    if (!state.printSheetResult) {
      state.printSheetResult = await engine.buildPrintSheet4x6(res.finalCanvas, sanitizeFilename(els.filenameInput.value));
    }
    els.previewCanvas.width = state.printSheetResult.canvas.width;
    els.previewCanvas.height = state.printSheetResult.canvas.height;
    pctx.drawImage(state.printSheetResult.canvas, 0, 0);
    els.captionDims.textContent = `1800 × 1200 px · 4×6 in @ 300 DPI (${state.printSheetResult.encoded.forensic.kb.toFixed(0)} KB)`;
  } else {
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

async function renderResult(res, elapsedSec) {
  state.lastResult = res;
  state.printSheetResult = null;
  syncSlidersFromState();

  const hasPreview = Boolean(res.finalCanvas);
  els.dropzone.style.display = hasPreview ? 'none' : 'block';
  els.previewWrap.classList.toggle('visible', hasPreview);

  for (const btn of viewButtons) {
    btn.disabled = !hasPreview || (btn.dataset.view === 'print' && !res.passed);
  }
  for (const ctrl of allAdjustmentControls) ctrl.disabled = !hasPreview;

  if (hasPreview) {
    updateGuidesOverlay(res.guides);
    await applyViewMode(state.viewMode === 'print' && !res.passed ? 'digital' : state.viewMode);
    els.captionLatency.textContent = `Verified in ${elapsedSec.toFixed(2)}s`;
  }

  const fixableCount = res.fixableFailedCodes?.length || 0;
  const unfixableCount = res.unfixableFailedCodes?.length || 0;
  const fixableOnly = !res.passed && fixableCount > 0 && unfixableCount === 0;

  els.auditStatus.dataset.status = res.status;
  els.auditStatus.dataset.failedCodes = res.failedCodes.join(',');
  els.auditStatus.dataset.fixableOnly = String(fixableOnly);

  const rulePass = res.ruleChecks.filter((c) => c.passed).length;
  const binPass = res.binaryChecks.filter((c) => c.passed).length;
  els.verdictScore.textContent = `${rulePass} / ${res.ruleChecks.length}`;
  els.bioCount.textContent = `${rulePass}/${res.ruleChecks.length}`;
  els.binCount.textContent = res.binaryChecks.length ? `${binPass}/${res.binaryChecks.length}` : 'Blocked pre-export';

  renderCheckList(els.biometricList, res.ruleChecks, true);
  renderCheckList(els.binaryList, res.binaryChecks, false);

  if (res.passed) {
    els.verdictIcon.textContent = '✓';
    els.verdictTitle.textContent = 'Verified Ready for Passport Seva';
    els.verdictSub.textContent = 'All 19 official Passport Seva rules and raw JPEG byte gates passed.';
    els.autofixBar.classList.remove('visible');
    els.btnAutofixAll.disabled = true;
    els.retakeBox.classList.remove('visible');
    els.retakeList.innerHTML = '';

    const m = res.metrics;
    els.telemetryPills.innerHTML = `
      <span class="t-pill">${m.width}×${m.height} px</span>
      <span class="t-pill">${m.kb.toFixed(1)} KB</span>
      <span class="t-pill">${m.dpi} DPI</span>
      <span class="t-pill">SOF0 Baseline</span>
      <span class="t-pill">Head ${m.headHeightPct}%</span>
      <span class="t-pill">Roll ${m.eyeRollDeg >= 0 ? '+' : ''}${m.eyeRollDeg}°</span>
    `;

    els.btnDownloadDigital.disabled = false;
    els.btnDownloadPrint.disabled = false;
    const hash = await shortSha256(res.exportResult.bytes);
    els.shaPill.textContent = hash ? `SHA-256: ${hash}…` : '';
  } else {
    els.telemetryPills.innerHTML = '';
    els.shaPill.textContent = '';
    els.btnDownloadDigital.disabled = true;
    els.btnDownloadPrint.disabled = true;

    if (fixableOnly) {
      els.verdictIcon.textContent = '⚡';
      els.verdictTitle.textContent = `${fixableCount} Fixable Issue${fixableCount === 1 ? '' : 's'} Found`;
      els.verdictSub.textContent = 'Click Auto-Fix All below (or tweak sliders) and SevaPass will re-verify all 19 rules live.';
      els.autofixLabel.textContent = `${fixableCount} photographic adjustment${fixableCount === 1 ? '' : 's'} can be fixed automatically`;
      els.btnAutofixAll.textContent = `✨ Auto-Fix All (${fixableCount})`;
      els.autofixBar.classList.add('visible');
      els.btnAutofixAll.disabled = false;
      els.retakeHeading.textContent = 'Auto-Fixable Issues — Click Fix or Use Studio Sliders';
    } else {
      els.verdictIcon.textContent = '✕';
      els.verdictTitle.textContent = 'Blocked — Retake Required';
      els.verdictSub.textContent = `${unfixableCount} unfixable biometric rule${unfixableCount === 1 ? '' : 's'} failed. Download stays locked to protect your 12 GPSP 2.0 attempts.`;
      if (fixableCount > 0) {
        els.autofixLabel.textContent = `${fixableCount} secondary issue${fixableCount === 1 ? '' : 's'} fixable, but ${unfixableCount} require a retake`;
        els.btnAutofixAll.textContent = `✨ Fix ${fixableCount} Secondary`;
        els.autofixBar.classList.add('visible');
        els.btnAutofixAll.disabled = false;
      } else {
        els.autofixBar.classList.remove('visible');
        els.btnAutofixAll.disabled = true;
      }
      els.retakeHeading.textContent = 'Download Locked — Fix or Retake Before Uploading';
    }

    els.retakeList.innerHTML = '';
    for (const code of res.failedCodes) {
      const meta = RULE_META[code] || { name: code.replace(/_/g, ' '), fixable: false, fix: 'Adjust or retake photo.' };
      const item = document.createElement('div');
      item.className = `retake-item ${meta.fixable ? 'fixable' : ''}`;
      item.innerHTML = `
        <div>
          <strong>${meta.name}</strong>
          <span>${meta.fix}</span>
        </div>
        ${
          meta.fixable
            ? `<button class="btn-inline-fix" type="button" data-fix-code="${code}">Fix</button>`
            : `<span class="tag-retake">Retake Required</span>`
        }
      `;
      els.retakeList.appendChild(item);
    }
    els.retakeBox.classList.add('visible');
  }
}

async function runPipeline(label) {
  if (!state.sourceCanvas || !engine.ready) return;
  const t0 = performance.now();
  setProcessing(true, label);
  try {
    await new Promise((r) => requestAnimationFrame(r));
    const res = await engine.processPhoto(state.sourceCanvas, {
      ...state.adj,
      filename: sanitizeFilename(els.filenameInput.value),
    });
    const elapsed = (performance.now() - t0) / 1000;
    await renderResult(res, elapsed);
    return res;
  } catch (err) {
    console.error('Pipeline error:', err);
    els.auditStatus.dataset.status = 'FAIL';
    els.auditStatus.dataset.failedCodes = 'PROCESSING_ERROR';
    els.verdictIcon.textContent = '!';
    els.verdictTitle.textContent = 'Could not process image';
    els.verdictSub.textContent = err?.message || 'Please try a standard JPEG or PNG portrait.';
    els.btnDownloadDigital.disabled = true;
    els.btnDownloadPrint.disabled = true;
    return null;
  } finally {
    setProcessing(false);
  }
}

/**
 * Deterministic Auto-Fix runner (up to 2 quick convergence passes so multi-defect photos
 * like tilt + dim + warm cast converge dead-center to 19/19 PASS in a single click).
 */
async function runAutoFix(targetCode = null) {
  if (!state.sourceCanvas || !state.lastResult || state.busy) return;
  const t0 = performance.now();
  setProcessing(true, targetCode ? `Applying fix for ${RULE_META[targetCode]?.name || targetCode}...` : 'Running deterministic Auto-Fix & re-verifying all 19 rules...');
  try {
    await new Promise((r) => requestAnimationFrame(r));
    const maxPasses = targetCode ? 1 : 2;
    let res = state.lastResult;
    for (let pass = 0; pass < maxPasses; pass++) {
      const fixableLeft = targetCode
        ? (res.failedCodes.includes(targetCode) ? [targetCode] : [])
        : (res.fixableFailedCodes || []);
      if (!fixableLeft.length) break;
      state.adj = engine.computeAutoFix(res, state.adj, targetCode);
      res = await engine.processPhoto(state.sourceCanvas, {
        ...state.adj,
        filename: sanitizeFilename(els.filenameInput.value),
      });
      if (res.passed) break;
    }
    const elapsed = (performance.now() - t0) / 1000;
    await renderResult(res, elapsed);
  } catch (err) {
    console.error('Auto-Fix error:', err);
  } finally {
    setProcessing(false);
  }
}

async function handlePhotoFile(file) {
  if (!file) return;
  if (!engine.ready) {
    await engine.init((msg) => { els.engineText.textContent = msg; });
  }
  setProcessing(true, 'Decoding upright pixels (honoring EXIF orientation)...');
  try {
    const { canvas } = await engine.decodeUprightCanvas(file);
    state.sourceCanvas = canvas;
    state.adj = { ...DEFAULT_ADJUSTMENTS };
    syncSlidersFromState();
    await runPipeline();
  } catch (err) {
    console.error('Image decode error:', err);
    setProcessing(false);
    els.auditStatus.dataset.status = 'FAIL';
    els.auditStatus.dataset.failedCodes = 'DECODE_ERROR';
    els.verdictTitle.textContent = 'Unsupported or unreadable file';
    els.verdictSub.textContent = 'Please upload a valid JPEG, PNG, or WebP photograph.';
  }
}

// ==========================================================================
// Event Bindings
// ==========================================================================

// Top Mode Tabs
document.querySelectorAll('.mode-tab').forEach((tab) => {
  tab.addEventListener('click', () => {
    const target = tab.dataset.tab;
    document.querySelectorAll('.mode-tab').forEach((t) => {
      const active = t === tab;
      t.classList.toggle('active', active);
      t.setAttribute('aria-selected', String(active));
    });
    document.querySelectorAll('.tab-panel').forEach((p) => p.classList.toggle('active', p.id === `panel-${target}`));
  });
});

// Studio Adjustment Sub-Tabs
document.querySelectorAll('.adj-tab').forEach((tab) => {
  tab.addEventListener('click', () => {
    const target = tab.dataset.adjTab;
    document.querySelectorAll('.adj-tab').forEach((t) => t.classList.toggle('active', t === tab));
    document.querySelectorAll('.adj-pane').forEach((p) => p.classList.toggle('active', p.id === `adj-pane-${target}`));
  });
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

// View Mode Pills & Split Slider
viewButtons.forEach((btn) => btn.addEventListener('click', () => { if (!btn.disabled) applyViewMode(btn.dataset.view); }));
els.splitRange.addEventListener('input', (e) => {
  const pct = Number(e.target.value);
  els.splitBeforeWrap.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
  els.splitDivider.style.left = `${pct}%`;
});

// Auto-Fix All + Delegated Inline Per-Rule Fix buttons
els.btnAutofixAll.addEventListener('click', () => runAutoFix(null));
document.addEventListener('click', (e) => {
  const btn = e.target.closest?.('[data-fix-code]');
  if (btn) runAutoFix(btn.getAttribute('data-fix-code'));
});

// Debounced Manual Studio Sliders
let sliderTimer = null;
const scheduleReprocess = () => {
  clearTimeout(sliderTimer);
  sliderTimer = setTimeout(() => runPipeline('Applying studio adjustment & re-verifying...'), 150);
};

els.toggleCleanBg.addEventListener('change', () => { state.adj.cleanBackground = els.toggleCleanBg.checked; runPipeline(); });
els.toggleRedEye.addEventListener('change', () => { state.adj.fixRedEyes = els.toggleRedEye.checked; runPipeline(); });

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
  state.adj = { ...DEFAULT_ADJUSTMENTS };
  syncSlidersFromState();
  runPipeline();
});

els.filenameInput.addEventListener('input', () => {
  els.filenamePreview.textContent = sanitizeFilename(els.filenameInput.value);
});

// Strict Fail-Closed Downloads
els.btnDownloadDigital.addEventListener('click', () => {
  if (!state.lastResult?.passed || !state.lastResult.exportResult) return;
  triggerDownload(state.lastResult.exportResult.blob, sanitizeFilename(els.filenameInput.value));
});

els.btnDownloadPrint.addEventListener('click', async () => {
  if (!state.lastResult?.passed || !state.lastResult.finalCanvas) return;
  const cleanName = sanitizeFilename(els.filenameInput.value);
  if (!state.printSheetResult) {
    state.printSheetResult = await engine.buildPrintSheet4x6(state.lastResult.finalCanvas, cleanName);
  }
  triggerDownload(state.printSheetResult.encoded.blob, state.printSheetResult.encoded.filename);
});

// Signature Tab
async function reprocessSignature() {
  if (!state.sigFile) return;
  const res = await engine.formatSignature(state.sigFile, {
    inkThreshold: Number(els.sigThresh.value),
    contrastBoost: Number(els.sigContrast.value),
    filename: sanitizeFilename(els.sigFilename.value, 'applicant_signature'),
  });
  state.sigResult = res;
  if (!res.passed) {
    els.sigStatusMsg.textContent = res.error;
    els.btnDownloadSig.disabled = true;
    return;
  }
  const sctx = els.sigCanvas.getContext('2d');
  sctx.clearRect(0, 0, els.sigCanvas.width, els.sigCanvas.height);
  sctx.drawImage(res.canvas, 0, 0);
  const kb = res.encoded.forensic.kb.toFixed(1);
  els.sigCaption.textContent = `420 × 180 px · ${kb} KB Baseline JPEG · Pure #FFFFFF Background`;
  els.sigStatusMsg.textContent = `Verified ready for GPSP 2.0 (${kb} KB — strictly under 100 KB limit).`;
  els.btnDownloadSig.disabled = false;
}

$('btn-upload-sig').addEventListener('click', () => els.sigInput.click());
els.sigInput.addEventListener('change', (e) => {
  const f = e.target.files?.[0];
  if (f) { state.sigFile = f; reprocessSignature(); }
  e.target.value = '';
});
els.sigThresh.addEventListener('input', () => { els.sigThreshVal.textContent = els.sigThresh.value; reprocessSignature(); });
els.sigContrast.addEventListener('input', () => { els.sigContrastVal.textContent = `${Number(els.sigContrast.value).toFixed(2)}×`; reprocessSignature(); });
els.sigFilename.addEventListener('input', () => { els.sigFilenamePreview.textContent = sanitizeFilename(els.sigFilename.value, 'applicant_signature'); });
els.btnDownloadSig.addEventListener('click', () => {
  if (!state.sigResult?.passed) return;
  triggerDownload(state.sigResult.encoded.blob, sanitizeFilename(els.sigFilename.value, 'applicant_signature'));
});

// Boot on-device runtime
(async function boot() {
  try {
    await engine.init((msg) => { els.engineText.textContent = msg; });
    els.enginePill.classList.add('ready');
    els.enginePill.setAttribute('data-testid', 'models-ready');
  } catch (err) {
    console.error('Model init failed:', err);
    els.engineText.textContent = 'Model load failed — refresh page';
  }
})();
