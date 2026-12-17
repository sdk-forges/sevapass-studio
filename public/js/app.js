/**
 * SevaPass Studio UI Controller
 * Zero idle animation loops, memory-clean canvas handling, strict fail-closed download gating.
 */

import { PassportStudioEngine, RETAKE_GUIDES, TARGET_W, TARGET_H } from './engine.js';
import { sanitizeFilename } from './jpeg-forensic.js';

const engine = new PassportStudioEngine();

const state = {
  sourceCanvas: null,
  lastResult: null,
  printSheetResult: null,
  viewMode: 'digital', // digital | guides | split | print
  cleanBackground: true,
  zoomAdjust: 1.0,
  nudgeY: 0.0,
  sigFile: null,
  sigResult: null,
  busy: false,
};

// DOM References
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

  toggleCleanBg: $('toggle-clean-bg'),
  sliderZoom: $('slider-zoom'),
  zoomVal: $('zoom-val'),
  sliderNudge: $('slider-nudge'),
  nudgeVal: $('nudge-val'),
  btnResetFraming: $('btn-reset-framing'),
  filenameInput: $('filename-input'),
  filenamePreview: $('filename-preview'),

  auditStatus: $('audit-status'),
  verdictIcon: $('verdict-icon'),
  verdictTitle: $('verdict-title'),
  verdictSub: $('verdict-sub'),
  verdictScore: $('verdict-score'),
  telemetryPills: $('telemetry-pills'),
  retakeBox: $('retake-box'),
  retakeList: $('retake-list'),
  biometricList: $('biometric-checklist'),
  binaryList: $('binary-checklist'),
  bioCount: $('bio-count'),
  binCount: $('bin-count'),
  btnDownloadDigital: $('download-digital'),
  btnDownloadPrint: $('download-print4x6'),
  shaPill: $('sha-pill'),

  // Signature elements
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

function setProcessing(active, label = 'Analyzing landmarks, lighting & JPEG bytes...') {
  state.busy = active;
  els.processingLabel.textContent = label;
  els.processingScrim.classList.toggle('active', active);
  if (active) {
    els.auditStatus.dataset.status = 'PROCESSING';
    els.auditStatus.dataset.failedCodes = '';
    els.btnDownloadDigital.disabled = true;
    els.btnDownloadPrint.disabled = true;
  }
}

function renderCheckList(container, checks) {
  container.innerHTML = '';
  for (const c of checks) {
    const row = document.createElement('div');
    row.className = `check-row ${c.passed ? 'pass' : 'fail'}`;
    row.innerHTML = `
      <div class="check-left">
        <span class="check-badge" aria-hidden="true">${c.passed ? '✓' : '✕'}</span>
        <div>
          <span class="check-name">${c.label}</span>
          <span class="check-expected">${c.expected}</span>
        </div>
      </div>
      <span class="check-measured">${c.measured}</span>
    `;
    container.appendChild(row);
  }
}

function updateGuidesOverlay(guides) {
  if (!guides) return;
  const setLine = (id, y) => {
    const el = $(id);
    if (el) {
      el.setAttribute('y1', String(Math.round(y)));
      el.setAttribute('y2', String(Math.round(y)));
    }
  };
  const setLbl = (id, y, text) => {
    const el = $(id);
    if (el) {
      el.setAttribute('y', String(Math.max(18, Math.round(y - 7))));
      el.textContent = text;
    }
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
  for (const btn of viewButtons) {
    btn.classList.toggle('active', btn.dataset.view === mode);
  }

  const res = state.lastResult;
  if (!res || !res.finalCanvas) return;

  const isPrint = mode === 'print';
  els.photoFrame.classList.toggle('print-mode', isPrint);
  els.guidesOverlay.classList.toggle('visible', mode === 'guides');
  els.splitLayer.classList.toggle('visible', mode === 'split');

  const pctx = els.previewCanvas.getContext('2d');

  if (isPrint) {
    if (!state.printSheetResult) {
      const cleanName = sanitizeFilename(els.filenameInput.value);
      state.printSheetResult = await engine.buildPrintSheet4x6(res.finalCanvas, cleanName);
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

  // Show preview frame if we have a rendered canvas (even on soft/framing fail so user sees why)
  const hasPreview = Boolean(res.finalCanvas);
  els.dropzone.style.display = hasPreview ? 'none' : 'block';
  els.previewWrap.classList.toggle('visible', hasPreview);

  for (const btn of viewButtons) {
    btn.disabled = !hasPreview || (btn.dataset.view === 'print' && !res.passed);
  }
  els.sliderZoom.disabled = !hasPreview;
  els.sliderNudge.disabled = !hasPreview;
  els.btnResetFraming.disabled = !hasPreview;

  if (hasPreview) {
    updateGuidesOverlay(res.guides);
    await applyViewMode(state.viewMode === 'print' && !res.passed ? 'digital' : state.viewMode);
    els.captionLatency.textContent = `Verified in ${elapsedSec.toFixed(2)}s`;
  }

  // Verdict Banner & Test Hooks
  els.auditStatus.dataset.status = res.status;
  els.auditStatus.dataset.failedCodes = res.failedCodes.join(',');

  const allChecks = [...res.biometricChecks, ...res.binaryChecks];
  const passCount = allChecks.filter((c) => c.passed).length;
  els.verdictScore.textContent = `${passCount} / ${allChecks.length}`;

  const bioPass = res.biometricChecks.filter((c) => c.passed).length;
  const binPass = res.binaryChecks.filter((c) => c.passed).length;
  els.bioCount.textContent = `${bioPass}/${res.biometricChecks.length}`;
  els.binCount.textContent = res.binaryChecks.length ? `${binPass}/${res.binaryChecks.length}` : 'Blocked pre-export';

  renderCheckList(els.biometricList, res.biometricChecks);
  renderCheckList(els.binaryList, res.binaryChecks);

  if (res.passed) {
    els.verdictIcon.textContent = '✓';
    els.verdictTitle.textContent = 'Verified Ready for Passport Seva';
    els.verdictSub.textContent = 'All biometric ICAO checks and post-export raw JPEG byte gates passed.';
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
    els.verdictIcon.textContent = '✕';
    els.verdictTitle.textContent = 'Blocked — Not Safe to Upload';
    els.verdictSub.textContent = `${res.failedCodes.length} compliance check${res.failedCodes.length === 1 ? '' : 's'} failed. Download stays locked to protect your 12 GPSP 2.0 attempts.`;
    els.telemetryPills.innerHTML = '';
    els.shaPill.textContent = '';

    els.retakeList.innerHTML = '';
    for (const code of res.failedCodes) {
      const info = RETAKE_GUIDES[code] || {
        title: code.replace(/_/g, ' '),
        fix: 'Adjust framing or retake under even lighting against a plain white wall.',
      };
      const item = document.createElement('div');
      item.className = 'retake-item';
      item.innerHTML = `<strong>${info.title}</strong><span>${info.fix}</span>`;
      els.retakeList.appendChild(item);
    }
    els.retakeBox.classList.add('visible');

    // STRICT FAIL-CLOSED GATE
    els.btnDownloadDigital.disabled = true;
    els.btnDownloadPrint.disabled = true;
  }
}

async function runPipeline() {
  if (!state.sourceCanvas || !engine.ready) return;
  const t0 = performance.now();
  setProcessing(true);
  try {
    // Yield one frame so processing spinner paints smoothly
    await new Promise((r) => requestAnimationFrame(r));
    const cleanName = sanitizeFilename(els.filenameInput.value);
    const res = await engine.processPhoto(state.sourceCanvas, {
      cleanBackground: state.cleanBackground,
      zoomAdjust: state.zoomAdjust,
      nudgeY: state.nudgeY,
      filename: cleanName,
    });
    const elapsed = (performance.now() - t0) / 1000;
    await renderResult(res, elapsed);
  } catch (err) {
    console.error('Pipeline error:', err);
    els.auditStatus.dataset.status = 'FAIL';
    els.auditStatus.dataset.failedCodes = 'PROCESSING_ERROR';
    els.verdictIcon.textContent = '!';
    els.verdictTitle.textContent = 'Could not process image';
    els.verdictSub.textContent = err?.message || 'Please try a standard JPEG or PNG portrait.';
    els.btnDownloadDigital.disabled = true;
    els.btnDownloadPrint.disabled = true;
  } finally {
    setProcessing(false);
  }
}

async function handlePhotoFile(file) {
  if (!file) return;
  if (!engine.ready) {
    await engine.init((msg) => {
      els.engineText.textContent = msg;
    });
  }
  setProcessing(true, 'Decoding upright pixels (honoring EXIF orientation)...');
  try {
    const { canvas } = await engine.decodeUprightCanvas(file);
    state.sourceCanvas = canvas;
    state.zoomAdjust = 1.0;
    state.nudgeY = 0.0;
    els.sliderZoom.value = '100';
    els.zoomVal.textContent = '100%';
    els.sliderNudge.value = '0';
    els.nudgeVal.textContent = '0%';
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

// Top Tab Navigation
document.querySelectorAll('.mode-tab').forEach((tab) => {
  tab.addEventListener('click', () => {
    const target = tab.dataset.tab;
    document.querySelectorAll('.mode-tab').forEach((t) => {
      const active = t === tab;
      t.classList.toggle('active', active);
      t.setAttribute('aria-selected', String(active));
    });
    document.querySelectorAll('.tab-panel').forEach((p) => {
      p.classList.toggle('active', p.id === `panel-${target}`);
    });
  });
});

// Upload triggers & drag-and-drop
$('btn-choose-file').addEventListener('click', (e) => {
  e.stopPropagation();
  els.photoInput.click();
});
$('btn-replace-photo').addEventListener('click', () => els.photoInput.click());
els.dropzone.addEventListener('click', () => els.photoInput.click());
els.dropzone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    els.photoInput.click();
  }
});

els.photoInput.addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  if (file) handlePhotoFile(file);
  e.target.value = '';
});

$('stage-viewport').addEventListener('dragover', (e) => {
  e.preventDefault();
  els.dropzone.classList.add('drag-over');
});
$('stage-viewport').addEventListener('dragleave', () => {
  els.dropzone.classList.remove('drag-over');
});
$('stage-viewport').addEventListener('drop', (e) => {
  e.preventDefault();
  els.dropzone.classList.remove('drag-over');
  const file = e.dataTransfer?.files?.[0];
  if (file) handlePhotoFile(file);
});

// Sample Portrait Demo
$('btn-try-sample').addEventListener('click', async (e) => {
  e.stopPropagation();
  const resp = await fetch('/samples/demo_portrait.jpg');
  const blob = await resp.blob();
  const file = new File([blob], 'sample_portrait.jpg', { type: 'image/jpeg' });
  await handlePhotoFile(file);
});

// View Mode Pills
viewButtons.forEach((btn) => {
  btn.addEventListener('click', () => {
    if (!btn.disabled) applyViewMode(btn.dataset.view);
  });
});

// Split Before/After Slider (zero-lag CSS clip-path + transform)
els.splitRange.addEventListener('input', (e) => {
  const pct = Number(e.target.value);
  els.splitBeforeWrap.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
  els.splitDivider.style.left = `${pct}%`;
});

// Studio Controls
els.toggleCleanBg.addEventListener('change', () => {
  state.cleanBackground = els.toggleCleanBg.checked;
  runPipeline();
});

let sliderTimer = null;
const scheduleReprocess = () => {
  clearTimeout(sliderTimer);
  sliderTimer = setTimeout(() => runPipeline(), 140);
};

els.sliderZoom.addEventListener('input', () => {
  const pct = Number(els.sliderZoom.value);
  state.zoomAdjust = pct / 100;
  els.zoomVal.textContent = `${pct}%`;
  scheduleReprocess();
});

els.sliderNudge.addEventListener('input', () => {
  const val = Number(els.sliderNudge.value);
  state.nudgeY = val / 100;
  els.nudgeVal.textContent = `${val > 0 ? '+' : ''}${val}%`;
  scheduleReprocess();
});

els.btnResetFraming.addEventListener('click', () => {
  state.zoomAdjust = 1.0;
  state.nudgeY = 0.0;
  state.cleanBackground = true;
  els.toggleCleanBg.checked = true;
  els.sliderZoom.value = '100';
  els.zoomVal.textContent = '100%';
  els.sliderNudge.value = '0';
  els.nudgeVal.textContent = '0%';
  runPipeline();
});

els.filenameInput.addEventListener('input', () => {
  els.filenamePreview.textContent = sanitizeFilename(els.filenameInput.value);
});

// Downloads (Strict Fail-Closed)
els.btnDownloadDigital.addEventListener('click', () => {
  if (!state.lastResult?.passed || !state.lastResult.exportResult) return;
  const cleanName = sanitizeFilename(els.filenameInput.value);
  triggerDownload(state.lastResult.exportResult.blob, cleanName);
});

els.btnDownloadPrint.addEventListener('click', async () => {
  if (!state.lastResult?.passed || !state.lastResult.finalCanvas) return;
  const cleanName = sanitizeFilename(els.filenameInput.value);
  if (!state.printSheetResult) {
    state.printSheetResult = await engine.buildPrintSheet4x6(state.lastResult.finalCanvas, cleanName);
  }
  triggerDownload(state.printSheetResult.encoded.blob, state.printSheetResult.encoded.filename);
});

// ==========================================================================
// Signature Formatter Tab
// ==========================================================================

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
  if (f) {
    state.sigFile = f;
    reprocessSignature();
  }
  e.target.value = '';
});
els.sigThresh.addEventListener('input', () => {
  els.sigThreshVal.textContent = els.sigThresh.value;
  reprocessSignature();
});
els.sigContrast.addEventListener('input', () => {
  els.sigContrastVal.textContent = `${Number(els.sigContrast.value).toFixed(2)}×`;
  reprocessSignature();
});
els.sigFilename.addEventListener('input', () => {
  els.sigFilenamePreview.textContent = sanitizeFilename(els.sigFilename.value, 'applicant_signature');
});
els.btnDownloadSig.addEventListener('click', () => {
  if (!state.sigResult?.passed) return;
  const name = sanitizeFilename(els.sigFilename.value, 'applicant_signature');
  triggerDownload(state.sigResult.encoded.blob, name);
});

// ==========================================================================
// Bootstrap On-Device Models Immediately on Load
// ==========================================================================

(async function boot() {
  try {
    await engine.init((msg) => {
      els.engineText.textContent = msg;
    });
    els.enginePill.classList.add('ready');
    els.enginePill.setAttribute('data-testid', 'models-ready');
  } catch (err) {
    console.error('Model init failed:', err);
    els.engineText.textContent = 'Model load failed — refresh page';
  }
})();
