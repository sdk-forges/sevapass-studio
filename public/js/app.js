/**
 * SevaPass Studio v3 UI Controller
 * Wires:
 *  - Dual modes: Prepare & Auto-Fix (630x810) vs Check As-Is (zero edits, mirrors photopass.ai/check + 19 rules + OFIQ)
 *  - Transparent Original Upload Diagnosis banner (never hides issues found on the uploaded file!)
 *  - Monotonic runSeq & concurrency guard (zero stale verdicts or overlapping WASM runs)
 *  - 1-click Auto-Fix All, per-rule inline Fix buttons, tabbed Studio Sliders, and strict fail-closed downloads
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
  studioMode: 'prepare', // 'prepare' | 'check'
  sourceCanvas: null,
  rawBytes: null,
  origWidth: 0,
  origHeight: 0,
  origFilename: 'passport_photo.jpg',
  lastResult: null,
  printSheetResult: null,
  viewMode: 'digital',
  adj: { ...DEFAULT_ADJUSTMENTS },
  sigFile: null,
  sigResult: null,
  busy: false,
  runSeq: 0,
  pendingRunLabel: null,
  pendingFile: null,
};

let sliderTimer = null;

function escapeHtml(val) {
  return String(val ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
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
  guidesOverlay: $('guides-overlay'),
  splitLayer: $('split-layer'),
  splitBeforeWrap: $('split-before-wrap'),
  splitDivider: $('split-divider'),
  splitRange: $('split-range'),
  processingScrim: $('processing-scrim'),
  processingLabel: $('processing-label'),
  captionDims: $('caption-dims'),
  captionLatency: $('caption-latency'),

  // Mode buttons & Raw Diagnosis
  btnModePrepare: $('studio-mode-prepare'),
  btnModeCheck: $('studio-mode-check'),
  rawDiagBox: $('raw-diagnosis-box'),
  rawDiagText: $('raw-diagnosis-text'),
  btnSwitchPrepare: $('btn-switch-to-prepare'),
  btnClearPhoto: $('btn-clear-photo'),
  bioSectionTitle: $('bio-section-title'),
  binSectionTitle: $('bin-section-title'),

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
  els.warmthVal.textContent = a.wbGains ? 'Auto WB' : `${a.warmth > 0 ? '+' : ''}${a.warmth}`;
  els.sliderHighlights.value = String(a.highlightRecovery);
  els.highlightsVal.textContent = `${a.highlightRecovery}%`;
  els.sliderEdge.value = String(a.edgeTightness);
  els.edgeVal.textContent = `${a.edgeTightness}%`;
  els.toggleRedEye.checked = Boolean(a.fixRedEyes);
}

function setProcessing(active, label = 'Auditing all 19 Passport Seva + OFIQ rules & JPEG bytes...') {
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
        ? `<button class="btn-inline-fix" type="button" data-fix-code="${escapeHtml(c.code)}">Fix</button>`
        : !c.passed && allowInlineFix
        ? `<span class="tag-retake">Retake</span>`
        : '';

    row.innerHTML = `
      <div class="check-left">
        <span class="check-badge" aria-hidden="true">${c.passed ? '✓' : '✕'}</span>
        <div>
          <span class="check-name">${escapeHtml(c.label)}</span>
          <span class="check-expected">${escapeHtml(c.expected)}</span>
        </div>
      </div>
      <div class="check-right">
        <span class="check-measured">${escapeHtml(c.measured)}</span>
        ${fixBtnHtml}
      </div>
    `;
    container.appendChild(row);
  }
}

function updateGuidesOverlay(guides, canvasW, canvasH, isCheck = false) {
  if (!guides) return;
  const vbW = isCheck ? Math.max(1, canvasW) : TARGET_W;
  const vbH = isCheck ? Math.max(1, canvasH) : TARGET_H;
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

async function applyViewMode(mode) {
  state.viewMode = mode;
  for (const btn of viewButtons) btn.classList.toggle('active', btn.dataset.view === mode);
  const res = state.lastResult;
  if (!res || !res.finalCanvas) return;

  const isCheck = res.mode === 'check';
  const isPrint = !isCheck && mode === 'print';
  els.photoFrame.classList.toggle('print-mode', isPrint);
  els.guidesOverlay.classList.toggle('visible', mode === 'guides');
  els.splitLayer.classList.toggle('visible', !isCheck && mode === 'split');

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
  } else if (isCheck) {
    // Preserve exact uploaded aspect ratio in Check As-Is mode (never stretch 1:1 or 16:9 into 7:9!)
    const cw = Math.max(1, res.finalCanvas.width);
    const ch = Math.max(1, res.finalCanvas.height);
    const maxW = 480;
    const maxH = 441;
    const fitScale = Math.min(maxW / cw, maxH / ch);
    els.photoFrame.style.width = `${Math.max(120, Math.round(cw * fitScale))}px`;
    els.photoFrame.style.height = `${Math.max(120, Math.round(ch * fitScale))}px`;
    els.previewCanvas.width = cw;
    els.previewCanvas.height = ch;
    pctx.drawImage(res.finalCanvas, 0, 0);
    els.captionDims.textContent = `UNMODIFIED UPLOAD · ${state.origWidth} × ${state.origHeight} px`;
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
    els.captionDims.textContent = `PREPARED OUTPUT · 630 × 810 px · 35×45 mm @ 457 DPI`;
  }
}

async function renderResult(res, elapsedSec) {
  state.lastResult = res;
  state.printSheetResult = null;
  state.runSeq += 1;
  syncSlidersFromState();

  const isCheck = res.mode === 'check';
  const hasPreview = Boolean(res.finalCanvas);
  els.dropzone.style.display = hasPreview ? 'none' : 'block';
  els.previewWrap.classList.toggle('visible', hasPreview);
  els.btnClearPhoto.hidden = !hasPreview;

  for (const btn of viewButtons) {
    if (isCheck) {
      btn.disabled = !hasPreview || (btn.dataset.view !== 'digital' && btn.dataset.view !== 'guides');
    } else {
      btn.disabled = !hasPreview || (btn.dataset.view === 'print' && !res.passed);
    }
  }
  for (const ctrl of allAdjustmentControls) ctrl.disabled = !hasPreview || isCheck;

  if (hasPreview) {
    updateGuidesOverlay(res.guides, res.finalCanvas.width, res.finalCanvas.height, isCheck);
    const desiredView = isCheck && (state.viewMode === 'split' || state.viewMode === 'print')
      ? 'digital'
      : state.viewMode === 'print' && !res.passed
      ? 'digital'
      : state.viewMode;
    await applyViewMode(desiredView);
    els.captionLatency.textContent = `Verified in ${elapsedSec.toFixed(2)}s`;
  }

  const fixableCount = res.fixableFailedCodes?.length || 0;
  const unfixableCount = res.unfixableFailedCodes?.length || 0;
  const fixableOnly = !res.passed && fixableCount > 0 && unfixableCount === 0;

  els.auditStatus.dataset.mode = res.mode;
  els.auditStatus.dataset.status = res.status;
  els.auditStatus.dataset.failedCodes = res.failedCodes.join(',');
  els.auditStatus.dataset.fixableOnly = String(fixableOnly);
  els.auditStatus.dataset.runSeq = String(state.runSeq);

  els.bioSectionTitle.textContent = isCheck
    ? '19 Official Rules — Original Upload As-Is (Zero Edits)'
    : '19 Official Rules — Final Exported 630×810 JPEG';
  els.binSectionTitle.textContent = isCheck
    ? 'Original Uploaded File Raw-Byte Audit'
    : 'Post-Export Raw-Byte JPEG Forensic Audit';

  const rulePass = res.ruleChecks.filter((c) => c.passed).length;
  const binPass = res.binaryChecks.filter((c) => c.passed).length;
  const totalPass = rulePass + binPass;
  const totalChecks = res.ruleChecks.length + res.binaryChecks.length;
  els.verdictScore.textContent = isCheck && res.binaryChecks.length
    ? `${totalPass} / ${totalChecks}`
    : `${rulePass} / ${res.ruleChecks.length}`;
  els.bioCount.textContent = `${rulePass}/${res.ruleChecks.length}`;
  els.binCount.textContent = res.binaryChecks.length ? `${binPass}/${res.binaryChecks.length}` : 'Blocked pre-export';

  renderCheckList(els.biometricList, res.ruleChecks, !isCheck);
  renderCheckList(els.binaryList, res.binaryChecks, false);

  // Transparent Stage 0 Raw Upload Diagnosis Callout
  if (isCheck) {
    if (!res.passed) {
      els.rawDiagText.innerHTML = `<strong>As-Is Audit:</strong> Your uploaded file failed <strong>${res.failedCodes.length} check${res.failedCodes.length === 1 ? '' : 's'}</strong> and would be rejected if uploaded directly.`;
      els.btnSwitchPrepare.classList.toggle('visible', unfixableCount === 0);
      els.rawDiagBox.classList.add('visible');
    } else {
      els.rawDiagBox.classList.remove('visible');
      els.btnSwitchPrepare.classList.remove('visible');
    }
  } else if (res.rawDiagnosis?.rawIssues?.length) {
    const issueStr = escapeHtml(res.rawDiagnosis.rawIssues.join(' · '));
    els.rawDiagText.innerHTML = `<strong>Original upload had ${res.rawDiagnosis.rawIssues.length} issue${res.rawDiagnosis.rawIssues.length === 1 ? '' : 's'}:</strong> ${issueStr}. ${res.passed ? '<strong>Auto-fixed in the 630×810 output below</strong> — download &amp; upload the new file (not your original).' : 'See remaining items below.'}`;
    els.btnSwitchPrepare.classList.remove('visible');
    els.rawDiagBox.classList.add('visible');
  } else {
    els.rawDiagBox.classList.remove('visible');
    els.btnSwitchPrepare.classList.remove('visible');
  }

  if (res.passed) {
    els.verdictIcon.textContent = '✓';
    els.verdictTitle.textContent = isCheck
      ? 'Original Upload Passed All Checks As-Is'
      : 'Verified Ready for Passport Seva';
    els.verdictSub.textContent = isCheck
      ? 'Your uploaded file already passes all 19 Passport Seva + OFIQ rules and raw JPEG byte gates with zero edits.'
      : 'All 19 official Passport Seva + OFIQ rules and post-export raw JPEG byte gates passed.';
    els.autofixBar.classList.remove('visible');
    els.btnAutofixAll.disabled = true;
    els.retakeBox.classList.remove('visible');
    els.retakeList.innerHTML = '';

    const m = res.metrics;
    els.telemetryPills.innerHTML = `
      <span class="t-pill">${m.width}×${m.height} px</span>
      <span class="t-pill">${m.kb.toFixed(1)} KB</span>
      <span class="t-pill">${m.dpi || 457} DPI</span>
      <span class="t-pill">SOF0 Baseline</span>
      <span class="t-pill">Head ${m.headPctRounded ?? Math.round(m.headHeightPct)}%</span>
      <span class="t-pill">Roll ${m.eyeRollDeg >= 0 ? '+' : ''}${m.eyeRollDeg}°</span>
    `;

    if (isCheck) {
      els.btnDownloadDigital.disabled = true;
      els.btnDownloadPrint.disabled = true;
      els.shaPill.textContent = 'Original file verified as-is';
    } else {
      els.btnDownloadDigital.disabled = false;
      els.btnDownloadPrint.disabled = false;
      const hash = await shortSha256(res.exportResult.bytes);
      els.shaPill.textContent = hash ? `SHA-256: ${hash}…` : '';
    }
  } else {
    els.telemetryPills.innerHTML = '';
    els.shaPill.textContent = '';
    els.btnDownloadDigital.disabled = true;
    els.btnDownloadPrint.disabled = true;

    if (isCheck) {
      els.verdictIcon.textContent = '✕';
      els.verdictTitle.textContent = `Original Upload Failed (${res.failedCodes.length} Issue${res.failedCodes.length === 1 ? '' : 's'})`;
      els.verdictSub.textContent =
        unfixableCount === 0
          ? 'Do not upload this file as-is. Switch to "Prepare & Auto-Fix (630×810)" to fix framing/size/lighting automatically.'
          : `${unfixableCount} unfixable biometric issue${unfixableCount === 1 ? '' : 's'} detected. A fresh photo is required.`;
      els.autofixBar.classList.remove('visible');
      els.btnAutofixAll.disabled = true;
      els.retakeHeading.textContent = 'Issues Found on Uploaded File (Unmodified)';
    } else if (fixableOnly) {
      els.verdictIcon.textContent = '⚡';
      els.verdictTitle.textContent = `${fixableCount} Fixable Issue${fixableCount === 1 ? '' : 's'} Found`;
      els.verdictSub.textContent = 'Click Auto-Fix All below (or tweak sliders) and SevaPass will re-verify all 19 rules on the final JPEG.';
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
      const ruleObj = res.ruleChecks.find((r) => r.code === code);
      const binObj = res.binaryChecks.find((b) => b.code === code);
      const meta = RULE_META[code] || {
        name: binObj?.label || code.replace(/_/g, ' '),
        fixable: Boolean(binObj?.fixable),
        fix: binObj ? `Measured ${binObj.measured}; expected ${binObj.expected}.` : 'Adjust or retake photo.',
      };
      const canFixInPrepare = Boolean(ruleObj ? ruleObj.fixable : binObj ? binObj.fixable : meta.fixable);
      const isItemFixable = !isCheck && canFixInPrepare;
      const item = document.createElement('div');
      item.className = `retake-item ${isItemFixable || (isCheck && canFixInPrepare) ? 'fixable' : ''}`;
      const measuredPrefix = ruleObj ? `${escapeHtml(ruleObj.measured)} — ` : '';
      item.innerHTML = `
        <div>
          <strong>${escapeHtml(meta.name)}</strong>
          <span>${measuredPrefix}${escapeHtml(meta.fix)}</span>
        </div>
        ${
          isItemFixable
            ? `<button class="btn-inline-fix" type="button" data-fix-code="${escapeHtml(code)}">Fix</button>`
            : isCheck
            ? `<span class="tag-retake">${canFixInPrepare ? 'Fix in Prepare' : 'Retake Required'}</span>`
            : `<span class="tag-retake">Retake Required</span>`
        }
      `;
      els.retakeList.appendChild(item);
    }
    els.retakeBox.classList.add('visible');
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
    runPipeline(nextLabel);
  }
}

async function runPipeline(label) {
  if (!state.sourceCanvas || !engine.ready) return null;
  if (state.busy) {
    state.pendingRunLabel = label || 'Re-verifying updated adjustments...';
    return null;
  }
  const t0 = performance.now();
  const modeLabel =
    label ||
    (state.studioMode === 'check'
      ? 'Checking original upload As-Is (zero edits)...'
      : 'Preparing 630×810 & auditing all 19 Passport Seva + OFIQ rules...');
  setProcessing(true, modeLabel);
  try {
    await new Promise((r) => requestAnimationFrame(r));
    const res =
      state.studioMode === 'check'
        ? await engine.auditUploadedAsIs(
            state.sourceCanvas,
            state.rawBytes,
            state.origFilename,
            state.origWidth,
            state.origHeight
          )
        : await engine.processPhoto(state.sourceCanvas, {
            ...state.adj,
            filename: sanitizeFilename(els.filenameInput.value),
            rawBytes: state.rawBytes,
            origFilename: state.origFilename,
            origWidth: state.origWidth,
            origHeight: state.origHeight,
          });
    // If a newer file arrived mid-run, skip rendering stale results and immediately process the newer file
    if (state.pendingFile) return null;
    const elapsed = (performance.now() - t0) / 1000;
    await renderResult(res, elapsed);
    return res;
  } catch (err) {
    console.error('Pipeline error:', err);
    if (!state.pendingFile) {
      state.runSeq += 1;
      els.auditStatus.dataset.status = 'FAIL';
      els.auditStatus.dataset.failedCodes = 'PROCESSING_ERROR';
      els.auditStatus.dataset.runSeq = String(state.runSeq);
      els.verdictIcon.textContent = '!';
      els.verdictTitle.textContent = 'Could not process image';
      els.verdictSub.textContent = err?.message || 'Please try a standard JPEG or PNG portrait.';
      els.btnDownloadDigital.disabled = true;
      els.btnDownloadPrint.disabled = true;
    }
    return null;
  } finally {
    setProcessing(false);
    drainPendingWork();
  }
}

async function runAutoFix(targetCode = null) {
  if (!state.sourceCanvas || !state.lastResult || state.busy || state.studioMode !== 'prepare') return;
  clearTimeout(sliderTimer);
  state.pendingRunLabel = null;
  const t0 = performance.now();
  setProcessing(
    true,
    targetCode
      ? `Applying fix for ${RULE_META[targetCode]?.name || targetCode}...`
      : 'Running deterministic Auto-Fix & re-verifying final 630×810 JPEG...'
  );
  try {
    await new Promise((r) => requestAnimationFrame(r));
    const maxPasses = targetCode ? 2 : 3;
    let res = state.lastResult;
    for (let pass = 0; pass < maxPasses; pass++) {
      if (state.pendingFile) return;
      const fixableLeft = targetCode
        ? res.failedCodes.includes(targetCode) ? [targetCode] : []
        : res.fixableFailedCodes || [];
      if (!fixableLeft.length) break;
      const prevJson = JSON.stringify(state.adj);
      const nextAdj = engine.computeAutoFix(res, state.adj, targetCode);
      if (JSON.stringify(nextAdj) === prevJson) break; // prevent infinite no-op loop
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
    if (state.pendingFile) return;
    const elapsed = (performance.now() - t0) / 1000;
    await renderResult(res, elapsed);
  } catch (err) {
    console.error('Auto-Fix error:', err);
    if (!state.pendingFile) {
      state.runSeq += 1;
      els.auditStatus.dataset.status = 'FAIL';
      els.auditStatus.dataset.failedCodes = 'AUTOFIX_ERROR';
      els.auditStatus.dataset.runSeq = String(state.runSeq);
      els.verdictTitle.textContent = 'Auto-Fix failed';
      els.verdictSub.textContent = err?.message || 'Unexpected adjustment error.';
    }
  } finally {
    setProcessing(false);
    drainPendingWork();
  }
}

function setStudioMode(mode) {
  if (mode !== 'prepare' && mode !== 'check') return;
  clearTimeout(sliderTimer);
  state.studioMode = mode;
  els.btnModePrepare.classList.toggle('active', mode === 'prepare');
  els.btnModeCheck.classList.toggle('active', mode === 'check');
  els.auditStatus.dataset.mode = mode;
  if (state.sourceCanvas) {
    runPipeline();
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
  if (!engine.ready) {
    await engine.init((msg) => { els.engineText.textContent = msg; });
  }
  setProcessing(true, 'Decoding upright pixels & reading raw file bytes...');
  try {
    const decoded = await engine.decodeUploadedFile(file);
    state.sourceCanvas = decoded.canvas;
    state.rawBytes = decoded.rawBytes;
    state.origWidth = decoded.origWidth;
    state.origHeight = decoded.origHeight;
    state.origFilename = decoded.origFilename;
    state.adj = { ...DEFAULT_ADJUSTMENTS };
    syncSlidersFromState();
    setProcessing(false);
    if (state.pendingFile) {
      drainPendingWork();
      return;
    }
    await runPipeline();
  } catch (err) {
    console.error('Image decode error:', err);
    state.runSeq += 1;
    setProcessing(false);
    els.auditStatus.dataset.status = 'FAIL';
    els.auditStatus.dataset.failedCodes = 'DECODE_ERROR';
    els.auditStatus.dataset.runSeq = String(state.runSeq);
    els.verdictIcon.textContent = '!';
    els.verdictTitle.textContent = 'Unsupported or unreadable file';
    els.verdictSub.textContent = err?.message || 'Please upload a valid JPEG, PNG, or WebP photograph.';
    els.btnDownloadDigital.disabled = true;
    els.btnDownloadPrint.disabled = true;
    drainPendingWork();
  }
}

function clearPhotoSession() {
  if (state.busy) return;
  clearTimeout(sliderTimer);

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
  state.lastResult = null;
  state.printSheetResult = null;
  state.viewMode = 'digital';
  state.adj = { ...DEFAULT_ADJUSTMENTS };
  state.pendingRunLabel = null;
  state.pendingFile = null;
  state.runSeq += 1;

  els.photoInput.value = '';
  els.btnClearPhoto.hidden = true;
  els.dropzone.style.display = '';
  els.previewWrap.classList.remove('visible');
  els.photoFrame.classList.remove('print-mode');
  els.photoFrame.style.width = '';
  els.photoFrame.style.height = '';
  els.guidesOverlay.setAttribute('viewBox', `0 0 ${TARGET_W} ${TARGET_H}`);
  els.guidesOverlay.classList.remove('visible');
  els.splitLayer.classList.remove('visible');

  for (const btn of viewButtons) {
    btn.classList.toggle('active', btn.dataset.view === 'digital');
    btn.disabled = true;
  }
  for (const ctrl of allAdjustmentControls) ctrl.disabled = true;
  syncSlidersFromState();

  els.auditStatus.dataset.status = 'IDLE';
  els.auditStatus.dataset.failedCodes = '';
  els.auditStatus.dataset.fixableOnly = 'false';
  els.auditStatus.dataset.runSeq = String(state.runSeq);

  els.verdictIcon.textContent = '◎';
  els.verdictTitle.textContent = 'Upload a photo to verify';
  els.verdictSub.textContent = 'Audits all 19 official Passport Seva + OFIQ rules and raw JPEG bytes before unlocking download.';
  els.verdictScore.textContent = '0 / 19';
  els.bioCount.textContent = '—';
  els.binCount.textContent = '—';
  els.telemetryPills.innerHTML = '';
  els.biometricList.innerHTML = '';
  els.binaryList.innerHTML = '';
  els.retakeList.innerHTML = '';
  els.shaPill.textContent = '';
  els.captionLatency.textContent = '';
  els.captionDims.textContent = '630 × 810 px · 35×45 mm';
  els.rawDiagBox.classList.remove('visible');
  els.btnSwitchPrepare.classList.remove('visible');
  els.autofixBar.classList.remove('visible');
  els.btnAutofixAll.disabled = true;
  els.retakeBox.classList.remove('visible');
  els.btnDownloadDigital.disabled = true;
  els.btnDownloadPrint.disabled = true;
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

// Studio Verification Mode Switcher (Prepare vs Check As-Is)
els.btnModePrepare.addEventListener('click', () => setStudioMode('prepare'));
els.btnModeCheck.addEventListener('click', () => setStudioMode('check'));
els.btnSwitchPrepare.addEventListener('click', () => setStudioMode('prepare'));
els.btnClearPhoto.addEventListener('click', clearPhotoSession);

// Top Mode Tabs (WAI-ARIA roving tabindex + arrow keys)
wireAriaTabs('.mode-tab', (tab) => {
  const target = tab.dataset.tab;
  document.querySelectorAll('.tab-panel').forEach((p) => p.classList.toggle('active', p.id === `panel-${target}`));
});

// Studio Adjustment Sub-Tabs (WAI-ARIA roving tabindex + arrow keys)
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
const scheduleReprocess = () => {
  clearTimeout(sliderTimer);
  sliderTimer = setTimeout(() => runPipeline('Applying studio adjustment & re-verifying...'), 150);
};

els.toggleCleanBg.addEventListener('change', () => { clearTimeout(sliderTimer); state.adj.cleanBackground = els.toggleCleanBg.checked; runPipeline(); });
els.toggleRedEye.addEventListener('change', () => { clearTimeout(sliderTimer); state.adj.fixRedEyes = els.toggleRedEye.checked; runPipeline(); });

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
  runPipeline();
});

els.filenameInput.addEventListener('input', () => {
  els.filenamePreview.textContent = sanitizeFilename(els.filenameInput.value);
  state.printSheetResult = null; // invalidate cached print sheet filename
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
    if (myGen !== sigGen) return; // discard stale async run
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
    els.sigStatusMsg.textContent = `Verified ready for GPSP 2.0 (${kb} KB — inside 10–100 KB limit).`;
    els.btnDownloadSig.disabled = false;
  } catch (err) {
    if (myGen !== sigGen) return;
    console.error('Signature format error:', err);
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
    if (f) { state.sigFile = f; reprocessSignature(); }
  });
}

els.sigInput.addEventListener('change', (e) => {
  const f = e.target.files?.[0];
  if (f) { state.sigFile = f; reprocessSignature(); }
  e.target.value = '';
});
els.sigThresh.addEventListener('input', () => { els.sigThreshVal.textContent = els.sigThresh.value; scheduleSignatureReprocess(); });
els.sigContrast.addEventListener('input', () => { els.sigContrastVal.textContent = `${Number(els.sigContrast.value).toFixed(2)}×`; scheduleSignatureReprocess(); });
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
