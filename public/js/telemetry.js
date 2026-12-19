/**
 * SevaPass Studio — Privacy-Preserving Funnel, Drop-Off & Error Telemetry Client
 *
 * - Strictly same-origin (POST /api/telemetry): zero third-party requests, zero cookies.
 * - Never sends photos, filenames, pixel data, or PII.
 * - Detects mid-flow abandonment via pagehide / visibilitychange sendBeacon.
 */

const ENDPOINT = '/api/telemetry';

function generateSessionId() {
  try {
    const existing = sessionStorage.getItem('sevapass_sid');
    if (existing && /^[a-zA-Z0-9_-]{8,64}$/.test(existing)) return existing;
  } catch {
    // sessionStorage unavailable
  }
  const bytes = new Uint8Array(12);
  if (crypto?.getRandomValues) {
    crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < bytes.length; i++) bytes[i] = Math.floor(Math.random() * 256);
  }
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
  const sid = `sess_${hex}`;
  try {
    sessionStorage.setItem('sevapass_sid', sid);
  } catch {
    // ignore
  }
  return sid;
}

function detectDeviceType() {
  const ua = navigator.userAgent || '';
  if (/iPad|Tablet/i.test(ua)) return 'tablet';
  if (/Mobi|Android|iPhone/i.test(ua)) return 'mobile';
  return 'desktop';
}

function safeReferrerHost() {
  try {
    if (!document.referrer) return '';
    const u = new URL(document.referrer);
    if (u.host === window.location.host) return '';
    return u.host.slice(0, 120);
  } catch {
    return '';
  }
}

class StudioTelemetry {
  constructor() {
    this.sessionId = generateSessionId();
    this.startedAt = Date.now();
    this.stage = 'visited';
    this.downloaded = false;
    this.abandonSent = false;
    this.lastFailedCodes = [];
    this.deviceType = detectDeviceType();
    this.referrerHost = safeReferrerHost();
    this._bindGlobalListeners();
    this.track('session_start', {
      deviceType: this.deviceType,
      referrerHost: this.referrerHost,
    });
  }

  _send(payload, useBeacon = false) {
    const body = JSON.stringify({
      sessionId: this.sessionId,
      durationMs: Math.max(0, Date.now() - this.startedAt),
      deviceType: this.deviceType,
      ...payload,
    });
    try {
      if (useBeacon && navigator.sendBeacon) {
        const blob = new Blob([body], { type: 'application/json' });
        if (navigator.sendBeacon(ENDPOINT, blob)) return;
      }
      fetch(ENDPOINT, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body,
        keepalive: true,
      }).catch(() => {});
    } catch {
      // Never impact UX
    }
  }

  track(event, extra = {}) {
    this._send({ event, ...extra }, false);
  }

  trackPhotoUploaded() {
    this.stage = 'uploaded';
    this.downloaded = false;
    this.abandonSent = false;
    this.lastFailedCodes = [];
    this.track('photo_uploaded');
  }

  trackVerifyCompleted({ status, fixableOnly, failedCodes = [], durationMs = 0 }) {
    this.lastFailedCodes = Array.isArray(failedCodes) ? failedCodes.slice(0, 25) : [];
    if (status === 'PASS') this.stage = 'verified_pass';
    else if (fixableOnly) this.stage = 'verified_fixable';
    else this.stage = 'verified_unfixable';
    this.track('verify_completed', {
      status,
      fixableOnly: Boolean(fixableOnly),
      failedCodes: this.lastFailedCodes,
      durationMs: Math.round(durationMs),
    });
  }

  trackFixClicked(fixType, targetCode = '') {
    this.track('fix_clicked', { fixType, targetCode: targetCode || '' });
  }

  trackFixCompleted({ status, failedCodes = [], durationMs = 0 }) {
    this.lastFailedCodes = Array.isArray(failedCodes) ? failedCodes.slice(0, 25) : [];
    if (status === 'PASS') this.stage = 'fixed';
    this.track('fix_completed', {
      status,
      failedCodes: this.lastFailedCodes,
      durationMs: Math.round(durationMs),
    });
  }

  trackDownload(kind = 'digital') {
    this.downloaded = true;
    this.stage = kind === 'signature' ? 'signature_downloaded' : 'downloaded';
    this.track('download', { kind });
  }

  trackSignatureUploaded() {
    if (this.stage === 'visited') this.stage = 'signature_uploaded';
    this.abandonSent = false;
    this.track('signature_uploaded');
  }

  trackError(source, errOrMsg, stage = '') {
    const message =
      errOrMsg instanceof Error
        ? errOrMsg.message || String(errOrMsg)
        : String(errOrMsg || 'Unknown error');
    const stack = errOrMsg instanceof Error && errOrMsg.stack ? String(errOrMsg.stack).slice(0, 2000) : '';
    this.track('client_error', {
      source,
      message: message.slice(0, 500),
      stack,
      stage: stage || this.stage,
      pagePath: window.location.pathname || '/',
    });
  }

  _computeAbandonStage() {
    if (this.downloaded) return null;
    if (this.stage === 'uploaded') return 'uploaded_not_verified';
    if (this.stage === 'verified_fixable') return 'verified_fixable_left';
    if (this.stage === 'verified_unfixable') return 'verified_unfixable_left';
    if (this.stage === 'verified_pass') return 'verified_pass_not_downloaded';
    if (this.stage === 'fixed') return 'fixed_not_downloaded';
    if (this.stage === 'signature_uploaded') return 'signature_uploaded_only';
    return null;
  }

  flushAbandonment() {
    if (this.abandonSent || this.downloaded) return;
    const abandonStage = this._computeAbandonStage();
    if (!abandonStage) return;
    this.abandonSent = true;
    this._send(
      {
        event: 'session_abandoned',
        abandonStage,
        furthestStage: this.stage,
        lastFailedCodes: this.lastFailedCodes,
      },
      true
    );
  }

  _bindGlobalListeners() {
    window.addEventListener('pagehide', () => this.flushAbandonment());
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'hidden') this.flushAbandonment();
    });
    window.addEventListener('error', (evt) => {
      if (!evt) return;
      this.trackError('client_runtime', evt.error || evt.message || 'Runtime error', this.stage);
    });
    window.addEventListener('unhandledrejection', (evt) => {
      this.trackError('unhandled_rejection', evt?.reason || 'Unhandled promise rejection', this.stage);
    });
  }
}

export const telemetry = new StudioTelemetry();
