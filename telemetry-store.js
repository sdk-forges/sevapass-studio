/**
 * SevaPass Studio — Privacy-Preserving Telemetry, Drop-Off & Error Store
 *
 * - On Cloud Run (K_SERVICE set, or TELEMETRY_STORE=firestore): persists to
 *   Cloud Firestore Enterprise database `sevapass-studio-db` via firebase-admin
 *   and emits structured Cloud Logging JSON entries.
 * - Locally without K_SERVICE: falls back to an isolated in-memory store so
 *   local E2E tests never pollute production metrics.
 * - Zero photos, zero filenames, zero PII are ever stored.
 */

const crypto = require('crypto');
const fs = require('fs');
const path = require('path');

const ADMIN_EMAIL = (process.env.ADMIN_EMAIL || 'kondurisaideep@gmail.com').trim().toLowerCase();
const CONFIG_PATH = path.join(__dirname, 'firebase-applet-config.json');

let firebaseConfig = {
  projectId: process.env.GOOGLE_CLOUD_PROJECT || 'starlit-isotope-0c43l',
  firestoreDatabaseId: process.env.FIRESTORE_DATABASE_ID || 'sevapass-studio-db',
};
try {
  if (fs.existsSync(CONFIG_PATH)) {
    firebaseConfig = { ...firebaseConfig, ...JSON.parse(fs.readFileSync(CONFIG_PATH, 'utf8')) };
  }
} catch (err) {
  console.error(JSON.stringify({ severity: 'WARNING', event: 'firebase_config_read_failed', message: err.message }));
}

const USE_FIRESTORE =
  process.env.TELEMETRY_STORE === 'firestore' ||
  (Boolean(process.env.K_SERVICE) && process.env.TELEMETRY_STORE !== 'memory');

let adminApp = null;
let adminAuth = null;
let firestoreDb = null;
let FieldValue = null;
let Timestamp = null;

function ensureAdminApp() {
  if (adminApp && adminAuth) return adminApp;
  try {
    const { getApps, initializeApp } = require('firebase-admin/app');
    const { getAuth } = require('firebase-admin/auth');
    const { getFirestore, FieldValue: FV, Timestamp: TS } = require('firebase-admin/firestore');
    FieldValue = FV;
    Timestamp = TS;
    const apps = getApps();
    adminApp = apps.length > 0 ? apps[0] : initializeApp({ projectId: firebaseConfig.projectId });
    adminAuth = getAuth(adminApp);
    if (USE_FIRESTORE && !firestoreDb) {
      firestoreDb = getFirestore(adminApp, firebaseConfig.firestoreDatabaseId);
    }
    return adminApp;
  } catch (err) {
    console.error(JSON.stringify({ severity: 'ERROR', event: 'firebase_admin_init_failed', message: err.message }));
    return null;
  }
}

if (USE_FIRESTORE) {
  ensureAdminApp();
}

// Local isolated fallback store (used only during local dev / E2E tests)
const memStore = {
  daily: new Map(),
  sessions: new Map(),
  errors: [],
};

const ALLOWED_EVENTS = new Set([
  'session_start',
  'photo_uploaded',
  'verify_completed',
  'fix_clicked',
  'fix_completed',
  'download',
  'signature_uploaded',
  'session_abandoned',
  'client_error',
]);

const ALLOWED_ERROR_SOURCES = new Set([
  'client_runtime',
  'unhandled_rejection',
  'model_init',
  'decode_error',
  'verify_error',
  'autofix_error',
  'pipeline_error',
  'signature_error',
  'server_error',
]);

const STAGE_ORDER = {
  visited: 0,
  uploaded: 1,
  signature_uploaded: 1,
  verified_unfixable: 2,
  verified_fixable: 2,
  verified_pass: 3,
  fixed: 4,
  downloaded: 5,
  signature_downloaded: 5,
};

function utcDateKey(d = new Date()) {
  return d.toISOString().slice(0, 10);
}

function clampStr(val, maxLen) {
  if (val === undefined || val === null) return '';
  return String(val).replace(/[\u0000-\u001f]/g, ' ').trim().slice(0, maxLen);
}

function sanitizeCode(val) {
  const s = clampStr(val, 40).toUpperCase();
  return /^[A-Z0-9_]+$/.test(s) ? s : '';
}

function sanitizeCodes(arr) {
  if (!Array.isArray(arr)) return [];
  const out = [];
  for (const item of arr) {
    const c = sanitizeCode(item);
    if (c && !out.includes(c)) out.push(c);
    if (out.length >= 25) break;
  }
  return out;
}

function sanitizeSessionId(val) {
  const s = clampStr(val, 64);
  return /^[a-zA-Z0-9_-]{8,64}$/.test(s) ? s : '';
}

function sanitizeStage(val) {
  const s = clampStr(val, 40).toLowerCase();
  return /^[a-z0-9_]+$/.test(s) ? s : 'unknown';
}

function sanitizeDevice(val) {
  const s = clampStr(val, 16).toLowerCase();
  return s === 'mobile' || s === 'tablet' || s === 'desktop' ? s : 'desktop';
}

function validateTelemetryPayload(body) {
  if (!body || typeof body !== 'object' || Array.isArray(body)) {
    return { ok: false, error: 'Invalid JSON payload' };
  }
  const event = clampStr(body.event, 40);
  if (!ALLOWED_EVENTS.has(event)) {
    return { ok: false, error: 'Unsupported event type' };
  }
  const sessionId = sanitizeSessionId(body.sessionId);
  if (!sessionId) {
    return { ok: false, error: 'Invalid sessionId' };
  }
  return { ok: true, event, sessionId, data: body };
}

function ensureMemDaily(dateKey) {
  if (!memStore.daily.has(dateKey)) {
    memStore.daily.set(dateKey, {
      date: dateKey,
      sessions: 0,
      uploads: 0,
      verifies: 0,
      verifyPass: 0,
      verifyFixable: 0,
      verifyUnfixable: 0,
      autofixClicks: 0,
      singleFixClicks: 0,
      fixSuccess: 0,
      downloadsDigital: 0,
      downloadsPrint: 0,
      signatureUploads: 0,
      signatureDownloads: 0,
      abandonedTotal: 0,
      abandonedStages: {},
      failedRuleCounts: {},
      errorsCount: 0,
      updatedAt: new Date().toISOString(),
    });
  }
  return memStore.daily.get(dateKey);
}

let lastWebhookSentMs = 0;
async function maybeDispatchWebhookAlert(errorRecord) {
  const webhookUrl = process.env.ALERT_WEBHOOK_URL;
  if (!webhookUrl || !/^https:\/\//i.test(webhookUrl)) return;
  const now = Date.now();
  if (now - lastWebhookSentMs < 15000) return; // dedupe / throttle burst alerts
  lastWebhookSentMs = now;
  try {
    await fetch(webhookUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        text: `[SevaPass Studio Error] ${errorRecord.source} at ${errorRecord.stage || 'app'}: ${errorRecord.message}`,
        error: errorRecord,
      }),
      signal: AbortSignal.timeout(4000),
    });
  } catch (err) {
    console.error(JSON.stringify({ severity: 'WARNING', event: 'webhook_alert_failed', message: err.message }));
  }
}

async function recordTelemetryEvent(validated, reqMeta = {}) {
  const { event, sessionId, data } = validated;
  const dateKey = utcDateKey();
  const nowIso = new Date().toISOString();
  const ua = clampStr(reqMeta.userAgent || '', 300);

  // Structured Cloud Logging output for observability & GCP Log-Based Metrics
  const logEntry = {
    severity: event === 'client_error' ? 'ERROR' : 'INFO',
    event: `sevapass_${event}`,
    sessionId,
    date: dateKey,
  };

  if (event === 'client_error') {
    const sourceRaw = clampStr(data.source || 'client_runtime', 40);
    const source = ALLOWED_ERROR_SOURCES.has(sourceRaw) ? sourceRaw : 'client_runtime';
    const message = clampStr(data.message || 'Unknown client error', 500) || 'Unknown client error';
    const stack = clampStr(data.stack || '', 2000);
    const stage = sanitizeStage(data.stage || 'unknown');
    const pagePath = clampStr(data.pagePath || '/', 120) || '/';
    const errorId = `err_${Date.now().toString(36)}_${crypto.randomBytes(4).toString('hex')}`;

    logEntry.source = source;
    logEntry.message = message;
    logEntry.stage = stage;
    logEntry.errorId = errorId;
    console.error(JSON.stringify(logEntry));

    const errorRecord = {
      errorId,
      date: dateKey,
      source,
      message,
      stack,
      stage,
      sessionId,
      userAgent: ua,
      pagePath,
      resolved: false,
      notified: false,
      createdAt: firestoreDb && Timestamp ? Timestamp.now() : nowIso,
    };

    if (firestoreDb) {
      await Promise.all([
        firestoreDb.collection('error_logs').doc(errorId).set(errorRecord),
        firestoreDb.collection('daily_metrics').doc(dateKey).set(
          {
            date: dateKey,
            sessions: FieldValue.increment(0),
            errorsCount: FieldValue.increment(1),
            updatedAt: Timestamp.now(),
          },
          { merge: true }
        ),
      ]);
    } else {
      const d = ensureMemDaily(dateKey);
      d.errorsCount += 1;
      d.updatedAt = nowIso;
      memStore.errors.unshift(errorRecord);
      if (memStore.errors.length > 200) memStore.errors.length = 200;
    }

    maybeDispatchWebhookAlert({ ...errorRecord, createdAt: nowIso });
    return { ok: true, errorId };
  }

  // Funnel / Usage Metrics
  const incFields = {};
  let nextStage = null;
  let downloaded = false;
  let abandoned = false;
  let abandonStage = '';
  const failedCodes = sanitizeCodes(data.failedCodes || data.lastFailedCodes);
  const durationMs = Math.max(0, Math.min(86400000, Math.round(Number(data.durationMs) || 0)));
  const deviceType = sanitizeDevice(data.deviceType);
  const referrerHost = clampStr(data.referrerHost || '', 120);

  if (event === 'session_start') {
    incFields.sessions = 1;
    nextStage = 'visited';
  } else if (event === 'photo_uploaded') {
    incFields.uploads = 1;
    nextStage = 'uploaded';
  } else if (event === 'verify_completed') {
    incFields.verifies = 1;
    const status = clampStr(data.status, 16).toUpperCase();
    const fixableOnly = Boolean(data.fixableOnly);
    if (status === 'PASS') {
      incFields.verifyPass = 1;
      nextStage = 'verified_pass';
    } else if (fixableOnly) {
      incFields.verifyFixable = 1;
      nextStage = 'verified_fixable';
    } else {
      incFields.verifyUnfixable = 1;
      nextStage = 'verified_unfixable';
    }
    logEntry.status = status;
    logEntry.failedCodes = failedCodes;
  } else if (event === 'fix_clicked') {
    if (data.fixType === 'single') incFields.singleFixClicks = 1;
    else incFields.autofixClicks = 1;
  } else if (event === 'fix_completed') {
    const status = clampStr(data.status, 16).toUpperCase();
    if (status === 'PASS') {
      incFields.fixSuccess = 1;
      nextStage = 'fixed';
    }
    logEntry.status = status;
  } else if (event === 'download') {
    const kind = clampStr(data.kind, 20).toLowerCase();
    downloaded = true;
    if (kind === 'print4x6') {
      incFields.downloadsPrint = 1;
      nextStage = 'downloaded';
    } else if (kind === 'signature') {
      incFields.signatureDownloads = 1;
      nextStage = 'signature_downloaded';
    } else {
      incFields.downloadsDigital = 1;
      nextStage = 'downloaded';
    }
    logEntry.kind = kind;
  } else if (event === 'signature_uploaded') {
    incFields.signatureUploads = 1;
    nextStage = 'signature_uploaded';
  } else if (event === 'session_abandoned') {
    abandoned = true;
    abandonStage = sanitizeStage(data.abandonStage || 'left_in_middle');
    logEntry.abandonStage = abandonStage;
  }

  console.log(JSON.stringify(logEntry));

  if (firestoreDb) {
    const sessionRef = firestoreDb.collection('sessions').doc(sessionId);
    const dailyRef = firestoreDb.collection('daily_metrics').doc(dateKey);

    await firestoreDb.runTransaction(async (tx) => {
      const snap = await tx.get(sessionRef);
      const existing = snap.exists ? snap.data() : null;

      // Prevent double-counting abandonment or counting abandonment after download
      let countAbandon = false;
      if (abandoned) {
        if (existing && (existing.downloaded || existing.abandoned)) {
          return;
        }
        countAbandon = true;
      }

      // Deduplicate session_start if repeated in same session
      if (event === 'session_start' && existing) {
        return;
      }

      const prevStage = existing?.furthestStage || 'visited';
      const resolvedStage =
        nextStage && (STAGE_ORDER[nextStage] ?? 0) >= (STAGE_ORDER[prevStage] ?? 0)
          ? nextStage
          : prevStage;

      const sessionDoc = {
        sessionId,
        date: existing?.date || dateKey,
        furthestStage: resolvedStage,
        downloaded: Boolean(existing?.downloaded || downloaded),
        abandoned: Boolean(existing?.downloaded || downloaded ? false : (existing?.abandoned || countAbandon)),
        abandonStage: existing?.downloaded || downloaded ? '' : (countAbandon ? abandonStage : (existing?.abandonStage || '')),
        lastFailedCodes: failedCodes.length ? failedCodes : (existing?.lastFailedCodes || []),
        deviceType: existing?.deviceType || deviceType,
        referrerHost: existing?.referrerHost || referrerHost,
        durationMs: Math.max(Number(existing?.durationMs) || 0, durationMs),
        createdAt: existing?.createdAt || Timestamp.now(),
        updatedAt: Timestamp.now(),
      };
      tx.set(sessionRef, sessionDoc, { merge: true });

      const dailyUpdate = {
        date: dateKey,
        sessions: FieldValue.increment(incFields.sessions || 0),
        updatedAt: Timestamp.now(),
      };
      for (const [k, v] of Object.entries(incFields)) {
        if (k !== 'sessions' && v) dailyUpdate[k] = FieldValue.increment(v);
      }
      if (countAbandon) {
        dailyUpdate.abandonedTotal = FieldValue.increment(1);
        dailyUpdate.abandonedStages = { [abandonStage]: FieldValue.increment(1) };
      }
      if (event === 'verify_completed' && failedCodes.length > 0) {
        dailyUpdate.failedRuleCounts = {};
        for (const c of failedCodes) {
          dailyUpdate.failedRuleCounts[c] = FieldValue.increment(1);
        }
      }
      tx.set(dailyRef, dailyUpdate, { merge: true });
    });
  } else {
    const existing = memStore.sessions.get(sessionId);
    if (abandoned && existing && (existing.downloaded || existing.abandoned)) {
      return { ok: true };
    }
    if (event === 'session_start' && existing) {
      return { ok: true };
    }
    const prevStage = existing?.furthestStage || 'visited';
    const resolvedStage =
      nextStage && (STAGE_ORDER[nextStage] ?? 0) >= (STAGE_ORDER[prevStage] ?? 0)
        ? nextStage
        : prevStage;

    memStore.sessions.set(sessionId, {
      sessionId,
      date: existing?.date || dateKey,
      furthestStage: resolvedStage,
      downloaded: Boolean(existing?.downloaded || downloaded),
      abandoned: Boolean(existing?.downloaded || downloaded ? false : (existing?.abandoned || abandoned)),
      abandonStage: existing?.downloaded || downloaded ? '' : (abandoned ? abandonStage : (existing?.abandonStage || '')),
      lastFailedCodes: failedCodes.length ? failedCodes : (existing?.lastFailedCodes || []),
      deviceType: existing?.deviceType || deviceType,
      referrerHost: existing?.referrerHost || referrerHost,
      durationMs: Math.max(Number(existing?.durationMs) || 0, durationMs),
      createdAt: existing?.createdAt || nowIso,
      updatedAt: nowIso,
    });
    if (memStore.sessions.size > 1000) {
      const oldest = memStore.sessions.keys().next().value;
      memStore.sessions.delete(oldest);
    }

    const d = ensureMemDaily(dateKey);
    for (const [k, v] of Object.entries(incFields)) {
      d[k] = (d[k] || 0) + v;
    }
    if (abandoned) {
      d.abandonedTotal += 1;
      d.abandonedStages[abandonStage] = (d.abandonedStages[abandonStage] || 0) + 1;
    }
    if (event === 'verify_completed' && failedCodes.length > 0) {
      for (const c of failedCodes) {
        d.failedRuleCounts[c] = (d.failedRuleCounts[c] || 0) + 1;
      }
    }
    d.updatedAt = nowIso;
  }

  return { ok: true };
}

async function recordServerError(err, reqPath = '/') {
  const sessionId = `srv_${Date.now().toString(36)}_${crypto.randomBytes(3).toString('hex')}`;
  try {
    await recordTelemetryEvent(
      {
        event: 'client_error',
        sessionId,
        data: {
          source: 'server_error',
          message: err?.message || 'Unhandled server error',
          stack: err?.stack || '',
          stage: 'server',
          pagePath: reqPath,
        },
      },
      { userAgent: 'server' }
    );
  } catch {
    // Never throw inside error handler
  }
}

async function verifyAdminRequest(req) {
  const authHeader = String(req.headers.authorization || '');
  if (!authHeader.startsWith('Bearer ')) {
    return { ok: false, status: 401, error: 'Missing Bearer token' };
  }
  const token = authHeader.slice(7).trim();
  if (!token || token.length < 20) {
    return { ok: false, status: 401, error: 'Invalid Bearer token' };
  }
  const app = ensureAdminApp();
  if (!app || !adminAuth) {
    return { ok: false, status: 503, error: 'Auth verifier unavailable' };
  }
  try {
    const decoded = await adminAuth.verifyIdToken(token, true);
    const email = String(decoded.email || '').trim().toLowerCase();
    if (!decoded.email_verified || email !== ADMIN_EMAIL) {
      return { ok: false, status: 403, error: 'Access restricted to studio owner' };
    }
    return { ok: true, user: { uid: decoded.uid, email } };
  } catch (err) {
    return { ok: false, status: 401, error: 'Invalid or expired ID token' };
  }
}

function serializeTimestamp(val) {
  if (!val) return null;
  if (typeof val.toDate === 'function') return val.toDate().toISOString();
  return String(val);
}

async function getAdminMetricsSummary(days = 14) {
  const clampedDays = Math.max(1, Math.min(90, Math.round(Number(days) || 14)));
  const dateKeys = [];
  const now = new Date();
  for (let i = clampedDays - 1; i >= 0; i--) {
    const d = new Date(now.getTime() - i * 86400000);
    dateKeys.push(utcDateKey(d));
  }
  const minDate = dateKeys[0];

  let dailyDocs = [];
  let recentSessions = [];
  let errorLogs = [];

  if (firestoreDb) {
    const [dailySnap, sessSnap, errSnap] = await Promise.all([
      firestoreDb.collection('daily_metrics').where('date', '>=', minDate).orderBy('date', 'asc').limit(90).get(),
      firestoreDb.collection('sessions').orderBy('updatedAt', 'desc').limit(30).get(),
      firestoreDb.collection('error_logs').orderBy('createdAt', 'desc').limit(50).get(),
    ]);
    dailyDocs = dailySnap.docs.map((doc) => doc.data());
    recentSessions = sessSnap.docs.map((doc) => {
      const s = doc.data();
      return { ...s, createdAt: serializeTimestamp(s.createdAt), updatedAt: serializeTimestamp(s.updatedAt) };
    });
    errorLogs = errSnap.docs.map((doc) => {
      const e = doc.data();
      return {
        ...e,
        createdAt: serializeTimestamp(e.createdAt),
        resolvedAt: serializeTimestamp(e.resolvedAt),
      };
    });
  } else {
    dailyDocs = Array.from(memStore.daily.values())
      .filter((d) => d.date >= minDate)
      .sort((a, b) => a.date.localeCompare(b.date));
    recentSessions = Array.from(memStore.sessions.values())
      .sort((a, b) => String(b.updatedAt).localeCompare(String(a.updatedAt)))
      .slice(0, 30);
    errorLogs = memStore.errors.slice(0, 50);
  }

  const dailyByDate = new Map(dailyDocs.map((d) => [d.date, d]));
  const totals = {
    sessions: 0,
    uploads: 0,
    verifies: 0,
    verifyPass: 0,
    verifyFixable: 0,
    verifyUnfixable: 0,
    autofixClicks: 0,
    singleFixClicks: 0,
    fixSuccess: 0,
    downloadsDigital: 0,
    downloadsPrint: 0,
    signatureUploads: 0,
    signatureDownloads: 0,
    abandonedTotal: 0,
    errorsCount: 0,
  };
  const abandonedStages = {};
  const failedRuleCounts = {};
  const dailySeries = [];

  for (const dk of dateKeys) {
    const row = dailyByDate.get(dk) || { date: dk };
    const cleanRow = { date: dk };
    for (const k of Object.keys(totals)) {
      const val = Number(row[k]) || 0;
      cleanRow[k] = val;
      totals[k] += val;
    }
    dailySeries.push(cleanRow);

    if (row.abandonedStages && typeof row.abandonedStages === 'object') {
      for (const [st, cnt] of Object.entries(row.abandonedStages)) {
        abandonedStages[st] = (abandonedStages[st] || 0) + (Number(cnt) || 0);
      }
    }
    if (row.failedRuleCounts && typeof row.failedRuleCounts === 'object') {
      for (const [code, cnt] of Object.entries(row.failedRuleCounts)) {
        failedRuleCounts[code] = (failedRuleCounts[code] || 0) + (Number(cnt) || 0);
      }
    }
  }

  const topFailedRules = Object.entries(failedRuleCounts)
    .map(([code, count]) => ({ code, count }))
    .sort((a, b) => b.count - a.count)
    .slice(0, 12);

  const openErrorsCount = errorLogs.filter((e) => !e.resolved).length;
  const uploadBase = Math.max(1, totals.uploads);
  const completionRatePct = totals.uploads
    ? Math.min(100, Math.round((totals.downloadsDigital / uploadBase) * 1000) / 10)
    : 0;
  const dropoffRatePct = totals.uploads
    ? Math.min(100, Math.round((totals.abandonedTotal / uploadBase) * 1000) / 10)
    : 0;

  return {
    storageMode: firestoreDb ? 'firestore' : 'memory',
    databaseId: firebaseConfig.firestoreDatabaseId,
    days: clampedDays,
    totals,
    completionRatePct,
    dropoffRatePct,
    openErrorsCount,
    abandonedStages,
    topFailedRules,
    dailySeries,
    recentSessions,
    errors: errorLogs,
    generatedAt: new Date().toISOString(),
  };
}

async function setErrorResolved(errorId, resolved = true) {
  const cleanId = sanitizeSessionId(errorId);
  if (!cleanId) return { ok: false, error: 'Invalid errorId' };

  if (firestoreDb) {
    const ref = firestoreDb.collection('error_logs').doc(cleanId);
    const snap = await ref.get();
    if (!snap.exists) return { ok: false, status: 404, error: 'Error log not found' };
    await ref.update({
      resolved: Boolean(resolved),
      resolvedAt: resolved ? Timestamp.now() : null,
    });
    return { ok: true, errorId: cleanId, resolved: Boolean(resolved) };
  }

  const item = memStore.errors.find((e) => e.errorId === cleanId);
  if (!item) return { ok: false, status: 404, error: 'Error log not found' };
  item.resolved = Boolean(resolved);
  item.resolvedAt = resolved ? new Date().toISOString() : null;
  return { ok: true, errorId: cleanId, resolved: Boolean(resolved) };
}

module.exports = {
  ADMIN_EMAIL,
  firebaseConfig,
  validateTelemetryPayload,
  recordTelemetryEvent,
  recordServerError,
  verifyAdminRequest,
  getAdminMetricsSummary,
  setErrorResolved,
};
