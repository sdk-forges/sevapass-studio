const express = require('express');
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');
const {
  firebaseConfig,
  validateTelemetryPayload,
  recordTelemetryEvent,
  recordServerError,
  verifyAdminRequest,
  getAdminMetricsSummary,
  setErrorResolved,
} = require('./telemetry-store');

const app = express();
app.disable('x-powered-by');
app.set('trust proxy', 1);

const PORT = Number(process.env.PORT) || 8080;
const HOST = process.env.K_SERVICE ? '0.0.0.0' : '127.0.0.1';

const PUBLIC_DIR = path.join(__dirname, 'public');
const MODELS_DIR = path.join(PUBLIC_DIR, 'models');
const FONTS_DIR = path.join(PUBLIC_DIR, 'fonts');
const MEDIAPIPE_DIR = path.join(__dirname, 'node_modules', '@mediapipe', 'tasks-vision');

// Proper MIME types for WASM, TFLite/Task models, WOFF2 fonts, and PWA manifest
express.static.mime.define({
  'application/wasm': ['wasm'],
  'application/octet-stream': ['task', 'tflite'],
  'font/woff2': ['woff2'],
  'application/manifest+json': ['webmanifest'],
});

const MIME_BY_EXT = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.webmanifest': 'application/manifest+json; charset=utf-8',
  '.xml': 'application/xml; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.wasm': 'application/wasm',
};

const COMPRESSIBLE_EXTS = new Set(Object.keys(MIME_BY_EXT));
const compressedCache = new Map();
const MAX_CACHE_ENTRIES = 96;

function getCompressedEntry(filePath, stat, encoding) {
  const key = `${filePath}:${stat.mtimeMs}:${encoding}`;
  const hit = compressedCache.get(key);
  if (hit) return hit;

  const raw = fs.readFileSync(filePath);
  let body = raw;
  if (encoding === 'br') {
    const ext = path.extname(filePath).toLowerCase();
    body = zlib.brotliCompressSync(raw, {
      params: {
        [zlib.constants.BROTLI_PARAM_QUALITY]: ext === '.wasm' ? 5 : 6,
      },
    });
  } else if (encoding === 'gzip') {
    body = zlib.gzipSync(raw, { level: 6 });
  }

  if (compressedCache.size >= MAX_CACHE_ENTRIES) {
    const oldestKey = compressedCache.keys().next().value;
    compressedCache.delete(oldestKey);
  }
  const entry = {
    body,
    etag: `W/"${stat.size.toString(16)}-${Math.floor(stat.mtimeMs).toString(16)}-${encoding}"`,
  };
  compressedCache.set(key, entry);
  return entry;
}

function pickEncoding(req) {
  const accept = String(req.headers['accept-encoding'] || '').toLowerCase();
  if (accept.includes('br')) return 'br';
  if (accept.includes('gzip')) return 'gzip';
  return 'identity';
}

function sendCompressedFile(req, res, filePath, { cacheControl }) {
  let stat;
  try {
    stat = fs.statSync(filePath);
    if (!stat.isFile()) return false;
  } catch {
    return false;
  }

  const ext = path.extname(filePath).toLowerCase();
  const mime = MIME_BY_EXT[ext];
  if (!mime) return false;

  const encoding = pickEncoding(req);
  const entry = getCompressedEntry(filePath, stat, encoding);

  res.setHeader('Content-Type', mime);
  res.setHeader('Cache-Control', cacheControl);
  res.setHeader('ETag', entry.etag);
  res.setHeader('Vary', 'Accept-Encoding');
  if (encoding !== 'identity') {
    res.setHeader('Content-Encoding', encoding);
  }

  if (req.headers['if-none-match'] === entry.etag) {
    res.status(304).end();
    return true;
  }

  res.setHeader('Content-Length', String(entry.body.length));
  if (req.method === 'HEAD') {
    res.status(200).end();
  } else {
    res.status(200).send(entry.body);
  }
  return true;
}

function createCompressedStaticMiddleware(rootDir, { cacheControl, allowRelPath = null }) {
  const resolvedRoot = path.resolve(rootDir);
  return (req, res, next) => {
    if (req.method !== 'GET' && req.method !== 'HEAD') return next();
    let relPath;
    try {
      relPath = decodeURIComponent(req.path || '/');
    } catch {
      return res.status(400).type('text/plain').send('Bad Request');
    }
    if (relPath === '/') relPath = '/index.html';
    if (allowRelPath && !allowRelPath(relPath)) {
      return res.status(404).type('text/plain').send('Not Found');
    }

    const candidate = path.resolve(resolvedRoot, `.${relPath}`);
    if (candidate !== resolvedRoot && !candidate.startsWith(resolvedRoot + path.sep)) {
      return res.status(403).type('text/plain').send('Forbidden');
    }

    const ext = path.extname(candidate).toLowerCase();
    if (!COMPRESSIBLE_EXTS.has(ext)) return next();

    if (sendCompressedFile(req, res, candidate, { cacheControl })) {
      return;
    }
    return next();
  };
}

// Strict HTTP Security Headers for Public Studio (zero external origins — 100% self-hosted)
const PUBLIC_CSP_HEADER = [
  "default-src 'self'",
  "script-src 'self' 'wasm-unsafe-eval'",
  "style-src 'self' 'unsafe-inline'",
  "font-src 'self'",
  "img-src 'self' blob: data:",
  "connect-src 'self' blob: data:",
  "worker-src 'self' blob:",
  "object-src 'none'",
  "base-uri 'self'",
  "frame-ancestors 'none'",
  "form-action 'self'",
].join('; ');

// Admin Dashboard CSP allows Google Sign-In popup & Firebase Auth token exchange only on /admin
const ADMIN_CSP_HEADER = [
  "default-src 'self'",
  "script-src 'self' https://apis.google.com https://accounts.google.com",
  "style-src 'self' 'unsafe-inline'",
  "font-src 'self'",
  "img-src 'self' data: https://*.googleusercontent.com",
  "connect-src 'self' https://identitytoolkit.googleapis.com https://securetoken.googleapis.com https://www.googleapis.com",
  `frame-src 'self' https://${firebaseConfig.authDomain} https://accounts.google.com`,
  "object-src 'none'",
  "base-uri 'self'",
  "frame-ancestors 'none'",
  "form-action 'self'",
].join('; ');

app.use((req, res, next) => {
  const isAdminPage = req.path === '/admin' || req.path === '/admin.html';
  const host = String(req.hostname || '').toLowerCase();
  const isDuplicateRunAppHost = host.endsWith('.run.app');
  const isHttps = req.secure || String(req.headers['x-forwarded-proto'] || '').toLowerCase() === 'https';

  res.setHeader('Content-Security-Policy', isAdminPage ? ADMIN_CSP_HEADER : PUBLIC_CSP_HEADER);
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('X-Frame-Options', 'DENY');
  res.setHeader('Referrer-Policy', isAdminPage ? 'strict-origin-when-cross-origin' : 'no-referrer');
  res.setHeader('Permissions-Policy', 'camera=(), microphone=(), geolocation=()');
  if (isHttps) {
    res.setHeader('Strict-Transport-Security', 'max-age=31536000; includeSubDomains');
  }
  if (isAdminPage || req.path.startsWith('/api/') || isDuplicateRunAppHost) {
    res.setHeader('X-Robots-Tag', 'noindex, nofollow');
  }
  next();
});

// Simple sliding-window per-IP rate limiter for telemetry ingestion
const rateBuckets = new Map();
function checkTelemetryRateLimit(ip, isErrorEvent) {
  const now = Date.now();
  const windowMs = 60_000;
  let bucket = rateBuckets.get(ip);
  if (!bucket || now - bucket.windowStart > windowMs) {
    bucket = { windowStart: now, total: 0, errors: 0 };
    rateBuckets.set(ip, bucket);
    if (rateBuckets.size > 4000) {
      const oldestKey = rateBuckets.keys().next().value;
      rateBuckets.delete(oldestKey);
    }
  }
  bucket.total += 1;
  if (isErrorEvent) bucket.errors += 1;
  if (bucket.total > 120 || (isErrorEvent && bucket.errors > 20)) {
    return false;
  }
  return true;
}

// Parse small JSON / sendBeacon text/plain bodies on API routes only
const apiJsonParser = express.json({
  limit: '8kb',
  type: ['application/json', 'text/plain'],
});

// Health endpoints (/health works on Cloud Run behind Google Frontend; /healthz kept for local probes)
app.get(['/health', '/healthz'], (_req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  res.status(200).json({ ok: true });
});

// Same-origin privacy-preserving telemetry & error reporting endpoint
app.post('/api/telemetry', apiJsonParser, async (req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  const validated = validateTelemetryPayload(req.body);
  if (!validated.ok) {
    return res.status(400).json({ ok: false, error: validated.error });
  }
  const ip = String(req.ip || req.socket?.remoteAddress || 'unknown');
  if (!checkTelemetryRateLimit(ip, validated.event === 'client_error')) {
    res.setHeader('Retry-After', '60');
    return res.status(429).json({ ok: false, error: 'Rate limit exceeded' });
  }
  try {
    const result = await recordTelemetryEvent(validated, {
      userAgent: req.headers['user-agent'] || '',
    });
    return res.status(202).json(result);
  } catch (err) {
    console.error(JSON.stringify({ severity: 'ERROR', event: 'telemetry_write_failed', message: err.message }));
    return res.status(500).json({ ok: false, error: 'Failed to record telemetry' });
  }
});

// Public Firebase Web App config for /admin Google Sign-In initialization (zero secrets)
app.get('/api/admin/config', (_req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  res.status(200).json({
    apiKey: firebaseConfig.apiKey,
    authDomain: firebaseConfig.authDomain,
    projectId: firebaseConfig.projectId,
    appId: firebaseConfig.appId,
  });
});

// Owner-protected Admin Metrics & Error Feed API (Firebase Admin ID token verified)
app.get('/api/admin/metrics', async (req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  const authRes = await verifyAdminRequest(req);
  if (!authRes.ok) {
    return res.status(authRes.status).json({ ok: false, error: authRes.error });
  }
  try {
    const summary = await getAdminMetricsSummary(req.query.days);
    return res.status(200).json({ ok: true, owner: authRes.user.email, ...summary });
  } catch (err) {
    await recordServerError(err, req.path);
    return res.status(500).json({ ok: false, error: 'Failed to load metrics' });
  }
});

app.post('/api/admin/errors/:errorId/resolve', apiJsonParser, async (req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  const authRes = await verifyAdminRequest(req);
  if (!authRes.ok) {
    return res.status(authRes.status).json({ ok: false, error: authRes.error });
  }
  try {
    const resolved = req.body && typeof req.body.resolved === 'boolean' ? req.body.resolved : true;
    const out = await setErrorResolved(req.params.errorId, resolved);
    if (!out.ok) {
      return res.status(out.status || 400).json(out);
    }
    return res.status(200).json(out);
  } catch (err) {
    await recordServerError(err, req.path);
    return res.status(500).json({ ok: false, error: 'Failed to update error log' });
  }
});

// Owner Analytics & Error Dashboard page
app.get(['/admin', '/admin.html'], (req, res) => {
  if (!sendCompressedFile(req, res, path.join(PUBLIC_DIR, 'admin.html'), { cacheControl: 'no-store' })) {
    res.status(404).type('text/plain').send('Not Found');
  }
});

// Long-term cache for immutable ML models and self-hosted WOFF2 fonts
app.use(
  '/models',
  express.static(MODELS_DIR, {
    maxAge: '7d',
    immutable: true,
    fallthrough: false,
  })
);

app.use(
  '/fonts',
  express.static(FONTS_DIR, {
    maxAge: '30d',
    immutable: true,
    fallthrough: false,
  })
);

// Strictly whitelist only the MediaPipe bundle + WASM runtime (never expose full node_modules package)
const isAllowedMediapipePath = (relPath) =>
  relPath === '/vision_bundle.mjs' ||
  /^\/wasm\/vision_wasm(?:_module|_nosimd)?_internal\.(?:js|wasm)$/.test(relPath);

app.use(
  '/vendor/mediapipe',
  createCompressedStaticMiddleware(MEDIAPIPE_DIR, {
    cacheControl: 'public, max-age=604800, immutable',
    allowRelPath: isAllowedMediapipePath,
  }),
  (_req, res) => {
    res.status(404).type('text/plain').send('Not Found');
  }
);

// Static public assets with Brotli/Gzip compression for HTML, CSS, JS, SVG, XML, TXT, WebManifest
app.use(
  createCompressedStaticMiddleware(PUBLIC_DIR, {
    cacheControl: 'public, max-age=0',
    allowRelPath: (relPath) => relPath !== '/admin.html',
  })
);

app.use(
  express.static(PUBLIC_DIR, {
    maxAge: '1d',
    etag: true,
    index: false,
  })
);

// Exact root route only — unknown paths return 404 instead of 200 text/html
app.get('/', (req, res) => {
  sendCompressedFile(req, res, path.join(PUBLIC_DIR, 'index.html'), {
    cacheControl: 'public, max-age=0',
  });
});

app.use((_req, res) => {
  res.status(404).type('text/plain').send('Not Found');
});

// Handle malformed JSON / express.static 404 / unexpected 500 cleanly without stack leaks
app.use((err, req, res, _next) => {
  const status = err && typeof err.status === 'number' ? err.status : 500;
  if (status >= 500) {
    recordServerError(err, req.path);
  }
  if (req.path.startsWith('/api/')) {
    return res.status(status).json({
      ok: false,
      error: status === 400 ? 'Malformed JSON payload' : status === 404 ? 'Not Found' : 'Internal Server Error',
    });
  }
  return res.status(status).type('text/plain').send(status === 404 ? 'Not Found' : 'Internal Server Error');
});

const server = app.listen(PORT, HOST, () => {
  console.log(`SevaPass Studio running at http://${HOST}:${PORT}`);
});

function gracefulShutdown(signal) {
  console.log(JSON.stringify({ severity: 'INFO', event: 'server_shutdown', signal }));
  server.close(() => process.exit(0));
  setTimeout(() => process.exit(1), 8000).unref();
}

process.on('SIGTERM', () => gracefulShutdown('SIGTERM'));
process.on('SIGINT', () => gracefulShutdown('SIGINT'));
