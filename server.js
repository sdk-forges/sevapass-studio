const express = require('express');
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

const app = express();
app.disable('x-powered-by');

const PORT = Number(process.env.PORT) || 8080;
const HOST = process.env.K_SERVICE ? '0.0.0.0' : '127.0.0.1';

const PUBLIC_DIR = path.join(__dirname, 'public');
const MODELS_DIR = path.join(PUBLIC_DIR, 'models');
const FONTS_DIR = path.join(PUBLIC_DIR, 'fonts');
const MEDIAPIPE_DIR = path.join(__dirname, 'node_modules', '@mediapipe', 'tasks-vision');

// Proper MIME types for WASM, TFLite/Task models, and WOFF2 fonts
express.static.mime.define({
  'application/wasm': ['wasm'],
  'application/octet-stream': ['task', 'tflite'],
  'font/woff2': ['woff2'],
});

const MIME_BY_EXT = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.wasm': 'application/wasm',
};

const COMPRESSIBLE_EXTS = new Set(Object.keys(MIME_BY_EXT));
const compressedCache = new Map();
const MAX_CACHE_ENTRIES = 64;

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

// Strict HTTP Security Headers (zero external origins — 100% self-hosted fonts, WASM, and models)
const CSP_HEADER = [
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

app.use((_req, res, next) => {
  res.setHeader('Content-Security-Policy', CSP_HEADER);
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('X-Frame-Options', 'DENY');
  res.setHeader('Referrer-Policy', 'no-referrer');
  res.setHeader('Permissions-Policy', 'camera=(), microphone=(), geolocation=()');
  next();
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

// Static public assets with Brotli/Gzip compression for HTML, CSS, JS, and SVG
app.use(
  createCompressedStaticMiddleware(PUBLIC_DIR, {
    cacheControl: 'public, max-age=0',
  })
);

app.use(
  express.static(PUBLIC_DIR, {
    maxAge: '0',
    etag: true,
    index: false,
  })
);

// Health endpoints (/health works on Cloud Run behind Google Frontend; /healthz kept for local probes)
app.get(['/health', '/healthz'], (_req, res) => {
  res.status(200).json({ ok: true });
});

// Exact root route only — unknown paths return 404 instead of 200 text/html
app.get('/', (req, res) => {
  sendCompressedFile(req, res, path.join(PUBLIC_DIR, 'index.html'), {
    cacheControl: 'public, max-age=0',
  });
});

app.use((_req, res) => {
  res.status(404).type('text/plain').send('Not Found');
});

// Handle express.static fallthrough:false 404 errors cleanly without stack leaks
app.use((err, _req, res, _next) => {
  const status = err && typeof err.status === 'number' ? err.status : 500;
  res.status(status).type('text/plain').send(status === 404 ? 'Not Found' : 'Internal Server Error');
});

app.listen(PORT, HOST, () => {
  console.log(`SevaPass Studio running at http://${HOST}:${PORT}`);
});
