const express = require('express');
const path = require('path');

const app = express();
const PORT = Number(process.env.PORT) || 8080;
const HOST = process.env.K_SERVICE ? '0.0.0.0' : '127.0.0.1';

// Proper MIME types for WASM & TFLite/Task model assets
express.static.mime.define({
  'application/wasm': ['wasm'],
  'application/octet-stream': ['task', 'tflite'],
});

// Long-term cache for immutable ML models and WASM binaries (fast repeat loads, low bandwidth)
app.use(
  '/models',
  express.static(path.join(__dirname, 'public', 'models'), {
    maxAge: '7d',
    immutable: true,
  })
);

app.use(
  '/vendor/mediapipe',
  express.static(path.join(__dirname, 'node_modules', '@mediapipe', 'tasks-vision'), {
    maxAge: '7d',
    immutable: true,
  })
);

app.use(
  express.static(path.join(__dirname, 'public'), {
    maxAge: '0',
    etag: true,
  })
);

app.get('/healthz', (_req, res) => {
  res.status(200).json({ ok: true });
});

app.get('*', (_req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

app.listen(PORT, HOST, () => {
  console.log(`SevaPass Studio running at http://localhost:${PORT}`);
});
