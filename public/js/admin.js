(async function initAdminDashboard() {
  const $ = (id) => document.getElementById(id);

  const authGate = $('auth-gate');
  const authError = $('auth-error');
  const btnSignIn = $('btn-google-signin');
  const btnSignOut = $('btn-sign-out');
  const standaloneWrap = $('standalone-link-wrap');
  const standaloneLink = $('standalone-signin-link');
  const dashRoot = $('dashboard-root');
  const dashMeta = $('dashboard-meta');
  const dashError = $('dash-error');
  const selectDays = $('select-days');
  const btnRefresh = $('btn-refresh');

  const STAGE_LABELS = {
    uploaded_not_verified: 'Uploaded photo, left before clicking Verify',
    verified_fixable_left: 'Verified (fixable issues), left before Auto-Fix',
    verified_unfixable_left: 'Blocked (Retake required — glasses/blur/etc.)',
    verified_pass_not_downloaded: 'Passed 19/19, left before clicking Download',
    fixed_not_downloaded: 'Auto-Fixed to 19/19, left before Downloading',
    signature_uploaded_only: 'Uploaded signature, left before Downloading',
    left_in_middle: 'Left mid-session',
  };

  function escapeHtml(val) {
    return String(val ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function showAuthError(msg, showStandalone = false) {
    authError.textContent = msg;
    authError.hidden = false;
    if (showStandalone) {
      standaloneLink.href = window.location.href;
      standaloneWrap.hidden = false;
    }
  }

  if (window.self !== window.top) {
    standaloneLink.href = window.location.href;
    standaloneWrap.hidden = false;
  }

  let auth = null;
  let currentUser = null;

  try {
    const cfgResp = await fetch('/api/admin/config', { cache: 'no-store' });
    const cfg = await cfgResp.json();
    if (!cfg?.apiKey) throw new Error('Firebase configuration missing.');
    if (!firebase.apps.length) {
      firebase.initializeApp(cfg);
    }
    auth = firebase.auth();
  } catch (err) {
    showAuthError(`Could not initialize sign-in: ${err.message}`);
    return;
  }

  async function loadMetrics() {
    if (!currentUser) return;
    dashError.hidden = true;
    dashMeta.textContent = 'Refreshing metrics…';
    try {
      const token = await currentUser.getIdToken();
      const days = Number(selectDays.value) || 14;
      const resp = await fetch(`/api/admin/metrics?days=${days}`, {
        headers: { Authorization: `Bearer ${token}` },
        cache: 'no-store',
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        if (resp.status === 403) {
          dashRoot.hidden = true;
          authGate.hidden = false;
          showAuthError(`Signed in as ${currentUser.email}, which is not authorized for Owner Analytics.`);
          return;
        }
        throw new Error(data.error || `HTTP ${resp.status}`);
      }
      renderDashboard(data);
    } catch (err) {
      dashError.textContent = `Failed to load metrics: ${err.message}`;
      dashError.hidden = false;
    }
  }

  function renderBars(container, rows, variant = '') {
    if (!rows.length) {
      container.innerHTML = '<p style="font-size:0.8rem;color:var(--ink-400);margin:0;">No data recorded yet in this period.</p>';
      return;
    }
    const maxVal = Math.max(1, ...rows.map((r) => r.value));
    container.innerHTML = rows
      .map((r) => {
        const pct = Math.max(2, Math.round((r.value / maxVal) * 100));
        return `
          <div>
            <div class="bar-row-head">
              <span>${escapeHtml(r.label)}</span>
              <span>${escapeHtml(r.display)}</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill ${variant}" style="width:${pct}%"></div>
            </div>
          </div>
        `;
      })
      .join('');
  }

  function renderDashboard(data) {
    const t = data.totals;
    const totalDownloads = t.downloadsDigital + t.downloadsPrint + t.signatureDownloads;
    dashMeta.textContent = `Signed in as ${data.owner} · Storage: ${data.storageMode} (${data.databaseId}) · Updated ${new Date(data.generatedAt).toLocaleTimeString()}`;

    $('kpi-grid').innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Sessions</div>
        <div class="kpi-value">${t.sessions}</div>
        <div class="kpi-sub">Last ${data.days} days</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Photos Uploaded</div>
        <div class="kpi-value">${t.uploads}</div>
        <div class="kpi-sub">${t.verifies} verifications</div>
      </div>
      <div class="kpi-card good">
        <div class="kpi-label">Downloaded</div>
        <div class="kpi-value">${totalDownloads}</div>
        <div class="kpi-sub">${t.downloadsDigital} JPG · ${t.downloadsPrint} 4×6 · ${t.signatureDownloads} Sig</div>
      </div>
      <div class="kpi-card good">
        <div class="kpi-label">Completion Rate</div>
        <div class="kpi-value">${data.completionRatePct}%</div>
        <div class="kpi-sub">Uploaded → Downloaded</div>
      </div>
      <div class="kpi-card ${t.abandonedTotal > 0 ? 'alert' : ''}">
        <div class="kpi-label">Left in Middle</div>
        <div class="kpi-value">${t.abandonedTotal}</div>
        <div class="kpi-sub">${data.dropoffRatePct}% drop-off rate</div>
      </div>
      <div class="kpi-card ${data.openErrorsCount > 0 ? 'alert' : 'good'}">
        <div class="kpi-label">Open Errors</div>
        <div class="kpi-value">${data.openErrorsCount}</div>
        <div class="kpi-sub">${t.errorsCount} total in ${data.days}d</div>
      </div>
    `;

    $('funnel-sub').textContent = `${data.completionRatePct}% conv`;
    renderBars(
      $('funnel-bars'),
      [
        { label: '1. Visited Studio', value: t.sessions, display: String(t.sessions) },
        { label: '2. Uploaded Photo', value: t.uploads, display: String(t.uploads) },
        { label: '3. Clicked Verify Photo', value: t.verifies, display: `${t.verifies} (${t.verifyFixable} fixable · ${t.verifyUnfixable} retake)` },
        { label: '4. Applied Auto-Fix / Fix', value: t.autofixClicks + t.singleFixClicks, display: `${t.autofixClicks + t.singleFixClicks} (${t.fixSuccess} passed)` },
        { label: '5. Downloaded Digital JPG', value: t.downloadsDigital, display: String(t.downloadsDigital) },
        { label: '6. Downloaded 4×6 Print Sheet', value: t.downloadsPrint, display: String(t.downloadsPrint) },
      ],
      'pass'
    );

    $('dropoff-sub').textContent = `${t.abandonedTotal} total`;
    const dropRows = Object.entries(data.abandonedStages || {})
      .map(([stage, count]) => ({
        label: STAGE_LABELS[stage] || stage,
        value: Number(count) || 0,
        display: String(count),
      }))
      .sort((a, b) => b.value - a.value);
    renderBars($('dropoff-bars'), dropRows, 'warn');

    const ruleRows = (data.topFailedRules || []).map((r) => ({
      label: r.code.replace(/_/g, ' '),
      value: r.count,
      display: `${r.count}×`,
    }));
    renderBars($('rules-bars'), ruleRows, '');

    const openBadge = $('error-open-badge');
    openBadge.textContent = `${data.openErrorsCount} open`;
    openBadge.className = `pill-sm ${data.openErrorsCount > 0 ? 'drop' : 'ok'}`;

    const errList = $('error-list');
    if (!data.errors?.length) {
      errList.innerHTML = '<p style="font-size:0.8rem;color:var(--pass-700);margin:0;">Zero production errors recorded.</p>';
    } else {
      errList.innerHTML = data.errors
        .map(
          (e) => `
          <div class="error-item ${e.resolved ? 'resolved' : ''}">
            <div class="error-item-top">
              <div>
                <div class="error-msg">[${escapeHtml(e.source)}] ${escapeHtml(e.message)}</div>
                <div class="error-meta">${escapeHtml(e.createdAt || e.date)} · stage=${escapeHtml(e.stage || '-')} · ${escapeHtml(e.pagePath || '/')}</div>
              </div>
              <button class="btn-inline-fix" type="button" data-resolve-id="${escapeHtml(e.errorId)}" data-next-state="${e.resolved ? 'false' : 'true'}">
                ${e.resolved ? 'Reopen' : 'Resolve'}
              </button>
            </div>
            ${e.stack ? `<pre class="error-stack">${escapeHtml(e.stack)}</pre>` : ''}
          </div>
        `
        )
        .join('');
    }

    const tbody = $('sessions-tbody');
    if (!data.recentSessions?.length) {
      tbody.innerHTML = '<tr><td colspan="6" style="color:var(--ink-400);">No sessions recorded yet.</td></tr>';
    } else {
      tbody.innerHTML = data.recentSessions
        .map((s) => {
          const outcome = s.downloaded
            ? '<span class="pill-sm ok">Downloaded</span>'
            : s.abandoned
            ? `<span class="pill-sm drop">Left: ${escapeHtml(s.abandonStage || s.furthestStage)}</span>`
            : '<span class="pill-sm">Active / Browsing</span>';
          const sec = s.durationMs ? `${(s.durationMs / 1000).toFixed(1)}s` : '-';
          const codes = (s.lastFailedCodes || []).slice(0, 4).join(', ') || '—';
          return `
            <tr>
              <td style="font-family:var(--font-mono);font-size:0.73rem;">${escapeHtml((s.updatedAt || s.date || '').replace('T', ' ').slice(0, 19))}</td>
              <td>${escapeHtml(s.deviceType || 'desktop')}</td>
              <td>${escapeHtml(s.furthestStage || 'visited')}</td>
              <td>${outcome}</td>
              <td style="font-family:var(--font-mono);font-size:0.72rem;">${escapeHtml(codes)}</td>
              <td style="font-family:var(--font-mono);font-size:0.73rem;">${escapeHtml(sec)}</td>
            </tr>
          `;
        })
        .join('');
    }
  }

  document.addEventListener('click', async (e) => {
    const btn = e.target.closest?.('[data-resolve-id]');
    if (!btn || !currentUser) return;
    const errorId = btn.getAttribute('data-resolve-id');
    const resolved = btn.getAttribute('data-next-state') === 'true';
    btn.disabled = true;
    try {
      const token = await currentUser.getIdToken();
      await fetch(`/api/admin/errors/${encodeURIComponent(errorId)}/resolve`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ resolved }),
      });
      await loadMetrics();
    } finally {
      btn.disabled = false;
    }
  });

  btnSignIn.addEventListener('click', async () => {
    authError.hidden = true;
    const standaloneUrl = new URL(window.location.href);
    if (standaloneUrl.hostname === '127.0.0.1') {
      standaloneUrl.hostname = 'localhost';
      window.location.replace(standaloneUrl.toString());
      return;
    }
    try {
      const provider = new firebase.auth.GoogleAuthProvider();
      await auth.signInWithPopup(provider);
    } catch (err) {
      const popupIssue = [
        'auth/popup-blocked',
        'auth/popup-closed-by-user',
        'auth/cancelled-popup-request',
        'auth/unauthorized-domain',
      ].includes(err?.code);
      showAuthError(err?.message || 'Sign-in failed.', popupIssue);
    }
  });

  btnSignOut.addEventListener('click', async () => {
    await auth.signOut();
  });

  selectDays.addEventListener('change', loadMetrics);
  btnRefresh.addEventListener('click', loadMetrics);

  auth.onAuthStateChanged(async (user) => {
    currentUser = user;
    if (!user) {
      authGate.hidden = false;
      dashRoot.hidden = true;
      btnSignOut.hidden = true;
      return;
    }
    authGate.hidden = true;
    dashRoot.hidden = false;
    btnSignOut.hidden = false;
    await loadMetrics();
  });
})();
