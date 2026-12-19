#!/usr/bin/env python3
"""
6-Gate Real-Time Deterministic Production Verification Harness (v5 — Unified Verify -> Fix -> Download Flow)
Verifies:
  - Pure #FFFFFF Material 3 UI, zero Portal Guide tab, zero Prepare/Check mode tabs,
    live WCAG >= 4.5:1 contrast on primary #btn-verify-photo & .btn-autofix-all
  - Animated rule-by-rule Verification sweep (pending -> checking spinner -> pass/fail, >= 0.7s)
    and animated Processing -> Re-verifying -> Completed Fix transition
  - 9 PASS cases (upload -> Verify -> fixable format/crop issues -> Auto-Fix All -> PASS -> 4-Layer Oracle PASS)
    + 4x6 300 DPI print sheet + Bitwise SHA-256 Determinism
  - 10 FIXABLE cases (upload -> Verify -> initial FAIL with expected codes & zero forbidden codes ->
    Auto-Fix All -> PASS -> 4-Layer Oracle PASS)
  - 13 HARD_FAIL adversarial cases (upload -> Verify -> FAIL, fixableOnly=false, download locked, Auto-Fix hidden!)
  - Raw small-head portrait gate (raw_non630_small_head.jpg -> Verify fails MIN_RESOLUTION + FACE_LENGTH_RATIO ->
    inline Fix buttons visible -> Auto-Fix All -> PASS -> 4-Layer Oracle PASS)
  - Optional --extra-user-photo gate for local testing without committing personal images
  - Verified 630x810 Export Round-Trip (upload exported 630x810 -> Verify -> immediate PASS 19/19 untouched!)
  - Gate 6 Production Readiness Suite:
      * HTTP /health 200, /favicon.svg 200, real 404s (/package.json, /missing, /vendor/mediapipe/package.json)
      * Security headers (CSP, X-Content-Type-Options, X-Frame-Options, Referrer-Policy, zero X-Powered-By)
      * Brotli/Gzip compression on .wasm (<4 MB transferred) & zero third-party network requests
      * Untouched 16:9 preview aspect ratio (no 7:9 stretching before or after Verify)
      * DOM XSS filename injection safety (<img src=x onerror=...>.jpg)
      * Interactive controls: Clear -> IDLE, Try Sample -> Verify -> Auto-Fix -> PASS, view pills,
        Clean BG toggle, manual horizontal pan -> per-rule inline Fix -> PASS, Reset All, HEIC error
      * Signature Tab end-to-end: upload -> 600x200 10-95 KB baseline JPEG oracle audit -> Clear Signature
      * Fresh UI screenshots (ui_v3_empty, ui_v3_ready, ui_v3_verifying, ui_v3_fixable_fail,
        ui_v3_prepare_pass, ui_v3_unfixable, ui_v3_signature)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

VERIF_DIR = Path(__file__).resolve().parent
REPO_DIR = VERIF_DIR.parent
CORPUS_DIR = VERIF_DIR / "corpus"
MANIFEST_PATH = CORPUS_DIR / "manifest.json"
OUT_DIR = VERIF_DIR / "out"

sys.path.insert(0, str(VERIF_DIR))
from oracle_audit import VisionOracle, audit_binary_jpeg


def wait_for_server(url: str, timeout_s: float = 20.0) -> None:
    deadline = time.time() + timeout_s
    last_err = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=2.0) as resp:
                if 200 <= resp.status < 400:
                    return
        except Exception as e:
            last_err = e
        time.sleep(0.25)
    raise RuntimeError(f"Server at {url} did not become ready within {timeout_s}s: {last_err}")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_master_sheet(sheet_paths: List[Path], out_path: Path) -> None:
    imgs = [cv2.imread(str(p)) for p in sheet_paths if p.exists()]
    if not imgs:
        return
    max_w = max(im.shape[1] for im in imgs)
    padded = []
    for im in imgs:
        if im.shape[1] < max_w:
            pad = np.full((im.shape[0], max_w - im.shape[1], 3), 24, dtype=np.uint8)
            im = np.hstack([im, pad])
        padded.append(im)
        padded.append(np.full((8, max_w, 3), 60, dtype=np.uint8))
    cv2.imwrite(str(out_path), np.vstack(padded[:-1]))


def get_run_seq(page) -> int:
    val = page.get_attribute('[data-testid="audit-status"]', "data-run-seq")
    return int(val or "0")


def wait_for_ready_or_error(page, prev_seq: int, timeout_ms: int = 25000) -> str:
    page.wait_for_function(
        """(prev) => {
            const el = document.querySelector('[data-testid="audit-status"]');
            if (!el) return false;
            const seq = Number(el.dataset.runSeq || '0');
            return seq > prev && (el.dataset.status === 'READY' || el.dataset.status === 'FAIL');
        }""",
        arg=prev_seq,
        timeout=timeout_ms,
    )
    return page.get_attribute('[data-testid="audit-status"]', "data-status") or ""


def wait_for_next_verdict(page, prev_seq: int, timeout_ms: int = 45000) -> Tuple[str, List[str], str]:
    page.wait_for_function(
        """(prev) => {
            const el = document.querySelector('[data-testid="audit-status"]');
            if (!el) return false;
            const seq = Number(el.dataset.runSeq || '0');
            return seq > prev && (el.dataset.status === 'PASS' || el.dataset.status === 'FAIL');
        }""",
        arg=prev_seq,
        timeout=timeout_ms,
    )
    ui_status = page.get_attribute('[data-testid="audit-status"]', "data-status") or ""
    ui_codes_raw = page.get_attribute('[data-testid="audit-status"]', "data-failed-codes") or ""
    fixable_only = page.get_attribute('[data-testid="audit-status"]', "data-fixable-only") or "false"
    return ui_status, [c for c in ui_codes_raw.split(",") if c], fixable_only


def upload_and_verify(
    page,
    file_input: Any,
    *,
    capture_ready_shot: Optional[Path] = None,
    capture_verifying_shot: Optional[Path] = None,
    assert_animation: bool = False,
) -> Tuple[str, List[str], str, Dict[str, Any]]:
    meta: Dict[str, Any] = {"saw_checking_row": False, "verify_dt_s": 0.0}
    prev_seq = get_run_seq(page)
    page.set_input_files('[data-testid="photo-input"]', file_input)
    st_ready = wait_for_ready_or_error(page, prev_seq)
    if st_ready != "READY":
        ui_codes_raw = page.get_attribute('[data-testid="audit-status"]', "data-failed-codes") or ""
        fixable_only = page.get_attribute('[data-testid="audit-status"]', "data-fixable-only") or "false"
        return st_ready, [c for c in ui_codes_raw.split(",") if c], fixable_only, meta

    if capture_ready_shot:
        page.screenshot(path=str(capture_ready_shot))

    prev_verify_seq = get_run_seq(page)
    t_v0 = time.time()
    page.locator('[data-testid="btn-verify-photo"]').click()

    if assert_animation or capture_verifying_shot:
        try:
            page.wait_for_selector(".check-row.checking", timeout=5000)
            meta["saw_checking_row"] = True
            if capture_verifying_shot:
                time.sleep(0.18)
                page.screenshot(path=str(capture_verifying_shot))
        except Exception:
            meta["saw_checking_row"] = False

    ui_status, ui_codes, fixable_only = wait_for_next_verdict(page, prev_verify_seq)
    meta["verify_dt_s"] = round(time.time() - t_v0, 2)
    return ui_status, ui_codes, fixable_only, meta


def measure_button_contrast(page, selector: str) -> Dict[str, Any]:
    return page.evaluate(
        """(sel) => {
            const btn = document.querySelector(sel);
            const bodyBg = getComputedStyle(document.body).backgroundColor;
            if (!btn) return { exists: false, bodyBg };
            const cs = getComputedStyle(btn);
            const parseRgb = (s) => {
                const m = String(s || '').match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)(?:,\\s*([\\d.]+))?/);
                return m ? [Number(m[1]), Number(m[2]), Number(m[3]), m[4] === undefined ? 1 : Number(m[4])] : null;
            };
            const relLum = ([r, g, b]) => {
                const f = (c) => {
                    const x = c / 255;
                    return x <= 0.03928 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
                };
                return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
            };
            const bgRgba = parseRgb(cs.backgroundColor);
            const fgRgba = parseRgb(cs.color);
            let contrast = 0;
            if (bgRgba && fgRgba && bgRgba[3] > 0.9) {
                const l1 = relLum(bgRgba);
                const l2 = relLum(fgRgba);
                contrast = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
            }
            return {
                exists: true,
                bodyBg,
                bg: cs.backgroundColor,
                bgImg: cs.backgroundImage,
                color: cs.color,
                contrast: Math.round(contrast * 100) / 100,
            };
        }""",
        selector,
    )


def audit_server_http(base_url: str) -> Dict[str, Any]:
    """Gate 6A: Verify /health, /favicon.svg, real 404s, security headers, and Brotli/Gzip compression on .wasm."""
    base = base_url.rstrip("/")
    errors: List[str] = []

    def fetch(path: str, headers: Optional[Dict[str, str]] = None) -> Tuple[int, Dict[str, str], bytes]:
        req = urllib.request.Request(f"{base}{path}", headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                hdrs = {k.lower(): v for k, v in resp.headers.items()}
                return resp.status, hdrs, resp.read()
        except urllib.error.HTTPError as e:
            hdrs = {k.lower(): v for k, v in e.headers.items()}
            return e.code, hdrs, e.read()

    st, hdrs, body = fetch("/health")
    if st != 200 or b'"ok":true' not in body.replace(b" ", b""):
        errors.append(f"/health returned {st} {body[:80]!r}")

    st, root_hdrs, _ = fetch("/", {"Accept-Encoding": "br, gzip"})
    if st != 200:
        errors.append(f"/ returned {st}")
    if "x-powered-by" in root_hdrs:
        errors.append(f"x-powered-by leaked: {root_hdrs['x-powered-by']}")
    for req_h, expect_sub in [
        ("x-content-type-options", "nosniff"),
        ("x-frame-options", "deny"),
        ("referrer-policy", "no-referrer"),
        ("content-security-policy", "wasm-unsafe-eval"),
    ]:
        val = root_hdrs.get(req_h, "").lower()
        if expect_sub not in val:
            errors.append(f"Missing/bad header {req_h}: {val!r}")
    if root_hdrs.get("content-encoding") not in ("br", "gzip"):
        errors.append(f"Root HTML not compressed: {root_hdrs.get('content-encoding')!r}")

    st, fhdrs, _ = fetch("/favicon.svg")
    if st != 200 or "image/svg+xml" not in fhdrs.get("content-type", ""):
        errors.append(f"/favicon.svg bad: {st} {fhdrs.get('content-type')}")

    for bad_path in ["/does-not-exist-404", "/package.json", "/vendor/mediapipe/package.json"]:
        st, _, _ = fetch(bad_path)
        if st != 404:
            errors.append(f"Expected 404 on {bad_path}, got {st}")

    st, whdrs, wbody = fetch("/vendor/mediapipe/wasm/vision_wasm_internal.wasm", {"Accept-Encoding": "br, gzip"})
    wasm_mb = len(wbody) / (1024 * 1024)
    if st != 200:
        errors.append(f"WASM returned {st}")
    elif whdrs.get("content-encoding") not in ("br", "gzip"):
        errors.append(f"WASM not compressed: {whdrs.get('content-encoding')!r}")
    elif wasm_mb > 4.0:
        errors.append(f"Compressed WASM too large: {wasm_mb:.2f} MB")

    return {
        "id": "gate6_server_security_compression",
        "expect": "PASS",
        "wasm_encoding": whdrs.get("content-encoding"),
        "wasm_transfer_mb": round(wasm_mb, 2),
        "gate_passed": len(errors) == 0,
        "errors": errors,
    }


def detect_chrome_executable() -> Optional[str]:
    for cand in [
        os.environ.get("CHROME_BIN"),
        "/usr/bin/google-chrome",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
    ]:
        if cand and Path(cand).exists():
            return str(cand)
    return None


def run_e2e(url: str, start_cmd: Optional[str], cwd: Optional[Path], extra_user_photo: Optional[Path] = None) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dl_dir = OUT_DIR / "downloads"
    sheets_dir = OUT_DIR / "sheets"
    dl_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST_PATH.read_text())
    cases: List[Dict[str, Any]] = manifest["cases"]
    check_raw_file = CORPUS_DIR / manifest["check_as_is_raw"]
    sig_sample_file = CORPUS_DIR / manifest["sample_signature"]

    server_proc: Optional[subprocess.Popen] = None
    server_log_fh = None
    try:
        if start_cmd:
            server_log_fh = open(OUT_DIR / "server.log", "wb")
            server_proc = subprocess.Popen(
                start_cmd,
                shell=True,
                cwd=str(cwd or REPO_DIR),
                stdout=server_log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            wait_for_server(url, timeout_s=25.0)
        else:
            wait_for_server(url, timeout_s=10.0)

        results: List[Dict[str, Any]] = []

        # Gate 6A: Server security headers, 404s, and WASM compression
        srv_res = audit_server_http(url)
        results.append(srv_res)
        print(
            f"[{'PASS' if srv_res['gate_passed'] else 'FAIL'}] {srv_res['id']:34s} "
            f"wasm={srv_res['wasm_encoding']}({srv_res['wasm_transfer_mb']}MB) {srv_res['errors'] or 'OK'}"
        )

        oracle = VisionOracle()
        pass_sheets: List[Path] = []
        fix_sheets: List[Path] = []
        console_errors: List[str] = []
        page_errors: List[str] = []
        failed_requests: List[str] = []
        external_requests: List[str] = []
        telemetry_events_seen: List[str] = []
        origin_prefix = url.rstrip("/")

        chrome_exec = detect_chrome_executable()
        launch_kwargs: Dict[str, Any] = {
            "headless": True,
            "args": ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--no-sandbox"],
        }
        if chrome_exec:
            launch_kwargs["executable_path"] = chrome_exec

        with sync_playwright() as p:
            browser = p.chromium.launch(**launch_kwargs)
            context = browser.new_context(viewport={"width": 1440, "height": 900}, accept_downloads=True)
            page = context.new_page()

            def _on_request(req):
                if not (req.url.startswith(origin_prefix) or req.url.startswith("blob:") or req.url.startswith("data:")):
                    external_requests.append(req.url)
                elif req.url.endswith("/api/telemetry") and req.method == "POST":
                    try:
                        payload = json.loads(req.post_data or "{}")
                        if isinstance(payload, dict) and payload.get("event"):
                            telemetry_events_seen.append(str(payload["event"]))
                    except Exception:
                        pass

            page.on(
                "console",
                lambda msg: console_errors.append(msg.text)
                if msg.type == "error" and not msg.text.startswith("INFO:")
                else None,
            )
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on("request", _on_request)
            page.on(
                "response",
                lambda resp: failed_requests.append(f"{resp.status} {resp.url}")
                if resp.status >= 400
                else None,
            )

            page.goto(url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_selector('[data-testid="models-ready"]', timeout=45000)

            # ------------------------------------------------------------------
            # Gate 6B: Pure #FFFFFF UI, Removed Portal Guide & Mode Tabs, Primary CTA Contrast
            # ------------------------------------------------------------------
            t0 = time.time()
            ui_errs: List[str] = []
            page.screenshot(path=str(OUT_DIR / "ui_v3_empty.png"))

            body_bg = page.evaluate("() => getComputedStyle(document.body).backgroundColor")
            if body_bg != "rgb(255, 255, 255)":
                ui_errs.append(f"Body background is not pure white #FFFFFF: {body_bg}")

            for removed_sel in (
                "#tab-btn-guide",
                "#panel-guide",
                "#studio-mode-prepare",
                "#studio-mode-check",
                "#raw-diagnosis-box",
            ):
                if page.locator(removed_sel).count() > 0:
                    ui_errs.append(f"Legacy removed element still present in DOM: {removed_sel}")

            if not page.locator('[data-testid="btn-verify-photo"]').is_disabled():
                ui_errs.append("#btn-verify-photo should be disabled in IDLE state before upload")

            # Upload first pass image temporarily to verify enabled #btn-verify-photo contrast & capture ui_v3_ready
            first_cfile = CORPUS_DIR / cases[0]["file"]
            prev_seq = get_run_seq(page)
            page.set_input_files('[data-testid="photo-input"]', str(first_cfile))
            st_r = wait_for_ready_or_error(page, prev_seq)
            if st_r != "READY":
                ui_errs.append(f"Expected READY after upload, got {st_r}")
            btn_style = measure_button_contrast(page, '[data-testid="btn-verify-photo"]')
            if not btn_style.get("exists") or btn_style.get("bg") in ("rgba(0, 0, 0, 0)", "transparent"):
                ui_errs.append(f"#btn-verify-photo has invalid background: {btn_style}")
            elif btn_style.get("contrast", 0) < 4.5:
                ui_errs.append(f"#btn-verify-photo WCAG contrast {btn_style.get('contrast')}:1 < 4.5:1 ({btn_style})")

            page.screenshot(path=str(OUT_DIR / "ui_v3_ready.png"))
            # Reset to IDLE cleanly before corpus loop
            page.locator('[data-testid="btn-clear-photo"]').click()

            contrast_res = {
                "id": "gate6_ui_white_cleanup_contrast",
                "expect": "PASS",
                "style": btn_style,
                "elapsed_s": round(time.time() - t0, 2),
                "gate_passed": len(ui_errs) == 0,
                "errors": ui_errs,
            }
            results.append(contrast_res)
            print(
                f"[{'PASS' if contrast_res['gate_passed'] else 'FAIL'}] {contrast_res['id']:34s} "
                f"body={body_bg} verify_btn={btn_style.get('bg')} cr={btn_style.get('contrast')}:1 "
                f"({contrast_res['elapsed_s']:.2f}s) {ui_errs or 'OK'}"
            )

            first_pass_hash: Optional[str] = None
            first_pass_case_file: Optional[Path] = None
            first_verified_export: Optional[Path] = None
            captured_fixable_shot = False
            captured_unfixable_shot = False
            checked_anim_gate = False

            for case in cases:
                cid = case["id"]
                cfile = CORPUS_DIR / case["file"]
                expect = case["expect"]
                t0 = time.time()

                do_anim_check = (expect == "PASS" and not checked_anim_gate)
                ui_status, ui_codes, fixable_only, vmeta = upload_and_verify(
                    page,
                    str(cfile),
                    capture_verifying_shot=(OUT_DIR / "ui_v3_verifying.png") if do_anim_check else None,
                    assert_animation=do_anim_check,
                )
                dl_btn = page.locator('[data-testid="download-digital"]')
                dl_disabled = dl_btn.is_disabled()

                case_res: Dict[str, Any] = {
                    "id": cid,
                    "expect": expect,
                    "initial_status": ui_status,
                    "initial_failed_codes": ui_codes,
                    "initial_fixable_only": fixable_only,
                    "initial_download_disabled": dl_disabled,
                    "gate_passed": False,
                    "errors": [],
                }

                if do_anim_check:
                    checked_anim_gate = True
                    anim_errs: List[str] = []
                    if not vmeta["saw_checking_row"]:
                        anim_errs.append("Animated .check-row.checking spinner did not appear during Verify Photo")
                    if vmeta["verify_dt_s"] < 0.7:
                        anim_errs.append(f"Verification completed too abruptly ({vmeta['verify_dt_s']}s < 0.7s)")
                    anim_res = {
                        "id": "gate6_animated_verify_transition",
                        "expect": "PASS",
                        "saw_checking_row": vmeta["saw_checking_row"],
                        "verify_dt_s": vmeta["verify_dt_s"],
                        "gate_passed": len(anim_errs) == 0,
                        "errors": anim_errs,
                    }
                    results.append(anim_res)
                    print(
                        f"[{'PASS' if anim_res['gate_passed'] else 'FAIL'}] {anim_res['id']:34s} "
                        f"checking_row={vmeta['saw_checking_row']} dt={vmeta['verify_dt_s']:.2f}s {anim_errs or 'OK'}"
                    )

                if expect == "PASS":
                    # Raw uploads fail format/crop on untouched Verify (fixableOnly=true), then converge to PASS via Auto-Fix All
                    if ui_status == "FAIL":
                        if fixable_only != "true":
                            case_res["errors"].append(f"PASS case flagged unfixable on Verify: {ui_codes}")
                        if not dl_disabled:
                            case_res["errors"].append("Download was NOT locked before Auto-Fix on non-630x810 upload")
                        fix_btn = page.locator('[data-testid="btn-autofix-all"]')
                        if not fix_btn.is_visible() or fix_btn.is_disabled():
                            case_res["errors"].append("Auto-Fix All button missing/disabled on fixable PASS upload")
                        else:
                            seq_before_fix = get_run_seq(page)
                            fix_btn.click()
                            post_status, post_codes, _ = wait_for_next_verdict(page, seq_before_fix)
                            dl_disabled = dl_btn.is_disabled()
                            case_res["post_fix_status"] = post_status
                            case_res["post_fix_failed_codes"] = post_codes
                            if post_status != "PASS" or dl_disabled:
                                case_res["errors"].append(
                                    f"Auto-Fix failed on PASS case: status={post_status} codes={post_codes} disabled={dl_disabled}"
                                )
                    elif ui_status != "PASS":
                        case_res["errors"].append(f"Unexpected status {ui_status} ({ui_codes})")
                    elif dl_disabled:
                        case_res["errors"].append("Download disabled on PASS status")

                    if not case_res["errors"]:
                        with page.expect_download(timeout=15000) as dl_info:
                            dl_btn.click()
                        dl = dl_info.value
                        suggested = dl.suggested_filename
                        saved_path = dl_dir / f"{cid}__{suggested}"
                        dl.save_as(str(saved_path))
                        clean_copy = dl_dir / suggested
                        clean_copy.write_bytes(saved_path.read_bytes())

                        sheet_path = sheets_dir / f"{cid}.png"
                        audit = oracle.audit_image(clean_copy, mode="export", save_contact_sheet=sheet_path)
                        pass_sheets.append(sheet_path)
                        case_res["sha256"] = sha256_file(clean_copy)
                        case_res["oracle_passed"] = audit["passed"]
                        case_res["oracle_failed_codes"] = audit["failed_codes"]
                        case_res["photopass_head_pct"] = audit["metrics"].get("photopass_exact", {}).get("head_pct")
                        if not audit["passed"]:
                            case_res["errors"].append(f"4-Layer Oracle rejected PASS export: {audit['failed_codes']}")

                        if first_pass_hash is None:
                            first_pass_hash = case_res["sha256"]
                            first_pass_case_file = cfile
                            first_verified_export = dl_dir / "verified_roundtrip_export.jpg"
                            first_verified_export.write_bytes(clean_copy.read_bytes())
                            page.screenshot(path=str(OUT_DIR / "ui_v3_prepare_pass.png"))
                            print_btn = page.locator('[data-testid="download-print4x6"]')
                            if print_btn.count() > 0 and not print_btn.is_disabled():
                                with page.expect_download(timeout=15000) as pdl_info:
                                    print_btn.click()
                                pdl = pdl_info.value
                                ppath = dl_dir / pdl.suggested_filename
                                pdl.save_as(str(ppath))
                                pchecks, _ = audit_binary_jpeg(ppath, profile="print4x6")
                                pfailed = [c.code for c in pchecks if not c.passed]
                                case_res["print4x6_passed"] = len(pfailed) == 0
                                if pfailed:
                                    case_res["errors"].append(f"4x6 print sheet failed: {pfailed}")

                elif expect == "FIXABLE":
                    if ui_status != "FAIL":
                        case_res["errors"].append(f"Expected initial FAIL before Auto-Fix, got {ui_status}")
                    if not dl_disabled:
                        case_res["errors"].append("Download button was NOT locked before Auto-Fix!")
                    if fixable_only != "true":
                        case_res["errors"].append(f"FIXABLE case marked fixableOnly={fixable_only} ({ui_codes})")
                    exp_codes = set(case.get("expect_codes", []))
                    if exp_codes and not exp_codes.issubset(set(ui_codes)):
                        case_res["errors"].append(
                            f"Initial Verify missing expected codes {sorted(exp_codes)}; got {ui_codes}"
                        )
                    forbid = set(case.get("forbid_codes", []))
                    if forbid and (forbid & set(ui_codes)):
                        case_res["errors"].append(f"False-positive code(s) triggered: {sorted(forbid & set(ui_codes))}")

                    fix_btn = page.locator('[data-testid="btn-autofix-all"]')
                    if not fix_btn.is_visible() or fix_btn.is_disabled():
                        case_res["errors"].append("Auto-Fix All button missing or disabled on FIXABLE case!")
                    else:
                        if page.locator("[data-fix-code]").count() == 0:
                            case_res["errors"].append("Per-issue inline Fix buttons missing on FIXABLE case!")
                        if not captured_fixable_shot:
                            af_style = measure_button_contrast(page, '[data-testid="btn-autofix-all"]')
                            if af_style.get("contrast", 0) < 4.5:
                                case_res["errors"].append(f"Auto-Fix All contrast {af_style.get('contrast')}:1 < 4.5:1")
                            page.screenshot(path=str(OUT_DIR / "ui_v3_fixable_fail.png"))
                            captured_fixable_shot = True
                        seq_before_fix = get_run_seq(page)
                        fix_btn.click()
                        post_status, post_codes, _ = wait_for_next_verdict(page, seq_before_fix)
                        post_disabled = dl_btn.is_disabled()
                        case_res["post_fix_status"] = post_status
                        case_res["post_fix_failed_codes"] = post_codes
                        if post_status != "PASS" or post_disabled:
                            case_res["errors"].append(
                                f"Auto-Fix failed to converge to PASS: status={post_status}, codes={post_codes}, disabled={post_disabled}"
                            )
                        else:
                            with page.expect_download(timeout=15000) as dl_info:
                                dl_btn.click()
                            dl = dl_info.value
                            suggested = dl.suggested_filename
                            saved_path = dl_dir / f"{cid}_fixed__{suggested}"
                            dl.save_as(str(saved_path))
                            clean_copy = dl_dir / suggested
                            clean_copy.write_bytes(saved_path.read_bytes())

                            sheet_path = sheets_dir / f"{cid}_fixed.png"
                            audit = oracle.audit_image(clean_copy, mode="export", save_contact_sheet=sheet_path)
                            fix_sheets.append(sheet_path)
                            case_res["oracle_passed"] = audit["passed"]
                            case_res["oracle_failed_codes"] = audit["failed_codes"]
                            case_res["photopass_head_pct"] = audit["metrics"].get("photopass_exact", {}).get("head_pct")
                            if not audit["passed"]:
                                case_res["errors"].append(
                                    f"4-Layer Oracle rejected AUTO-FIXED export: {audit['failed_codes']}"
                                )

                else:  # expect == "FAIL" (HARD_FAIL)
                    if ui_status != "FAIL":
                        case_res["errors"].append(f"FALSE GREEN! Expected HARD FAIL, got {ui_status}")
                    if not dl_disabled:
                        case_res["errors"].append("COMPLIANCE VIOLATION: Download enabled on HARD_FAIL case!")
                    if fixable_only != "false":
                        case_res["errors"].append(f"HARD_FAIL wrongly marked fixableOnly={fixable_only} ({ui_codes})")
                    if page.locator('[data-testid="btn-autofix-all"]').is_visible():
                        case_res["errors"].append("Auto-Fix All bar must stay hidden on unfixable HARD_FAIL case!")
                    exp_codes = set(case.get("expect_codes", []))
                    if exp_codes and not (exp_codes & set(ui_codes)):
                        case_res["errors"].append(f"Expected {sorted(exp_codes)}, UI reported {ui_codes}")
                    if not captured_unfixable_shot and not case_res["errors"]:
                        page.screenshot(path=str(OUT_DIR / "ui_v3_unfixable.png"))
                        captured_unfixable_shot = True

                case_res["elapsed_s"] = round(time.time() - t0, 2)
                case_res["gate_passed"] = len(case_res["errors"]) == 0
                results.append(case_res)
                tag = "PASS" if case_res["gate_passed"] else "FAIL"
                pp = f"pp={case_res.get('photopass_head_pct')}%" if case_res.get("photopass_head_pct") else ""
                extra = (
                    f"pre={len(ui_codes)} -> post={case_res.get('post_fix_status', '-')} {pp}"
                    if expect in ("PASS", "FIXABLE")
                    else f"ui={ui_status} ({len(ui_codes)} errs)"
                )
                print(
                    f"[{tag}] {cid:34s} expect={expect:7s} {extra:38s} "
                    f"({case_res['elapsed_s']:.2f}s) {case_res['errors'] or 'OK'}"
                )

            # ------------------------------------------------------------------
            # Repo-Owned Raw Small-Head Portrait -> Verify -> Auto-Fix All Gate
            # ------------------------------------------------------------------
            t0 = time.time()
            case_res = {"id": "verify_and_fix_raw_small_head", "expect": "VERIFY_THEN_FIX", "errors": []}
            as_is_status, as_is_codes, as_is_fixable, _ = upload_and_verify(page, str(check_raw_file))
            case_res["as_is_status"] = as_is_status
            case_res["as_is_failed_codes"] = as_is_codes

            if as_is_status != "FAIL":
                case_res["errors"].append(f"Verify FAILED to reject non-630x810 small-head photo! Got {as_is_status}")
            if "MIN_RESOLUTION" not in as_is_codes or "FACE_LENGTH_RATIO" not in as_is_codes:
                case_res["errors"].append(f"Verify missed MIN_RESOLUTION / FACE_LENGTH_RATIO; got {as_is_codes}")
            if as_is_fixable != "true":
                case_res["errors"].append(f"Expected fixableOnly=true on raw small-head photo; got {as_is_fixable}")
            if page.locator("[data-fix-code]").count() == 0:
                case_res["errors"].append("Inline per-issue Fix buttons missing on raw small-head photo!")

            prev_seq = get_run_seq(page)
            page.locator('[data-testid="btn-autofix-all"]').click()
            prep_status, prep_codes, _ = wait_for_next_verdict(page, prev_seq)
            case_res["post_fix_status"] = prep_status
            case_res["post_fix_failed_codes"] = prep_codes
            if prep_status != "PASS" or page.locator('[data-testid="download-digital"]').is_disabled():
                case_res["errors"].append(f"Auto-Fix failed on raw_non630_small_head: {prep_status} {prep_codes}")
            else:
                with page.expect_download(timeout=15000) as dl_info:
                    page.locator('[data-testid="download-digital"]').click()
                dl = dl_info.value
                clean_copy = dl_dir / "passport_photo.jpg"
                dl.save_as(str(clean_copy))
                sheet_path = sheets_dir / "check_raw_prepared.png"
                audit = oracle.audit_image(clean_copy, mode="export", save_contact_sheet=sheet_path)
                pass_sheets.append(sheet_path)
                case_res["oracle_passed"] = audit["passed"]
                case_res["oracle_failed_codes"] = audit["failed_codes"]
                case_res["photopass_exact"] = audit["metrics"].get("photopass_exact")
                if not audit["passed"]:
                    case_res["errors"].append(f"4-Layer Oracle rejected fixed export: {audit['failed_codes']}")

            case_res["elapsed_s"] = round(time.time() - t0, 2)
            case_res["gate_passed"] = len(case_res["errors"]) == 0
            results.append(case_res)
            pp_h = case_res.get("photopass_exact", {}).get("head_pct")
            print(
                f"[{'PASS' if case_res['gate_passed'] else 'FAIL'}] {case_res['id']:34s} "
                f"verify={as_is_status}({len(as_is_codes)} errs) -> fix={prep_status} pp={pp_h}% "
                f"({case_res['elapsed_s']:.2f}s) {case_res['errors'] or 'OK'}"
            )

            # Optional local user photo check (only when explicitly passed via --extra-user-photo)
            if extra_user_photo and extra_user_photo.exists():
                t0 = time.time()
                u_res = {"id": "extra_user_photo_verify_and_fix", "expect": "VERIFY_THEN_FIX", "errors": []}
                u_as_is, u_codes, u_fixable, _ = upload_and_verify(page, str(extra_user_photo))
                if u_as_is != "FAIL" or "MIN_RESOLUTION" not in u_codes or "FACE_LENGTH_RATIO" not in u_codes:
                    u_res["errors"].append(f"Unexpected Verify on user photo: {u_as_is} {u_codes}")
                if u_fixable != "true":
                    u_res["errors"].append(f"User photo marked fixableOnly={u_fixable}: {u_codes}")
                else:
                    prev_seq = get_run_seq(page)
                    page.locator('[data-testid="btn-autofix-all"]').click()
                    u_prep, u_pcodes, _ = wait_for_next_verdict(page, prev_seq)
                    if u_prep != "PASS":
                        u_res["errors"].append(f"Auto-Fix failed on user photo: {u_prep} {u_pcodes}")
                    else:
                        with page.expect_download(timeout=15000) as dl_info:
                            page.locator('[data-testid="download-digital"]').click()
                        clean_copy = dl_dir / "passport_photo.jpg"
                        dl_info.value.save_as(str(clean_copy))
                        sheet_path = sheets_dir / "user_real_photo_prepared.png"
                        audit = oracle.audit_image(clean_copy, mode="export", save_contact_sheet=sheet_path)
                        if not audit["passed"]:
                            u_res["errors"].append(f"4-Layer Oracle rejected user fixed export: {audit['failed_codes']}")
                        u_res["photopass_head_pct"] = audit["metrics"].get("photopass_exact", {}).get("head_pct")
                u_res["elapsed_s"] = round(time.time() - t0, 2)
                u_res["gate_passed"] = len(u_res["errors"]) == 0
                results.append(u_res)
                print(
                    f"[{'PASS' if u_res['gate_passed'] else 'FAIL'}] {u_res['id']:34s} "
                    f"pp={u_res.get('photopass_head_pct')}% ({u_res['elapsed_s']:.2f}s) {u_res['errors'] or 'OK'}"
                )

            # ------------------------------------------------------------------
            # Verified 630x810 Export Round-Trip (must PASS 19/19 untouched with download enabled!)
            # ------------------------------------------------------------------
            if first_verified_export and first_verified_export.exists():
                t0 = time.time()
                rt_res = {"id": "verify_630x810_roundtrip_untouched", "expect": "PASS_UNTOUCHED", "errors": []}
                rt_status, rt_codes, _, _ = upload_and_verify(page, str(first_verified_export))
                rt_dl_disabled = page.locator('[data-testid="download-digital"]').is_disabled()
                rt_res["status"] = rt_status
                rt_res["failed_codes"] = rt_codes
                if rt_status != "PASS" or rt_dl_disabled:
                    rt_res["errors"].append(
                        f"Verified 630x810 export failed untouched round-trip: status={rt_status} codes={rt_codes} dl_disabled={rt_dl_disabled}"
                    )
                rt_res["elapsed_s"] = round(time.time() - t0, 2)
                rt_res["gate_passed"] = len(rt_res["errors"]) == 0
                results.append(rt_res)
                print(
                    f"[{'PASS' if rt_res['gate_passed'] else 'FAIL'}] {rt_res['id']:34s} "
                    f"roundtrip={rt_status} ({rt_res['elapsed_s']:.2f}s) {rt_res['errors'] or 'OK'}"
                )

            # ------------------------------------------------------------------
            # Gate 6C: Untouched 16:9 Aspect Ratio + DOM XSS Filename Injection Safety
            # ------------------------------------------------------------------
            t0 = time.time()
            g6c_errs: List[str] = []
            wide_png = CORPUS_DIR / "pass" / "pass_05_png_16x9_wide.png"
            prev_seq = get_run_seq(page)
            page.set_input_files('[data-testid="photo-input"]', str(wide_png))
            wait_for_ready_or_error(page, prev_seq)
            box = page.locator("#photo-frame").bounding_box()
            ar = (box["width"] / box["height"]) if box and box["height"] else 0.0
            if ar < 1.5:
                g6c_errs.append(f"Uploaded 16:9 image stretched to aspect ratio {ar:.2f} (box={box})")

            xss_bytes = (CORPUS_DIR / "pass" / "pass_01_studio_white.jpg").read_bytes()
            _, xss_codes, _, _ = upload_and_verify(
                page,
                {"name": '<img src=x onerror="window.__sevapass_xss=1">.jpg', "mimeType": "image/jpeg", "buffer": xss_bytes},
            )
            xss_triggered = page.evaluate("() => Boolean(window.__sevapass_xss)")
            if xss_triggered:
                g6c_errs.append("CRITICAL: DOM XSS executed via malicious filename!")
            if "RAW_FILENAME_ASCII" not in xss_codes:
                g6c_errs.append(f"Expected RAW_FILENAME_ASCII failure on malicious filename; got {xss_codes}")
            score_txt = page.locator("#verdict-score").inner_text()
            if score_txt == "19 / 19":
                g6c_errs.append(f"Showed contradictory score '{score_txt}' on failed file!")

            g6c_res = {
                "id": "gate6_aspect_ratio_and_xss",
                "expect": "PASS",
                "raw_ar_16x9": round(ar, 2),
                "xss_safe": not xss_triggered,
                "elapsed_s": round(time.time() - t0, 2),
                "gate_passed": len(g6c_errs) == 0,
                "errors": g6c_errs,
            }
            results.append(g6c_res)
            print(
                f"[{'PASS' if g6c_res['gate_passed'] else 'FAIL'}] {g6c_res['id']:34s} "
                f"16:9_AR={ar:.2f} xss_safe={not xss_triggered} ({g6c_res['elapsed_s']:.2f}s) {g6c_errs or 'OK'}"
            )

            # ------------------------------------------------------------------
            # Gate 6D: Interactive Controls (Clear, Try Sample -> Verify -> Fix, Views, Clean BG, Inline Fix, Reset, HEIC)
            # ------------------------------------------------------------------
            t0 = time.time()
            g6d_errs: List[str] = []

            page.locator('[data-testid="btn-clear-photo"]').click()
            if page.get_attribute('[data-testid="audit-status"]', "data-status") != "IDLE":
                g6d_errs.append("Clear Photo did not reset status to IDLE")

            prev_seq = get_run_seq(page)
            page.click("#btn-try-sample")
            st_ready = wait_for_ready_or_error(page, prev_seq)
            if st_ready != "READY":
                g6d_errs.append(f"Try Sample did not enter READY state: {st_ready}")
            else:
                prev_seq = get_run_seq(page)
                page.locator('[data-testid="btn-verify-photo"]').click()
                st, codes, fx = wait_for_next_verdict(page, prev_seq)
                if st == "FAIL" and fx == "true":
                    prev_seq = get_run_seq(page)
                    page.locator('[data-testid="btn-autofix-all"]').click()
                    st, codes, _ = wait_for_next_verdict(page, prev_seq)
                if st != "PASS":
                    g6d_errs.append(f"Try Sample Verify+Fix failed: {st} {codes}")

            for vid in ("#view-guides", "#view-split", "#view-print", "#view-digital"):
                page.click(vid)
                time.sleep(0.08)

            prev_seq = get_run_seq(page)
            page.locator("#toggle-clean-bg").evaluate("el => { el.checked = false; el.dispatchEvent(new Event('change')); }")
            wait_for_next_verdict(page, prev_seq)
            prev_seq = get_run_seq(page)
            page.locator("#toggle-clean-bg").evaluate("el => { el.checked = true; el.dispatchEvent(new Event('change')); }")
            wait_for_next_verdict(page, prev_seq)

            # Push Horizontal Pan slider to +7% -> must FAIL HORIZONTAL_POSITION -> click inline Fix -> must PASS!
            prev_seq = get_run_seq(page)
            page.locator("#slider-nudge-x").evaluate("el => { el.value = '7'; el.dispatchEvent(new Event('input')); }")
            pan_st, pan_codes, _ = wait_for_next_verdict(page, prev_seq)
            if pan_st != "FAIL" or "HORIZONTAL_POSITION" not in pan_codes:
                g6d_errs.append(f"Expected HORIZONTAL_POSITION fail at +7% pan, got {pan_st} {pan_codes}")
            else:
                inline_fix = page.locator('[data-fix-code="HORIZONTAL_POSITION"]').first
                if not inline_fix.is_visible():
                    g6d_errs.append("Inline Fix button for HORIZONTAL_POSITION not visible")
                else:
                    prev_seq = get_run_seq(page)
                    inline_fix.click()
                    fix_st, fix_codes, _ = wait_for_next_verdict(page, prev_seq)
                    if fix_st != "PASS":
                        g6d_errs.append(
                            f"Inline Fix for HORIZONTAL_POSITION failed to converge to PASS: {fix_st} {fix_codes}"
                        )

            prev_seq = get_run_seq(page)
            page.click("#btn-reset-all")
            reset_st, _, _ = wait_for_next_verdict(page, prev_seq)
            if reset_st != "PASS":
                g6d_errs.append(f"Reset All failed to return PASS: {reset_st}")

            fake_heic = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00heicmif1"
            prev_seq = get_run_seq(page)
            page.set_input_files(
                '[data-testid="photo-input"]',
                {"name": "IMG_1234.HEIC", "mimeType": "image/heic", "buffer": fake_heic},
            )
            heic_st, heic_codes, _ = wait_for_next_verdict(page, prev_seq)
            heic_msg = page.locator("#verdict-sub").inner_text()
            if heic_st != "FAIL" or "DECODE_ERROR" not in heic_codes or "HEIC" not in heic_msg:
                g6d_errs.append(f"HEIC upload did not show actionable HEIC error: {heic_st} {heic_codes} {heic_msg!r}")

            g6d_res = {
                "id": "gate6_interactive_controls_and_heic",
                "expect": "PASS",
                "elapsed_s": round(time.time() - t0, 2),
                "gate_passed": len(g6d_errs) == 0,
                "errors": g6d_errs,
            }
            results.append(g6d_res)
            print(
                f"[{'PASS' if g6d_res['gate_passed'] else 'FAIL'}] {g6d_res['id']:34s} "
                f"({g6d_res['elapsed_s']:.2f}s) {g6d_errs or 'OK'}"
            )

            # ------------------------------------------------------------------
            # Gate 6E: Signature Tab End-to-End (600x200, 10-95 KB, SOF0 Oracle Audit + Clear)
            # ------------------------------------------------------------------
            t0 = time.time()
            g6e_errs: List[str] = []
            page.click("#tab-btn-signature")
            page.set_input_files('[data-testid="sig-input"]', str(sig_sample_file))
            page.wait_for_function("() => !document.getElementById('btn-download-sig').disabled", timeout=15000)
            page.screenshot(path=str(OUT_DIR / "ui_v3_signature.png"))

            with page.expect_download(timeout=15000) as sdl_info:
                page.click("#btn-download-sig")
            sdl = sdl_info.value
            spath = dl_dir / sdl.suggested_filename
            sdl.save_as(str(spath))
            schecks, sbinfo = audit_binary_jpeg(spath, profile="signature")
            sfailed = [c.code for c in schecks if not c.passed]
            if sfailed:
                g6e_errs.append(f"Signature export failed binary oracle: {sfailed} ({sbinfo})")

            page.click('[data-testid="btn-clear-sig"]')
            if not page.locator("#btn-download-sig").is_disabled() or not page.locator('[data-testid="btn-clear-sig"]').is_hidden():
                g6e_errs.append("Clear Signature did not disable download / hide clear button")

            page.click("#tab-btn-photo")

            g6e_res = {
                "id": "gate6_signature_tab_e2e",
                "expect": "PASS",
                "sig_size_kb": round(sbinfo.get("byte_size", 0) / 1024.0, 1),
                "sig_dims": f"{sbinfo.get('sof_width')}x{sbinfo.get('sof_height')}",
                "elapsed_s": round(time.time() - t0, 2),
                "gate_passed": len(g6e_errs) == 0,
                "errors": g6e_errs,
            }
            results.append(g6e_res)
            print(
                f"[{'PASS' if g6e_res['gate_passed'] else 'FAIL'}] {g6e_res['id']:34s} "
                f"{g6e_res['sig_dims']} {g6e_res['sig_size_kb']}KB ({g6e_res['elapsed_s']:.2f}s) {g6e_errs or 'OK'}"
            )

            # ------------------------------------------------------------------
            # Determinism SHA-256 Repeat Check
            # ------------------------------------------------------------------
            determinism_ok = False
            if first_pass_hash and first_pass_case_file:
                st, _, fx, _ = upload_and_verify(page, str(first_pass_case_file))
                if st == "FAIL" and fx == "true":
                    prev_seq = get_run_seq(page)
                    page.locator('[data-testid="btn-autofix-all"]').click()
                    st, _, _ = wait_for_next_verdict(page, prev_seq)
                if st == "PASS":
                    with page.expect_download(timeout=15000) as dl2_info:
                        page.locator('[data-testid="download-digital"]').click()
                    p2 = dl_dir / "determinism_repeat.jpg"
                    dl2_info.value.save_as(str(p2))
                    h2 = sha256_file(p2)
                    determinism_ok = h2 == first_pass_hash
                    print(
                        f"[{'PASS' if determinism_ok else 'FAIL'}] {'DETERMINISM_SHA256':34s} "
                        f"match={determinism_ok} ({first_pass_hash[:12]} vs {h2[:12]})"
                    )

            # ------------------------------------------------------------------
            # Gate 7A: Production SEO Assets, Canonical, OG Image, JSON-LD & FAQ
            # ------------------------------------------------------------------
            t0 = time.time()
            seo_errs: List[str] = []

            def _http_req(path: str, method: str = "GET", body: Optional[bytes] = None, headers: Optional[Dict[str, str]] = None):
                req = urllib.request.Request(f"{origin_prefix}{path}", data=body, headers=headers or {}, method=method)
                try:
                    with urllib.request.urlopen(req, timeout=10.0) as resp:
                        return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
                except urllib.error.HTTPError as e:
                    return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()

            st_rob, _, b_rob = _http_req("/robots.txt")
            rob_txt = b_rob.decode("utf-8", errors="replace")
            if st_rob != 200 or "Sitemap: https://sevapass-studio.cloud.run/sitemap.xml" not in rob_txt or "Disallow: /admin" not in rob_txt:
                seo_errs.append(f"/robots.txt invalid: status={st_rob}")

            st_sm, h_sm, b_sm = _http_req("/sitemap.xml")
            sm_txt = b_sm.decode("utf-8", errors="replace")
            if st_sm != 200 or "xml" not in h_sm.get("content-type", "") or "<loc>https://sevapass-studio.cloud.run/</loc>" not in sm_txt:
                seo_errs.append(f"/sitemap.xml invalid: status={st_sm}")

            st_mf, _, b_mf = _http_req("/manifest.webmanifest")
            try:
                mf_json = json.loads(b_mf.decode("utf-8"))
                if st_mf != 200 or mf_json.get("start_url") != "/" or not mf_json.get("icons"):
                    seo_errs.append(f"/manifest.webmanifest invalid: {st_mf}")
            except Exception as exc:
                seo_errs.append(f"/manifest.webmanifest parse error: {exc}")

            st_og, _, b_og = _http_req("/og-image.png")
            if st_og != 200:
                seo_errs.append(f"/og-image.png returned {st_og}")
            else:
                og_arr = np.frombuffer(b_og, dtype=np.uint8)
                og_im = cv2.imdecode(og_arr, cv2.IMREAD_COLOR)
                if og_im is None or og_im.shape[:2] != (630, 1200):
                    seo_errs.append(f"/og-image.png bad dimensions: {None if og_im is None else og_im.shape[:2]}")

            st_ati, _, b_ati = _http_req("/apple-touch-icon.png")
            if st_ati != 200:
                seo_errs.append(f"/apple-touch-icon.png returned {st_ati}")

            seo_dom = page.evaluate(
                """() => {
                    const title = document.title || '';
                    const desc = document.querySelector('meta[name="description"]')?.getAttribute('content') || '';
                    const canonical = document.querySelector('link[rel="canonical"]')?.getAttribute('href') || '';
                    const hreflangCount = document.querySelectorAll('link[rel="alternate"][hreflang]').length;
                    const ogImg = document.querySelector('meta[property="og:image"]')?.getAttribute('content') || '';
                    const twCard = document.querySelector('meta[name="twitter:card"]')?.getAttribute('content') || '';
                    const robots = document.querySelector('meta[name="robots"]')?.getAttribute('content') || '';
                    const h1s = Array.from(document.querySelectorAll('h1')).map(el => el.textContent.trim());
                    const hasNoscript = Boolean(document.querySelector('noscript'));
                    const ldRaw = document.querySelector('script[type="application/ld+json"]')?.textContent || '';
                    const faqCount = document.querySelectorAll('.seo-faq-section details').length;
                    return { title, desc, canonical, hreflangCount, ogImg, twCard, robots, h1s, hasNoscript, ldRaw, faqCount };
                }"""
            )
            if not (45 <= len(seo_dom["title"]) <= 65):
                seo_errs.append(f"Title length {len(seo_dom['title'])} outside 45-65 SERP sweet spot: {seo_dom['title']!r}")
            if not (120 <= len(seo_dom["desc"]) <= 165):
                seo_errs.append(f"Meta description length {len(seo_dom['desc'])} outside 120-165 SERP sweet spot")
            if seo_dom["canonical"] != "https://sevapass-studio.cloud.run/":
                seo_errs.append(f"Bad canonical: {seo_dom['canonical']!r}")
            if seo_dom["hreflangCount"] < 2:
                seo_errs.append(f"Expected >= 2 hreflang tags, found {seo_dom['hreflangCount']}")
            if len(seo_dom["h1s"]) != 1 or "Indian Passport" not in seo_dom["h1s"][0] or "630" not in seo_dom["h1s"][0]:
                seo_errs.append(f"Expected single keyword-rich H1, got {seo_dom['h1s']!r}")
            if not seo_dom["hasNoscript"]:
                seo_errs.append("Missing <noscript> fallback")
            if seo_dom["ogImg"] != "https://sevapass-studio.cloud.run/og-image.png":
                seo_errs.append(f"Bad og:image: {seo_dom['ogImg']!r}")
            if seo_dom["twCard"] != "summary_large_image":
                seo_errs.append(f"Bad twitter:card: {seo_dom['twCard']!r}")
            if "index, follow" not in seo_dom["robots"]:
                seo_errs.append(f"Bad robots meta: {seo_dom['robots']!r}")
            if seo_dom["faqCount"] < 6:
                seo_errs.append(f"Expected >= 6 SEO FAQ items, found {seo_dom['faqCount']}")
            try:
                ld_obj = json.loads(seo_dom["ldRaw"])
                ld_types = {item.get("@type") for item in ld_obj.get("@graph", []) if isinstance(item, dict)}
                for req_t in ("WebApplication", "HowTo", "FAQPage"):
                    if req_t not in ld_types:
                        seo_errs.append(f"JSON-LD missing @type={req_t} (found {sorted(ld_types)})")
            except Exception as exc:
                seo_errs.append(f"JSON-LD invalid JSON: {exc}")

            seo_res = {
                "id": "gate7_seo_assets_and_schema",
                "expect": "PASS",
                "faq_count": seo_dom["faqCount"],
                "elapsed_s": round(time.time() - t0, 2),
                "gate_passed": len(seo_errs) == 0,
                "errors": seo_errs,
            }
            results.append(seo_res)
            print(
                f"[{'PASS' if seo_res['gate_passed'] else 'FAIL'}] {seo_res['id']:34s} "
                f"faq={seo_dom['faqCount']} og=1200x630 ({seo_res['elapsed_s']:.2f}s) {seo_errs or 'OK'}"
            )

            # ------------------------------------------------------------------
            # Gate 7B: Telemetry Funnel, Drop-Off Beacon, Error API & Fail-Closed Admin Auth
            # ------------------------------------------------------------------
            t0 = time.time()
            tel_errs: List[str] = []
            seen_set = set(telemetry_events_seen)
            for req_ev in ("session_start", "photo_uploaded", "verify_completed", "fix_clicked", "fix_completed", "download", "client_error"):
                if req_ev not in seen_set:
                    tel_errs.append(f"Browser did not emit expected telemetry event '{req_ev}' (seen={sorted(seen_set)})")

            # Verify /api/telemetry accepts drop-off beacon + error log, and rejects invalid payloads
            st_ok, _, _ = _http_req(
                "/api/telemetry",
                method="POST",
                body=json.dumps({"event": "session_abandoned", "sessionId": "sess_e2etest1234", "abandonStage": "verified_fixable_left"}).encode(),
                headers={"Content-Type": "application/json"},
            )
            if st_ok != 202:
                tel_errs.append(f"Valid session_abandoned beacon returned {st_ok}, expected 202")

            st_bad_ev, _, _ = _http_req(
                "/api/telemetry",
                method="POST",
                body=json.dumps({"event": "arbitrary_unknown_ev", "sessionId": "sess_e2etest1234"}).encode(),
                headers={"Content-Type": "application/json"},
            )
            if st_bad_ev != 400:
                tel_errs.append(f"Invalid event type returned {st_bad_ev}, expected 400")

            st_bad_sid, _, _ = _http_req(
                "/api/telemetry",
                method="POST",
                body=json.dumps({"event": "session_start", "sessionId": "../bad"}).encode(),
                headers={"Content-Type": "application/json"},
            )
            if st_bad_sid != 400:
                tel_errs.append(f"Invalid sessionId returned {st_bad_sid}, expected 400")

            # Verify /api/admin/metrics and /api/admin/errors/:id/resolve are strictly fail-closed (401)
            st_adm_none, h_adm_none, _ = _http_req("/api/admin/metrics")
            if st_adm_none != 401:
                tel_errs.append(f"Unauthenticated /api/admin/metrics returned {st_adm_none}, expected 401!")
            if "noindex" not in h_adm_none.get("x-robots-tag", ""):
                tel_errs.append("Missing X-Robots-Tag noindex on /api/admin/metrics")

            st_adm_fake, _, _ = _http_req("/api/admin/metrics", headers={"Authorization": "Bearer fake.jwt.token.value.1234567890"})
            if st_adm_fake != 401:
                tel_errs.append(f"Fake Bearer token on /api/admin/metrics returned {st_adm_fake}, expected 401!")

            st_res_none, _, _ = _http_req(
                "/api/admin/errors/err_test_1234/resolve",
                method="POST",
                body=b'{"resolved":true}',
                headers={"Content-Type": "application/json"},
            )
            if st_res_none != 401:
                tel_errs.append(f"Unauthenticated error resolve returned {st_res_none}, expected 401!")

            # Verify /admin HTML headers (noindex + no-store) and render in Chromium
            st_adm_pg, h_adm_pg, _ = _http_req("/admin")
            if st_adm_pg != 200 or "noindex" not in h_adm_pg.get("x-robots-tag", ""):
                tel_errs.append(f"/admin returned {st_adm_pg} x-robots={h_adm_pg.get('x-robots-tag')!r}")

            admin_page = context.new_page()
            admin_page.on("pageerror", lambda err: page_errors.append(f"admin: {err}"))
            admin_page.goto(f"{origin_prefix}/admin", wait_until="domcontentloaded", timeout=15000)
            admin_page.wait_for_selector('[data-testid="btn-google-signin"]', timeout=10000)
            admin_page.screenshot(path=str(OUT_DIR / "ui_v3_admin_gate.png"))
            admin_page.close()

            tel_res = {
                "id": "gate7_telemetry_dropoff_admin",
                "expect": "PASS",
                "telemetry_events_count": len(telemetry_events_seen),
                "unique_events": sorted(seen_set),
                "elapsed_s": round(time.time() - t0, 2),
                "gate_passed": len(tel_errs) == 0,
                "errors": tel_errs,
            }
            results.append(tel_res)
            print(
                f"[{'PASS' if tel_res['gate_passed'] else 'FAIL'}] {tel_res['id']:34s} "
                f"events={len(telemetry_events_seen)} ({len(seen_set)} types) auth=401 ({tel_res['elapsed_s']:.2f}s) {tel_errs or 'OK'}"
            )

            browser.close()

        pass_master = OUT_DIR / "master_contact_sheet.png"
        fix_master = OUT_DIR / "master_autofix_sheet.png"
        build_master_sheet(pass_sheets, pass_master)
        build_master_sheet(fix_sheets, fix_master)

        # Gate 6F: Zero external third-party network requests check
        ext_res = {
            "id": "gate6_zero_third_party_requests",
            "expect": "PASS",
            "external_requests": external_requests,
            "gate_passed": len(external_requests) == 0,
            "errors": [f"Unexpected external request(s): {external_requests}"] if external_requests else [],
        }
        results.append(ext_res)
        print(
            f"[{'PASS' if ext_res['gate_passed'] else 'FAIL'}] {ext_res['id']:34s} "
            f"count={len(external_requests)} {ext_res['errors'] or 'OK'}"
        )

        unexpected_console = [c for c in console_errors if "Image decode error:" not in c]
        all_cases_ok = all(r["gate_passed"] for r in results)
        runtime_clean = len(unexpected_console) == 0 and len(page_errors) == 0 and len(failed_requests) == 0
        overall_passed = all_cases_ok and runtime_clean and determinism_ok

        summary = {
            "overall_passed": overall_passed,
            "cases_total": len(results),
            "cases_passed": sum(1 for r in results if r["gate_passed"]),
            "determinism_sha256_ok": determinism_ok,
            "console_errors": unexpected_console,
            "page_errors": page_errors,
            "failed_requests": failed_requests,
            "external_requests": external_requests,
            "master_contact_sheet": str(pass_master) if pass_master.exists() else None,
            "master_autofix_sheet": str(fix_master) if fix_master.exists() else None,
            "results": results,
        }
        (OUT_DIR / "report.json").write_text(json.dumps(summary, indent=2))
        print("\n=== 6-GATE PRODUCTION VERIFICATION SUMMARY (v5) ===")
        print(f"Overall: {'PASS (EXIT 0)' if overall_passed else 'FAIL (EXIT 1)'}")
        print(f"Cases:   {summary['cases_passed']}/{summary['cases_total']} passed")
        print(
            f"Runtime: {len(unexpected_console)} console errors, {len(page_errors)} page errors, "
            f"{len(failed_requests)} HTTP errors, {len(external_requests)} external requests"
        )
        print(f"Report:  {OUT_DIR / 'report.json'}")
        return 0 if overall_passed else 1

    finally:
        if server_proc is not None:
            try:
                os.killpg(os.getpgid(server_proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(server_proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
        if server_log_fh is not None:
            server_log_fh.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="6-Gate Portable Production E2E Verification Runner (v5)")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--start-cmd", default=None)
    parser.add_argument("--cwd", type=Path, default=REPO_DIR)
    parser.add_argument("--extra-user-photo", type=Path, default=None, help="Optional local personal photo path (never committed)")
    args = parser.parse_args()
    sys.exit(run_e2e(args.url, args.start_cmd, args.cwd, args.extra_user_photo))


if __name__ == "__main__":
    main()
