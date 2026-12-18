#!/usr/bin/env python3
"""
6-Gate Real-Time Deterministic Production Verification Harness (v4 — 100% Portable)
Verifies:
  - 9 PASS cases (studio white, textured beige wall, EXIF 90°, 600x600 square, 16:9 PNG,
    transparent RGBA PNG, Indian bindi portrait, deep melanin skin tone, white dress shirt)
    + 4x6 300 DPI print sheet + Bitwise SHA-256 Determinism
  - 10 FIXABLE cases (initial FAIL, zero false-positive codes -> click Auto-Fix All -> PASS -> 4-Layer Oracle PASS)
  - 13 HARD_FAIL adversarial cases (glasses, smile, blur, low-res, no face, closed eyes, non-frontal,
    B&W monochrome, dark sunglasses, multiple faces, clipped crown, 18° tilt, overhead raccoon shadow -> stay locked!)
  - Check As-Is Mode on repo-owned non-630x810 small-head portrait (must fail MIN_RESOLUTION + FACE_LENGTH_RATIO,
    preserve aspect ratio, badge Fix in Prepare -> switch to Prepare -> 4-Layer Oracle PASS with zero WARN)
  - Check As-Is Round-Trip on verified 630x810 export (must PASS 19/19 + 7/7 untouched)
  - Optional --extra-user-photo gate for local testing without committing personal images
  - Gate 6 Production Readiness Suite:
      * HTTP /health 200, /favicon.svg 200, real 404s (/package.json, /missing, /vendor/mediapipe/package.json)
      * Security headers (CSP, X-Content-Type-Options, X-Frame-Options, Referrer-Policy, zero X-Powered-By)
      * Brotli/Gzip compression on .wasm (<4 MB transferred vs 10.64 MB raw) & zero third-party network requests
      * Live CSS contrast on #studio-mode-prepare.active (non-transparent dark indigo + white text)
      * Check As-Is unmodified 16:9 preview aspect ratio (no 7:9 face stretching!)
      * DOM XSS filename injection safety (<img src=x onerror=...>.jpg)
      * Interactive controls: Try Sample, Guides/Split/Print view pills, Clean BG toggle, manual horizontal pan
        -> per-rule inline Fix (verifies non-no-op framing fix!), Reset All, Clear Photo, HEIC guidance
      * Signature Tab end-to-end: upload -> 600x200 10-95 KB baseline JPEG oracle audit -> Clear Signature
      * Fresh UI screenshots (ui_v3_prepare_pass.png, ui_v3_check_as_is.png, ui_v3_signature.png)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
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
    ui_status = page.get_attribute('[data-testid="audit-status"]', "data-status")
    ui_codes_raw = page.get_attribute('[data-testid="audit-status"]', "data-failed-codes") or ""
    fixable_only = page.get_attribute('[data-testid="audit-status"]', "data-fixable-only") or "false"
    return ui_status, [c for c in ui_codes_raw.split(",") if c], fixable_only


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

    # 1. /health -> 200 JSON { ok: true }
    st, hdrs, body = fetch("/health")
    if st != 200 or b'"ok":true' not in body.replace(b" ", b""):
        errors.append(f"/health returned {st} {body[:80]!r}")

    # 2. Security headers & zero x-powered-by on root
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

    # 3. /favicon.svg -> 200 image/svg+xml
    st, fhdrs, _ = fetch("/favicon.svg")
    if st != 200 or "image/svg+xml" not in fhdrs.get("content-type", ""):
        errors.append(f"/favicon.svg bad: {st} {fhdrs.get('content-type')}")

    # 4. Real 404s (no 200 HTML catch-all and no node_modules leakage!)
    for bad_path in ["/does-not-exist-404", "/package.json", "/vendor/mediapipe/package.json"]:
        st, _, _ = fetch(bad_path)
        if st != 404:
            errors.append(f"Expected 404 on {bad_path}, got {st}")

    # 5. Brotli/Gzip compression on 10.64 MB WASM (< 4.0 MB transferred)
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
    for cand in [os.environ.get("CHROME_BIN"), "/usr/bin/google-chrome", shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chromium-browser")]:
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
    try:
        if start_cmd:
            server_proc = subprocess.Popen(
                start_cmd,
                shell=True,
                cwd=str(cwd or REPO_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            wait_for_server(url, timeout_s=25.0)
        else:
            wait_for_server(url, timeout_s=10.0)

        results: List[Dict[str, Any]] = []

        # Gate 6A: Server security headers, 404s, and WASM compression
        srv_res = audit_server_http(url)
        results.append(srv_res)
        print(f"[{'PASS' if srv_res['gate_passed'] else 'FAIL'}] {srv_res['id']:34s} wasm={srv_res['wasm_encoding']}({srv_res['wasm_transfer_mb']}MB) {srv_res['errors'] or 'OK'}")

        oracle = VisionOracle()
        pass_sheets: List[Path] = []
        fix_sheets: List[Path] = []
        console_errors: List[str] = []
        page_errors: List[str] = []
        failed_requests: List[str] = []
        external_requests: List[str] = []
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

            page.on(
                "console",
                lambda msg: console_errors.append(msg.text)
                if msg.type == "error" and not msg.text.startswith("INFO:")
                else None,
            )
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on(
                "request",
                lambda req: external_requests.append(req.url)
                if not (req.url.startswith(origin_prefix) or req.url.startswith("blob:") or req.url.startswith("data:"))
                else None,
            )
            page.on(
                "response",
                lambda resp: failed_requests.append(f"{resp.status} {resp.url}")
                if resp.status >= 400
                else None,
            )

            page.goto(url, wait_until="networkidle", timeout=30000)
            page.wait_for_selector('[data-testid="models-ready"]', timeout=45000)

            # Gate 6B: Live WCAG contrast on active mode button + pure #FFFFFF page background (zero cream!)
            t0 = time.time()
            contrast_errs: List[str] = []
            page.screenshot(path=str(OUT_DIR / "ui_v3_empty.png"))
            ui_style = page.evaluate(
                """() => {
                    const btn = document.querySelector('#studio-mode-prepare');
                    const cs = getComputedStyle(btn);
                    const bodyBg = getComputedStyle(document.body).backgroundColor;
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
                        bodyBg,
                        bg: cs.backgroundColor,
                        bgImg: cs.backgroundImage,
                        color: cs.color,
                        contrast: Math.round(contrast * 100) / 100,
                    };
                }"""
            )
            if ui_style["bodyBg"] != "rgb(255, 255, 255)":
                contrast_errs.append(f"Body background is not pure white #FFFFFF: {ui_style['bodyBg']}")
            if ui_style["bg"] in ("rgba(0, 0, 0, 0)", "transparent") and ui_style["bgImg"] == "none":
                contrast_errs.append(f"#studio-mode-prepare.active has transparent background! {ui_style}")
            elif ui_style["bgImg"] == "none" and ui_style["contrast"] < 4.5:
                contrast_errs.append(f"#studio-mode-prepare.active WCAG contrast {ui_style['contrast']}:1 < 4.5:1 ({ui_style})")
            contrast_res = {
                "id": "gate6_ui_active_button_contrast",
                "expect": "PASS",
                "style": ui_style,
                "elapsed_s": round(time.time() - t0, 2),
                "gate_passed": len(contrast_errs) == 0,
                "errors": contrast_errs,
            }
            results.append(contrast_res)
            print(f"[{'PASS' if contrast_res['gate_passed'] else 'FAIL'}] {contrast_res['id']:34s} body={ui_style['bodyBg']} btn={ui_style['bg']} cr={ui_style['contrast']}:1 ({contrast_res['elapsed_s']:.2f}s) {contrast_errs or 'OK'}")

            first_pass_hash: Optional[str] = None
            first_pass_case_file: Optional[Path] = None
            first_verified_export: Optional[Path] = None
            captured_fixable_shot = False

            # Ensure Prepare mode is active for base corpus
            page.locator('[data-testid="studio-mode-prepare"]').click()

            for case in cases:
                cid = case["id"]
                cfile = CORPUS_DIR / case["file"]
                expect = case["expect"]
                t0 = time.time()

                prev_seq = get_run_seq(page)
                page.set_input_files('[data-testid="photo-input"]', str(cfile))
                ui_status, ui_codes, fixable_only = wait_for_next_verdict(page, prev_seq)
                dl_btn = page.locator('[data-testid="download-digital"]')
                dl_disabled = dl_btn.is_disabled()

                case_res: Dict[str, Any] = {
                    "id": cid,
                    "expect": expect,
                    "initial_status": ui_status,
                    "initial_failed_codes": ui_codes,
                    "initial_download_disabled": dl_disabled,
                    "gate_passed": False,
                    "errors": [],
                }

                if expect == "PASS":
                    if ui_status != "PASS":
                        case_res["errors"].append(f"Expected PASS, got {ui_status} ({ui_codes})")
                    if dl_disabled:
                        case_res["errors"].append("Download button disabled on PASS case")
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
                    exp_codes = set(case.get("expect_codes", []))
                    if exp_codes and not exp_codes.issubset(set(ui_codes)):
                        case_res["errors"].append(f"Initial fail missing expected codes {sorted(exp_codes)}; got {ui_codes}")
                    forbid = set(case.get("forbid_codes", []))
                    if forbid and (forbid & set(ui_codes)):
                        case_res["errors"].append(f"False-positive code(s) triggered: {sorted(forbid & set(ui_codes))}")

                    fix_btn = page.locator('[data-testid="btn-autofix-all"]')
                    if not fix_btn.is_visible() or fix_btn.is_disabled():
                        case_res["errors"].append("Auto-Fix All button missing or disabled on FIXABLE case!")
                    else:
                        if not captured_fixable_shot:
                            page.screenshot(path=str(OUT_DIR / "ui_v3_fixable_fail.png"))
                            captured_fixable_shot = True
                        seq_before_fix = get_run_seq(page)
                        fix_btn.click()
                        post_status, post_codes, _ = wait_for_next_verdict(page, seq_before_fix)
                        post_disabled = dl_btn.is_disabled()
                        case_res["post_fix_status"] = post_status
                        case_res["post_fix_failed_codes"] = post_codes
                        if post_status != "PASS" or post_disabled:
                            case_res["errors"].append(f"Auto-Fix failed to converge to PASS: status={post_status}, codes={post_codes}, disabled={post_disabled}")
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
                                case_res["errors"].append(f"4-Layer Oracle rejected AUTO-FIXED export: {audit['failed_codes']}")

                else:  # expect == "FAIL" (HARD_FAIL)
                    if ui_status != "FAIL":
                        case_res["errors"].append(f"FALSE GREEN! Expected HARD FAIL, got {ui_status}")
                    if not dl_disabled:
                        case_res["errors"].append("COMPLIANCE VIOLATION: Download enabled on HARD_FAIL case!")
                    if fixable_only != "false":
                        case_res["errors"].append(f"HARD_FAIL wrongly marked fixableOnly={fixable_only} ({ui_codes})")
                    exp_codes = set(case.get("expect_codes", []))
                    if exp_codes and not (exp_codes & set(ui_codes)):
                        case_res["errors"].append(f"Expected {sorted(exp_codes)}, UI reported {ui_codes}")

                case_res["elapsed_s"] = round(time.time() - t0, 2)
                case_res["gate_passed"] = len(case_res["errors"]) == 0
                results.append(case_res)
                tag = "PASS" if case_res["gate_passed"] else "FAIL"
                pp = f"pp={case_res.get('photopass_head_pct')}%" if case_res.get("photopass_head_pct") else ""
                extra = f"pre={ui_codes} -> post={case_res.get('post_fix_status', '-')} {pp}" if expect == "FIXABLE" else f"ui={ui_status} {pp}"
                print(f"[{tag}] {cid:34s} expect={expect:7s} {extra:40s} ({case_res['elapsed_s']:.2f}s) {case_res['errors'] or 'OK'}")

            # ------------------------------------------------------------------
            # Repo-Owned Check As-Is -> Prepare & Fix Gate (100% Portable!)
            # ------------------------------------------------------------------
            t0 = time.time()
            case_res = {"id": "check_and_fix_raw_small_head", "expect": "CHECK_THEN_PREPARE", "errors": []}
            prev_seq = get_run_seq(page)
            page.locator('[data-testid="studio-mode-check"]').click()
            wait_for_next_verdict(page, prev_seq)

            prev_seq = get_run_seq(page)
            page.set_input_files('[data-testid="photo-input"]', str(check_raw_file))
            as_is_status, as_is_codes, _ = wait_for_next_verdict(page, prev_seq)
            case_res["as_is_status"] = as_is_status
            case_res["as_is_failed_codes"] = as_is_codes
            page.screenshot(path=str(OUT_DIR / "ui_v3_check_as_is.png"))

            if as_is_status != "FAIL":
                case_res["errors"].append(f"Check As-Is FAILED to reject non-630x810 small-head photo! Got {as_is_status}")
            if "MIN_RESOLUTION" not in as_is_codes or "FACE_LENGTH_RATIO" not in as_is_codes:
                case_res["errors"].append(f"Check As-Is missed MIN_RESOLUTION / FACE_LENGTH_RATIO; got {as_is_codes}")

            # Verify binary failure badge says 'Fix in Prepare' (NOT 'Retake Required')
            badge_texts = page.locator("#retake-list .tag-retake").all_inner_texts()
            if not any("Fix in Prepare" in b for b in badge_texts):
                case_res["errors"].append(f"Check As-Is missing 'Fix in Prepare' badge on fixable failures: {badge_texts}")

            # Click "Fix & Prepare 630x810 ->"
            prev_seq = get_run_seq(page)
            page.locator('[data-testid="btn-switch-to-prepare"]').click()
            prep_status, prep_codes, _ = wait_for_next_verdict(page, prev_seq)
            case_res["prepare_status"] = prep_status
            case_res["prepare_failed_codes"] = prep_codes
            if not page.locator('[data-testid="raw-diagnosis"]').is_visible():
                case_res["errors"].append("Original Upload Diagnosis callout was NOT visible in Prepare mode!")
            if prep_status != "PASS" or page.locator('[data-testid="download-digital"]').is_disabled():
                case_res["errors"].append(f"Prepare mode failed on raw_non630_small_head: {prep_status} {prep_codes}")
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
                    case_res["errors"].append(f"4-Layer Oracle rejected prepared export: {audit['failed_codes']}")

            case_res["elapsed_s"] = round(time.time() - t0, 2)
            case_res["gate_passed"] = len(case_res["errors"]) == 0
            results.append(case_res)
            pp_h = case_res.get("photopass_exact", {}).get("head_pct")
            print(f"[{'PASS' if case_res['gate_passed'] else 'FAIL'}] {case_res['id']:34s} as_is={as_is_status}({len(as_is_codes)} errs) -> prep={prep_status} pp={pp_h}% ({case_res['elapsed_s']:.2f}s) {case_res['errors'] or 'OK'}")

            # Optional local user photo check (only when explicitly passed via --extra-user-photo)
            if extra_user_photo and extra_user_photo.exists():
                t0 = time.time()
                u_res = {"id": "extra_user_photo_check_and_prepare", "expect": "CHECK_THEN_PREPARE", "errors": []}
                prev_seq = get_run_seq(page)
                page.locator('[data-testid="studio-mode-check"]').click()
                wait_for_next_verdict(page, prev_seq)

                prev_seq = get_run_seq(page)
                page.set_input_files('[data-testid="photo-input"]', str(extra_user_photo))
                u_as_is, u_codes, _ = wait_for_next_verdict(page, prev_seq)
                if u_as_is != "FAIL" or "MIN_RESOLUTION" not in u_codes or "FACE_LENGTH_RATIO" not in u_codes:
                    u_res["errors"].append(f"Unexpected Check As-Is on user photo: {u_as_is} {u_codes}")
                prev_seq = get_run_seq(page)
                page.locator('[data-testid="btn-switch-to-prepare"]').click()
                u_prep, u_pcodes, _ = wait_for_next_verdict(page, prev_seq)
                if u_prep != "PASS":
                    u_res["errors"].append(f"Prepare failed on user photo: {u_prep} {u_pcodes}")
                else:
                    with page.expect_download(timeout=15000) as dl_info:
                        page.locator('[data-testid="download-digital"]').click()
                    clean_copy = dl_dir / "passport_photo.jpg"
                    dl_info.value.save_as(str(clean_copy))
                    sheet_path = sheets_dir / "user_real_photo_prepared.png"
                    audit = oracle.audit_image(clean_copy, mode="export", save_contact_sheet=sheet_path)
                    if not audit["passed"]:
                        u_res["errors"].append(f"4-Layer Oracle rejected user prepared export: {audit['failed_codes']}")
                    u_res["photopass_head_pct"] = audit["metrics"].get("photopass_exact", {}).get("head_pct")
                u_res["elapsed_s"] = round(time.time() - t0, 2)
                u_res["gate_passed"] = len(u_res["errors"]) == 0
                results.append(u_res)
                print(f"[{'PASS' if u_res['gate_passed'] else 'FAIL'}] {u_res['id']:34s} pp={u_res.get('photopass_head_pct')}% ({u_res['elapsed_s']:.2f}s) {u_res['errors'] or 'OK'}")

            # ------------------------------------------------------------------
            # Check As-Is Round-Trip on a Verified 630x810 Export (must PASS 19/19 + 7/7!)
            # ------------------------------------------------------------------
            if first_verified_export and first_verified_export.exists():
                t0 = time.time()
                rt_res = {"id": "check_as_is_verified_roundtrip", "expect": "PASS_AS_IS", "errors": []}
                prev_seq = get_run_seq(page)
                page.locator('[data-testid="studio-mode-check"]').click()
                wait_for_next_verdict(page, prev_seq)

                prev_seq = get_run_seq(page)
                page.set_input_files('[data-testid="photo-input"]', str(first_verified_export))
                rt_status, rt_codes, _ = wait_for_next_verdict(page, prev_seq)
                rt_res["status"] = rt_status
                rt_res["failed_codes"] = rt_codes
                if rt_status != "PASS":
                    rt_res["errors"].append(f"Verified 630x810 export failed Check As-Is round-trip: {rt_codes}")
                rt_res["elapsed_s"] = round(time.time() - t0, 2)
                rt_res["gate_passed"] = len(rt_res["errors"]) == 0
                results.append(rt_res)
                print(f"[{'PASS' if rt_res['gate_passed'] else 'FAIL'}] {rt_res['id']:34s} as_is_roundtrip={rt_status} ({rt_res['elapsed_s']:.2f}s) {rt_res['errors'] or 'OK'}")

            # ------------------------------------------------------------------
            # Gate 6C: Check As-Is 16:9 Aspect Ratio + DOM XSS Filename Injection Safety
            # ------------------------------------------------------------------
            t0 = time.time()
            g6c_errs: List[str] = []
            # Still in Check As-Is mode: upload 16:9 wide PNG and verify #photo-frame preserves landscape ratio
            wide_png = CORPUS_DIR / "pass" / "pass_05_png_16x9_wide.png"
            prev_seq = get_run_seq(page)
            page.set_input_files('[data-testid="photo-input"]', str(wide_png))
            wait_for_next_verdict(page, prev_seq)
            box = page.locator("#photo-frame").bounding_box()
            ar = (box["width"] / box["height"]) if box and box["height"] else 0.0
            if ar < 1.5:
                g6c_errs.append(f"Check As-Is stretched 16:9 image into aspect ratio {ar:.2f} (box={box})")

            # Upload JPEG with XSS payload filename in Check As-Is mode
            xss_bytes = (CORPUS_DIR / "pass" / "pass_01_studio_white.jpg").read_bytes()
            prev_seq = get_run_seq(page)
            page.set_input_files(
                '[data-testid="photo-input"]',
                {"name": '<img src=x onerror="window.__sevapass_xss=1">.jpg', "mimeType": "image/jpeg", "buffer": xss_bytes},
            )
            _, xss_codes, _ = wait_for_next_verdict(page, prev_seq)
            xss_triggered = page.evaluate("() => Boolean(window.__sevapass_xss)")
            if xss_triggered:
                g6c_errs.append("CRITICAL: DOM XSS executed via malicious filename!")
            if "RAW_FILENAME_ASCII" not in xss_codes:
                g6c_errs.append(f"Expected RAW_FILENAME_ASCII failure on malicious filename; got {xss_codes}")
            score_txt = page.locator("#verdict-score").inner_text()
            if score_txt == "19 / 19":
                g6c_errs.append(f"Check As-Is showed contradictory score '{score_txt}' on failed file!")

            g6c_res = {
                "id": "gate6_check_aspect_ratio_and_xss",
                "expect": "PASS",
                "check_ar_16x9": round(ar, 2),
                "xss_safe": not xss_triggered,
                "elapsed_s": round(time.time() - t0, 2),
                "gate_passed": len(g6c_errs) == 0,
                "errors": g6c_errs,
            }
            results.append(g6c_res)
            print(f"[{'PASS' if g6c_res['gate_passed'] else 'FAIL'}] {g6c_res['id']:34s} 16:9_AR={ar:.2f} xss_safe={not xss_triggered} ({g6c_res['elapsed_s']:.2f}s) {g6c_errs or 'OK'}")

            # ------------------------------------------------------------------
            # Gate 6D: Interactive Controls (Try Sample, View Pills, Clean BG, Inline Pan Fix, Reset, Clear, HEIC)
            # ------------------------------------------------------------------
            t0 = time.time()
            g6d_errs: List[str] = []
            prev_seq = get_run_seq(page)
            page.locator('[data-testid="studio-mode-prepare"]').click()
            wait_for_next_verdict(page, prev_seq)

            # Clear Photo first, then test Try Sample
            page.locator('[data-testid="btn-clear-photo"]').click()
            if page.get_attribute('[data-testid="audit-status"]', "data-status") != "IDLE":
                g6d_errs.append("Clear Photo did not reset status to IDLE")

            prev_seq = get_run_seq(page)
            page.click("#btn-try-sample")
            st, codes, _ = wait_for_next_verdict(page, prev_seq)
            if st != "PASS":
                g6d_errs.append(f"Try Sample Portrait failed: {st} {codes}")

            # View pills: Guides, Split, Print, Digital
            for vid in ("#view-guides", "#view-split", "#view-print", "#view-digital"):
                page.click(vid)
                time.sleep(0.1)

            # Toggle Clean BG off -> verify it runs -> toggle back on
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
                        g6d_errs.append(f"Inline Fix for HORIZONTAL_POSITION failed to converge to PASS: {fix_st} {fix_codes}")

            # Reset All
            prev_seq = get_run_seq(page)
            page.click("#btn-reset-all")
            reset_st, _, _ = wait_for_next_verdict(page, prev_seq)
            if reset_st != "PASS":
                g6d_errs.append(f"Reset All failed to return PASS: {reset_st}")

            # HEIC upload actionable error message check (synthetic ftyp/heic header)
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
            print(f"[{'PASS' if g6d_res['gate_passed'] else 'FAIL'}] {g6d_res['id']:34s} ({g6d_res['elapsed_s']:.2f}s) {g6d_errs or 'OK'}")

            # ------------------------------------------------------------------
            # Gate 6E: Signature Tab End-to-End (600x200, 10-95 KB, SOF0 Oracle Audit + Clear Signature)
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

            # Return to Photo tab for determinism check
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
            print(f"[{'PASS' if g6e_res['gate_passed'] else 'FAIL'}] {g6e_res['id']:34s} {g6e_res['sig_dims']} {g6e_res['sig_size_kb']}KB ({g6e_res['elapsed_s']:.2f}s) {g6e_errs or 'OK'}")

            # ------------------------------------------------------------------
            # Determinism SHA-256 Repeat Check
            # ------------------------------------------------------------------
            determinism_ok = False
            if first_pass_hash and first_pass_case_file:
                prev_seq = get_run_seq(page)
                page.set_input_files('[data-testid="photo-input"]', str(first_pass_case_file))
                st, _, _ = wait_for_next_verdict(page, prev_seq)
                if st == "PASS":
                    with page.expect_download(timeout=15000) as dl2_info:
                        page.locator('[data-testid="download-digital"]').click()
                    p2 = dl_dir / "determinism_repeat.jpg"
                    dl2_info.value.save_as(str(p2))
                    h2 = sha256_file(p2)
                    determinism_ok = (h2 == first_pass_hash)
                    print(f"[{'PASS' if determinism_ok else 'FAIL'}] {'DETERMINISM_SHA256':34s} match={determinism_ok} ({first_pass_hash[:12]} vs {h2[:12]})")

            browser.close()

        pass_master = OUT_DIR / "master_contact_sheet.png"
        fix_master = OUT_DIR / "master_autofix_sheet.png"
        build_master_sheet(pass_sheets, pass_master)
        build_master_sheet(fix_sheets, fix_master)

        # Gate 6F: Zero external third-party network requests check (proves self-hosted fonts & 100% privacy)
        ext_res = {
            "id": "gate6_zero_third_party_requests",
            "expect": "PASS",
            "external_requests": external_requests,
            "gate_passed": len(external_requests) == 0,
            "errors": [f"Unexpected external request(s): {external_requests}"] if external_requests else [],
        }
        results.append(ext_res)
        print(f"[{'PASS' if ext_res['gate_passed'] else 'FAIL'}] {ext_res['id']:34s} count={len(external_requests)} {ext_res['errors'] or 'OK'}")

        # Ignore expected decode console error from our synthetic fake_heic test? Wait: handlePhotoFile logs console.error('Image decode error:', err)!
        # Filter out ONLY that single expected test log from our intentional fake HEIC upload test.
        unexpected_console = [c for c in console_errors if "Image decode error:" not in c]

        all_cases_ok = all(r["gate_passed"] for r in results)
        runtime_clean = (len(unexpected_console) == 0 and len(page_errors) == 0 and len(failed_requests) == 0)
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
        print("\n=== 6-GATE PRODUCTION VERIFICATION SUMMARY (v4) ===")
        print(f"Overall: {'PASS (EXIT 0)' if overall_passed else 'FAIL (EXIT 1)'}")
        print(f"Cases:   {summary['cases_passed']}/{summary['cases_total']} passed")
        print(f"Runtime: {len(unexpected_console)} console errors, {len(page_errors)} page errors, {len(failed_requests)} HTTP errors, {len(external_requests)} external requests")
        print(f"Report:  {OUT_DIR / 'report.json'}")
        return 0 if overall_passed else 1

    finally:
        if server_proc is not None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description="6-Gate Portable Production E2E + Auto-Fix + Check-As-Is + Signature Verification Runner")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--start-cmd", default=None)
    parser.add_argument("--cwd", type=Path, default=REPO_DIR)
    parser.add_argument("--extra-user-photo", type=Path, default=None, help="Optional local personal photo path (never committed)")
    args = parser.parse_args()
    sys.exit(run_e2e(args.url, args.start_cmd, args.cwd, args.extra_user_photo))


if __name__ == "__main__":
    main()
