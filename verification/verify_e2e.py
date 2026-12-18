#!/usr/bin/env python3
"""
5-Gate Real-Time Deterministic Verification Harness (30-Case v3)
Verifies:
  - 6 PASS cases (including transparent PNG & 600x600 square & 16:9 PNG & EXIF 90° rotated)
  - 10 FIXABLE cases (initial FAIL, zero false-positive codes -> click Auto-Fix All -> PASS -> 4-layer Oracle PASS)
  - 12 HARD_FAIL adversarial cases (including B&W monochrome, dark sunglasses, multiple faces, clipped crown, 18° tilt -> stay locked!)
  - Check As-Is Mode on user's real photo (must catch Dimensions + Head Size=60% just like photopass.ai/check!)
    -> click "Fix & Prepare 630x810" -> must produce 630x810 passing ALL 4 Oracle Layers including PhotoPass Exact PASS (zero WARN)!
  - Check As-Is Round-Trip on verified export (must pass 19/19 + 7/7 with zero edits!)
  - 4x6 Print Sheet binary verification + Bitwise SHA-256 Determinism + Zero console/page/HTTP errors
  - Uses monotonic data-run-seq (zero stale-verdict race conditions!)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

from oracle_audit import VisionOracle, audit_binary_jpeg

VERIF_DIR = Path("/home/antigravity/verification")
CORPUS_DIR = VERIF_DIR / "corpus"
MANIFEST_PATH = CORPUS_DIR / "manifest.json"
OUT_DIR = VERIF_DIR / "out"
USER_UPLOAD_PATH = Path("/home/antigravity/upload/ede0c613-6736-4e05-ad94-f83eab166e99/passport_630x810.jpg")


def wait_for_server(url: str, timeout_s: float = 20.0) -> None:
    deadline = time.time() + timeout_s
    last_err = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if 200 <= resp.status < 400:
                    return
        except Exception as e:
            last_err = e
        time.sleep(0.3)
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


def run_e2e(url: str, start_cmd: Optional[str], cwd: Optional[Path]) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dl_dir = OUT_DIR / "downloads"
    sheets_dir = OUT_DIR / "sheets"
    dl_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST_PATH.read_text())
    cases: List[Dict[str, Any]] = manifest["cases"]

    server_proc: Optional[subprocess.Popen] = None
    try:
        if start_cmd:
            server_proc = subprocess.Popen(
                start_cmd,
                shell=True,
                cwd=str(cwd or Path.cwd()),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            wait_for_server(url, timeout_s=25.0)
        else:
            wait_for_server(url, timeout_s=10.0)

        oracle = VisionOracle()
        results: List[Dict[str, Any]] = []
        pass_sheets: List[Path] = []
        fix_sheets: List[Path] = []
        console_errors: List[str] = []
        page_errors: List[str] = []
        failed_requests: List[str] = []

        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path="/usr/bin/google-chrome",
                headless=True,
                args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--no-sandbox"],
            )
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
                "response",
                lambda resp: failed_requests.append(f"{resp.status} {resp.url}")
                if resp.status >= 400 and "favicon.ico" not in resp.url
                else None,
            )

            page.goto(url, wait_until="networkidle", timeout=30000)
            page.wait_for_selector('[data-testid="models-ready"]', timeout=45000)

            first_pass_hash: Optional[str] = None
            first_pass_case_file: Optional[Path] = None
            first_verified_export: Optional[Path] = None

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
                print(f"[{tag}] {cid:32s} expect={expect:7s} {extra:40s} ({case_res['elapsed_s']:.2f}s) {case_res['errors'] or 'OK'}")

            # ------------------------------------------------------------------
            # Case 29: Check As-Is Mode on User's Real Uploaded Photo -> Prepare & Fix!
            # ------------------------------------------------------------------
            if USER_UPLOAD_PATH.exists():
                t0 = time.time()
                case_res = {"id": "check_and_fix_user_real_photo", "expect": "CHECK_THEN_PREPARE", "errors": []}
                prev_seq = get_run_seq(page)
                page.locator('[data-testid="studio-mode-check"]').click()
                # Switching mode re-runs on existing canvas, wait briefly or upload directly
                wait_for_next_verdict(page, prev_seq)

                prev_seq = get_run_seq(page)
                page.set_input_files('[data-testid="photo-input"]', str(USER_UPLOAD_PATH))
                as_is_status, as_is_codes, _ = wait_for_next_verdict(page, prev_seq)
                case_res["as_is_status"] = as_is_status
                case_res["as_is_failed_codes"] = as_is_codes

                if as_is_status != "FAIL":
                    case_res["errors"].append(f"Check As-Is FAILED to reject user raw upload! Got {as_is_status}")
                if "MIN_RESOLUTION" not in as_is_codes or "FACE_LENGTH_RATIO" not in as_is_codes:
                    case_res["errors"].append(f"Check As-Is missed PhotoPass errors (MIN_RESOLUTION + FACE_LENGTH_RATIO); got {as_is_codes}")

                # Now click "Fix & Prepare 630x810 ->" button!
                prev_seq = get_run_seq(page)
                page.locator('[data-testid="btn-switch-to-prepare"]').click()
                prep_status, prep_codes, _ = wait_for_next_verdict(page, prev_seq)
                case_res["prepare_status"] = prep_status
                case_res["prepare_failed_codes"] = prep_codes
                raw_diag_visible = page.locator('[data-testid="raw-diagnosis"]').is_visible()
                if not raw_diag_visible:
                    case_res["errors"].append("Original Upload Diagnosis callout was NOT visible in Prepare mode!")
                if prep_status != "PASS" or page.locator('[data-testid="download-digital"]').is_disabled():
                    case_res["errors"].append(f"Prepare mode failed on user photo: {prep_status} {prep_codes}")
                else:
                    with page.expect_download(timeout=15000) as dl_info:
                        page.locator('[data-testid="download-digital"]').click()
                    dl = dl_info.value
                    clean_copy = dl_dir / "passport_photo.jpg"
                    dl.save_as(str(clean_copy))
                    sheet_path = sheets_dir / "user_real_photo_prepared.png"
                    audit = oracle.audit_image(clean_copy, mode="export", save_contact_sheet=sheet_path)
                    pass_sheets.append(sheet_path)
                    case_res["oracle_passed"] = audit["passed"]
                    case_res["oracle_failed_codes"] = audit["failed_codes"]
                    case_res["photopass_exact"] = audit["metrics"].get("photopass_exact")
                    if not audit["passed"]:
                        case_res["errors"].append(f"4-Layer Oracle rejected user prepared export: {audit['failed_codes']}")

                case_res["elapsed_s"] = round(time.time() - t0, 2)
                case_res["gate_passed"] = len(case_res["errors"]) == 0
                results.append(case_res)
                tag = "PASS" if case_res["gate_passed"] else "FAIL"
                pp_h = case_res.get("photopass_exact", {}).get("head_pct")
                print(f"[{tag}] {case_res['id']:32s} as_is={as_is_status}({len(as_is_codes)} errs) -> prep={prep_status} pp={pp_h}% ({case_res['elapsed_s']:.2f}s) {case_res['errors'] or 'OK'}")

            # ------------------------------------------------------------------
            # Case 30: Check As-Is Round-Trip on a Verified 630x810 Export (must PASS 19/19 + 7/7!)
            # ------------------------------------------------------------------
            if first_verified_export and first_verified_export.exists():
                t0 = time.time()
                case_res = {"id": "check_as_is_verified_roundtrip", "expect": "PASS_AS_IS", "errors": []}
                prev_seq = get_run_seq(page)
                page.locator('[data-testid="studio-mode-check"]').click()
                wait_for_next_verdict(page, prev_seq)

                prev_seq = get_run_seq(page)
                page.set_input_files('[data-testid="photo-input"]', str(first_verified_export))
                rt_status, rt_codes, _ = wait_for_next_verdict(page, prev_seq)
                case_res["status"] = rt_status
                case_res["failed_codes"] = rt_codes
                if rt_status != "PASS":
                    case_res["errors"].append(f"Verified 630x810 export failed Check As-Is round-trip: {rt_codes}")
                case_res["elapsed_s"] = round(time.time() - t0, 2)
                case_res["gate_passed"] = len(case_res["errors"]) == 0
                results.append(case_res)
                tag = "PASS" if case_res["gate_passed"] else "FAIL"
                print(f"[{tag}] {case_res['id']:32s} as_is_roundtrip={rt_status} ({case_res['elapsed_s']:.2f}s) {case_res['errors'] or 'OK'}")

            # Determinism SHA-256 repeat check (back in Prepare mode)
            determinism_ok = False
            if first_pass_hash and first_pass_case_file:
                prev_seq = get_run_seq(page)
                page.locator('[data-testid="studio-mode-prepare"]').click()
                wait_for_next_verdict(page, prev_seq)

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
                    print(f"[{'PASS' if determinism_ok else 'FAIL'}] DETERMINISM_SHA256               match={determinism_ok} ({first_pass_hash[:12]} vs {h2[:12]})")

            browser.close()

        pass_master = OUT_DIR / "master_contact_sheet.png"
        fix_master = OUT_DIR / "master_autofix_sheet.png"
        build_master_sheet(pass_sheets, pass_master)
        build_master_sheet(fix_sheets, fix_master)

        all_cases_ok = all(r["gate_passed"] for r in results)
        runtime_clean = (len(console_errors) == 0 and len(page_errors) == 0 and len(failed_requests) == 0)
        overall_passed = all_cases_ok and runtime_clean and determinism_ok

        summary = {
            "overall_passed": overall_passed,
            "cases_total": len(results),
            "cases_passed": sum(1 for r in results if r["gate_passed"]),
            "determinism_sha256_ok": determinism_ok,
            "console_errors": console_errors,
            "page_errors": page_errors,
            "failed_requests": failed_requests,
            "master_contact_sheet": str(pass_master) if pass_master.exists() else None,
            "master_autofix_sheet": str(fix_master) if fix_master.exists() else None,
            "results": results,
        }
        (OUT_DIR / "report.json").write_text(json.dumps(summary, indent=2))
        print("\n=== 30-CASE 4-LAYER VERIFICATION SUMMARY (v3) ===")
        print(f"Overall: {'PASS (EXIT 0)' if overall_passed else 'FAIL (EXIT 1)'}")
        print(f"Cases:   {summary['cases_passed']}/{summary['cases_total']} passed")
        print(f"Runtime: {len(console_errors)} console errors, {len(page_errors)} page errors, {len(failed_requests)} HTTP errors")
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
    parser = argparse.ArgumentParser(description="5-Gate 30-Case E2E + Auto-Fix + Check-As-Is Verification Runner")
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--start-cmd", default=None)
    parser.add_argument("--cwd", type=Path, default=Path("/home/antigravity"))
    args = parser.parse_args()
    sys.exit(run_e2e(args.url, args.start_cmd, args.cwd))


if __name__ == "__main__":
    main()
