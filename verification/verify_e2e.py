#!/usr/bin/env python3
"""
5-Gate Real-Time Deterministic Verification Harness for India Passport Seva Web App.

Gates enforced:
  Gate 1 (Fresh Evidence): Full corpus run in real Chromium; exits non-zero on ANY failure.
  Gate 2 (Real Browser E2E): Uploads all 13 real photos through the live UI, checks 0 console/page/network errors,
                             verifies FAIL cases are hard-blocked (download disabled + expected failure code),
                             and captures actual downloaded JPEG artifacts for PASS cases.
  Gate 3 (Independent Binary Forensic): Re-parses every downloaded JPEG from raw bytes (SOF0 baseline,
                                        630x810 exact, 457 DPI, 100-198 KB, EXIF stripped, clean filename).
  Gate 4 (Independent Biometric Oracle + Visual Contact Sheet): Runs separate MediaPipe + OpenCV audit
                                        on final compressed pixels + determinism SHA-256 check + contact sheets.
  Gate 5 (Summary & External Cross-Check Ready): Exports verified artifacts ready for external checker audit.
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
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

from oracle_audit import VisionOracle, audit_binary_jpeg

VERIF_DIR = Path(__file__).resolve().parent
CORPUS_DIR = VERIF_DIR / "corpus"
MANIFEST_PATH = CORPUS_DIR / "manifest.json"
OUT_DIR = VERIF_DIR / "out"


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
    master = np.vstack(padded[:-1])
    cv2.imwrite(str(out_path), master)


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
        sheet_paths: List[Path] = []
        console_errors: List[str] = []
        page_errors: List[str] = []
        failed_requests: List[str] = []

        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path="/usr/bin/google-chrome",
                headless=True,
                args=[
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-unsafe-swiftshader",
                    "--no-sandbox",
                ],
            )
            context = browser.new_context(
                viewport={"width": 1440, "height": 900},
                accept_downloads=True,
            )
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
            # Wait for on-device models to finish initializing
            page.wait_for_selector('[data-testid="models-ready"]', timeout=45000)

            first_pass_hash: Optional[str] = None
            first_pass_case_file: Optional[Path] = None

            for case in cases:
                cid = case["id"]
                cfile = CORPUS_DIR / case["file"]
                expect = case["expect"]
                t0 = time.time()

                # Reset state if button exists, then upload file
                page.set_input_files('[data-testid="photo-input"]', str(cfile))
                # Wait for processing to finish (data-status becomes PASS or FAIL)
                page.wait_for_function(
                    """() => {
                        const el = document.querySelector('[data-testid="audit-status"]');
                        return el && (el.dataset.status === 'PASS' || el.dataset.status === 'FAIL');
                    }""",
                    timeout=30000,
                )
                elapsed = round(time.time() - t0, 2)

                ui_status = page.get_attribute('[data-testid="audit-status"]', "data-status")
                ui_codes_raw = page.get_attribute('[data-testid="audit-status"]', "data-failed-codes") or ""
                ui_codes = [c for c in ui_codes_raw.split(",") if c]
                dl_btn = page.locator('[data-testid="download-digital"]')
                dl_disabled = dl_btn.is_disabled()

                case_res: Dict[str, Any] = {
                    "id": cid,
                    "expect": expect,
                    "ui_status": ui_status,
                    "ui_failed_codes": ui_codes,
                    "download_disabled": dl_disabled,
                    "elapsed_s": elapsed,
                    "gate_passed": False,
                    "errors": [],
                }

                if expect == "PASS":
                    if ui_status != "PASS":
                        case_res["errors"].append(f"Expected UI PASS, got {ui_status} ({ui_codes})")
                    if dl_disabled:
                        case_res["errors"].append("Download button unexpectedly disabled on PASS case")
                    if not case_res["errors"]:
                        with page.expect_download(timeout=15000) as dl_info:
                            dl_btn.click()
                        dl = dl_info.value
                        suggested = dl.suggested_filename
                        saved_path = dl_dir / f"{cid}__{suggested}"
                        dl.save_as(str(saved_path))
                        # Also check suggested filename cleanliness separately while auditing pixels
                        clean_copy = dl_dir / suggested
                        clean_copy.write_bytes(saved_path.read_bytes())

                        sheet_path = sheets_dir / f"{cid}.png"
                        audit = oracle.audit_image(clean_copy, mode="export", save_contact_sheet=sheet_path)
                        sheet_paths.append(sheet_path)
                        case_res["downloaded_filename"] = suggested
                        case_res["sha256"] = sha256_file(clean_copy)
                        case_res["oracle_passed"] = audit["passed"]
                        case_res["oracle_failed_codes"] = audit["failed_codes"]
                        case_res["oracle_metrics"] = audit["metrics"]

                        if not audit["passed"]:
                            case_res["errors"].append(f"Independent oracle rejected export: {audit['failed_codes']}")

                        # Save first pass case for determinism & 4x6 print sheet test
                        if first_pass_hash is None:
                            first_pass_hash = case_res["sha256"]
                            first_pass_case_file = cfile
                            # Test 4x6 print sheet download if present
                            print_btn = page.locator('[data-testid="download-print4x6"]')
                            if print_btn.count() > 0 and not print_btn.is_disabled():
                                with page.expect_download(timeout=15000) as pdl_info:
                                    print_btn.click()
                                pdl = pdl_info.value
                                ppath = dl_dir / pdl.suggested_filename
                                pdl.save_as(str(ppath))
                                pchecks, pbinfo = audit_binary_jpeg(ppath, profile="print4x6")
                                pfailed = [c.code for c in pchecks if not c.passed]
                                case_res["print4x6_passed"] = len(pfailed) == 0
                                case_res["print4x6_failed_codes"] = pfailed
                                if pfailed:
                                    case_res["errors"].append(f"4x6 print sheet failed audit: {pfailed}")

                else:  # expect == "FAIL"
                    if ui_status != "FAIL":
                        case_res["errors"].append(f"FALSE GREEN! Expected FAIL, got {ui_status}")
                    if not dl_disabled:
                        case_res["errors"].append("SECURITY/COMPLIANCE VIOLATION: Download button enabled on FAIL case!")
                    expected_codes = set(case.get("expect_codes", []))
                    if expected_codes and not (expected_codes & set(ui_codes)):
                        case_res["errors"].append(
                            f"Expected at least one of {sorted(expected_codes)}, UI reported {ui_codes}"
                        )

                case_res["gate_passed"] = len(case_res["errors"]) == 0
                results.append(case_res)
                tag = "PASS" if case_res["gate_passed"] else "FAIL"
                print(f"[{tag}] {cid:32s} expect={expect:4s} ui={ui_status:4s} ({elapsed:.2f}s) {case_res['errors'] or 'OK'}")

            # Determinism check: re-run first pass photo and compare SHA-256 byte-for-byte
            determinism_ok = False
            if first_pass_hash and first_pass_case_file:
                page.set_input_files('[data-testid="photo-input"]', str(first_pass_case_file))
                page.wait_for_function(
                    """() => {
                        const el = document.querySelector('[data-testid="audit-status"]');
                        return el && el.dataset.status === 'PASS';
                    }""",
                    timeout=30000,
                )
                with page.expect_download(timeout=15000) as dl2_info:
                    page.locator('[data-testid="download-digital"]').click()
                dl2 = dl2_info.value
                p2 = dl_dir / "determinism_repeat.jpg"
                dl2.save_as(str(p2))
                h2 = sha256_file(p2)
                determinism_ok = (h2 == first_pass_hash)
                print(f"[{'PASS' if determinism_ok else 'FAIL'}] DETERMINISM_SHA256               match={determinism_ok} ({first_pass_hash[:12]} vs {h2[:12]})")

            browser.close()

        master_sheet = OUT_DIR / "master_contact_sheet.png"
        build_master_sheet(sheet_paths, master_sheet)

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
            "master_contact_sheet": str(master_sheet) if master_sheet.exists() else None,
            "results": results,
        }
        (OUT_DIR / "report.json").write_text(json.dumps(summary, indent=2))
        print("\n=== VERIFICATION SUMMARY ===")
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
    parser = argparse.ArgumentParser(description="5-Gate E2E Verification Runner")
    parser.add_argument("--url", default="http://localhost:8080", help="App URL")
    parser.add_argument("--start-cmd", default=None, help="Optional shell command to start app server")
    parser.add_argument("--cwd", type=Path, default=Path(__file__).resolve().parent.parent, help="Working directory for start-cmd")
    args = parser.parse_args()
    sys.exit(run_e2e(args.url, args.start_cmd, args.cwd))


if __name__ == "__main__":
    main()
