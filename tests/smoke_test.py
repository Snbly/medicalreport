#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""End-to-end synthetic smoke test for the v2 colonoscopy report pipeline.

Tests:
1. Dataset inspection (directory + zip archive) with non-91 size and non-P* IDs.
2. Group-aware multi-label iterative stratification (train/val/test + 5-fold).
3. Refusal of remote non-loopback endpoints without explicit approval.
4. Full split-scoped run (test_api -> build_json -> concurrent run_inference with
   transient HTTP retry + --skip-existing -> summarize -> strict merge -> schema
   validation -> evaluation with bootstrap 95% CI).
5. Multimodal SFT dataset generation with zero-test-leakage verification.
"""
from __future__ import annotations

import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
PY = sys.executable


def make_synthetic_dataset(ds_root: pathlib.Path) -> None:
    (ds_root / "cases").mkdir(parents=True)
    (ds_root / "frames").mkdir(parents=True)
    (ds_root / "labels").mkdir(parents=True)
    sample_jpg = (ROOT / "examples" / "api_test.jpg").read_bytes()

    case_rows = []
    frame_rows = []
    # 24 synthetic cases; C0001 and C0002 share PAT_01 to verify patient grouping!
    for i in range(1, 25):
        cid = f"C{i:04d}"
        pid = "PAT_01" if i in (1, 2) else f"PAT_{i:02d}"
        has_polyp = (i % 2 == 0)
        has_hem = (i % 3 == 0)
        has_div = (i % 5 == 0)
        has_ero = (i % 4 == 0)
        has_scar = (i in (4, 8, 16, 20))
        has_ulcer = (i in (7, 14))
        has_colitis = (i in (9, 18))

        fids = []
        for fno in range(1, 4):
            fid = f"{cid}_F{fno:02d}"
            fids.append(fid)
            (ds_root / "frames" / f"{fid}.jpg").write_bytes(sample_jpg)
            frame_rows.append({
                "case_id": cid,
                "frame_id": fid,
                "frame_no": str(fno),
                "t_offset_s": str(fno * 10.5),
                "site_label": "",
            })

        diag_parts = []
        if has_polyp:
            diag_parts.append("结肠息肉")
        if has_hem:
            diag_parts.append("内痔")
        if has_ulcer:
            diag_parts.append("结肠溃疡？")
        diag_str = "；".join(diag_parts) if diag_parts else "结肠镜检查未见明显异常"

        txt = (
            f"病人来源：门诊\n"
            f"性别：{'男' if i % 2 else '女'}\n"
            f"年龄：{40 + i}\n"
            f"检查项目：普通电子结肠镜\n"
            f"观察范围：回盲部\n"
            f"到达回盲部：是\n"
            f"镜下所见：循腔进镜至回盲部。可见少量粪水。波士顿评分盲肠和升结肠2，肝曲横结肠脾曲3，降乙直肠2，总分7。"
            f"{'乙状结肠可见一枚息肉。' if has_polyp else '所见肠段黏膜光滑。'}\n"
            f"镜下诊断：{diag_str}\n"
            f"检查类别：结肠镜\n"
            f"临床诊断：腹痛待查\n"
            f"送检科室：消化内科\n"
            f"建议：随诊\n"
            f"助手：测试助手\n"
            f"活检部位：\n"
            f"活检次数：0\n"
            f"报告医师：测试医师\n"
            f"阳性：否\n"
        )
        (ds_root / "cases" / f"{cid}.txt").write_text(txt, encoding="utf-8")

        case_rows.append({
            "case_id": cid,
            "patient_id": pid,
            "sex": "男" if i % 2 else "女",
            "age": str(40 + i),
            "exam_year": "2026",
            "patient_source": "门诊",
            "exam_type": "结肠镜",
            "cecal_intubation": "True",
            "terminal_ileum_reached": "False",
            "procedure_complete": "True",
            "withdrawal_bucket": ">=6min",
            "video_duration_s": "420.0",
            "frames_n": "3",
            "boston_total": "7",
            "boston_right": "2",
            "boston_transverse": "3",
            "boston_left": "2",
            "biopsy": "False",
            "biopsy_site_count": "0",
            "biopsy_specimens": "0",
            "pathology_sent": "False",
            "resection": "False",
            "resection_methods": "",
            "clip_applied": "False",
            "charge": "350",
            "positive": "否",
            "diagnosis_tags": diag_str,
            "polyps": str(has_polyp),
            "hemorrhoid": str(has_hem),
            "diverticulosis": str(has_div),
            "erosion": str(has_ero),
            "scar": str(has_scar),
            "ulcer": str(has_ulcer),
            "colitis": str(has_colitis),
        })

    with (ds_root / "labels" / "cases.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(case_rows[0].keys()))
        w.writeheader()
        w.writerows(case_rows)

    with (ds_root / "labels" / "frame_index.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(frame_rows[0].keys()))
        w.writeheader()
        w.writerows(frame_rows)


class MockVLLMHandler(BaseHTTPRequestHandler):
    fail_once_done = False
    lock = threading.Lock()

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        user_items = body["messages"][-1]["content"]
        text_part = next(x["text"] for x in user_items if x["type"] == "text")

        # connectivity test prompt vs full report prompt
        if "只输出一句话" in text_part:
            reply_text = "这是一张合成测试图像。"
        else:
            with MockVLLMHandler.lock:
                if not MockVLLMHandler.fail_once_done:
                    MockVLLMHandler.fail_once_done = True
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b"transient server busy")
                    return
            m = re.search(r"病例编号：([A-Za-z0-9_.-]+)", text_part)
            cid = m.group(1) if m else "C0001"
            num = int(re.sub(r"\D", "", cid) or "1")
            lesions = []
            if num % 2 == 0:
                lesions.append({
                    "lesion_id": "L001",
                    "type": "polyp",
                    "anatomical_site": "乙状结肠",
                    "morphology": "亚蒂",
                    "surface": "光滑",
                    "color": "充血",
                    "size_mm": None,
                    "certainty": "definite",
                    "description": "乙状结肠可见息肉样隆起。",
                    "evidence_frame_ids": [f"{cid}_F01"],
                })
            reply_obj = {
                "case_id": cid,
                "normal_observations": [{
                    "anatomical_site": "结肠",
                    "description": "所见黏膜血管纹理清晰。",
                    "evidence_frame_ids": [f"{cid}_F02"],
                }],
                "lesions": lesions,
                "endoscopic_findings": "所见肠段黏膜光滑，局部见息肉。" if lesions else "所见肠段黏膜大致正常。",
                "visual_impression": "结肠息肉" if lesions else "未见明显异常",
                "not_assessable": [],
            }
            reply_text = "```json\n" + json.dumps(reply_obj, ensure_ascii=False) + "\n```"

        resp = {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply_text}}],
            "usage": {"prompt_tokens": 512, "completion_tokens": 128, "total_tokens": 640},
        }
        payload = json.dumps(resp, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def run_cmd(args: list[str], expect_fail: bool = False) -> subprocess.CompletedProcess:
    proc = subprocess.run([PY, *args], cwd=ROOT, capture_output=True, text=True)
    if expect_fail:
        assert proc.returncode != 0, f"Expected failure but succeeded: {args}"
        return proc
    if proc.returncode != 0:
        print("STDOUT:", proc.stdout)
        print("STDERR:", proc.stderr, file=sys.stderr)
        raise AssertionError(f"Command failed ({proc.returncode}): {args}")
    return proc


def make_raw_vendor_zip(zpath: pathlib.Path) -> None:
    """Create a synthetic raw vendor export zip mimicking /root/workspace/202609.zip."""
    from PIL import Image
    import io

    buf_land = io.BytesIO()
    Image.new("RGB", (640, 360), color=(120, 60, 60)).save(buf_land, format="JPEG")
    jpg_landscape = buf_land.getvalue()

    buf_port = io.BytesIO()
    Image.new("RGB", (300, 600), color=(250, 250, 250)).save(buf_port, format="JPEG")
    jpg_portrait = buf_port.getvalue()

    # Minimal valid .xlsx (zip with sharedStrings + sheet1)
    xlsx_buf = io.BytesIO()
    with zipfile.ZipFile(xlsx_buf, "w") as xzf:
        xzf.writestr(
            "xl/sharedStrings.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            "<si><t>检查号</t></si><si><t>姓名</t></si><si><t>身份证号</t></si><si><t>检出息肉</t></si>"
            "<si><t>202609001</t></si><si><t>张三测试名</t></si><si><t>110101198001011234</t></si><si><t>是</t></si>"
            "<si><t>202609002</t></si><si><t>李四测试名</t></si><si><t>110101198502025678</t></si><si><t>否</t></si>"
            "</sst>",
        )
        xzf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c><c r="C1" t="s"><v>2</v></c><c r="D1" t="s"><v>3</v></c></row>'
            '<row r="2"><c r="A2" t="s"><v>4</v></c><c r="B2" t="s"><v>5</v></c><c r="C2" t="s"><v>6</v></c><c r="D2" t="s"><v>7</v></c></row>'
            '<row r="3"><c r="A3" t="s"><v>8</v></c><c r="B3" t="s"><v>9</v></c><c r="C3" t="s"><v>10</v></c><c r="D3" t="s"><v>11</v></c></row>'
            "</sheetData></worksheet>",
        )

    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("202609/肠镜视频及报告/导出批次/统计.xlsx", xlsx_buf.getvalue())
        zf.writestr("202609/肠镜视频及报告/导出批次/肠镜视频/202609001.mp4", b"fake_mp4_skip_me")
        for idx, (exam_id, pat_name, id_no, diag) in enumerate([
            ("202609001", "张三测试名", "110101198001011234", "1.结肠多发息肉；2.内痔"),
            ("202609002", "李四测试名", "110101198502025678", "结肠镜检查未见明显异常"),
        ], start=1):
            base = f"202609/肠镜视频及报告/导出批次/标记图片及报告/病例_{pat_name}_{exam_id}"
            raw_txt = (
                f"姓名：{pat_name}\n"
                f"身份证号：{id_no}\n"
                f"电话：13812345678\n"
                f"检查号：{exam_id}\n"
                f"检查日期：2026-09-1{idx}\n"
                f"病人来源：门诊\n"
                f"性别：男\n"
                f"年龄：52\n"
                f"观察范围：回盲部\n"
                f"到达回盲部：是\n"
                f"报告医师：王五主任\n"
                f"镜下所见：进镜至回盲部。可见少量粪水。波士顿评分盲肠和升结肠2，肝曲横结肠脾曲3，降乙直肠2，总分7。\n"
                f"{'局部细节：黏膜光滑（测试冒号不断行）。\n' if idx == 1 else ''}"
                f"镜下诊断：{diag}\n"
                f"检查类别：结肠镜\n"
                f"临床诊断：体检\n"
                f"送检科室：体检中心\n"
                f"建议：定期复查\n"
                f"助手：赵六护士\n"
                f"活检次数：0\n"
            )
            zf.writestr(f"{base}/报告_{exam_id}.txt", raw_txt.encode("utf-8"))
            # 3 landscape keyframes + 1 portrait report screenshot
            for fno in range(1, 4):
                zf.writestr(f"{base}/图像/img_{exam_id}_0{fno}.jpg", jpg_landscape)
            zf.writestr(f"{base}/图像/report_page_{exam_id}.jpg", jpg_portrait)


def main() -> None:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="colon_v2_smoke_"))
    try:
        # 0. Test raw vendor 202609.zip adapter (PII scrubbing + portrait exclusion + xlsx join)
        raw_zip = tmp / "raw_202609.zip"
        conv_out = tmp / "converted_202609"
        make_raw_vendor_zip(raw_zip)
        run_cmd(["code/prepare_202609_dataset.py", "--zip-path", str(raw_zip), "--out-dir", str(conv_out)])
        conv_audit = json.loads((conv_out / "conversion_audit.json").read_text(encoding="utf-8"))
        assert conv_audit["n_cases"] == 2
        assert conv_audit["n_landscape_keyframes_kept"] == 6
        assert conv_audit["n_portrait_screenshots_excluded"] == 2
        assert conv_audit["label_positives"]["polyps"] == 1
        assert conv_audit["label_positives"]["hemorrhoid"] == 1
        # Verify zero PII leaked anywhere in converted directory!
        for out_f in conv_out.rglob("*"):
            if out_f.is_file() and out_f.suffix in (".txt", ".csv", ".json"):
                txt_content = out_f.read_text(encoding="utf-8")
                for secret_pii in ("张三测试名", "李四测试名", "110101198001011234", "13812345678", "王五主任", "赵六护士"):
                    assert secret_pii not in txt_content, f"PII {secret_pii} leaked into {out_f}!"
        # Verify multi-line findings with colon survived intact
        assert "局部细节：黏膜光滑" in (conv_out / "cases" / "P0001.txt").read_text(encoding="utf-8")
        # Verify converted dataset passes build_json + validate_json
        conv_scaf = tmp / "conv_scaf"
        run_cmd(["code/build_json.py", "--data-root", str(conv_out), "--out", str(conv_scaf), "--expected-n", "2"])
        run_cmd(["code/validate_json.py", "--root", str(conv_scaf), "--target", "scaffold"])

        ds = tmp / "dataset"
        make_synthetic_dataset(ds)

        # Zip inspection test (simulating /root/workspace/202609.zip)
        zpath = tmp / "202609_mock.zip"
        with zipfile.ZipFile(zpath, "w") as zf:
            for p in ds.rglob("*"):
                if p.is_file():
                    zf.write(p, p.relative_to(ds))
        z_out = tmp / "inspect_zip.json"
        run_cmd(["code/inspect_dataset.py", "--path", str(zpath), "--out-json", str(z_out)])
        z_meta = json.loads(z_out.read_text(encoding="utf-8"))
        assert z_meta["pipeline_ready_layout"] is True
        assert z_meta["n_cases_csv_rows"] == 24

        # 1. Make splits
        sp_dir = tmp / "splits"
        run_cmd(["code/make_splits.py", "--data-root", str(ds), "--out-dir", str(sp_dir)])
        sp_csv = sp_dir / "split_v1.csv"
        sp_meta = json.loads((sp_dir / "split_v1.meta.json").read_text(encoding="utf-8"))
        assert sp_meta["group_disjoint_verified"] is True
        assert "C0001" not in json.dumps(sp_meta), "meta.json must not leak case IDs!"
        n_test = sp_meta["splits"]["test"]["n_cases"]
        assert n_test >= 4

        # Verify PAT_01 cases (C0001, C0002) landed in the exact same split
        with sp_csv.open(encoding="utf-8") as f:
            smap = {r["case_id"]: r["split"] for r in csv.DictReader(f)}
        assert smap["C0001"] == smap["C0002"], "Multi-exam patient leaked across splits!"

        # 2. Verify remote non-loopback endpoint is blocked
        run_out = tmp / "runs" / "mock_test"
        run_cmd([
            "code/run_inference.py",
            "--data-root", str(ds),
            "--base-url", "https://external.example.com/v1",
            "--split-file", str(sp_csv),
            "--split", "test",
            "--out", str(run_out),
        ], expect_fail=True)

        # 3. Start local mock vLLM server on 127.0.0.1
        server = ThreadingHTTPServer(("127.0.0.1", 0), MockVLLMHandler)
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}/v1"
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()

        try:
            run_cmd(["code/test_api.py", "--base-url", base_url, "--model", "lingshu-7b"])
            run_cmd([
                "code/build_json.py",
                "--data-root", str(ds),
                "--out", str(run_out),
                "--split-file", str(sp_csv),
                "--split", "test",
            ])
            run_cmd([
                "code/run_inference.py",
                "--data-root", str(ds),
                "--base-url", base_url,
                "--model", "lingshu-7b",
                "--out", str(run_out),
                "--split-file", str(sp_csv),
                "--split", "test",
                "--workers", "3",
                "--retries", "2",
            ])
            # Re-run with --skip-existing
            proc_skip = run_cmd([
                "code/run_inference.py",
                "--data-root", str(ds),
                "--base-url", base_url,
                "--model", "lingshu-7b",
                "--out", str(run_out),
                "--split-file", str(sp_csv),
                "--split", "test",
                "--skip-existing",
            ])
            assert "ok_or_skipped=" in proc_skip.stdout

            run_cmd([
                "code/summarize_inference.py",
                "--out", str(run_out),
                "--split-file", str(sp_csv),
                "--split", "test",
            ])
            run_cmd([
                "code/merge_reports.py",
                "--out", str(run_out),
                "--strict",
                "--split-file", str(sp_csv),
                "--split", "test",
            ])
            run_cmd([
                "code/validate_json.py",
                "--root", str(run_out),
                "--target", "all",
                "--update",
                "--split-file", str(sp_csv),
                "--split", "test",
            ])
            run_cmd([
                "code/evaluate.py",
                "--data-root", str(ds),
                "--out", str(run_out),
                "--split-file", str(sp_csv),
                "--split", "test",
                "--bootstrap", "200",
            ])
            metrics = json.loads((run_out / "evaluation" / "metrics_summary.json").read_text(encoding="utf-8"))
            assert metrics["status"] == "ok"
            assert metrics["n_cases_total"] == n_test
            assert metrics["json_legality_rate"] == 1.0
            assert metrics["lesion_primary"]["classes"]["polyp"]["f1"] == 1.0
            assert metrics["bootstrap_95ci"]["n_eval_cases"] == n_test
        finally:
            server.shutdown()

        # 4. Build SFT data and assert zero test leakage
        sft_dir = tmp / "sft_data"
        run_cmd([
            "code/build_sft_data.py",
            "--data-root", str(ds),
            "--split-file", str(sp_csv),
            "--out-dir", str(sft_dir),
        ])
        sft_manifest = json.loads((sft_dir / "sft_manifest.json").read_text(encoding="utf-8"))
        assert sft_manifest["zero_test_leakage_verified"] is True
        assert sft_manifest["all_targets_schema_valid"] is True
        assert sft_manifest["n_train"] + sft_manifest["n_val"] + n_test == 24

        print(f"ALL SMOKE TESTS PASSED (24 synthetic cases, test={n_test}, train={sft_manifest['n_train']}, val={sft_manifest['n_val']}).")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
