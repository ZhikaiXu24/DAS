"""Offline evaluation tests with synthetic manuscripts and simulated judges."""

import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from das_eval import bsc, cli, mar, prepare, tsq_hdq
from das_eval.config import DEFAULT_CONFIG, TOPIC_TITLES


def run_script(root, script, *args):
    return subprocess.run(
        [sys.executable, "-m", "das_eval.cli", script, "--method", "das", "--topic-id", "001", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


class InputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.inputs = self.root / "inputs/das"
        self.inputs.mkdir(parents=True)

    def test_dry_run_has_no_cache_side_effects(self):
        (self.inputs / "001.pdf").touch()
        output = run_script(
            self.root,
            "prepare",
            "--input-root",
            "inputs/das",
            "--cache-root",
            "cache",
            "--temp-root",
            "temp",
            "--dry-run",
        )
        self.assertIn("DRY_RUN_TASK 001", output)
        self.assertFalse((self.root / "cache").exists())
        self.assertFalse((self.root / "temp").exists())

    def test_dry_run_only_checks_the_selected_topic(self):
        for topic in ("001", "002"):
            (self.inputs / f"{topic}.pdf").touch()
        cache = self.root / "eval_cache/das"
        (cache / "md").mkdir(parents=True)
        (cache / "md/002.md").touch()
        (cache / "png/002").mkdir(parents=True)
        (cache / "png/002/003.png").touch()
        output = run_script(self.root, "prepare", "--input-root", "inputs/das", "--dry-run")
        self.assertIn("DRY_RUN_TASK 001", output)
        self.assertNotIn("DRY_RUN_TASK 002", output)

    def test_existing_scores_block_requests_before_rendering(self):
        (self.root / "manuscript.pdf").touch()
        for command, module, request in (
            ("mar", mar, "request_judgment"),
            ("tsq-hdq", tsq_hdq, "call_page_judge"),
        ):
            metric = command.replace("-", "_")
            score = self.root / f"results/das/{metric}/api_off/001.json"
            score.parent.mkdir(parents=True)
            score.write_bytes(b'{"status":"success"}')
            with patch.object(module, request) as judge, patch.object(module, "page_images") as renderer:
                output = self.run_cli(
                    command, "--pdf", str(self.root / "manuscript.pdf"), expect_failure=True
                )
                self.assertIn("--overwrite", output)
                renderer.assert_not_called()
                judge.assert_not_called()
            self.assertEqual(score.read_bytes(), b'{"status":"success"}')

    def make_sources(self):
        ids = ["2308.05487", "2308.05488"]
        (self.inputs / "ref_001.json").write_text(json.dumps(dict(enumerate(ids, 1))), encoding="utf-8")
        survey = self.root / "cache/das/md/001.md"
        survey.parent.mkdir(parents=True)
        survey.write_text(
            "# Overview\n\nAn indexing approach reduces query latency by storing precomputed records [1]. "
            "A second approach trades extra computation for reduced storage [2].\n\n"
            "## Comparison\n\nBoth approaches trade memory for query latency [1, 2].\n",
            encoding="utf-8",
        )
        month = Path("2023_new/2023-08")
        for directory in ("metadata", "papers"):
            (self.root / directory / month).mkdir(parents=True)
        for pid in ids:
            source = month / f"001_{pid}.md"
            (self.root / "papers" / source).write_text(
                "# Indexing\n\n## Abstract\n\nAn indexing approach reduces query latency by storing "
                "precomputed records. A second approach trades extra computation for reduced storage. "
                "Both approaches trade memory for query latency.\n",
                encoding="utf-8",
            )
            info = {"basic_info": {"title": "Indexing", "file_path": source.as_posix()}}
            (self.root / "metadata" / month / f"001_{pid}_processed.json").write_text(
                json.dumps(info), encoding="utf-8"
            )

    def test_source_passages_and_claim_groups(self):
        self.make_sources()
        run_script(
            self.root,
            "bsc",
            "--build-only",
            "--ref-input-root",
            "inputs",
            "--md-cache-root",
            "cache",
            "--results-root",
            "results",
            "--metadata-root",
            "metadata",
            "--mineru-root",
            "papers",
        )
        text = (self.root / "cache/das/ref/001.jsonl").read_text(encoding="utf-8")
        self.assertNotIn(str(self.root.resolve()), text)
        records = [json.loads(line) for line in text.splitlines()]
        claims = [row for row in records if row["record_type"] == "bsc_claim_context"]
        self.assertEqual({len(row["citation_group"]) for row in claims}, {1, 2})
        for row in claims:
            for ref in row["citation_group"]:
                source = ref["source_evidence"]
                self.assertEqual(source["status"], "passages_found")
                self.assertTrue((self.root / "papers" / source["source_path"]).is_file())

    def run_cli(self, command, *options, expect_failure=False):
        argv = [command, "--root", str(self.root), "--topic-id", "001", *options]
        with redirect_stdout(StringIO()) as output:
            if expect_failure:
                with self.assertRaises(SystemExit) as failure:
                    cli.main(argv)
                self.assertEqual(failure.exception.code, 1)
            else:
                cli.main(argv)
        return output.getvalue()

    def test_bsc_rerun_preserves_previous_scores_and_evidence(self):
        self.make_sources()
        args = [
            "--ref-input-root",
            str(self.root / "inputs"),
            "--md-cache-root",
            str(self.root / "cache"),
            "--metadata-root",
            str(self.root / "metadata"),
            "--mineru-root",
            str(self.root / "papers"),
        ]
        score = self.root / "results/das/bsc/api_off/001.json"
        score.parent.mkdir(parents=True)
        score.write_bytes(b'{"status":"success","bsc_raw_20":17}')
        evidence = self.root / "cache/das/ref/001.jsonl"
        evidence.parent.mkdir(parents=True)
        evidence.write_bytes(b'{"previous":true}\n')
        original = (score.read_bytes(), evidence.read_bytes())
        with patch.object(bsc, "request_judgment") as judge:
            self.assertIn("--overwrite", self.run_cli("bsc", *args, expect_failure=True))
            judge.assert_not_called()
            for response in ("invalid", '{"strata":{}}'):
                judge.return_value = (response, "stub", "api_off")
                self.run_cli("bsc", *args, "--overwrite", expect_failure=True)
                self.assertEqual((score.read_bytes(), evidence.read_bytes()), original)
            judge.side_effect = RuntimeError("Test failure")
            self.assertIn("Test failure", self.run_cli("bsc", *args, "--overwrite", expect_failure=True))
            self.assertEqual(judge.call_count, 3)
        self.assertEqual((score.read_bytes(), evidence.read_bytes()), original)
        self.assertIn("Test failure", (self.root / "cache/das/logs/bsc_log.txt").read_text())

    def test_bsc_population_weighting_and_validation(self):
        records = [{"global_stratum_counts": {"single": 3, "group": 1}}]
        review = {
            "strata": {
                "single": {"support": 5, "faithfulness": 3, "rationale": "Single."},
                "group": {"support": 3, "faithfulness": 5, "rationale": "Group."},
            },
            "synthesis": {"score": 4, "rationale": "Comparison."},
            "balance": {"score": 3, "rationale": "Distribution."},
            "audits": [],
        }
        for mode in ("single", "group"):
            group = [{"paper_id": "a"}] if mode == "single" else [{"paper_id": "a"}, {"paper_id": "b"}]
            records.append(
                {
                    "record_type": "bsc_claim_context",
                    "claim_id": mode,
                    "citation_mode": mode,
                    "citation_group": group,
                }
            )
            review["audits"].append(
                {
                    "claim_id": mode,
                    "facts": [
                        {
                            "claim": "Indexing reduces latency.",
                            "basis": "Timing.",
                            "support": "supported",
                            "attributions": [
                                {
                                    "paper_id": "a",
                                    "detail": "Indexing.",
                                    "basis": "Methods.",
                                    "verdict": "supported",
                                }
                            ],
                        }
                    ],
                }
            )
        result = bsc.normalize_stratified_review(review, records)
        scores, warnings = bsc.validate_scores(result)
        self.assertEqual(warnings, [])
        self.assertEqual([scores["scores"][name]["score"] for name in bsc.DIMENSIONS], [5, 4, 4, 3])
        self.assertEqual(scores["bsc_raw_20"], 16)
        review["strata"]["single"]["support"] = 6
        with self.assertRaises(bsc.BSCError):
            bsc.normalize_stratified_review(review, records)

    def test_pdf_cache_and_page_judge_reruns(self):
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz

        pdf = self.root / "survey.pdf"
        with fitz.open() as doc:
            for i in range(3):
                doc.new_page(width=100, height=100).insert_text((10, 20), f"Page {i + 1}")
            doc.save(pdf)
        args = ["--pdf", str(pdf), "--method", "new-method"]
        mar_response = {"MAR": {dim: {"score": 4} for dim in mar.DIMENSIONS}}
        tsq_response = {
            "TSQ": {dim: {"score": 4} for dim in tsq_hdq.TSQ_SUBMETRICS},
            "HDQ": {dim: {"score": 3} for dim in tsq_hdq.HDQ_SUBMETRICS},
        }
        with patch.object(
            mar, "request_judgment", return_value=(json.dumps(mar_response), "stub", "api_off")
        ):
            self.run_cli("mar", *args)
        cache = self.root / "eval_cache/new-method/png/001"
        self.assertEqual(
            [p.name for p in prepare.list_page_images(cache)], ["001.png", "002.png", "003.png"]
        )
        with patch.object(prepare, "render_pages", side_effect=AssertionError("Cache expected")):
            with patch.object(tsq_hdq, "call_page_judge", return_value=(json.dumps(tsq_response), [])):
                self.run_cli("tsq-hdq", *args)
        folder = self.root / "results/new-method"
        mar_path = folder / "mar/api_off/001.json"
        tsq_path = folder / "tsq_hdq/api_off/001.json"
        csv_path = self.root / "results/tsq_hdq_scores.csv"
        self.assertEqual(json.loads(mar_path.read_text())["mar_raw_20"], 16)
        result = json.loads(tsq_path.read_text())
        self.assertEqual((result["tsq_raw_20"], result["hdq_raw_20"]), (16, 12))
        saved = {p: p.read_bytes() for p in (mar_path, tsq_path, csv_path)}
        with patch.object(mar, "request_judgment", return_value=("invalid", "stub", "api_off")):
            self.run_cli("mar", *args, "--overwrite", expect_failure=True)
        with patch.object(tsq_hdq, "call_page_judge", return_value=("", ["Failed"])):
            self.run_cli("tsq-hdq", *args, "--overwrite", expect_failure=True)
        self.assertEqual(saved, {p: p.read_bytes() for p in saved})
        with pdf.open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            prepare.page_images(pdf, cache, {})
        self.assertEqual(len(prepare.page_images(pdf, cache, {}, overwrite=True)), 3)

    def test_legacy_cache_order_and_gaps(self):
        for name in ("page_002.png", "page_001.png"):
            (self.root / name).touch()
        pages = prepare.page_images(self.root / "absent.pdf", self.root, {})
        self.assertEqual([page.name for page in pages], ["page_001.png", "page_002.png"])
        for name in ("001.png", "004.png"):
            (self.root / name).touch()
            with self.assertRaisesRegex(ValueError, "Missing or duplicate"):
                prepare.list_page_images(self.root)
            (self.root / name).unlink()

    def test_page_budgets_and_resources(self):
        self.assertEqual(list(TOPIC_TITLES), [f"{i:03d}" for i in range(1, 31)])
        settings = json.loads(DEFAULT_CONFIG.read_text())["llm_api"]["api_off"]
        pages = list(range(1, 121))
        selected, _ = mar.sample_pages_for_mar(pages)
        self.assertEqual(len(selected), 50)
        self.assertEqual(selected[:10], pages[:10])
        self.assertEqual(selected[-5:], pages[-5:])
        self.assertEqual(tsq_hdq._limit_image_paths(pages, settings)[0], pages[:100])


if __name__ == "__main__":
    unittest.main()
