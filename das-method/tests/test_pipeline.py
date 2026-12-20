"""Offline regression tests for the packaged example, failure handling and final output."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from das_method import pipeline
from das_method.config import RESOURCES

SETTINGS = {
    f"SURVEY_{kind}_{name}": value
    for kind in ("LLM", "T2I")
    for name, value in (("BASE_URL", "https://example.invalid/v1"), ("MODEL_NAME", "demo"), ("API_KEY", "test"))
}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.demo = pipeline.load_candidates(RESOURCES / "demo.json")

    def test_example_round_trip(self):
        folder = self.root / "input with spaces"
        pipeline.prepare_candidates(self.demo, folder)
        base = folder / "query_plan_hybrid_results"
        self.assertEqual(json.loads(base.with_suffix(".meta.json").read_text())["query"], self.demo["query"])
        lines = base.with_suffix(".jsonl").read_text().splitlines()
        self.assertEqual(len(lines), 300)
        for line, original in zip(lines, self.demo["papers"], strict=True):
            row = json.loads(line)
            path = Path(row.pop("source_metadata_file"))
            self.assertEqual(path.parent, folder / "metadata")
            self.assertEqual(dict(row, metadata=json.loads(path.read_text(encoding="utf-8"))), original)
        for name in ("prompts/assign_papers.txt", "prompts/generate_skeleton.txt", "anonymous_survey.tex"):
            self.assertTrue((RESOURCES / name).is_file())

    def test_bad_inputs(self):
        file = self.root / "papers.json"
        first = self.demo["papers"][0]["metadata"]
        for papers in ([], [{}], [{"metadata": first}] * 2):
            with self.subTest(count=len(papers)):
                file.write_text(json.dumps({"query": "Example", "papers": papers}))
                with self.assertRaises(ValueError):
                    pipeline.load_candidates(file)

    def test_input_expands_relative_paths(self):
        record = self.demo["papers"][0]["metadata"]
        record["basic_info"]["file_path"] = "texts/example.md"
        file = self.root / "papers.json"
        file.write_text(json.dumps({"query": "Example", "papers": [{"metadata": record}]}))
        row = pipeline.load_candidates(file)["papers"][0]
        self.assertEqual(row["rank"], 1)
        self.assertEqual(row["metadata"]["basic_info"]["file_path"], str((self.root / "texts/example.md").resolve()))

    def test_outline_numbering_and_structure(self):
        with patch.dict(os.environ, SETTINGS):
            from das_method.stages.build_outline import validate_methods_outline_requirements
        chapters = [{"title": f"{i} Section"} for i in range(1, 6)]
        methods = [{"title": f"3.{n} Method", "sub_sections": [
            {"title": f"3.{n}.{j} Approach"} for j in range(1, 5)
        ]} for n in range(1, 4)]
        chapters[2]["sub_sections"] = methods + [{"title": "3.4 Discussion"}]
        for title, expected in [("1 Introduction", True), ("1. Introduction", True), ("10 Introduction", False)]:
            chapters[0]["title"] = title
            self.assertEqual(validate_methods_outline_requirements({"chapters": chapters})[0], expected)
        chapters[0]["title"] = "1 Introduction"
        methods[0]["sub_sections"].pop()
        self.assertFalse(validate_methods_outline_requirements({"chapters": chapters})[0])

    def test_assignment_stops_on_invalid_credentials(self):
        with patch.dict(os.environ, SETTINGS):
            from das_method.stages import build_outline as outline
        with patch.object(outline, "call_llm_without_thinking", side_effect=outline.ModelConfigurationError("HTTP 401")) as api:
            with self.assertRaisesRegex(RuntimeError, "batch 1"):
                outline.step2_route_papers([{"id": "2508.15214", "step2_inventory": "Paper"}], "Outline")
            self.assertEqual(api.call_count, 1)

    def test_check_rejects_incomplete_environment_without_running(self):
        env = dict(os.environ)
        env.update(SETTINGS, SURVEY_T2I_API_KEY="", SURVEY_LLM_API_KEY="never-print-me")
        result = subprocess.run(
            [sys.executable, "-m", "das_method.cli", "--check"],
            env=env, cwd=self.root, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("SURVEY_T2I_API_KEY", result.stderr)
        self.assertNotIn("never-print-me", result.stdout + result.stderr)
        self.assertFalse((self.root / "runs").exists())

    def test_failure_and_resume(self):
        done = [m for group in pipeline.STAGES for m in group if m != "stages.compile_pdf"]
        state = {"mode": "demo", "profile": "medium", "query": "Test", "completed": done}
        pipeline.save_json(self.root / "run.json", state)
        with patch("das_method.pipeline.subprocess.run", return_value=subprocess.CompletedProcess([], 1)):
            with self.assertRaisesRegex(RuntimeError, "compile_pdf failed"):
                pipeline.generate(mode="demo", resume=self.root)
        self.assertEqual(pipeline.read_run(self.root), state)

        def compile_once(cmd, **kwargs):
            self.assertEqual(cmd[2], "das_method.stages.compile_pdf")
            self.assertIn(str(self.root.resolve()), cmd)
            (self.root / "survey.pdf").write_bytes(b"%PDF-1.7\n%%EOF\n")
            return subprocess.CompletedProcess(cmd, 0)

        with patch("das_method.pipeline.subprocess.run", side_effect=compile_once) as run:
            output = pipeline.generate(mode="demo", resume=self.root)
            self.assertEqual(output, self.root.resolve() / "survey.pdf")
            pipeline.generate(mode="demo", resume=self.root)
            run.assert_called_once()

    def test_truncated_pdf_and_missing_inputs_fail(self):
        (self.root / "survey.pdf").write_bytes(b"%PDF-1.7\n")
        with self.assertRaisesRegex(RuntimeError, "complete PDF"):
            pipeline.check_stage("compile_pdf", self.root, "medium")
        drafts = self.root / "drafts_medium"
        drafts.mkdir()
        (drafts / "latex_inputs.txt").write_text("incomplete inputs")
        (drafts / "sec_3.tex").write_text("Body")
        with self.assertRaisesRegex(RuntimeError, "sec_3.tex"):
            pipeline.check_stage("latex_inputs", self.root, "medium")


if __name__ == "__main__":
    unittest.main()
