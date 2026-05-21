import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.pipeline import Pipeline, RunConfig


class PipelineProcessParsedReportsTest(unittest.TestCase):
    def test_process_parsed_reports_skips_merge_and_markdown_when_outputs_exist(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "subset.csv").write_text("sha1,company_name\n", encoding="utf-8")
            (root / "questions.json").write_text("[]", encoding="utf-8")
            (root / "pdf_reports").mkdir()

            pipeline = Pipeline(root, run_config=RunConfig(use_serialized_tables=False))
            pipeline.paths.merged_reports_path.mkdir(parents=True, exist_ok=True)
            pipeline.paths.reports_markdown_path.mkdir(parents=True, exist_ok=True)
            (pipeline.paths.merged_reports_path / "demo.json").write_text("{}", encoding="utf-8")
            (pipeline.paths.reports_markdown_path / "demo.md").write_text("# demo\n", encoding="utf-8")

            with patch.object(pipeline, "merge_reports") as merge_reports, \
                 patch.object(pipeline, "export_reports_to_markdown") as export_reports_to_markdown, \
                 patch.object(pipeline, "chunk_reports") as chunk_reports, \
                 patch.object(pipeline, "create_vector_dbs") as create_vector_dbs:
                pipeline.process_parsed_reports()

            merge_reports.assert_not_called()
            export_reports_to_markdown.assert_not_called()
            chunk_reports.assert_called_once_with()
            create_vector_dbs.assert_called_once_with()

    def test_process_parsed_reports_runs_merge_and_markdown_when_outputs_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "subset.csv").write_text("sha1,company_name\n", encoding="utf-8")
            (root / "questions.json").write_text("[]", encoding="utf-8")
            (root / "pdf_reports").mkdir()

            pipeline = Pipeline(root, run_config=RunConfig(use_serialized_tables=False))

            with patch.object(pipeline, "merge_reports") as merge_reports, \
                 patch.object(pipeline, "export_reports_to_markdown") as export_reports_to_markdown, \
                 patch.object(pipeline, "chunk_reports") as chunk_reports, \
                 patch.object(pipeline, "create_vector_dbs") as create_vector_dbs:
                pipeline.process_parsed_reports()

            merge_reports.assert_called_once_with()
            export_reports_to_markdown.assert_called_once_with()
            chunk_reports.assert_called_once_with()
            create_vector_dbs.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
