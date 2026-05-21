import json
import sys
import tempfile
import unittest
from pathlib import Path

from src.mineru_parsing import MinerUPDFParser, MinerUReportAdapter


class MinerUReportAdapterTest(unittest.TestCase):
    def test_content_list_json_is_converted_to_merged_report_schema(self):
        mineru_blocks = [
            {"type": "title", "text": "第一章 总则", "page_idx": 0},
            {"type": "text", "text": "这是第一页正文。", "page_idx": 0},
            {"type": "table", "table_body": "| 项目 | 金额 |\n|---|---|\n| 收入 | 100 |", "page_idx": 1},
            {"type": "equation", "text": "E = mc^2", "page_idx": 1},
        ]

        report = MinerUReportAdapter().to_merged_report(
            mineru_data=mineru_blocks,
            pdf_stem="demo_report",
            company_name="示例公司",
        )

        self.assertEqual(report["metainfo"]["sha1_name"], "demo_report")
        self.assertEqual(report["metainfo"]["company_name"], "示例公司")
        self.assertIsNone(report["content"]["chunks"])
        self.assertEqual(report["content"]["pages"][0]["page"], 1)
        self.assertIn("# 第一章 总则", report["content"]["pages"][0]["text"])
        self.assertIn("这是第一页正文。", report["content"]["pages"][0]["text"])
        self.assertEqual(report["content"]["pages"][1]["page"], 2)
        self.assertIn("| 项目 | 金额 |", report["content"]["pages"][1]["text"])
        self.assertIn("E = mc^2", report["content"]["pages"][1]["text"])

    def test_convert_output_writes_merged_json_and_debug_markdown(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            mineru_output = root / "mineru_raw"
            mineru_output.mkdir()
            json_path = mineru_output / "demo_content_list.json"
            md_path = mineru_output / "demo.md"
            json_path.write_text(
                json.dumps([{"type": "text", "text": "中文正文", "page_idx": 0}], ensure_ascii=False),
                encoding="utf-8",
            )
            md_path.write_text("# 中文正文\n", encoding="utf-8")

            merged_output = root / "merged"
            markdown_output = root / "markdown"

            MinerUReportAdapter().convert_output(
                pdf_stem="demo",
                mineru_output_dir=mineru_output,
                merged_output_dir=merged_output,
                markdown_output_dir=markdown_output,
                company_name="中文公司",
            )

            merged = json.loads((merged_output / "demo.json").read_text(encoding="utf-8"))
            self.assertEqual(merged["metainfo"]["company_name"], "中文公司")
            self.assertEqual(merged["content"]["pages"][0]["text"], "中文正文")
            self.assertEqual((markdown_output / "demo.md").read_text(encoding="utf-8"), "# 中文正文\n")

    def test_parser_runs_command_and_exports_project_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pdf_dir = root / "pdf_reports"
            pdf_dir.mkdir()
            (pdf_dir / "demo.pdf").write_bytes(b"%PDF-1.4\n")
            subset_path = root / "subset.csv"
            subset_path.write_text("sha1,company_name\ndemo,测试公司\n", encoding="utf-8")

            fake_mineru = root / "fake_mineru.py"
            fake_mineru.write_text(
                "import json, pathlib, sys\n"
                "out = pathlib.Path(sys.argv[2])\n"
                "out.mkdir(parents=True, exist_ok=True)\n"
                "(out / 'demo_content_list.json').write_text(json.dumps([{'type': 'text', 'text': '端到端正文', 'page_idx': 0}], ensure_ascii=False), encoding='utf-8')\n"
                "(out / 'demo.md').write_text('# 端到端正文\\n', encoding='utf-8')\n",
                encoding="utf-8",
            )

            parser = MinerUPDFParser(
                raw_output_dir=root / "raw",
                merged_output_dir=root / "merged",
                markdown_output_dir=root / "markdown",
                csv_metadata_path=subset_path,
                command_template=f"{sys.executable} {fake_mineru} {{pdf}} {{output}}",
            )

            parser.parse_and_export(doc_dir=pdf_dir)

            merged = json.loads((root / "merged" / "demo.json").read_text(encoding="utf-8"))
            self.assertEqual(merged["metainfo"]["company_name"], "测试公司")
            self.assertEqual(merged["content"]["pages"][0]["text"], "端到端正文")
            self.assertEqual((root / "markdown" / "demo.md").read_text(encoding="utf-8"), "# 端到端正文\n")


if __name__ == "__main__":
    unittest.main()
