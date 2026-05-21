import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

from src.mineru_parsing import MinerUApiClient, MinerUPDFParser, MinerUReportAdapter


def _build_result_zip(content_json_name="demo_content_list.json", markdown_name="full.md"):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr(
            content_json_name,
            json.dumps([{"type": "text", "text": "端到端正文", "page_idx": 0}], ensure_ascii=False),
        )
        zf.writestr(markdown_name, "# 端到端正文\n")
    return buffer.getvalue()


def _mock_response(json_data=None, content=b"", status_code=200):
    response = Mock()
    response.status_code = status_code
    response.content = content
    response.text = json.dumps(json_data, ensure_ascii=False) if json_data is not None else ""
    response.json.return_value = json_data
    response.raise_for_status.return_value = None
    return response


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


class MinerUApiClientTest(unittest.TestCase):
    @patch("src.mineru_parsing.requests.get")
    @patch("src.mineru_parsing.requests.put")
    def test_process_pdf_batch_uploads_polls_and_extracts_zip(self, mock_put, mock_get):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pdf_path = root / "demo.pdf"
            pdf_path.write_bytes(b"%PDF-1.4\n")
            raw_output_dir = root / "raw"

            client = MinerUApiClient(
                api_key="test-key",
                poll_interval_seconds=0,
                poll_timeout_seconds=10,
            )

            client.session.post = Mock(return_value=_mock_response({
                "data": {
                    "batch_id": "batch-1",
                    "file_urls": ["https://upload.example/demo.pdf"],
                }
            }))
            mock_put.return_value = _mock_response()
            client.session.get = Mock(side_effect=[
                _mock_response({
                    "data": {
                        "extract_result": [
                            {
                                "file_name": "demo.pdf",
                                "state": "done",
                                "full_zip_url": "https://download.example/demo.zip",
                            }
                        ]
                    }
                }),
            ])
            mock_get.return_value = _mock_response(content=_build_result_zip())

            client.process_pdf_batch([pdf_path], raw_output_dir)

            extracted_json = raw_output_dir / "demo" / "demo_content_list.json"
            extracted_md = raw_output_dir / "demo" / "full.md"
            self.assertTrue(extracted_json.exists())
            self.assertTrue(extracted_md.exists())
            mock_put.assert_called_once()
            mock_get.assert_called_once_with("https://download.example/demo.zip", timeout=60.0)
            self.assertEqual(
                json.loads(extracted_json.read_text(encoding="utf-8"))[0]["text"],
                "端到端正文",
            )


class MinerUPDFParserTest(unittest.TestCase):
    def test_parser_exports_project_outputs_from_api_results(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pdf_dir = root / "pdf_reports"
            pdf_dir.mkdir()
            (pdf_dir / "demo.pdf").write_bytes(b"%PDF-1.4\n")
            subset_path = root / "subset.csv"
            subset_path.write_text("sha1,company_name\ndemo,测试公司\n", encoding="utf-8")

            fake_client = Mock()

            def fake_process(pdf_paths, raw_output_dir):
                output_dir = raw_output_dir / "demo"
                output_dir.mkdir(parents=True, exist_ok=True)
                (output_dir / "demo_content_list.json").write_text(
                    json.dumps([{"type": "text", "text": "端到端正文", "page_idx": 0}], ensure_ascii=False),
                    encoding="utf-8",
                )
                (output_dir / "full.md").write_text("# 端到端正文\n", encoding="utf-8")

            fake_client.process_pdf_batch.side_effect = fake_process

            parser = MinerUPDFParser(
                raw_output_dir=root / "raw",
                merged_output_dir=root / "merged",
                markdown_output_dir=root / "markdown",
                csv_metadata_path=subset_path,
                api_client=fake_client,
            )

            parser.parse_and_export(doc_dir=pdf_dir)

            merged = json.loads((root / "merged" / "demo.json").read_text(encoding="utf-8"))
            self.assertEqual(merged["metainfo"]["company_name"], "测试公司")
            self.assertEqual(merged["content"]["pages"][0]["text"], "端到端正文")
            self.assertEqual((root / "markdown" / "demo.md").read_text(encoding="utf-8"), "# 端到端正文\n")

    @patch.dict("os.environ", {}, clear=True)
    def test_parser_requires_api_key_when_no_client_is_injected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            with self.assertRaises(ValueError):
                MinerUPDFParser(
                    raw_output_dir=root / "raw",
                    merged_output_dir=root / "merged",
                )


if __name__ == "__main__":
    unittest.main()
