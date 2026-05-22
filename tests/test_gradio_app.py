import json
import tempfile
import unittest
from pathlib import Path

from src.gradio_app import (
    DEFAULT_KIND,
    KIND_CHOICES,
    build_question_data,
    load_company_names,
    parse_answer_result,
)


class GradioAppHelpersTest(unittest.TestCase):
    def test_load_company_names_from_subset_csv(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            subset_path = Path(tmpdir) / "subset.csv"
            subset_path.write_text(
                "sha1,company_name\nabc,中芯国际\nxyz,寒武纪\n",
                encoding="utf-8",
            )

            self.assertEqual(load_company_names(subset_path), ["中芯国际", "寒武纪"])

    def test_build_question_data_defaults_to_open_kind(self):
        self.assertEqual(DEFAULT_KIND, "open")
        self.assertEqual(KIND_CHOICES, ["open", "number", "boolean"])

        question_data = build_question_data("中芯国际2024年的营业收入是多少？")

        self.assertEqual(
            question_data,
            {
                "_question_index": 0,
                "text": "中芯国际2024年的营业收入是多少？",
                "kind": "open",
            },
        )

    def test_parse_answer_result_extracts_fenced_json_value(self):
        answer_json = {
            "step_by_step_analysis": "先定位营收表，再交叉核对正文。",
            "reasoning_summary": "2024年营业收入为577.96亿元。",
            "relevant_pages": [6, 1],
            "final_answer": "577.96亿元",
        }
        result = {
            "question_text": "中芯国际2024年的营业收入是多少？",
            "kind": "open",
            "value": f"```json\n{json.dumps(answer_json, ensure_ascii=False)}\n```",
            "references": [{"pdf_sha1": "abc", "page_index": 1}],
        }

        parsed = parse_answer_result(result)

        self.assertEqual(parsed["answer"], "577.96亿元")
        self.assertEqual(parsed["reasoning_summary"], "2024年营业收入为577.96亿元。")
        self.assertEqual(parsed["step_by_step_analysis"], "先定位营收表，再交叉核对正文。")
        self.assertEqual(parsed["relevant_pages"], [6, 1])
        self.assertEqual(parsed["references"], [{"pdf_sha1": "abc", "page_index": 1}])
        self.assertEqual(parsed["raw_result"], result)

    def test_parse_answer_result_surfaces_errors(self):
        result = {
            "question_text": "没有公司名的问题",
            "kind": "open",
            "value": None,
            "references": [],
            "error": "ValueError: No company name found in the question.",
        }

        parsed = parse_answer_result(result)

        self.assertEqual(parsed["answer"], "")
        self.assertEqual(parsed["error"], "ValueError: No company name found in the question.")


if __name__ == "__main__":
    unittest.main()
