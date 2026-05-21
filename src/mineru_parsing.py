import csv
import json
import shlex
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


class MinerUReportAdapter:
    """Convert MinerU outputs into the merged-report schema used by the RAG pipeline."""

    JSON_NAME_HINTS = (
        "content_list",
        "middle",
        "model",
        "layout",
    )

    def convert_output(
        self,
        pdf_stem: str,
        mineru_output_dir: Path,
        merged_output_dir: Path,
        markdown_output_dir: Optional[Path] = None,
        company_name: str = "",
    ) -> Path:
        mineru_json_path = self.find_mineru_json(mineru_output_dir)
        with mineru_json_path.open("r", encoding="utf-8") as fp:
            mineru_data = json.load(fp)

        merged_report = self.to_merged_report(
            mineru_data=mineru_data,
            pdf_stem=pdf_stem,
            company_name=company_name,
        )

        merged_output_dir.mkdir(parents=True, exist_ok=True)
        merged_report_path = merged_output_dir / f"{pdf_stem}.json"
        with merged_report_path.open("w", encoding="utf-8") as fp:
            json.dump(merged_report, fp, indent=2, ensure_ascii=False)

        if markdown_output_dir is not None:
            markdown_path = self.find_markdown(mineru_output_dir)
            if markdown_path is not None:
                markdown_output_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(markdown_path, markdown_output_dir / f"{pdf_stem}.md")

        return merged_report_path

    def find_mineru_json(self, mineru_output_dir: Path) -> Path:
        json_paths = sorted(mineru_output_dir.rglob("*.json"))
        if not json_paths:
            raise FileNotFoundError(f"No MinerU JSON output found under {mineru_output_dir}")

        for hint in self.JSON_NAME_HINTS:
            for path in json_paths:
                if hint in path.name:
                    return path
        return json_paths[0]

    def find_markdown(self, mineru_output_dir: Path) -> Optional[Path]:
        markdown_paths = sorted(mineru_output_dir.rglob("*.md"))
        if not markdown_paths:
            return None
        return markdown_paths[0]

    def to_merged_report(self, mineru_data: Any, pdf_stem: str, company_name: str = "") -> Dict[str, Any]:
        blocks = list(self._extract_blocks(mineru_data))
        pages = self._blocks_to_pages(blocks)

        return {
            "metainfo": {
                "sha1_name": pdf_stem,
                "pages_amount": len(pages),
                "text_blocks_amount": len(blocks),
                "tables_amount": sum(1 for block in blocks if self._block_type(block) == "table"),
                "pictures_amount": sum(1 for block in blocks if self._block_type(block) in {"image", "picture"}),
                "equations_amount": sum(1 for block in blocks if self._block_type(block) in {"equation", "formula"}),
                "footnotes_amount": sum(1 for block in blocks if self._block_type(block) == "footnote"),
                "company_name": company_name,
            },
            "content": {
                "chunks": None,
                "pages": pages,
            },
        }

    def _extract_blocks(self, mineru_data: Any) -> Iterable[Dict[str, Any]]:
        if isinstance(mineru_data, list):
            yield from (block for block in mineru_data if isinstance(block, dict))
            return

        if not isinstance(mineru_data, dict):
            return

        for key in ("content_list", "content", "blocks", "layout_dets"):
            value = mineru_data.get(key)
            if isinstance(value, list):
                yield from (block for block in value if isinstance(block, dict))
                return

        pdf_info = mineru_data.get("pdf_info")
        if isinstance(pdf_info, list):
            for page_idx, page in enumerate(pdf_info):
                if not isinstance(page, dict):
                    continue
                page_blocks = page.get("para_blocks") or page.get("blocks") or page.get("layout_dets") or []
                for block in page_blocks:
                    if isinstance(block, dict):
                        block = dict(block)
                        block.setdefault("page_idx", page_idx)
                        yield block

    def _blocks_to_pages(self, blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        pages_by_number: Dict[int, List[str]] = defaultdict(list)

        for block in blocks:
            text = self._block_text(block).strip()
            if not text:
                continue
            pages_by_number[self._page_number(block)].append(text)

        if not pages_by_number:
            return [{"page": 1, "text": ""}]

        pages = []
        for page_number in sorted(pages_by_number):
            pages.append({
                "page": page_number,
                "text": "\n\n".join(pages_by_number[page_number]).strip(),
            })
        return pages

    def _page_number(self, block: Dict[str, Any]) -> int:
        if "page_idx" in block:
            return int(block["page_idx"]) + 1
        for key in ("page", "page_no", "page_num"):
            if key in block:
                page_value = int(block[key])
                return page_value + 1 if page_value == 0 else page_value
        return 1

    def _block_text(self, block: Dict[str, Any]) -> str:
        block_type = self._block_type(block)

        text = self._first_string(
            block,
            ("text", "content", "table_body", "table", "latex", "html", "md"),
        )
        if not text:
            text = self._caption_text(block)

        if block_type in {"title", "header"} and text:
            return f"# {text}"
        if block_type in {"equation", "formula"} and text:
            return f"$$\n{text}\n$$"
        return text

    def _block_type(self, block: Dict[str, Any]) -> str:
        return str(block.get("type") or block.get("category") or "").lower()

    def _first_string(self, block: Dict[str, Any], keys: Iterable[str]) -> str:
        for key in keys:
            value = block.get(key)
            if isinstance(value, str):
                return value
        return ""

    def _caption_text(self, block: Dict[str, Any]) -> str:
        captions = block.get("img_caption") or block.get("caption")
        if isinstance(captions, str):
            return captions
        if isinstance(captions, list):
            return "\n".join(str(item) for item in captions if item)
        return ""


class MinerUPDFParser:
    """Run MinerU for PDF files and adapt its outputs for this project."""

    def __init__(
        self,
        raw_output_dir: Path,
        merged_output_dir: Path,
        markdown_output_dir: Optional[Path] = None,
        csv_metadata_path: Optional[Path] = None,
        command_template: str = "mineru -p {pdf} -o {output} --lang ch",
    ):
        self.raw_output_dir = raw_output_dir
        self.merged_output_dir = merged_output_dir
        self.markdown_output_dir = markdown_output_dir
        self.command_template = command_template
        self.adapter = MinerUReportAdapter()
        self.metadata_lookup = self._parse_csv_metadata(csv_metadata_path) if csv_metadata_path else {}

    def parse_and_export(self, doc_dir: Path = None, input_doc_paths: Optional[List[Path]] = None) -> None:
        if input_doc_paths is None and doc_dir is not None:
            input_doc_paths = sorted(doc_dir.glob("*.pdf"))
        if input_doc_paths is None:
            raise ValueError("Either doc_dir or input_doc_paths must be provided.")

        for pdf_path in input_doc_paths:
            pdf_output_dir = self.raw_output_dir / pdf_path.stem
            pdf_output_dir.mkdir(parents=True, exist_ok=True)
            self._run_mineru(pdf_path, pdf_output_dir)
            company_name = self.metadata_lookup.get(pdf_path.stem, {}).get("company_name", "")
            self.adapter.convert_output(
                pdf_stem=pdf_path.stem,
                mineru_output_dir=pdf_output_dir,
                merged_output_dir=self.merged_output_dir,
                markdown_output_dir=self.markdown_output_dir,
                company_name=company_name,
            )

    def _run_mineru(self, pdf_path: Path, output_dir: Path) -> None:
        command = self.command_template.format(
            pdf=shlex.quote(str(pdf_path)),
            output=shlex.quote(str(output_dir)),
        )
        try:
            subprocess.run(shlex.split(command), check=True)
        except FileNotFoundError as exc:
            raise RuntimeError(
                "MinerU command was not found. Install MinerU or pass a different command template."
            ) from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"MinerU failed for {pdf_path}: exit code {exc.returncode}") from exc

    @staticmethod
    def _parse_csv_metadata(csv_path: Path) -> Dict[str, Dict[str, str]]:
        metadata_lookup = {}
        with csv_path.open("r", encoding="utf-8") as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                company_name = row.get("company_name", row.get("name", "")).strip('"')
                metadata_lookup[row["sha1"]] = {"company_name": company_name}
        return metadata_lookup
