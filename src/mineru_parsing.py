import csv
import io
import json
import os
import shutil
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import requests
from dotenv import load_dotenv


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


class MinerUApiClient:
    """Minimal client for MinerU precise parsing API."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://mineru.net/api/v4",
        poll_interval_seconds: float = 2.0,
        poll_timeout_seconds: float = 600.0,
        batch_size: int = 50,
        enable_formula: bool = True,
        enable_table: bool = True,
        language: str = "ch",
        request_timeout_seconds: float = 60.0,
    ):
        if not api_key:
            raise ValueError("MinerU API key is required.")

        self.base_url = base_url.rstrip("/")
        self.poll_interval_seconds = poll_interval_seconds
        self.poll_timeout_seconds = poll_timeout_seconds
        self.batch_size = batch_size
        self.enable_formula = enable_formula
        self.enable_table = enable_table
        self.language = language
        self.request_timeout_seconds = request_timeout_seconds
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {api_key}",
        })

    def process_pdf_batch(self, pdf_paths: List[Path], raw_output_dir: Path) -> None:
        for batch in self._chunked(pdf_paths, self.batch_size):
            upload_batch = self._create_upload_batch(batch)
            self._upload_files(batch, upload_batch["file_urls"])
            results = self._wait_for_batch_results(upload_batch["batch_id"], len(batch))
            self._download_and_extract_results(batch, results, raw_output_dir)

    def _create_upload_batch(self, pdf_paths: List[Path]) -> Dict[str, Any]:
        payload = {
            "files": [
                {
                    "name": pdf_path.name,
                    "is_ocr": True,
                    "language": self.language,
                    "enable_formula": self.enable_formula,
                    "enable_table": self.enable_table,
                }
                for pdf_path in pdf_paths
            ]
        }
        response = self.session.post(
            f"{self.base_url}/file-urls/batch",
            json=payload,
            timeout=self.request_timeout_seconds,
        )
        self._raise_for_status(response)
        data = response.json().get("data")
        if not isinstance(data, dict):
            raise RuntimeError("MinerU upload batch response missing data payload.")
        file_urls = data.get("file_urls")
        if not isinstance(file_urls, list) or len(file_urls) != len(pdf_paths):
            raise RuntimeError("MinerU upload batch response did not return one upload URL per PDF.")
        return data

    def _upload_files(self, pdf_paths: List[Path], file_urls: List[str]) -> None:
        for pdf_path, upload_url in zip(pdf_paths, file_urls):
            with pdf_path.open("rb") as fp:
                response = requests.put(
                    upload_url,
                    data=fp,
                    timeout=self.request_timeout_seconds,
                )
            self._raise_for_status(response)

    def _wait_for_batch_results(self, batch_id: str, expected_count: int) -> List[Dict[str, Any]]:
        deadline = time.time() + self.poll_timeout_seconds
        while time.time() < deadline:
            response = self.session.get(
                f"{self.base_url}/extract-results/batch/{batch_id}",
                timeout=self.request_timeout_seconds,
            )
            self._raise_for_status(response)
            data = response.json().get("data")
            if not isinstance(data, dict):
                raise RuntimeError("MinerU batch status response missing data payload.")

            extract_result = data.get("extract_result")
            if isinstance(extract_result, list) and len(extract_result) >= expected_count:
                if self._all_results_finished(extract_result[:expected_count]):
                    return extract_result[:expected_count]

            time.sleep(self.poll_interval_seconds)

        raise TimeoutError(f"Timed out waiting for MinerU batch {batch_id} to finish.")

    def _all_results_finished(self, results: List[Dict[str, Any]]) -> bool:
        terminal_statuses = {"done", "success", "failed"}
        for result in results:
            state = str(result.get("state") or result.get("status") or "").lower()
            if state not in terminal_statuses:
                return False
        return True

    def _download_and_extract_results(
        self,
        pdf_paths: List[Path],
        results: List[Dict[str, Any]],
        raw_output_dir: Path,
    ) -> None:
        results_by_name = {
            str(result.get("file_name") or result.get("name") or ""): result
            for result in results
        }

        for pdf_path in pdf_paths:
            result = results_by_name.get(pdf_path.name)
            if result is None:
                raise RuntimeError(f"MinerU batch result missing file entry for {pdf_path.name}.")

            state = str(result.get("state") or result.get("status") or "").lower()
            if state in {"failed"}:
                message = result.get("err_msg") or result.get("message") or "unknown error"
                raise RuntimeError(f"MinerU failed for {pdf_path.name}: {message}")

            download_url = result.get("full_zip_url") or result.get("result_zip_url")
            if not download_url:
                raise RuntimeError(f"MinerU result for {pdf_path.name} does not contain a download URL.")

            output_dir = raw_output_dir / pdf_path.stem
            output_dir.mkdir(parents=True, exist_ok=True)
            response = requests.get(download_url, timeout=self.request_timeout_seconds)
            self._raise_for_status(response)
            self._extract_zip_bytes(response.content, output_dir)

    @staticmethod
    def _extract_zip_bytes(zip_bytes: bytes, output_dir: Path) -> None:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            zf.extractall(output_dir)

    @staticmethod
    def _chunked(items: List[Path], size: int) -> Iterable[List[Path]]:
        for index in range(0, len(items), size):
            yield items[index:index + size]

    @staticmethod
    def _raise_for_status(response: requests.Response) -> None:
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            body = response.text[:500]
            raise RuntimeError(
                f"MinerU API request failed with status {response.status_code}: {body}"
            ) from exc


class MinerUPDFParser:
    """Parse PDFs with the MinerU precise parsing API and adapt outputs for this project."""

    def __init__(
        self,
        raw_output_dir: Path,
        merged_output_dir: Path,
        markdown_output_dir: Optional[Path] = None,
        csv_metadata_path: Optional[Path] = None,
        api_client: Optional[MinerUApiClient] = None,
    ):
        load_dotenv()
        self.raw_output_dir = raw_output_dir
        self.merged_output_dir = merged_output_dir
        self.markdown_output_dir = markdown_output_dir
        self.adapter = MinerUReportAdapter()
        self.metadata_lookup = self._parse_csv_metadata(csv_metadata_path) if csv_metadata_path else {}
        self.api_client = api_client or MinerUApiClient(
            api_key=os.getenv("MINERU_API_KEY", ""),
            base_url=os.getenv("MINERU_API_BASE_URL", "https://mineru.net/api/v4"),
        )

    def parse_and_export(self, doc_dir: Path = None, input_doc_paths: Optional[List[Path]] = None) -> None:
        if input_doc_paths is None and doc_dir is not None:
            input_doc_paths = sorted(doc_dir.glob("*.pdf"))
        if input_doc_paths is None:
            raise ValueError("Either doc_dir or input_doc_paths must be provided.")
        if not input_doc_paths:
            return

        self.raw_output_dir.mkdir(parents=True, exist_ok=True)
        self.api_client.process_pdf_batch(input_doc_paths, self.raw_output_dir)

        for pdf_path in input_doc_paths:
            company_name = self.metadata_lookup.get(pdf_path.stem, {}).get("company_name", "")
            self.adapter.convert_output(
                pdf_stem=pdf_path.stem,
                mineru_output_dir=self.raw_output_dir / pdf_path.stem,
                merged_output_dir=self.merged_output_dir,
                markdown_output_dir=self.markdown_output_dir,
                company_name=company_name,
            )

    @staticmethod
    def _parse_csv_metadata(csv_path: Path) -> Dict[str, Dict[str, str]]:
        metadata_lookup = {}
        with csv_path.open("r", encoding="utf-8") as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                company_name = row.get("company_name", row.get("name", "")).strip('"')
                metadata_lookup[row["sha1"]] = {"company_name": company_name}
        return metadata_lookup
