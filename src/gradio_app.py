import json
import re
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from pyprojroot import here

from src.pipeline import Pipeline, configs
from src.questions_processing import QuestionsProcessor


DEFAULT_DATA_ROOT = here() / "data" / "stock_data"
DEFAULT_KIND = "open"
KIND_CHOICES = ["open", "number", "boolean"]
APP_CSS = """
.gradio-container {
    background: radial-gradient(circle at 18% 0%, #23364c 0, #0b111a 34%, #070a0f 100%);
    color: #e8eef6;
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
#rag-shell {
    max-width: 1280px;
    margin: 0 auto;
}
#hero {
    padding: 34px 0 18px;
    border-bottom: 1px solid rgba(216, 226, 238, 0.16);
}
#hero h1 {
    font-size: clamp(32px, 5vw, 64px);
    line-height: 1.02;
    margin: 0 0 12px;
    letter-spacing: 0;
}
#hero p {
    max-width: 760px;
    color: #aebbd0;
    font-size: 16px;
    margin: 0;
}
.panel {
    background: rgba(12, 18, 27, 0.78);
    border: 1px solid rgba(216, 226, 238, 0.12);
    border-radius: 8px;
    box-shadow: 0 24px 70px rgba(0, 0, 0, 0.28);
}
.company-strip {
    color: #b9c7da;
    font-size: 14px;
}
button.primary {
    background: #d7b56d !important;
    color: #101318 !important;
    border: 0 !important;
}
"""


def load_company_names(subset_path: Path) -> list[str]:
    companies_df = pd.read_csv(subset_path)
    return companies_df["company_name"].dropna().astype(str).tolist()


def build_question_data(question: str, kind: str = DEFAULT_KIND) -> dict[str, Any]:
    return {
        "_question_index": 0,
        "text": question.strip(),
        "kind": kind,
    }


def _parse_fenced_json(value: Any) -> Optional[dict[str, Any]]:
    if not isinstance(value, str):
        return None

    text = value.strip()
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if match:
        text = match.group(1).strip()

    if not text.startswith("{"):
        return None

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def parse_answer_result(result: dict[str, Any], answer_detail: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    parsed_value = _parse_fenced_json(result.get("value"))
    answer_detail = answer_detail or {}

    answer = result.get("value") or ""
    reasoning_summary = answer_detail.get("reasoning_summary") or ""
    step_by_step_analysis = answer_detail.get("step_by_step_analysis") or ""
    relevant_pages = answer_detail.get("relevant_pages") or []

    if parsed_value:
        answer = parsed_value.get("final_answer") or answer
        reasoning_summary = parsed_value.get("reasoning_summary") or reasoning_summary
        step_by_step_analysis = parsed_value.get("step_by_step_analysis") or step_by_step_analysis
        relevant_pages = parsed_value.get("relevant_pages") or relevant_pages

    return {
        "answer": answer,
        "reasoning_summary": reasoning_summary,
        "step_by_step_analysis": step_by_step_analysis,
        "relevant_pages": relevant_pages,
        "references": result.get("references", []),
        "error": result.get("error", ""),
        "raw_result": result,
        "answer_detail": answer_detail,
    }


def create_processor(data_root: Path = DEFAULT_DATA_ROOT) -> QuestionsProcessor:
    pipeline = Pipeline(data_root, run_config=configs["max_nst_o3m"])
    run_config = pipeline.run_config
    return QuestionsProcessor(
        vector_db_dir=pipeline.paths.vector_db_dir,
        documents_dir=pipeline.paths.documents_dir,
        questions_file_path=None,
        new_challenge_pipeline=True,
        subset_path=pipeline.paths.subset_path,
        parent_document_retrieval=run_config.parent_document_retrieval,
        llm_reranking=run_config.llm_reranking,
        llm_reranking_sample_size=run_config.llm_reranking_sample_size,
        top_n_retrieval=run_config.top_n_retrieval,
        parallel_requests=1,
        api_provider=run_config.api_provider,
        answering_model=run_config.answering_model,
        full_context=run_config.full_context,
    )


def answer_single_question(
    question: str,
    kind: str = DEFAULT_KIND,
    processor: Optional[QuestionsProcessor] = None,
) -> dict[str, Any]:
    processor = processor or create_processor()
    processor.answer_details = [None]
    result = processor._process_single_question(build_question_data(question, kind))
    answer_detail = processor.answer_details[0] if processor.answer_details else None
    return parse_answer_result(result, answer_detail=answer_detail)


def _format_answer_markdown(parsed: dict[str, Any]) -> str:
    if parsed["error"]:
        return f"### 处理失败\n\n`{parsed['error']}`"
    return f"### 答案\n\n{parsed['answer']}"


def _format_analysis_markdown(parsed: dict[str, Any]) -> str:
    pages = ", ".join(str(page) for page in parsed["relevant_pages"]) or "暂无"
    parts = [
        "### 推理摘要",
        parsed["reasoning_summary"] or "暂无推理摘要。",
        "",
        f"**相关页码：** {pages}",
    ]
    if parsed["step_by_step_analysis"]:
        parts.extend(["", "### 分步分析", parsed["step_by_step_analysis"]])
    return "\n".join(parts)


def _answer_for_ui(question: str, kind: str) -> tuple[str, pd.DataFrame, str, dict[str, Any]]:
    if not question or not question.strip():
        empty = {"message": "请输入包含公司名的问题。"}
        return "### 等待问题\n\n请输入包含公司名的问题。", pd.DataFrame(), "", empty

    parsed = answer_single_question(question, kind)
    references = pd.DataFrame(parsed["references"])
    raw_payload = {"result": parsed["raw_result"], "answer_detail": parsed["answer_detail"]}
    return (
        _format_answer_markdown(parsed),
        references,
        _format_analysis_markdown(parsed),
        raw_payload,
    )


def build_interface(data_root: Path = DEFAULT_DATA_ROOT):
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError("gradio is not installed. Install it with `pip install gradio`.") from exc

    data_root = Path(data_root)
    companies = load_company_names(data_root / "subset.csv")
    company_markdown = "  ".join(f"`{company}`" for company in companies)

    with gr.Blocks(title="Stock RAG Research Terminal") as demo:
        with gr.Column(elem_id="rag-shell"):
            gr.HTML(
                """
                <section id="hero">
                    <h1>Stock RAG Research Terminal</h1>
                    <p>基于 data/stock_data 的投研问答工作台，使用 max_nst_o3m 配置检索并回答单个问题。</p>
                </section>
                """
            )
            with gr.Row(equal_height=False):
                with gr.Column(scale=5, elem_classes=["panel"]):
                    gr.Markdown("### 可提问公司")
                    gr.Markdown(company_markdown or "未在 subset.csv 中找到公司。", elem_classes=["company-strip"])
                    question = gr.Textbox(
                        label="问题",
                        lines=7,
                        placeholder="例如：中芯国际2024年的营业收入是多少？",
                    )
                    kind = gr.Dropdown(
                        choices=KIND_CHOICES,
                        value=DEFAULT_KIND,
                        label="答案类型 kind",
                    )
                    submit = gr.Button("开始分析", variant="primary")

                with gr.Column(scale=7, elem_classes=["panel"]):
                    answer = gr.Markdown("### 答案\n\n等待提问。")
                    references = gr.Dataframe(label="引用", interactive=False, wrap=True)
                    analysis = gr.Markdown()
                    raw = gr.JSON(label="原始返回")

            submit.click(
                fn=_answer_for_ui,
                inputs=[question, kind],
                outputs=[answer, references, analysis, raw],
            )

    return demo


def launch(data_root: Path = DEFAULT_DATA_ROOT, server_port: int = 7860, share: bool = False):
    import gradio as gr

    demo = build_interface(data_root=data_root)
    demo.launch(
        server_name="127.0.0.1",
        server_port=server_port,
        share=share,
        theme=gr.themes.Soft(primary_hue="amber", neutral_hue="slate"),
        css=APP_CSS,
    )
