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
:root {
    --smic-blue: #173b91;
    --smic-navy: #071e5f;
    --smic-sky: #eaf5ff;
    --smic-orange: #ff8a00;
    --smic-line: rgba(23, 59, 145, 0.14);
    --smic-text: #17233f;
    --smic-muted: #667491;
}
.gradio-container {
    background:
        radial-gradient(circle at 5% 82%, rgba(72, 160, 255, 0.30) 0 13%, transparent 14%),
        radial-gradient(circle at 92% 12%, rgba(24, 92, 178, 0.30) 0 17%, transparent 18%),
        linear-gradient(180deg, #f8fbff 0%, #edf6ff 44%, #ffffff 100%);
    color: var(--smic-text);
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
#rag-shell {
    max-width: 1360px;
    margin: 0 auto;
    padding: 0 22px 36px;
}
.topbar {
    height: 74px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    background: rgba(255, 255, 255, 0.92);
    border-bottom: 1px solid var(--smic-line);
    margin: 0 -22px;
    padding: 0 38px;
    box-shadow: 0 10px 30px rgba(23, 59, 145, 0.06);
}
.brand {
    display: flex;
    align-items: baseline;
    gap: 10px;
    font-weight: 900;
    color: var(--smic-blue);
    font-size: 30px;
    font-style: italic;
    letter-spacing: 0;
}
.brand-mark {
    width: 9px;
    height: 34px;
    border-radius: 999px;
    display: inline-block;
    background: linear-gradient(180deg, var(--smic-orange), #ffb24b);
    transform: rotate(26deg);
}
.nav-copy {
    color: #2c3650;
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0;
}
.hero {
    position: relative;
    overflow: hidden;
    min-height: 270px;
    display: grid;
    align-items: center;
    margin: 24px 0 18px;
    padding: 44px 54px;
    color: #fff;
    background:
        linear-gradient(96deg, rgba(8, 35, 100, 0.88) 0%, rgba(31, 94, 161, 0.70) 48%, rgba(221, 238, 255, 0.26) 100%),
        radial-gradient(circle at 76% 30%, rgba(255, 255, 255, 0.34) 0 3px, transparent 4px),
        radial-gradient(circle at 84% 48%, rgba(255, 255, 255, 0.22) 0 7px, transparent 8px),
        linear-gradient(135deg, #6cb8ee 0%, #175aa5 58%, #0a2f73 100%);
    border-radius: 0 0 24px 24px;
    box-shadow: 0 26px 70px rgba(23, 59, 145, 0.24);
}
.hero::before {
    content: "";
    position: absolute;
    inset: 0;
    background:
        linear-gradient(125deg, transparent 0 52%, rgba(255, 255, 255, 0.24) 53%, transparent 54%),
        linear-gradient(145deg, transparent 0 64%, rgba(255, 255, 255, 0.15) 65%, transparent 66%);
    pointer-events: none;
}
.hero::after {
    content: "";
    position: absolute;
    right: -58px;
    bottom: -82px;
    width: 310px;
    height: 170px;
    border-radius: 50% 50% 0 0;
    background: rgba(255, 138, 0, 0.84);
}
.hero-inner {
    position: relative;
    z-index: 1;
    max-width: 780px;
}
.eyebrow {
    color: #ffe2bd;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin: 0 0 12px;
}
.hero h1 {
    font-size: clamp(34px, 5vw, 62px);
    line-height: 1.04;
    margin: 0 0 14px;
    letter-spacing: 0;
}
.hero h1 strong {
    color: var(--smic-orange);
    font-weight: 900;
}
.hero p {
    max-width: 650px;
    font-size: 17px;
    line-height: 1.72;
    color: rgba(255, 255, 255, 0.86);
    margin: 0;
}
.workspace {
    gap: 18px;
    align-items: stretch;
}
.panel {
    background: rgba(255, 255, 255, 0.82);
    border: 1px solid rgba(23, 59, 145, 0.13);
    border-radius: 14px;
    box-shadow: 0 18px 44px rgba(20, 73, 143, 0.12);
    backdrop-filter: blur(16px);
    padding: 18px !important;
}
.panel h3 {
    color: var(--smic-navy);
    font-size: 18px;
    margin-top: 0;
}
.input-panel {
    border-top: 4px solid var(--smic-orange);
}
.result-panel {
    border-top: 4px solid var(--smic-blue);
}
.company-strip {
    color: var(--smic-blue);
    font-size: 14px;
    font-weight: 700;
    background: rgba(234, 245, 255, 0.82);
    border: 1px solid rgba(23, 59, 145, 0.12);
    border-radius: 8px;
    padding: 10px 12px;
}
.hint-copy {
    color: var(--smic-muted);
    font-size: 13px;
}
.gradio-container textarea,
.gradio-container input,
.gradio-container select {
    border-radius: 10px !important;
    border-color: rgba(23, 59, 145, 0.18) !important;
}
.gradio-container label {
    color: var(--smic-navy) !important;
    font-weight: 700 !important;
}
button.primary {
    background: linear-gradient(135deg, var(--smic-orange), #ffae3d) !important;
    color: #fff !important;
    border: 0 !important;
    border-radius: 999px !important;
    min-height: 46px !important;
    font-weight: 800 !important;
    box-shadow: 0 12px 24px rgba(255, 138, 0, 0.28) !important;
}
button.primary:hover {
    transform: translateY(-1px);
    box-shadow: 0 16px 32px rgba(255, 138, 0, 0.34) !important;
}
.answer-focus {
    background: linear-gradient(180deg, rgba(234, 245, 255, 0.74), rgba(255, 255, 255, 0.74));
    border: 1px solid rgba(23, 59, 145, 0.10);
    border-radius: 12px;
    padding: 14px;
}
.answer-focus h3,
.analysis-block h3 {
    color: var(--smic-blue);
}
.analysis-block {
    border-top: 1px solid rgba(23, 59, 145, 0.12);
    padding-top: 12px;
}
@media (max-width: 900px) {
    #rag-shell {
        padding: 0 14px 26px;
    }
    .topbar {
        height: auto;
        padding: 16px 20px;
        align-items: flex-start;
        flex-direction: column;
        margin: 0 -14px;
    }
    .hero {
        min-height: auto;
        padding: 34px 24px;
        border-radius: 0 0 18px 18px;
    }
    .hero::after {
        width: 190px;
        height: 98px;
        right: -56px;
        bottom: -48px;
    }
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
                <header class="topbar">
                    <div class="brand"><span>SMIC</span><span class="brand-mark"></span></div>
                    <div class="nav-copy">首页 · 投研问答 · 数据引用 · max_nst_o3m</div>
                </header>
                <section class="hero">
                    <div class="hero-inner">
                        <p class="eyebrow">Stock Intelligence Workspace</p>
                        <h1><strong>匠芯</strong>智答<br/>因数据而清晰</h1>
                        <p>公司财报 RAG 问答界面，自动检索年报语义片段、生成答案，并保留引用与原始返回便于复核。</p>
                    </div>
                </section>
                """
            )
            with gr.Row(equal_height=False, elem_classes=["workspace"]):
                with gr.Column(scale=5, elem_classes=["panel", "input-panel"]):
                    gr.Markdown("### 可提问公司")
                    gr.Markdown(company_markdown or "未在 subset.csv 中找到公司。", elem_classes=["company-strip"])
                    gr.Markdown("输入问题时请包含公司名，系统会匹配公司并检索对应材料。", elem_classes=["hint-copy"])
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

                with gr.Column(scale=7, elem_classes=["panel", "result-panel"]):
                    answer = gr.Markdown("### 答案\n\n等待提问。", elem_classes=["answer-focus"])
                    references = gr.Dataframe(label="引用", interactive=False, wrap=True)
                    analysis = gr.Markdown(elem_classes=["analysis-block"])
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
