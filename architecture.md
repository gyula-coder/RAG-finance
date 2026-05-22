# RAG Challenge 2 — 系统架构图

## 总览

```mermaid
graph TB
    subgraph Input["输入层"]
        PDF["PDF 年报文件<br/>data/*/pdf_reports/*.pdf"]
        Q["用户问题"]
    end

    subgraph Parsing["Step 1: PDF 解析"]
        direction TB
        PA["Path A: Docling 本地解析<br/>src/pdf_parsing.py::PDFParser"]
        PB["Path B: MinerU 云端解析<br/>src/mineru_parsing.py::MinerUPDFParser"]
        PA --- PA1["DoclingParseV2Backend"]
        PA --- PA2["EasyOCR (en)"]
        PA --- PA3["TableFormer ACCURATE"]
        PB --- PB1["REST API 上传"]
        PB --- PB2["轮询结果"]
        PB --- PB3["MinerUReportAdapter<br/>转统一 JSON schema"]
    end

    subgraph TableSer["Step 2: 表格序列化 (可选)"]
        TS["src/tables_serialization.py<br/>TableSerializer"]
        TS --- TS1["GPT-4o-mini"]
        TS --- TS2["HTML 表格 → 自然语言描述"]
    end

    subgraph Merging["Step 3: 报告合并"]
        MP["src/parsed_reports_merging.py<br/>PageTextPreparation"]
        MP --- MP1["过滤 page_footer / picture"]
        MP --- MP2["格式化: header/table/list"]
        MP --- MP3["清理 OCR 噪声"]
    end

    subgraph Chunking["Step 4: 文本分块"]
        CT["src/text_splitter.py<br/>TextSplitter"]
        CT --- CT1["RecursiveCharacterTextSplitter"]
        CT --- CT2["tiktoken / gpt-4o 编码"]
        CT --- CT3["chunk_size=300, overlap=50"]
    end

    subgraph Indexing["Step 5: 向量索引"]
        VI["src/ingestion.py<br/>VectorDBIngestor"]
        VI --- VI1["DashScope text-embedding-v3"]
        VI --- VI2["FAISS IndexFlatIP (余弦相似度)"]
        BM["BM25Ingestor (可选)"]
        BM --- BM1["rank_bm25.BM5Okapi"]
    end

    subgraph Retrieval["Step 6: 检索"]
        VR["VectorRetriever<br/>FAISS 向量搜索"]
        HR["HybridRetriever (可选)<br/>向量 + LLM 重排"]
        HR --- LR["LLMReranker<br/>src/reranking.py"]
        LR --- LR1["评分 0-1, 步长 0.1"]
        LR --- LR2["综合分 = 0.7×LLM + 0.3×向量"]
        PDR["Parent Document Retrieval (可选)<br/>返回完整页面而非 chunk"]
    end

    subgraph Generation["Step 7: 答案生成"]
        AP["APIProcessor<br/>src/api_requests.py"]
        AP --- PR["Prompt 选择<br/>根据 schema 类型"]
        PR --- PR1["NamePrompt → str"]
        PR --- PR2["NumberPrompt → float|int"]
        PR --- PR3["BooleanPrompt → bool"]
        PR --- PR4["NamesPrompt → List[str]"]
        PR --- PR5["OpenPrompt → str"]
        AP --- CO["Chain-of-Thought 推理"]
        AP --- SO["Pydantic 结构化输出"]
        AP --- VP["页码引用验证"]
        AP --- MC["多提供商: DashScope / OpenAI / Gemini"]
    end

    subgraph PostProc["后处理"]
        CQ["比较类问题处理<br/>拆解 → 并行回答 → 聚合"]
        FX["JSON 修复<br/>AnswerSchemaFixPrompt"]
    end

    subgraph Output["输出"]
        ANS["answers_{config}.json"]
    end

    PDF --> PA & PB
    PA & PB --> TableSer
    TableSer --> Merging
    Merging --> Chunking
    Chunking --> Indexing
    Indexing --> VR & HR
    Q --> VR & HR
    VR & HR --> PDR
    PDR --> Generation
    Generation --> CQ
    CQ --> ANS
    FX -.-> Generation

    style Input fill:#1a2332,stroke:#4a90d9,color:#e8eef6
    style Parsing fill:#1a2332,stroke:#4a90d9,color:#e8eef6
    style TableSer fill:#1a2332,stroke:#d7b56d,color:#e8eef6
    style Merging fill:#1a2332,stroke:#4a90d9,color:#e8eef6
    style Chunking fill:#1a2332,stroke:#4a90d9,color:#e8eef6
    style Indexing fill:#1a2332,stroke:#4a90d9,color:#e8eef6
    style Retrieval fill:#1a2332,stroke:#4a90d9,color:#e8eef6
    style Generation fill:#1a2332,stroke:#4a90d9,color:#e8eef6
    style PostProc fill:#1a2332,stroke:#d7b56d,color:#e8eef6
    style Output fill:#1a2332,stroke:#4a90d9,color:#e8eef6
```

## 数据流转与目录结构

```mermaid
flowchart LR
    subgraph Stages["数据目录流转"]
        A["data/*/pdf_reports/*.pdf"]
        B["debug_data/01_parsed_reports/{sha1}.json"]
        C["debug_data/01_mineru_output/{stem}/"]
        D["debug_data/02_merged_reports/{sha1}.json"]
        E["debug_data/03_reports_markdown/{sha1}.md"]
        F["databases/chunked_reports/{sha1}.json"]
        G["databases/vector_dbs/{sha1}.faiss"]
        H["databases/bm25/{sha1}.pkl"]
        I["answers_{config}.json"]

        A -->|Docling| B
        A -->|MinerU| C
        B --> D
        C -->|MinerUReportAdapter| D
        D --> E
        D --> F
        F --> G
        F --> H
        G & H --> I
    end
```

## Prompt 体系

```mermaid
graph TB
    subgraph PromptLib["src/prompts.py — Prompt 体系"]
        direction TB

        subgraph Rewrite["问题重写"]
            RQ["RephrasedQuestionsPrompt<br/>比较问题 → 单公司子问题"]
            RQ --- RQ_S["RephrasedQuestions<br/>List[RephrasedQuestion]"]
        end

        subgraph AnswerPrompts["答案生成 (6 种类型)"]
            SH["共享结构:<br/>step_by_step_analysis<br/>reasoning_summary<br/>relevant_pages<br/>final_answer"]
            NP["NamePrompt<br/>final: str | N/A"]
            NUP["NumberPrompt<br/>final: float | int | N/A<br/>严格指标匹配, 单位换算"]
            BP["BooleanPrompt<br/>final: bool"]
            NSP["NamesPrompt<br/>final: List[str] | N/A"]
            OP["OpenPrompt<br/>final: str | N/A<br/>自然语言回答"]
            CP["ComparativeAnswerPrompt<br/>聚合多公司答案做比较"]
        end

        subgraph AuxPrompts["辅助 Prompt"]
            RF["RerankingPrompt<br/>检索重排打分 0-1"]
            FX["AnswerSchemaFixPrompt<br/>LLM 输出 JSON 修复"]
            BLD["build_system_prompt()<br/>instruction + schema + example"]
        end

        SH --- NP & NUP & BP & NSP & OP
        RQ_S --> CP
        BLD -.-> Rewrite & AnswerPrompts
    end
```

## Gradio 界面

```mermaid
graph LR
    subgraph GradioUI["src/gradio_app.py — Stock RAG Research Terminal"]
        direction TB

        subgraph Left["左栏 (scale=5)"]
            CL["可提问公司<br/>从 subset.csv 加载"]
            QI["问题输入框<br/>7 行 textarea"]
            KD["答案类型 kind<br/>open / number / boolean"]
            SB["[开始分析] 金色按钮"]
        end

        subgraph Right["右栏 (scale=7)"]
            AN["最终答案<br/>Markdown 展示"]
            RF["引用文档<br/>DataFrame 表格"]
            RA["推理摘要 + 分步分析<br/>Markdown 展示"]
            RJ["原始返回<br/>JSON 折叠"]
        end

        CL --> QI --> KD --> SB
        SB -->|"调用 QuestionsProcessor<br/>max_nst_o3m 配置"| AN & RF & RA & RJ
    end
```

## 配置预设

```mermaid
graph LR
    subgraph Configs["RunConfig 预设 (src/pipeline.py)"]
        direction TB
        BASE["base<br/>基础配置"]
        PDR["pdr<br/>Parent Doc Retrieval"]
        MAX["max<br/>全功能"]
        MAXNST["max_nst_o3m ★最佳<br/>无序列化表格, o3-mini"]
        MAXST["max_st_o3m<br/>含序列化表格, o3-mini"]
        IBM["ibm_llama70b / llama8b<br/>IBM WatsonX"]
        GEM["gemini_thinking<br/>Gemini 思考模式"]
    end

    subgraph Flags["RunConfig 关键参数"]
        US["use_serialized_tables"]
        PDRF["parent_document_retrieval"]
        UV["use_vector_dbs"]
        UB["use_bm25_db"]
        LR["llm_reranking"]
        AP["api_provider<br/>dashscope / openai / ibm / gemini"]
        AM["answering_model"]
        FC["full_context"]
    end
```
