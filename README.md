# semicap-kb

面向半导体设备手册的混合检索知识库：**pgvector（向量 + 关键词）+ 小型知识图谱 + 查询改写 + rerank 阈值过滤 + 带引用作答**，用 **LangGraph** 编排，对外提供 **MCP** 服务（stdio / streamable HTTP），也可以当命令行工具用。

> English summary: a hybrid-retrieval knowledge base over semiconductor equipment manuals — Postgres + pgvector (dense + full-text), a small triple-based knowledge graph, LLM query rewrite, cross-encoder rerank with a sigmoid threshold, and citation-grounded answering. Orchestrated with LangGraph, exposed as an MCP server and a CLI. No evaluation module ships in this repo by design; use LangSmith traces to inspect a run.

---

## 架构

```mermaid
flowchart LR
    Q[question] --> R[route]
    R --> RW[rewrite<br/>en / exp 路由]
    RW --> D[dense<br/>pgvector HNSW]
    RW --> K[keyword<br/>PG FTS simple]
    RW --> G[kg<br/>实体链接 + 1+1 跳邻域]
    D --> F[rrf_fuse<br/>加权 RRF k=60]
    K --> F
    G --> F
    F --> RR[rerank<br/>sigmoid + 阈值]
    RR --> FL[filter<br/>top_k]
    FL -->|空| REF[refuse]
    FL --> GEN[generate<br/>v2 提示词 + ID 引用]
    GEN --> V[validate<br/>引用越界 / 空答 / 拒答]
    V -->|不合格且 attempts<2| GEN
    V -->|仍不合格| REF
    V -->|合格| ANS[answer + citations]
```

数据侧：`PP 解析产物 → md（带 <!-- page N -->）→ CPU 切块 → embedding → Postgres(pgvector)`，KG 侧 `三元组 json → kg_entities / kg_triples`。

细节看 [`docs/architecture.md`](docs/architecture.md)；配置项看 [`docs/config.md`](docs/config.md)；MCP 看 [`docs/mcp.md`](docs/mcp.md)。

---

## 特性

- **三路检索 + 加权 RRF**：dense（cosine，HNSW）、keyword（PG FTS `simple` 词典 + `ts_rank_cd`）、KG（报警码 / 实体名命中 → 1+1 跳邻域 → 文本块）
- **查询改写分流**：题面带报警码或型号 → `exp`（中文+括号补英文术语），否则 → `en`（翻成英文）；`rewrite.mode` 可关
- **rerank 阈值**：本地 rerank 返回 raw logits，**先 sigmoid 再按阈值过滤**，默认 `0.2` 需在自己语料上重扫
- **可拒答**：检索为空 / 引用越界重试 1 次仍不过 → 统一拒答文案，不猜不编
- **幂等**：`db init` 全 `IF NOT EXISTS`；`ingest` 按 doc 删旧插新；`kg import` 用 ON CONFLICT / NOT EXISTS；`schema_version` 不符直接报错，不静默改表
- **MCP**：`kb_answer` / `kb_search` / `kb_stats` / `kb_list_documents`，stdio + HTTP 8766 都可
- **两个模式**：`full`（默认，全链路）与 `simple`（只 dense + generate）

## 快速开始

### 1. 依赖

- Python ≥ 3.11、[uv](https://github.com/astral-sh/uv)
- Postgres 带 pgvector（`pgvector/pgvector:pg18` 即可）
- 本地 embedding / rerank 服务（OpenAI 兼容 `/v1/embeddings`、`/v1/rerank`；仓库用 `127.0.0.1:18812` 的 `Qwen3-Embedding-0.6B` + `Qwen3-Reranker-0.6B`），或换成你自己的 API
- 一个 OpenAI 兼容的 chat 接口（默认示例用 DeepSeek）

### 2. 起库（可选：用仓库自带 compose）

```bash
export SEMICAP_KB_PG_PASSWORD=change-me            # 别用默认值
docker compose up -d                               # pgvector:pg18，端口 5433
```

自带 compose 会把 `src/semicap_kb/schema.sql` 挂到 `/docker-entrypoint-initdb.d/`，**只在空数据卷首次启动时跑一次**；卷是数据本体，删卷 = 清库。用你自己的 Postgres 实例也行，见下一步。

### 3. 安装 & 配置

```bash
uv venv && source .venv/bin/activate
uv pip install -e .                                # 国内可加 UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

cp config.example.yaml config.yaml                 # 改 database.dsn / llm.base_url / 模型名
cp .env.example .env                               # 填 LLM_API_KEY（也可直接 export）
```

任意配置项都能用环境变量覆盖：`SEMICAP_KB__LLM__MODEL=...`（双下划线分段）。

```bash
semicap-kb config show                             # 打印生效配置，key 已打码
semicap-kb db init                                 # 建表建索引，幂等
semicap-kb db status                               # 版本 / 维度 / 行数 / 索引
```

### 4. 灌样例，问一句

```bash
semicap-kb ingest examples/sample.md               # 5 页自写合成样例 → 9 块
semicap-kb stats
semicap-kb search "E01 alarm cause"                # 只检索，不调 LLM
semicap-kb ask "E01 报警的原因是什么？"             # 全链路，带 [ID:n] 引用
```

### 5. 用自己的语料 / 三元组

```bash
# md 需带 `<!-- page N -->` 页标记；表格保持 HTML <table> 原样
semicap-kb ingest path/to/manual.md --doc-id manual --title "Manual"

# 三元组 json：{"triples": [{"h","r","t","doc","page","sec","ev"}, ...]}
semicap-kb kg import path/to/triples.json
```

## MCP

```bash
semicap-kb-mcp                                     # stdio（默认）
semicap-kb-mcp --transport http                    # http://127.0.0.1:8766/mcp
```

客户端配置片段在 [`examples/mcp-client.json`](examples/mcp-client.json)，工具表与返回样例看 [`docs/mcp.md`](docs/mcp.md)。

## 看一次运行（LangSmith，可选，默认关）

```yaml
tracing:
  langsmith: true
  project: semicap-kb
  api_key: ${LANGSMITH_API_KEY}     # 放 .env
  endpoint: https://api.smith.langchain.com
```

或者直接导出三个环境变量（环境变量优先于配置）：

```bash
export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_API_KEY=...
export LANGCHAIN_PROJECT=semicap-kb
```

打开后，图里每个节点、每次 `llm.chat` / `embed` / `rerank.score` 调用、每路命中、rerank 分数、重试次数都会进 trace。**仓库里不写任何评测代码**，也不带题库/金标。

## 仓库结构

```
src/semicap_kb/
  config.py          pydantic-settings 配置（yaml + 环境变量）
  db.py              连接池、schema 初始化、版本/维度守卫、行级 helper
  schema.sql         documents / chunks / kg_entities / kg_triples + 索引
  ingest/            pp_json_to_md（解析产物转 md）、chunk（5 条规则）、pipeline
  providers/         embedding / llm（OpenAI 兼容 HTTP）
  retrieval/         dense / keyword / kg / fusion（加权 RRF）/ rerank / rewrite / search
  graph/             state / nodes / build（图装配）/ run（ask）
  mcp_server.py      MCP 工具
  cli.py             semicap-kb 命令
examples/            sample.md（自写合成样例）+ mcp-client.json
tests/               切块 / 融合 / 配置 / 改写路由 / 提示词（无需数据库）
scripts/import_kg.py 三元组导入入口
docs/                architecture / config / mcp
```

## 边界与已知限制

- **只适配「页标记 + HTML 表格」的 md**；PDF 解析不在仓库内（用 PP-StructureV3 等外部工具生成）。
- **PG FTS 不做中文分词**（`simple` 词典）：纯中文问题靠 rewrite 补英文，`rewrite.mode: off` 时关键词路基本失效，退化为 dense 一路。
- **图片里的内容检索不到**：chunker 保留 `<img>` 引用但不做 OCR，金标只存在于图片中的问题会失配。
- **rerank 阈值要按自己的语料重扫**：0.2 是 sigmoid 空间的默认值，偏严会导致拒答变多。
- **KG 只认报警码相邻的邻域**（`kg.require_code: true`），否则泛实体（设备名、温度之类）会把不相关三元组拖进来。
- **小语料**：这个实现只在一套很小的私有语料（3 份设备手册，约 274 页）上跑过，结论不外推到其它文档类型。
- **没有评测模块**：命中、对错都没有人工金标；想看效果就开 trace 自己抽题看。

## 语料与版权

仓库**不包含**任何第三方手册、题库、解析产物或三元组；`examples/sample.md` 是为本仓库手写的合成样例。真实手册属第三方版权，需要自己准备；已有语料只需满足上面的输入格式。

## License

MIT，见 [LICENSE](LICENSE)。
