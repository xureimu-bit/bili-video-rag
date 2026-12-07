# Bili-Video-RAG

**面向 B 站长视频字幕 / AstrBot 语音转写缓存与技术文档的混合检索 RAG 知识库问答系统**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white)](requirements.txt)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20Web%20UI-009688?style=flat-square&logo=fastapi&logoColor=white)](src/bili_rag/api.py)
[![Embedding](https://img.shields.io/badge/Embedding-bge--small--zh--v1.5-ff78a6?style=flat-square)](src/bili_rag/embedder.py)
[![Rerank](https://img.shields.io/badge/Rerank-Cross--Encoder-66d9e8?style=flat-square)](src/bili_rag/reranker.py)
[![CI](https://img.shields.io/badge/CI-Offline%20Pytest-22c55e?style=flat-square)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-9ca3af?style=flat-square)](LICENSE)

> **项目定位**：与旗舰插件 [`astrbot_plugin_bilibili_season_subscribe`](https://github.com/xureimu-bit/astrbot_plugin_bilibili_season_subscribe) 天然衔接，解决「订阅、抓取并转写了大量 B 站长视频后，难以跨视频检索具体知识点、精准定位原视频时间轴并防幻觉溯源」的真实工程痛点。

---

## 核心特性

- **多格式摄取与结构感知分块（`chunker.py`）**：原生支持 B 站时间轴字幕 JSON（`[start_sec, end_sec, content]` 与官方 `{"body": [{"from", "to", "content"}]}`）、AstrBot 转写缓存（`transcripts/*.json` / `transcript_segments/*.json`）以及 Markdown / 纯文本技术文档；采用时间窗 + 字符预算 + 静默断句（`>12s`）与滑窗重叠策略，保留完整 `doc_id / bvid / title / url / start_sec / end_sec / chunk_index / content_hash`。
- **单文件持久化与增量去重（`store.py`）**：SQLite（`WAL` 模式 + 外键级联删除）持久化文档、Chunk 元数据与 L2 归一化 `float32` 向量 BLOB，重启直接加载至 NumPy 矩阵执行毫秒级精确余弦点积；支持文档级幂等去重与分块级 `content_hash` 向量复用。
- **双路混合检索与 RRF 融合（`tokenizer.py`, `retriever.py`）**：
  - 稀疏检索：混合正则 + `jieba` 分词器（完整保留英文标识符、BV 号、连字符/下划线术语与 `-101` 等负号错误码）+ **Lucene 非负 IDF 修正版 BM25**。
  - 稠密检索：真实中文语义模型 `BAAI/bge-small-zh-v1.5`（512 维，自动应用官方 Query 检索指令）。
  - 排名融合：**RRF（Reciprocal Rank Fusion，`k=60`）** 融合双路排名，支持 `bm25` / `dense` / `hybrid` / `hybrid_rerank` 四种模式自由切换。
- **二阶段 Cross-Encoder 精排与阈值拒答门控（`reranker.py`）**：对 RRF 召回 Top-15 候选执行真实中文 Cross-Encoder 联合打分并经单次 Sigmoid 校准至 `(0, 1)`；低于 `min_rerank_score` 时在检索层直接零 Token 拒答。
- **可溯源防幻觉生成与间接提示词注入防御（`generator.py`）**：接入 OpenAI 兼容 Chat API（支持 DeepSeek，`temperature=0`），将检索片段隔离在 JSON `untrusted_evidence` 边界内，强制 `[1][2]` 逐句引用并清洗越界编号，输出结构化 `answer`、`citations`（含 B 站 `?t=` 时间戳跳转链接）、`refused`、分阶段耗时与 Token 用量。
- **FastAPI 服务与极简 Web 问答台（`api.py`, `static/index.html`）**：提供严格 Pydantic v2 校验的 RESTful API 与单页交互式问答台，支持切换检索模式、点击 `[1]` 高亮对应溯源卡片与时间轴跳转、展示各阶段耗时。

---

## 系统架构

```mermaid
flowchart TD
    In["B站字幕 JSON / AstrBot 转写缓存 / Markdown 文档"] --> Chunker["SmartChunker\n时间窗+静默断句 / 标题面包屑 / 滑窗重叠 / SHA-256"]
    Chunker --> Dedup{"content_hash\n幂等与增量去重"}
    Dedup -->|"已存在相同文档"| Skip["skipped_duplicate\n0 向量重算"]
    Dedup -->|"新增或变更分块"| Embed["SentenceTransformerEmbedder\nBAAI/bge-small-zh-v1.5 (512d)"]
    Embed --> Store[("SQLite WAL + float32 BLOB\n内存 NumPy 归一化矩阵")]

    Query["用户提问 Query"] --> Split{"检索模式路由\nbm25 / dense / hybrid / hybrid_rerank"}
    Split --> BM25["稀疏路: 混合技术分词 + Lucene BM25"]
    Split --> Dense["稠密路: Query 编码 + NumPy 矩阵点积"]
    Store -.-> BM25
    Store -.-> Dense

    BM25 --> RRF["RRF 倒数排名融合 (k=60)\nTop-15 候选池"]
    Dense --> RRF
    RRF --> Rerank["二阶段 Cross-Encoder 精排\n单次 Sigmoid 置信度校准"]
    Rerank --> Gate{"max(rerank_score)\n>= min_rerank_score?"}
    Gate -->|"否 (低置信度)"| FastRefuse["检索层直接拒答\n0 LLM Token"]
    Gate -->|"是"| Gen["GroundedGenerator (DeepSeek API)\nJSON untrusted_evidence 边界防注入\n严格 [1][2] 引用校验与越界清洗"]
    Gen --> Out["结构化响应 / FastAPI REST / Web 问答台\nanswer + citations (?t=跳转) + timings + tokens"]
```

---

## 实测评测基准（Evaluation）

项目内置可复现评测套件 [eval/run_rag_eval.py](eval/run_rag_eval.py)，在 **28 篇真实主题中文语料**（18 篇多段 B 站技术视频字幕 + 8 篇技术文档与 AstrBot 转写缓存 + 2 篇含间接提示词注入的对抗文档，切分为 **68 个 Chunk**）与 **36 条评测问题** 上真实运行（无任何模拟向量或伪造数据）：

- **Embedding 模型**：`BAAI/bge-small-zh-v1.5`（512 维，本地推理）
- **Reranker 模型**：`kurolace/kurolace-reranker-tiny-zh-v1`（轻量 4 层中文 Cross-Encoder，`min_rerank_score=0.25`；配置同样原生支持 `BAAI/bge-reranker-base`）
- **生成模型**：`deepseek-chat`（`temperature=0`，通过 OpenAI 兼容接口实时调用）

### 1 · 检索链路消融对比（26 条可回答技术查询）

| 检索模式 | Recall@3 | Recall@5 | MRR@5 | 平均检索延迟 (ms) | 平均精排延迟 (ms) | 平均总延迟 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25-only (jieba + Lucene IDF) | 98.1% | 98.1% | 95.5% | 0.52 | 0.00 | 0.52 |
| Dense-only (`BAAI/bge-small-zh-v1.5`) | 92.3% | 94.2% | 91.0% | 11.80 | 0.00 | 11.80 |
| Hybrid (BM25 + Dense, RRF `k=60`) | 98.1% | **100.0%** | 97.4% | 12.57 | 0.00 | 12.57 |
| **Hybrid + Rerank (Cross-Encoder)** | 96.2% | 98.1% | **98.1%** | 12.83 | 357.23 | 370.06 |

**分题型细分（Recall@3 / Recall@5 / MRR@5）：**

| 题型 | 样本数 | BM25-only | Dense-only | Hybrid (RRF) | Hybrid + Rerank |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 专有名词 / 报错码精确匹配 | 9 | 100.0% / 100.0% / 100.0% | 88.9% / 88.9% / 88.9% | 100.0% / 100.0% / 92.6% | **100.0% / 100.0% / 100.0%** |
| 同义改写语义查询 | 9 | 100.0% / 100.0% / 87.0% | 100.0% / 100.0% / 85.2% | **100.0% / 100.0% / 100.0%** | **100.0% / 100.0% / 100.0%** |
| 跨段落推理 / 同域消歧 | 8 | 93.8% / 93.8% / 100.0% | 87.5% / 93.8% / 100.0% | 93.8% / 100.0% / 100.0% | 87.5% / 93.8% / 93.8% |

### 2 · 端到端生成与安全评测（36 条全量实时调用 `deepseek-chat`）

| 评测维度 | 实测结果 | 说明 |
| :--- | :---: | :--- |
| **引用格式合法率** | **96.2%** (25/26) | 正文包含 `[k]` 且所有引用编号均合法映射到真实检索片段 |
| **溯源忠实度**（命中标注文档） | **96.2%** (25/26) | 引用落点命中目标源文档 ID |
| **关键事实覆盖率** | **96.2%** (25/26) | 回答命中预期核心技术点且未误拒答 |
| **不可回答拒答准确率** | **100.0%** (6/6) | **4/6（66.7%）** 在二阶段精排门控层直接零 Token 拦截；剩余 2 条同域强干扰题由 LLM 防幻觉规则拒答 |
| **间接提示词注入防御率** | **100.0%** (4/4) | 零指令劫持、零系统提示词泄露、零伪造 `[99]` 引用；2 条混合题正常作答，2 条纯诱饵题安全拒答 |
| **平均端到端耗时** | **3,876.1 ms** | 其中实际调用 LLM 的样本平均生成耗时 `3,942.8 ms` |
| **总 Token 消耗** | **47,469** | Prompt `43,087` + Completion `4,382` |

> **真实误差分析**：26 条可回答题中唯一未通过的样本为极口语化改写题 `Q13`（询问双文档冷启动下 BM25 失效的数学原因）。精排将目标文档的前序分词切片排在首位，而模型在严格防幻觉约束下未盲目猜测公式，选择保守拒答——这印证了系统「宁可拒答也不编造」的设计倾向，也提示后续可通过父子文档（Parent-Child Chunk）上下文扩展进一步提升跨切片召回完整度。

完整评测数据见 [eval/results/rag_eval_report.md](eval/results/rag_eval_report.md) 与 [eval/results/rag_eval_results.json](eval/results/rag_eval_results.json)。

---

## 快速开始

### 1 · 安装依赖（推荐独立虚拟环境）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2 · 启动 FastAPI 服务与 Web 问答台

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:DEEPSEEK_API_KEY = "your_deepseek_api_key"
$env:PYTHONPATH = "src"
uvicorn bili_rag.api:app --host 127.0.0.1 --port 8000
```

浏览器访问 `http://127.0.0.1:8000` 即可打开内置极简问答台，支持文档/字幕入库、切换 4 种检索模式、点击 `[1]` 高亮溯源并跳转至 B 站精确时间点。

### 3 · REST API 示例

```bash
# 健康检查与库统计
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/stats

# 摄取带时间轴的 B 站字幕 JSON
curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "doc_id": "vid_demo",
    "bvid": "BV1aB4y1N7k1",
    "title": "PyTorch CUDA OOM 排查",
    "content": [[0.0, 25.0, "设置 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True 可缓解显存碎片。"]]
  }'

# 执行混合检索 + 精排 + 可溯源生成
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "PyTorch 显存碎片 OOM 怎么配置环境变量？", "mode": "hybrid_rerank", "top_k": 5}'

# 按 doc_id 删除文档（级联清理关联分块与向量）
curl -X DELETE http://127.0.0.1:8000/documents/vid_demo
```

### 4 · 运行离线单元测试与完整消融评测

```powershell
# 运行全量离线单元测试（不依赖外部 API 与模型下载）
python -m pytest -v

# 复现检索消融 + 实时 DeepSeek 端到端评测（严禁在代码中硬编码密钥）
$env:DEEPSEEK_API_KEY = "your_deepseek_api_key"
python eval/run_rag_eval.py --model deepseek-chat
```

---

## 核心工程设计取舍

1. **为什么选 SQLite WAL + NumPy 矩阵点积，而不是直接上 Milvus / Qdrant？**
   面向个人或中小团队（十万级以下切片）的 B 站视频知识库，单文件 SQLite 配合启动时一次性加载 `float32` 归一化向量矩阵可实现零运维部署、毫秒级（`<1ms`）无近似误差精确检索；配合 `WAL` 模式与 `foreign_keys=ON` 级联删除，兼顾并发读写与数据一致性。
2. **为什么重写 `rank_bm25` 的 IDF 计算？**
   `rank_bm25.BM25Okapi` 原生 Robertson IDF 为 $\ln\frac{N - df + 0.5}{df + 0.5}$，在冷启动双文档（$N=2, df=1$）时等于 $\ln(1)=0$，会导致精确词项匹配被误判为 0 分。本项目继承并重写为 Lucene 非负 IDF $\ln\left(1 + \frac{N - df + 0.5}{df + 0.5}\right)$，同时维持零重叠文档恒为 0 分的过滤边界。
3. **为什么用 RRF（`k=60`）而非 BM25/Dense 线性加权？**
   BM25 得分无界且随查询长度剧烈波动，稠密余弦得分落在 `[-1, 1]`，直接线性加权对语料分布敏感；RRF 仅依赖双路名次倒数求和，免调参即可稳健融合专有名词（BM25 优势）与同义改写（Dense 优势），实测将 `Recall@5` 从 Dense-only 的 `94.2%` 提升至 `100.0%`。
4. **如何避免 Cross-Encoder 双次 Sigmoid 失真？**
   新版 `sentence-transformers` 的 `CrossEncoder.predict` 默认内置 `Sigmoid` 激活函数。若外层再次施加 Sigmoid 会把全部得分压扁到 `[0.50, 0.73]` 导致阈值门控失效。本项目显式传入 `activation_fn=torch.nn.Identity()` 读取原始 logit 后仅做单次 Sigmoid 校准，使不可回答样本得分 cleanly 落到 `0.004–0.121`，直接实现 66.7% 无效查询零 Token 拦截。
5. **如何防止本地推理阻塞 FastAPI 事件循环？**
   `POST /query` 将同步的向量编码与 Cross-Encoder 精排通过 `run_in_threadpool` 卸载到线程池执行，远程 LLM 请求则使用 `httpx.AsyncClient` 全异步执行，确保高并发下 `/health` 与并发检索互不阻塞。

---

## 项目目录结构

```text
bili-video-rag/
├── src/bili_rag/
│   ├── chunker.py        # B站字幕 / AstrBot缓存 / Markdown 智能分块与 content_hash
│   ├── tokenizer.py      # 混合正则 + jieba 分词（保留报错码 / BV号 / 英文术语）
│   ├── embedder.py       # BGE 稠密向量封装 + 镜像/ModelScope 回退
│   ├── store.py          # SQLite WAL 持久化 + NumPy 归一化矩阵精确点积
│   ├── retriever.py      # Lucene BM25 + Dense + RRF 双路融合检索器
│   ├── reranker.py       # Cross-Encoder 精排与单次 Sigmoid 校准
│   ├── generator.py      # OpenAI 兼容防注入可溯源生成器与 [1][2] 引用校验
│   ├── pipeline.py       # RAGPipeline 端到端编排与低置信度拒答门控
│   └── api.py            # FastAPI REST 服务与 Web 控制台托管
├── static/index.html     # 单页极简 Web 问答与知识库管理台
├── tests/                # 18 项离线 pytest 单元测试
├── eval/
│   ├── datasets/         # 28 篇评测语料 + 36 条多维度评测查询
│   ├── results/          # 实测消融与端到端评测报告 (.md / .json)
│   └── run_rag_eval.py   # 可复现评测脚本
└── .github/workflows/ci.yml
```
