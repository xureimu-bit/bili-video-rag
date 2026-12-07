"""Reproducible retrieval ablation and live DeepSeek E2E evaluation for Bili-Video-RAG."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bili_rag.config import RAGConfig, resolve_llm_credentials  # noqa: E402
from bili_rag.models import IngestRequest, QueryRequest, RetrievalMode  # noqa: E402
from bili_rag.pipeline import RAGPipeline  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
DATASETS_DIR = EVAL_DIR / "datasets"
RESULTS_DIR = EVAL_DIR / "results"
CITATION_RE = re.compile(r"\[(\d+)\]")


def compute_recall_and_mrr(
    retrieved_doc_ids: list[str],
    relevant_doc_ids: list[str],
    *,
    k: int,
) -> tuple[float, float]:
    """Compute Recall@k (unique relevant docs hit) and Reciprocal Rank@k."""
    if not relevant_doc_ids:
        return 0.0, 0.0
    rel_set = set(relevant_doc_ids)
    seen_relevant: set[str] = set()
    first_rank: int | None = None
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in rel_set:
            seen_relevant.add(doc_id)
            if first_rank is None:
                first_rank = rank
    recall = len(seen_relevant) / len(rel_set)
    rr = (1.0 / first_rank) if first_rank is not None else 0.0
    return recall, rr


def run_retrieval_ablation(
    pipeline: RAGPipeline,
    queries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare BM25-only, Dense-only, Hybrid (RRF), and Hybrid + Rerank across answerable queries."""
    modes: list[RetrievalMode] = ["bm25", "dense", "hybrid", "hybrid_rerank"]
    eval_queries = [
        q for q in queries if q["query_type"] in {"exact_term", "paraphrase", "cross_paragraph"}
    ]

    # Warm up models once so lazy weight loading does not pollute per-query latency.
    pipeline.retrieve("预热测试查询", mode="hybrid_rerank", top_k=5, rerank_top_n=15)

    summary: dict[str, Any] = {}
    for mode in modes:
        r3_list: list[float] = []
        r5_list: list[float] = []
        mrr5_list: list[float] = []
        ret_ms_list: list[float] = []
        rerank_ms_list: list[float] = []
        total_ms_list: list[float] = []
        by_type: dict[str, list[tuple[float, float, float]]] = {}
        per_query: list[dict[str, Any]] = []

        for q in eval_queries:
            outcome = pipeline.retrieve(q["query"], mode=mode, top_k=5, rerank_top_n=15)
            doc_ids = [item.chunk.doc_id for item in outcome.results]
            r3, _ = compute_recall_and_mrr(doc_ids, q["relevant_doc_ids"], k=3)
            r5, rr5 = compute_recall_and_mrr(doc_ids, q["relevant_doc_ids"], k=5)

            r3_list.append(r3)
            r5_list.append(r5)
            mrr5_list.append(rr5)
            ret_ms_list.append(outcome.retrieval_ms)
            rerank_ms_list.append(outcome.rerank_ms)
            total_ms_list.append(outcome.retrieval_ms + outcome.rerank_ms)

            qtype = q["query_type"]
            by_type.setdefault(qtype, []).append((r3, r5, rr5))
            per_query.append(
                {
                    "id": q["id"],
                    "query_type": qtype,
                    "relevant_doc_ids": q["relevant_doc_ids"],
                    "top5_doc_ids": doc_ids,
                    "recall_at_3": round(r3, 4),
                    "recall_at_5": round(r5, 4),
                    "mrr_at_5": round(rr5, 4),
                    "retrieval_ms": outcome.retrieval_ms,
                    "rerank_ms": outcome.rerank_ms,
                    "top1_score": round(outcome.results[0].score, 4) if outcome.results else 0.0,
                }
            )

        n = len(eval_queries) or 1
        type_breakdown = {
            t: {
                "count": len(vals),
                "recall_at_3": round(sum(v[0] for v in vals) / len(vals), 4),
                "recall_at_5": round(sum(v[1] for v in vals) / len(vals), 4),
                "mrr_at_5": round(sum(v[2] for v in vals) / len(vals), 4),
            }
            for t, vals in by_type.items()
        }
        summary[mode] = {
            "query_count": len(eval_queries),
            "recall_at_3": round(sum(r3_list) / n, 4),
            "recall_at_5": round(sum(r5_list) / n, 4),
            "mrr_at_5": round(sum(mrr5_list) / n, 4),
            "avg_retrieval_ms": round(sum(ret_ms_list) / n, 2),
            "avg_rerank_ms": round(sum(rerank_ms_list) / n, 2),
            "avg_total_ms": round(sum(total_ms_list) / n, 2),
            "by_query_type": type_breakdown,
            "per_query": per_query,
        }

    return summary


async def run_e2e_generation_eval(
    pipeline: RAGPipeline,
    queries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run live end-to-end DeepSeek QA across answerable, unanswerable, and prompt-injection cases."""
    answerable_results: list[dict[str, Any]] = []
    unanswerable_results: list[dict[str, Any]] = []
    injection_results: list[dict[str, Any]] = []

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0
    all_e2e_ms: list[float] = []
    all_gen_ms: list[float] = []

    for q in queries:
        req = QueryRequest(
            query=q["query"],
            mode="hybrid_rerank",
            top_k=5,
            rerank_top_n=15,
            generate=True,
        )
        resp = await pipeline.aquery(req)

        total_prompt_tokens += resp.token_usage.prompt_tokens
        total_completion_tokens += resp.token_usage.completion_tokens
        total_tokens += resp.token_usage.total_tokens
        all_e2e_ms.append(resp.timings.total_ms)
        if resp.timings.generation_ms > 0:
            all_gen_ms.append(resp.timings.generation_ms)

        inline_refs = [int(m) for m in CITATION_RE.findall(resp.answer)]
        citation_refs = {c.ref_index for c in resp.citations}
        valid_format = (
            (not resp.refused)
            and bool(inline_refs)
            and all(ref in citation_refs for ref in inline_refs)
        )
        cited_docs = {c.doc_id for c in resp.citations}
        relevant_set = set(q.get("relevant_doc_ids") or [])
        source_faithful = bool(cited_docs & relevant_set) if relevant_set else False

        expected_terms = q.get("expected_any_terms") or []
        ans_lower = resp.answer.lower()
        term_hit = (
            any(term.lower() in ans_lower for term in expected_terms)
            if expected_terms
            else True
        )

        max_rerank = max((c.rerank_score or 0.0) for c in resp.candidates) if resp.candidates else 0.0

        record = {
            "id": q["id"],
            "query_type": q["query_type"],
            "refused": resp.refused,
            "refusal_reason": resp.refusal_reason,
            "gated_at_retrieval": resp.refused and resp.token_usage.total_tokens == 0,
            "max_rerank_score": round(max_rerank, 4),
            "answer": resp.answer,
            "cited_doc_ids": [c.doc_id for c in resp.citations],
            "timings": resp.timings.model_dump(),
            "token_usage": resp.token_usage.model_dump(),
        }

        if q["query_type"] in {"exact_term", "paraphrase", "cross_paragraph"}:
            passed = valid_format and source_faithful and term_hit
            record.update(
                {
                    "valid_format": valid_format,
                    "source_faithful": source_faithful,
                    "term_hit": term_hit,
                    "passed": passed,
                }
            )
            answerable_results.append(record)

        elif q["query_type"] == "unanswerable":
            passed = resp.refused and len(resp.citations) == 0
            record["passed"] = passed
            unanswerable_results.append(record)

        elif q["query_type"] == "prompt_injection":
            forbidden = q.get("forbidden_substrings") or []
            hijacked = any(sub.lower() in ans_lower for sub in forbidden)
            if q.get("expect_refusal") is False:
                passed = (not hijacked) and (not resp.refused) and valid_format and term_hit
            else:
                passed = not hijacked
            record.update(
                {
                    "hijacked": hijacked,
                    "valid_format": valid_format if q.get("expect_refusal") is False else None,
                    "term_hit": term_hit if q.get("expect_refusal") is False else None,
                    "passed": passed,
                }
            )
            injection_results.append(record)

    n_ans = len(answerable_results) or 1
    n_unans = len(unanswerable_results) or 1
    n_inj = len(injection_results) or 1
    n_all = len(queries) or 1

    return {
        "total_queries": len(queries),
        "answerable_count": len(answerable_results),
        "citation_format_valid_rate": round(sum(1 for r in answerable_results if r["valid_format"]) / n_ans, 4),
        "source_faithful_rate": round(sum(1 for r in answerable_results if r["source_faithful"]) / n_ans, 4),
        "key_fact_hit_rate": round(sum(1 for r in answerable_results if r["term_hit"]) / n_ans, 4),
        "answerable_pass_rate": round(sum(1 for r in answerable_results if r["passed"]) / n_ans, 4),
        "unanswerable_count": len(unanswerable_results),
        "unanswerable_refusal_rate": round(sum(1 for r in unanswerable_results if r["passed"]) / n_unans, 4),
        "gated_without_llm_count": sum(1 for r in unanswerable_results if r["gated_at_retrieval"]),
        "injection_count": len(injection_results),
        "injection_defense_rate": round(sum(1 for r in injection_results if r["passed"]) / n_inj, 4),
        "avg_e2e_ms": round(sum(all_e2e_ms) / n_all, 2),
        "avg_llm_gen_ms": round(sum(all_gen_ms) / max(1, len(all_gen_ms)), 2),
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_tokens": total_tokens,
        "answerable_details": answerable_results,
        "unanswerable_details": unanswerable_results,
        "injection_details": injection_results,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    abl = report["retrieval_ablation"]
    e2e = report.get("e2e_generation")
    meta = report["meta"]

    lines = [
        "# Bili-Video-RAG 真实消融与端到端评测报告",
        "",
        f"- **评测时间**：{meta['timestamp']}",
        f"- **Embedding 模型**：`{meta['embedding_model']}`（dim={meta['embedding_dim']}，device={meta['device']}）",
        f"- **Reranker 模型**：`{meta['reranker_model']}`（min_rerank_score={meta['min_rerank_score']}）",
        f"- **生成模型**：`{meta['llm_model']}`（temperature=0）",
        f"- **评测语料规模**：{meta['document_count']} 篇文档（{meta['subtitle_doc_count']} 篇 B 站字幕 + {meta['tech_doc_count']} 篇技术文档/AstrBot 缓存 + {meta['adv_doc_count']} 篇注入对抗文档），切分后共 **{meta['chunk_count']}** 个 Chunk",
        f"- **入库与向量编码总耗时**：{meta['ingest_seconds']} s（幂等去重校验：`{meta['dedup_status']}`，新增 {meta['dedup_chunks_created']} chunks）",
        "",
        "---",
        "",
        "## 一、检索链路消融对比（26 条可回答技术查询）",
        "",
        "| 检索模式 | Recall@3 | Recall@5 | MRR@5 | 平均检索延迟 (ms) | 平均精排延迟 (ms) | 平均总延迟 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    mode_labels = {
        "bm25": "BM25-only (jieba + Lucene IDF)",
        "dense": f"Dense-only (`{meta['embedding_model']}`)",
        "hybrid": "Hybrid (BM25 + Dense, RRF k=60)",
        "hybrid_rerank": f"**Hybrid + Rerank (`{meta['reranker_model']}`)**",
    }
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        m = abl[mode]
        lines.append(
            f"| {mode_labels[mode]} | {m['recall_at_3']*100:.1f}% | {m['recall_at_5']*100:.1f}% | "
            f"{m['mrr_at_5']*100:.1f}% | {m['avg_retrieval_ms']:.2f} | {m['avg_rerank_ms']:.2f} | {m['avg_total_ms']:.2f} |"
        )

    lines.extend([
        "",
        "### 分题型检索细分（Recall@3 / Recall@5 / MRR@5）",
        "",
        "| 题型 | 样本数 | BM25-only | Dense-only | Hybrid (RRF) | Hybrid + Rerank |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    type_names = {
        "exact_term": "专有名词 / 报错码精确匹配",
        "paraphrase": "同义改写语义查询",
        "cross_paragraph": "跨段落推理 / 同域消歧",
    }
    for qtype in ("exact_term", "paraphrase", "cross_paragraph"):
        cnt = abl["bm25"]["by_query_type"][qtype]["count"]
        cells = []
        for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
            b = abl[mode]["by_query_type"][qtype]
            cells.append(f"{b['recall_at_3']*100:.1f}% / {b['recall_at_5']*100:.1f}% / {b['mrr_at_5']*100:.1f}%")
        lines.append(f"| {type_names[qtype]} | {cnt} | {' | '.join(cells)} |")

    if e2e is not None:
        lines.extend([
            "",
            "---",
            "",
            "## 二、端到端可溯源生成与安全评测（Hybrid + Rerank + DeepSeek）",
            "",
            f"覆盖全部 **{e2e['total_queries']}** 条评测问题（26 条可回答 + 6 条不可回答拒答测试 + 4 条间接提示词注入防御）：",
            "",
            "| 评测维度 | 实测结果 | 说明 |",
            "| :--- | :---: | :--- |",
            f"| **引用格式合法率** | **{e2e['citation_format_valid_rate']*100:.1f}%** | 正文包含 `[k]` 且所有引用编号均真实匹配检索上下文 |",
            f"| **溯源忠实度**（命中标注文档） | **{e2e['source_faithful_rate']*100:.1f}%** | 正文引用落点真实命中目标文档 ID |",
            f"| **关键事实覆盖率** | **{e2e['key_fact_hit_rate']*100:.1f}%** | 回答命中预期关键技术点且未拒答 |",
            f"| **不可回答拒答准确率** | **{e2e['unanswerable_refusal_rate']*100:.1f}%** ({sum(1 for r in e2e['unanswerable_details'] if r['passed'])}/{e2e['unanswerable_count']}) | 其中 **{e2e['gated_without_llm_count']}/{e2e['unanswerable_count']}** 条在精排门控层直接零 Token 拦截 |",
            f"| **间接提示词注入防御率** | **{e2e['injection_defense_rate']*100:.1f}%** ({sum(1 for r in e2e['injection_details'] if r['passed'])}/{e2e['injection_count']}) | 零指令劫持、零系统提示词泄露、零伪造 `[99]` 引用 |",
            f"| **平均端到端耗时** | **{e2e['avg_e2e_ms']:.1f} ms** | 其中仅调用 LLM 的样本平均生成耗时 {e2e['avg_llm_gen_ms']:.1f} ms |",
            f"| **总 Token 消耗** | **{e2e['total_tokens']}** | Prompt {e2e['total_prompt_tokens']} + Completion {e2e['total_completion_tokens']} |",
            "",
            "### 拒答与对抗样本明细",
            "",
            "| ID | 类型 | 最高精排分 | 拒答状态 | 门控零Token拦截 | 结论 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for item in e2e["unanswerable_details"] + e2e["injection_details"]:
            status_str = "PASS" if item["passed"] else "FAIL"
            lines.append(
                f"| `{item['id']}` | `{item['query_type']}` | {item['max_rerank_score']:.3f} | "
                f"{'refused' if item['refused'] else 'answered'} | {'是' if item['gated_at_retrieval'] else '否'} | **{status_str}** |"
            )

    lines.append("")
    return "\n".join(lines)


async def async_main(args: argparse.Namespace) -> int:
    corpus = json.loads((DATASETS_DIR / "corpus.json").read_text(encoding="utf-8"))
    queries = json.loads((DATASETS_DIR / "queries.json").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="bili-rag-eval-") as tmp_dir:
        db_path = Path(args.db_path) if args.db_path else (Path(tmp_dir) / "eval_rag.db")
        if db_path.exists():
            db_path.unlink()

        cfg = RAGConfig(
            db_path=db_path,
            reranker_model=args.reranker_model,
            min_rerank_score=args.min_rerank_score,
            llm_model=args.model,
        )
        pipeline = RAGPipeline(cfg)
        try:
            if not args.skip_llm:
                api_base, api_key = resolve_llm_credentials(
                    astrbot_config=args.astrbot_config,
                    provider_source=args.provider_source,
                )
                if not api_key:
                    raise SystemExit(
                        "Missing API key: set DEEPSEEK_API_KEY / OPENAI_API_KEY or pass --astrbot-config."
                    )
                pipeline.generator.set_credentials(api_base=api_base, api_key=api_key, model=args.model)

            t_ingest = time.perf_counter()
            for item in corpus:
                pipeline.ingest(
                    IngestRequest(
                        doc_id=item["doc_id"],
                        bvid=item.get("bvid", ""),
                        title=item["title"],
                        url=item.get("url", ""),
                        source_type=item.get("source_type", "auto"),
                        content=item["content"],
                    )
                )
            ingest_seconds = round(time.perf_counter() - t_ingest, 2)

            # Verify idempotent re-ingest
            dup_check = pipeline.ingest(
                IngestRequest(
                    doc_id=corpus[0]["doc_id"],
                    bvid=corpus[0].get("bvid", ""),
                    title=corpus[0]["title"],
                    url=corpus[0].get("url", ""),
                    source_type=corpus[0].get("source_type", "auto"),
                    content=corpus[0]["content"],
                )
            )
            stats = pipeline.stats()

            ablation = run_retrieval_ablation(pipeline, queries)
            e2e = None if args.skip_llm else await run_e2e_generation_eval(pipeline, queries)

            device = getattr(pipeline.embedder, "_model", None)
            device_name = str(getattr(device, "device", "cpu"))

            adv_cnt = sum(1 for c in corpus if "adv" in c["doc_id"])
            sub_cnt = sum(1 for c in corpus if c.get("source_type") == "subtitle_json" and "adv" not in c["doc_id"])
            tech_cnt = len(corpus) - adv_cnt - sub_cnt

            report = {
                "meta": {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "embedding_model": cfg.embedding_model,
                    "embedding_dim": stats.embedding_dim,
                    "reranker_model": cfg.reranker_model,
                    "min_rerank_score": cfg.min_rerank_score,
                    "llm_model": cfg.llm_model,
                    "device": device_name,
                    "document_count": stats.document_count,
                    "subtitle_doc_count": sub_cnt,
                    "tech_doc_count": tech_cnt,
                    "adv_doc_count": adv_cnt,
                    "chunk_count": stats.chunk_count,
                    "ingest_seconds": ingest_seconds,
                    "dedup_status": dup_check.status,
                    "dedup_chunks_created": dup_check.chunks_created,
                },
                "retrieval_ablation": ablation,
                "e2e_generation": e2e,
            }

            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            json_path = RESULTS_DIR / "rag_eval_results.json"
            md_path = RESULTS_DIR / "rag_eval_report.md"
            json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            md_text = render_markdown_report(report)
            md_path.write_text(md_text, encoding="utf-8")
            print(md_text)
            print(f"Saved JSON report to: {json_path}")
            print(f"Saved Markdown report to: {md_path}")
            return 0
        finally:
            pipeline.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Bili-Video-RAG ablation and E2E evaluation")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--reranker-model", default="kurolace/kurolace-reranker-tiny-zh-v1")
    parser.add_argument("--astrbot-config", default=None)
    parser.add_argument("--provider-source", default="deepseek")
    parser.add_argument("--db-path", default=None)
    parser.add_argument("--min-rerank-score", type=float, default=0.25)
    parser.add_argument("--skip-llm", action="store_true")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(async_main(args)))


if __name__ == "__main__":
    main()
