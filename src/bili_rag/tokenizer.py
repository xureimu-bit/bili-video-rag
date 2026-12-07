"""Hybrid Chinese + technical identifier tokenizer for BM25 indexing and search."""

from __future__ import annotations

import logging
import re

import jieba

# Suppress verbose jieba dictionary loading logs during CLI/eval runs.
jieba.setLogLevel(logging.WARNING)

# Match technical identifiers, BV numbers, error codes (e.g. -101, CUDA_ERROR_OUT_OF_MEMORY),
# version strings (v1.5), flags, and numbers before jieba handles Chinese text.
TECH_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-/]*[A-Za-z0-9]|[A-Za-z0-9]+|-\d+")
TECH_SUBSPLIT_RE = re.compile(r"[_\-./]+")
CHINESE_RE = re.compile(r"[\u4e00-\u9fff]+")

# Minimal grammatical particles only; keep technical negations and numbers intact.
ZH_STOPWORDS = frozenset({
    "的", "了", "呢", "吗", "啊", "吧", "哦", "呀", "啦", "着", "过",
    "在", "是", "和", "与", "及", "或", "而", "把", "被", "对", "为",
    "这", "那", "其", "它", "他", "她", "我", "你", "您", "们", "很",
    "都", "也", "就", "还", "又", "但", "却", "并", "让", "给", "从",
    "到", "里", "中", "上", "下", "有", "个", "一个", "什么", "怎么",
    "如何", "为什么", "哪些", "哪个", "多少", "请问", "可以", "一下",
})


def tokenize(text: str) -> list[str]:
    """Tokenize mixed Chinese/English technical text while preserving code/BV/error tokens."""
    if not text or not text.strip():
        return []

    tokens: list[str] = []
    pos = 0
    for match in TECH_TOKEN_RE.finditer(text):
        start, end = match.span()
        if start > pos:
            _emit_chinese_tokens(text[pos:start], tokens)
        raw = match.group(0).lower()
        tokens.append(raw)
        # Also emit sub-parts for compound identifiers like CUDA_ERROR_OUT_OF_MEMORY or -101.
        parts = [p for p in TECH_SUBSPLIT_RE.split(raw) if p and p != raw]
        if parts and (len(parts) > 1 or raw.startswith("-")):
            tokens.extend(parts)
        pos = end

    if pos < len(text):
        _emit_chinese_tokens(text[pos:], tokens)
    return tokens


def _emit_chinese_tokens(segment: str, out: list[str]) -> None:
    for zh_run in CHINESE_RE.findall(segment):
        for word in jieba.lcut(zh_run, HMM=True):
            w = word.strip()
            if w and w not in ZH_STOPWORDS:
                out.append(w)
