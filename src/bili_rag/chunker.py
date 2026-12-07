"""Document and Bilibili subtitle/transcript ingestion with smart chunking."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from .models import BVID_RE, ChunkRecord, SourceFormat

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[。！？!?；;\n])")
INLINE_TS_RE = re.compile(
    r"^\[(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:\.\d+)?(?:\s*[-~]\s*(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:\.\d+)?)?\]\s*(.+)$"
)


@dataclass(slots=True)
class SubtitleSegment:
    """Normalized timed utterance from Bilibili captions or ASR transcripts."""

    start_sec: float
    end_sec: float
    content: str


@dataclass(slots=True)
class ChunkedDocument:
    """Result of parsing and chunking a source document."""

    doc_id: str
    bvid: str
    title: str
    url: str
    source_type: str
    doc_content_hash: str
    chunks: list[ChunkRecord]


def sha256_text(text: str) -> str:
    """Return SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_newlines(text: str) -> str:
    """Normalize CRLF/CR line endings to LF."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def compute_doc_content_hash(content: str | list[Any] | dict[str, Any], source_type: str) -> str:
    """Compute a deterministic hash for idempotent document deduplication."""
    if isinstance(content, str):
        canonical = normalize_newlines(content).strip()
    else:
        canonical = json.dumps(content, ensure_ascii=False, sort_keys=True)
    return sha256_text(f"{source_type}:{canonical}")


def derive_doc_id(
    *,
    doc_id: str | None,
    bvid: str,
    url: str,
    title: str,
    doc_content_hash: str,
) -> str:
    """Derive a stable document identifier if not explicitly supplied."""
    if doc_id and doc_id.strip():
        return doc_id.strip()
    if bvid and BVID_RE.fullmatch(bvid.strip()):
        return bvid.strip()
    if url and url.strip():
        return f"doc-{sha256_text(url.strip())[:12]}"
    seed = f"{title.strip()}:{doc_content_hash}"
    return f"doc-{sha256_text(seed)[:12]}"


def _parse_clock_seconds(hours: str | None, minutes: str, seconds: str) -> float:
    h = int(hours) if hours is not None else 0
    m = int(minutes)
    s = int(seconds)
    return float(h * 3600 + m * 60 + s)


def _extract_subtitle_segments(payload: Any) -> list[SubtitleSegment] | None:
    """Try parsing timestamped subtitle payloads in common Bilibili/ASR formats."""
    entries: list[Any] | None = None
    if isinstance(payload, list):
        entries = payload
    elif isinstance(payload, dict):
        if isinstance(payload.get("body"), list):
            entries = payload["body"]
        elif isinstance(payload.get("segments"), list):
            entries = payload["segments"]
        elif isinstance(payload.get("subtitles"), list):
            entries = payload["subtitles"]
    if not entries:
        return None

    segments: list[SubtitleSegment] = []
    for item in entries:
        if isinstance(item, (list, tuple)) and len(item) >= 3:
            try:
                start = float(item[0])
                end = float(item[1])
                text = str(item[2]).strip()
            except (TypeError, ValueError):
                return None
        elif isinstance(item, dict):
            raw_text = item.get("content") if "content" in item else item.get("text")
            if raw_text is None:
                return None
            raw_start = item.get("start_sec", item.get("from", item.get("start")))
            raw_end = item.get("end_sec", item.get("to", item.get("end")))
            if raw_start is None:
                return None
            try:
                start = float(raw_start)
                end = float(raw_end) if raw_end is not None else start
                text = str(raw_text).strip()
            except (TypeError, ValueError):
                return None
        else:
            return None

        if not text:
            continue
        start = max(0.0, start)
        end = max(start, end)
        segments.append(SubtitleSegment(start_sec=start, end_sec=end, content=text))

    return segments if segments else None


def _extract_astrbot_cache(payload: dict[str, Any]) -> tuple[list[SubtitleSegment] | None, str | None]:
    """Parse AstrBot transcription cache JSON (`text` or `segments` dict)."""
    # First check if an explicit timed list exists inside the dict.
    timed = _extract_subtitle_segments(payload)
    if timed is not None:
        return timed, None

    chunk_seconds_raw = payload.get("chunk_seconds")
    chunk_seconds: float | None = None
    if chunk_seconds_raw is not None:
        try:
            val = float(chunk_seconds_raw)
            if val > 0:
                chunk_seconds = val
        except (TypeError, ValueError):
            chunk_seconds = None

    if isinstance(payload.get("segments"), dict):
        parts = [str(v).strip() for v in payload["segments"].values() if isinstance(v, str) and v.strip()]
        if parts:
            if chunk_seconds:
                segs = [
                    SubtitleSegment(i * chunk_seconds, (i + 1) * chunk_seconds, part)
                    for i, part in enumerate(parts)
                ]
                return segs, None
            return None, "\n\n".join(parts)

    raw_text = payload.get("text") or payload.get("transcript")
    if isinstance(raw_text, str) and raw_text.strip():
        lines = [line.strip() for line in normalize_newlines(raw_text).split("\n") if line.strip()]
        inline = _try_parse_inline_timestamps(lines)
        if inline:
            return inline, None
        if chunk_seconds and len(lines) > 1:
            segs = [
                SubtitleSegment(i * chunk_seconds, (i + 1) * chunk_seconds, line)
                for i, line in enumerate(lines)
            ]
            return segs, None
        return None, raw_text.strip()

    return None, None


def _try_parse_inline_timestamps(lines: list[str]) -> list[SubtitleSegment] | None:
    parsed: list[SubtitleSegment] = []
    for line in lines:
        m = INLINE_TS_RE.match(line)
        if not m:
            return None
        start = _parse_clock_seconds(m.group(1), m.group(2), m.group(3))
        if m.group(5) is not None:
            end = _parse_clock_seconds(m.group(4), m.group(5), m.group(6))
        else:
            end = start
        text = m.group(7).strip()
        if text:
            parsed.append(SubtitleSegment(start_sec=start, end_sec=max(start, end), content=text))
    if not parsed:
        return None
    # Fill single-point timestamps with next segment's start when end == start.
    for idx in range(len(parsed) - 1):
        if parsed[idx].end_sec <= parsed[idx].start_sec:
            parsed[idx].end_sec = max(parsed[idx].start_sec, parsed[idx + 1].start_sec)
    return parsed


class SmartChunker:
    """Chunk Markdown/text documents and timestamped Bilibili subtitles with overlap."""

    def __init__(
        self,
        *,
        chunk_size: int = 380,
        chunk_overlap: int = 70,
        subtitle_max_window_sec: float = 90.0,
        subtitle_gap_split_sec: float = 12.0,
    ) -> None:
        if chunk_size < 40:
            raise ValueError("chunk_size must be >= 40")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be in [0, chunk_size)")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.subtitle_max_window_sec = subtitle_max_window_sec
        self.subtitle_gap_split_sec = subtitle_gap_split_sec

    def chunk_document(
        self,
        *,
        content: str | list[Any] | dict[str, Any],
        title: str,
        doc_id: str | None = None,
        bvid: str = "",
        url: str = "",
        source_type: SourceFormat = "auto",
    ) -> ChunkedDocument:
        """Parse input content, detect format if needed, and split into chunks."""
        resolved_bvid = bvid.strip()
        resolved_url = url.strip()
        parsed_payload: Any = content

        if isinstance(content, str):
            stripped = content.strip()
            if not stripped:
                raise ValueError("Document content is empty")
            if source_type in {"auto", "subtitle_json", "astrbot_cache"} and stripped[0] in {"[", "{"}:
                try:
                    parsed_payload = json.loads(stripped)
                except json.JSONDecodeError:
                    parsed_payload = content

        if isinstance(parsed_payload, dict) and not resolved_bvid:
            maybe_bvid = str(parsed_payload.get("bvid") or "").strip()
            if BVID_RE.fullmatch(maybe_bvid):
                resolved_bvid = maybe_bvid
        if isinstance(parsed_payload, dict) and not resolved_url:
            resolved_url = str(parsed_payload.get("url") or "").strip()
        if not resolved_url and resolved_bvid:
            resolved_url = f"https://www.bilibili.com/video/{resolved_bvid}"

        detected_type, segments, plain_text = self._resolve_source(parsed_payload, source_type)
        doc_hash = compute_doc_content_hash(content, detected_type)
        final_doc_id = derive_doc_id(
            doc_id=doc_id,
            bvid=resolved_bvid,
            url=resolved_url,
            title=title,
            doc_content_hash=doc_hash,
        )

        raw_chunks: list[tuple[str, float | None, float | None]]
        if segments is not None:
            raw_chunks = self._chunk_timestamped_segments(segments)
        elif plain_text is not None:
            raw_chunks = [
                (chunk_text, None, None)
                for chunk_text in self._chunk_markdown_or_text(plain_text, is_markdown=(detected_type == "markdown"))
            ]
        else:
            raise ValueError("Unable to extract non-empty text from document")

        records: list[ChunkRecord] = []
        for idx, (chunk_text, start_sec, end_sec) in enumerate(raw_chunks):
            clean = chunk_text.strip()
            if not clean:
                continue
            records.append(
                ChunkRecord(
                    chunk_id=f"{final_doc_id}#c{idx:04d}",
                    doc_id=final_doc_id,
                    bvid=resolved_bvid,
                    title=title.strip(),
                    url=resolved_url,
                    start_sec=round(start_sec, 2) if start_sec is not None else None,
                    end_sec=round(end_sec, 2) if end_sec is not None else None,
                    chunk_index=idx,
                    content=clean,
                    content_hash=sha256_text(clean),
                )
            )

        if not records:
            raise ValueError("Document produced zero non-empty chunks")

        return ChunkedDocument(
            doc_id=final_doc_id,
            bvid=resolved_bvid,
            title=title.strip(),
            url=resolved_url,
            source_type=detected_type,
            doc_content_hash=doc_hash,
            chunks=records,
        )

    def _resolve_source(
        self,
        payload: Any,
        source_type: SourceFormat,
    ) -> tuple[str, list[SubtitleSegment] | None, str | None]:
        if isinstance(payload, list):
            segs = _extract_subtitle_segments(payload)
            if segs is None:
                raise ValueError("Unsupported list payload: expected [start_sec, end_sec, content] or subtitle dicts")
            return "subtitle_json", segs, None

        if isinstance(payload, dict):
            if source_type == "subtitle_json":
                segs = _extract_subtitle_segments(payload)
                if segs is not None:
                    return "subtitle_json", segs, None
            segs, text = _extract_astrbot_cache(payload)
            if segs is not None:
                detected = "subtitle_json" if ("body" in payload or source_type == "subtitle_json") else "astrbot_cache"
                return detected, segs, None
            if text is not None:
                return "astrbot_cache", None, text
            raise ValueError("Unsupported dict payload: missing 'body', 'segments', or 'text'")

        if isinstance(payload, str):
            normalized = normalize_newlines(payload).strip()
            if source_type in {"auto", "subtitle_json"}:
                lines = [ln.strip() for ln in normalized.split("\n") if ln.strip()]
                inline = _try_parse_inline_timestamps(lines)
                if inline is not None and len(inline) >= 2:
                    return "subtitle_json", inline, None
            is_md = source_type == "markdown" or (
                source_type == "auto" and any(HEADING_RE.match(ln) for ln in normalized.splitlines())
            )
            return ("markdown" if is_md else "text"), None, normalized

        raise ValueError(f"Unsupported content type: {type(payload).__name__}")

    def _chunk_timestamped_segments(
        self, segments: list[SubtitleSegment]
    ) -> list[tuple[str, float | None, float | None]]:
        """Merge timed subtitle lines into semantic/time-window chunks with segment overlap."""
        # Pre-split any unusually long single utterance so chunk_size bound holds strictly.
        normalized_segs: list[SubtitleSegment] = []
        for seg in segments:
            if len(seg.content) <= self.chunk_size:
                normalized_segs.append(seg)
            else:
                pieces = self._split_long_block(seg.content)
                span = max(0.0, seg.end_sec - seg.start_sec)
                total_len = sum(len(p) for p in pieces) or 1
                cursor = seg.start_sec
                for piece in pieces:
                    piece_dur = span * (len(piece) / total_len)
                    normalized_segs.append(
                        SubtitleSegment(start_sec=cursor, end_sec=cursor + piece_dur, content=piece)
                    )
                    cursor += piece_dur

        chunks: list[tuple[str, float | None, float | None]] = []
        idx = 0
        n = len(normalized_segs)
        while idx < n:
            window: list[SubtitleSegment] = [normalized_segs[idx]]
            window_chars = len(normalized_segs[idx].content)
            window_start = normalized_segs[idx].start_sec

            j = idx + 1
            split_on_gap = False
            while j < n:
                nxt = normalized_segs[j]
                gap = nxt.start_sec - window[-1].end_sec
                if gap > self.subtitle_gap_split_sec:
                    split_on_gap = True
                    break
                if (nxt.end_sec - window_start) > self.subtitle_max_window_sec:
                    break
                projected = window_chars + 1 + len(nxt.content)
                if projected > self.chunk_size:
                    break
                window.append(nxt)
                window_chars = projected
                j += 1

            merged_text = " ".join(item.content for item in window)
            chunks.append((merged_text, window[0].start_sec, window[-1].end_sec))

            if j >= n:
                break

            if split_on_gap or self.chunk_overlap <= 0 or len(window) == 1:
                idx = j
            else:
                # Rewind by trailing segments fitting within chunk_overlap, always advancing >= 1 segment.
                overlap_chars = 0
                rewind = 0
                for back_seg in reversed(window[1:]):
                    add_len = len(back_seg.content) + (1 if overlap_chars > 0 else 0)
                    if overlap_chars + add_len > self.chunk_overlap and rewind > 0:
                        break
                    overlap_chars += add_len
                    rewind += 1
                    if overlap_chars >= self.chunk_overlap:
                        break
                idx = max(idx + 1, j - rewind)

        return chunks

    def _chunk_markdown_or_text(self, text: str, *, is_markdown: bool) -> list[str]:
        """Split Markdown by heading sections & paragraphs, then apply sliding sentence overlap."""
        sections = self._split_sections(text) if is_markdown else [("", text)]
        all_chunks: list[str] = []

        for heading, body in sections:
            paragraphs = [p.strip() for p in re.split(r"\n{2,}", body) if p.strip()]
            if not paragraphs and heading:
                all_chunks.append(heading)
                continue

            prefix = f"[{heading}] " if heading else ""
            effective_limit = max(60, self.chunk_size - len(prefix))

            # Flatten oversized paragraphs into bounded pieces first.
            units: list[str] = []
            for para in paragraphs:
                if len(para) <= effective_limit:
                    units.append(para)
                else:
                    units.extend(self._split_long_block(para, limit=effective_limit))

            section_chunks: list[str] = []
            current: list[str] = []
            current_len = 0
            for unit in units:
                joiner = 2 if current else 0
                if current and current_len + joiner + len(unit) > effective_limit:
                    section_chunks.append("\n\n".join(current))
                    overlap_tail = self._tail_overlap("\n\n".join(current), self.chunk_overlap)
                    if overlap_tail and len(overlap_tail) + 2 + len(unit) <= effective_limit:
                        current = [overlap_tail, unit]
                        current_len = len(overlap_tail) + 2 + len(unit)
                    else:
                        current = [unit]
                        current_len = len(unit)
                else:
                    current.append(unit)
                    current_len += joiner + len(unit)

            if current:
                section_chunks.append("\n\n".join(current))

            for chunk_body in section_chunks:
                all_chunks.append(f"{prefix}{chunk_body}" if prefix else chunk_body)

        return all_chunks

    @staticmethod
    def _split_sections(text: str) -> list[tuple[str, str]]:
        """Group Markdown text by active heading breadcrumb."""
        sections: list[tuple[str, str]] = []
        heading_stack: list[tuple[int, str]] = []
        buffer: list[str] = []

        def flush() -> None:
            body = "\n".join(buffer).strip()
            if body or heading_stack:
                breadcrumb = " > ".join(title for _, title in heading_stack)
                if body:
                    sections.append((breadcrumb, body))
            buffer.clear()

        for line in text.splitlines():
            m = HEADING_RE.match(line)
            if m:
                flush()
                level = len(m.group(1))
                title = m.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
            else:
                buffer.append(line)

        flush()
        return sections or [("", text)]

    def _split_long_block(self, text: str, *, limit: int | None = None) -> list[str]:
        """Split an oversized text block along sentence boundaries with character overlap."""
        max_len = limit or self.chunk_size
        overlap = min(self.chunk_overlap, max_len // 2)
        sentences = [s.strip() for s in SENTENCE_BOUNDARY_RE.split(text) if s.strip()]
        if not sentences:
            sentences = [text]

        pieces: list[str] = []
        current = ""
        for sent in sentences:
            if len(sent) > max_len:
                if current:
                    pieces.append(current)
                    current = ""
                pieces.extend(self._hard_slice(sent, max_len, overlap))
                continue
            sep = " " if current and not current.endswith(("\n", "。", "！", "？")) else ""
            if current and len(current) + len(sep) + len(sent) > max_len:
                pieces.append(current)
                tail = self._tail_overlap(current, overlap)
                if tail and len(tail) + len(sep) + len(sent) <= max_len:
                    current = f"{tail}{sep}{sent}"
                else:
                    current = sent
            else:
                current = f"{current}{sep}{sent}" if current else sent

        if current:
            pieces.append(current)
        return pieces

    @staticmethod
    def _hard_slice(text: str, max_len: int, overlap: int) -> list[str]:
        step = max(1, max_len - overlap)
        out: list[str] = []
        start = 0
        while start < len(text):
            end = min(len(text), start + max_len)
            out.append(text[start:end].strip())
            if end >= len(text):
                break
            start += step
        return [item for item in out if item]

    @staticmethod
    def _tail_overlap(text: str, overlap: int) -> str:
        if overlap <= 0:
            return ""
        if len(text) <= overlap:
            return text.strip()
        tail = text[-overlap:]
        # Prefer starting cleanly after whitespace or sentence boundary if close.
        boundary = re.search(r"[\s。！？；\n]", tail)
        if boundary and boundary.end() < len(tail) - 8:
            return tail[boundary.end():].strip()
        return tail.strip()
