"""64K-context token budgeting, water-filling compaction, and windowing."""

from __future__ import annotations

import math
import re
from typing import Callable

TokenCounter = Callable[[str], int]

_CMD_SPLIT_RE = re.compile(r"(?:^|\n)(?=\[CMD\s+\d+\])", re.MULTILINE)


def count_text_tokens(
    text: str,
    token_counter: TokenCounter | None = None,
    chars_per_token: float = 2.6,
) -> int:
    """Count tokens using an exact tokenizer if provided, else conservative char ratio."""
    if not text:
        return 0
    if token_counter is not None:
        return int(token_counter(text))
    return max(1, int(math.ceil(len(text) / max(1.0, chars_per_token))))


def _head_tail_compact(text: str, cap: int, label: str = "OUTPUT") -> str:
    """Compact `text` to at most `cap` chars using 60% head + 40% tail."""
    if len(text) <= cap:
        return text
    if cap <= 120:
        return text[:cap]
    marker_budget = 64
    usable = max(40, cap - marker_budget)
    head_len = int(usable * 0.60)
    tail_len = max(16, usable - head_len)
    omitted = len(text) - head_len - tail_len
    if omitted <= 0:
        return text
    return (
        text[:head_len]
        + f"\n... [{label} COMPACTED: {omitted} chars omitted] ...\n"
        + text[-tail_len:]
    )


def _split_cmd_blocks(transcript: str) -> tuple[str, list[tuple[str, str]]]:
    """Split `[CMD n]` transcript into `(preamble, [(cmd_head, cmd_output_tail), ...])`.

    `cmd_head` preserves the `[CMD n]` marker, command invocation, and first ~600 chars
    so the command itself is never truncated.
    """
    parts = [p for p in _CMD_SPLIT_RE.split(transcript) if p.strip()]
    if not parts:
        return "", []

    preamble = ""
    blocks = parts
    if not parts[0].lstrip().startswith("[CMD "):
        preamble = parts[0].strip()
        blocks = parts[1:]

    out: list[tuple[str, str]] = []
    for blk in blocks:
        blk = blk.strip()
        # Preserve command header + first line(s) up to ~600 chars untouched
        nl = blk.find("\n")
        if nl != -1 and nl < 600:
            # Also try to include the second line if it's short (e.g. Command: ...)
            split_pos = nl + 1
            nl2 = blk.find("\n", split_pos)
            if nl2 != -1 and nl2 <= 600:
                split_pos = nl2 + 1
            head = blk[:split_pos]
            tail = blk[split_pos:]
        elif len(blk) <= 600:
            head = blk
            tail = ""
        else:
            head = blk[:600]
            tail = blk[600:]
        out.append((head, tail))
    return preamble, out


def compact_transcript_waterfill(
    transcript: str,
    is_numbered: bool,
    max_tokens: int,
    token_counter: TokenCounter | None = None,
    chars_per_token: float = 2.6,
    min_tail_chars: int = 400,
) -> tuple[str, bool]:
    """Water-filling compaction: preserve commands and short outputs, compact only mega dumps."""
    text = (transcript or "").strip()
    if not text:
        return "", False
    if count_text_tokens(text, token_counter, chars_per_token) <= max_tokens:
        return text, False

    if is_numbered:
        preamble, blocks = _split_cmd_blocks(text)
        if blocks:
            max_tail = max((len(tail) for _, tail in blocks), default=0)
            if max_tail <= min_tail_chars:
                return text, False

            def _render_cmd(cap: int) -> str:
                rendered = []
                if preamble:
                    rendered.append(preamble)
                for head, tail in blocks:
                    comp_tail = _head_tail_compact(tail, cap, label="OUTPUT") if len(tail) > cap else tail
                    rendered.append(head + comp_tail)
                return "\n".join(rendered)

            lo = min_tail_chars
            hi = max_tail
            best: str | None = None
            while lo <= hi:
                mid = (lo + hi) // 2
                cand = _render_cmd(mid)
                if count_text_tokens(cand, token_counter, chars_per_token) <= max_tokens:
                    best = cand
                    lo = mid + 1
                else:
                    hi = mid - 1
            if best is not None:
                return best, True
            return _render_cmd(min_tail_chars), True

    # Unnumbered transcript: water-fill over paragraphs > 1200 chars
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if not paras:
        return text, False
    min_para_cap = max(min_tail_chars, 1200)
    max_para = max(len(p) for p in paras)
    if max_para <= min_para_cap:
        return text, False

    def _render_paras(cap: int) -> str:
        out_p = [
            _head_tail_compact(p, cap, label="SECTION") if len(p) > max(1200, cap) else p
            for p in paras
        ]
        return "\n\n".join(out_p)

    lo = min_para_cap
    hi = max_para
    best_p: str | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = _render_paras(mid)
        if count_text_tokens(cand, token_counter, chars_per_token) <= max_tokens:
            best_p = cand
            lo = mid + 1
        else:
            hi = mid - 1
    if best_p is not None:
        return best_p, True
    return _render_paras(min_para_cap), True


def chunk_transcript_by_budget(
    transcript: str,
    is_numbered: bool,
    max_tokens: int,
    context_mode: str = "window",
    overlap_cmds: int = 4,
    overlap_chars: int = 3000,
    token_counter: TokenCounter | None = None,
    chars_per_token: float = 2.6,
) -> list[str]:
    """Chunk or compact+chunk a transcript to fit within `max_tokens` per window."""
    text = (transcript or "").strip()
    if not text:
        return [""]

    if count_text_tokens(text, token_counter, chars_per_token) <= max_tokens:
        return [text]

    if context_mode == "compact_then_window":
        compacted, _ = compact_transcript_waterfill(
            text,
            is_numbered=is_numbered,
            max_tokens=max_tokens,
            token_counter=token_counter,
            chars_per_token=chars_per_token,
        )
        if count_text_tokens(compacted, token_counter, chars_per_token) <= max_tokens:
            return [compacted]
        # If commands alone exceed budget, window the compacted transcript cleanly
        text = compacted

    if is_numbered:
        blocks = [b.strip() for b in _CMD_SPLIT_RE.split(text) if b.strip()]
        if len(blocks) > 1:
            block_costs = [
                count_text_tokens(b + "\n", token_counter, chars_per_token) for b in blocks
            ]
            chunks: list[str] = []
            start = 0
            n = len(blocks)
            while start < n:
                acc = 0
                end = start
                while end < n:
                    cost = block_costs[end]
                    if end > start and acc + cost > max_tokens:
                        break
                    acc += cost
                    end += 1
                    if acc >= max_tokens:
                        break
                chunk_text = "\n".join(blocks[start:end])
                if count_text_tokens(chunk_text, token_counter, chars_per_token) > max_tokens and end == start + 1:
                    # Single mega command block: compact it to fit budget
                    chunk_text, _ = compact_transcript_waterfill(
                        chunk_text,
                        is_numbered=True,
                        max_tokens=max_tokens,
                        token_counter=token_counter,
                        chars_per_token=chars_per_token,
                    )
                chunks.append(chunk_text)
                if end >= n:
                    break
                start = max(start + 1, end - max(0, overlap_cmds))
            return chunks

    # Paragraph-aware token-budgeted windowing
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if len(paras) > 1:
        chunks = []
        buf: list[str] = []
        buf_tokens = 0
        for p in paras:
            p_toks = count_text_tokens(p + "\n\n", token_counter, chars_per_token)
            if p_toks > max_tokens:
                if buf:
                    chunks.append("\n\n".join(buf))
                    buf, buf_tokens = [], 0
                step_chars = max(2000, int((max_tokens * chars_per_token) * 0.85) - overlap_chars)
                win_chars = max(3000, int(max_tokens * chars_per_token * 0.90))
                for i in range(0, len(p), step_chars):
                    chunks.append(p[i : i + win_chars])
                continue
            if buf and buf_tokens + p_toks > max_tokens:
                chunks.append("\n\n".join(buf))
                carry: list[str] = []
                carry_chars = 0
                for prev in reversed(buf):
                    if carry_chars + len(prev) + 2 > overlap_chars:
                        break
                    carry.insert(0, prev)
                    carry_chars += len(prev) + 2
                buf = [*carry, p]
                buf_tokens = count_text_tokens("\n\n".join(buf), token_counter, chars_per_token)
            else:
                buf.append(p)
                buf_tokens += p_toks
        if buf:
            chunks.append("\n\n".join(buf))
        if chunks:
            return chunks

    win_chars = max(3000, int(max_tokens * chars_per_token * 0.90))
    step_chars = max(1500, win_chars - overlap_chars)
    return [text[i : i + win_chars] for i in range(0, len(text), step_chars)]
