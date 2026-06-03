"""
Chunker — Converts extracted PDF content into retrieval-ready chunks.

Upgraded from simple token-count splitting to:
  - Structure-aware chunking (headings, sections, lists, paragraphs)
  - Semantic boundary detection (never split mid-heading or mid-list)
  - Parent-child chunking (small retrieval chunks + larger context windows)
  - Rich metadata per chunk (section title, position, type)

v2: Added content_hash for idempotent ingestion, table_json for structured
    table data, and ocr_source flag per chunk.
"""

import re
import hashlib
import logging
from config import CHUNK_SIZE, CHUNK_OVERLAP, PARENT_CHUNK_SIZE, CHILD_CHUNK_SIZE, TABLE_SUMMARY_ENABLED

logger = logging.getLogger(__name__)


def _approximate_tokens(text):
    """Rough token count — ~4 chars per token for English text."""
    return len(text) // 4


# ── Structure Detection ──────────────────────────────────────

def _detect_section_title(text):
    """
    Extract the section title from a text block, if present.
    Looks for markdown headings, numbered sections, or ALL-CAPS titles.
    """
    lines = text.strip().split('\n')
    if not lines:
        return ""

    first_line = lines[0].strip()

    # Markdown headings: # Title, ## Title, ### Title
    md_match = re.match(r'^(#{1,4})\s+(.+)$', first_line)
    if md_match:
        return md_match.group(2).strip()

    # Numbered sections: 1. Title, 1.2 Title, 1.2.3 Title
    num_match = re.match(r'^(\d+\.?\d*\.?\d*)\s+([A-Z].*)', first_line)
    if num_match:
        return num_match.group(2).strip()

    # ALL-CAPS title (at least 3 words, all uppercase)
    words = first_line.split()
    if len(words) >= 2 and all(w.isupper() or not w.isalpha() for w in words):
        if len(first_line) < 100:  # Avoid false positives on long lines
            return first_line

    return ""


def _classify_block(text):
    """
    Classify a text block by type.
    Returns: 'heading', 'list', 'table', 'text'
    """
    stripped = text.strip()
    if not stripped:
        return "text"

    first_line = stripped.split('\n')[0].strip()

    # Heading
    if re.match(r'^#{1,4}\s+', first_line):
        return "heading"

    # List (bullet or numbered)
    lines = stripped.split('\n')
    list_lines = sum(1 for l in lines if re.match(r'^\s*([-*•]|\d+[.)]\s)', l.strip()))
    if list_lines > len(lines) * 0.5 and list_lines >= 2:
        return "list"

    return "text"


def _split_into_structural_blocks(text):
    """
    Split text into structural blocks that respect document structure.

    Splits on:
    - Markdown headings
    - Double newlines (paragraph breaks)
    - Section numbers

    Never splits inside a list or mid-sentence within a heading.
    """
    if not text or not text.strip():
        return []

    blocks = []
    current_block = []
    current_heading = ""

    # Split into lines for processing
    lines = text.split('\n')
    i = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Detect heading — starts a new block
        is_heading = bool(re.match(r'^#{1,4}\s+', stripped))
        is_numbered_section = bool(re.match(r'^\d+\.?\d*\.?\d*\s+[A-Z]', stripped))

        if is_heading or is_numbered_section:
            # Flush current block
            if current_block:
                block_text = '\n'.join(current_block).strip()
                if block_text:
                    blocks.append({
                        "text": block_text,
                        "section_title": current_heading,
                        "type": _classify_block(block_text),
                    })
                current_block = []

            current_heading = stripped.lstrip('#').strip()
            current_block.append(line)

        elif stripped == '' and current_block:
            # Check if this is a paragraph break (double newline effect)
            # Look ahead to see if next non-empty line is a new section
            next_content_idx = i + 1
            while next_content_idx < len(lines) and lines[next_content_idx].strip() == '':
                next_content_idx += 1

            if next_content_idx < len(lines):
                next_line = lines[next_content_idx].strip()
                is_next_heading = bool(re.match(r'^#{1,4}\s+', next_line))
                is_next_section = bool(re.match(r'^\d+\.?\d*\.?\d*\s+[A-Z]', next_line))

                if is_next_heading or is_next_section:
                    # Flush before new section
                    block_text = '\n'.join(current_block).strip()
                    if block_text:
                        blocks.append({
                            "text": block_text,
                            "section_title": current_heading,
                            "type": _classify_block(block_text),
                        })
                    current_block = []
                else:
                    # Just a paragraph break — keep accumulating but mark it
                    current_block.append(line)
            else:
                current_block.append(line)
        else:
            current_block.append(line)

        i += 1

    # Flush final block
    if current_block:
        block_text = '\n'.join(current_block).strip()
        if block_text:
            blocks.append({
                "text": block_text,
                "section_title": current_heading,
                "type": _classify_block(block_text),
            })

    return blocks


# ── Chunking with Structure Awareness ────────────────────────

def _split_text_into_chunks(text, max_tokens=CHUNK_SIZE, overlap_tokens=CHUNK_OVERLAP):
    """
    Split text into chunks respecting structural boundaries.

    Uses structural blocks as primary split points, then falls back to
    paragraph and sentence boundaries for oversized blocks.
    """
    if not text or not text.strip():
        return []

    # First, split into structural blocks
    blocks = _split_into_structural_blocks(text)

    if not blocks:
        # Fallback: split into paragraphs
        paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
        blocks = [{"text": p, "section_title": "", "type": "text"} for p in paragraphs]

    if not blocks:
        return []

    chunks = []
    current_parts = []
    current_tokens = 0
    current_section = ""

    for block in blocks:
        block_text = block["text"]
        block_tokens = _approximate_tokens(block_text)
        section = block.get("section_title", "") or current_section

        # If a single block exceeds max_tokens, split by sentences
        if block_tokens > max_tokens:
            # Flush current chunk first
            if current_parts:
                chunks.append({
                    "text": "\n\n".join(current_parts),
                    "section_title": current_section,
                })
                current_parts = []
                current_tokens = 0

            # Split oversized block by sentences
            sentences = re.split(r'(?<=[.!?])\s+', block_text)
            sent_chunk = []
            sent_tokens = 0

            for sent in sentences:
                sent_tok = _approximate_tokens(sent)
                if sent_tokens + sent_tok > max_tokens and sent_chunk:
                    chunks.append({
                        "text": " ".join(sent_chunk),
                        "section_title": section,
                    })
                    # Keep overlap
                    overlap_sents = sent_chunk[-2:] if len(sent_chunk) >= 2 else sent_chunk[-1:]
                    overlap_text = " ".join(overlap_sents)
                    sent_chunk = [overlap_text] if _approximate_tokens(overlap_text) <= overlap_tokens * 3 else []
                    sent_tokens = _approximate_tokens(" ".join(sent_chunk))

                sent_chunk.append(sent)
                sent_tokens += sent_tok

            if sent_chunk:
                chunks.append({
                    "text": " ".join(sent_chunk),
                    "section_title": section,
                })

            current_section = section
            continue

        # Check if adding this block exceeds the limit
        if current_tokens + block_tokens > max_tokens and current_parts:
            chunks.append({
                "text": "\n\n".join(current_parts),
                "section_title": current_section,
            })

            # Create overlap: keep the last part if small enough
            last_part = current_parts[-1]
            last_tokens = _approximate_tokens(last_part)

            if last_tokens <= overlap_tokens * 2:
                current_parts = [last_part]
                current_tokens = last_tokens
            else:
                current_parts = []
                current_tokens = 0

        current_parts.append(block_text)
        current_tokens += block_tokens
        current_section = section

    # Flush final chunk
    if current_parts:
        chunks.append({
            "text": "\n\n".join(current_parts),
            "section_title": current_section,
        })

    return chunks


# ── Parent-Child Chunk Building ──────────────────────────────

def _build_parent_chunks(child_chunks, max_parent_tokens=PARENT_CHUNK_SIZE):
    """
    Group child chunks into larger parent chunks for context expansion.

    Each child chunk gets a 'parent_content' field containing the parent's
    full text, which provides broader context during LLM generation.
    """
    if not child_chunks:
        return child_chunks

    # Group consecutive chunks from the same page into parents
    parents = []
    current_parent_parts = []
    current_parent_tokens = 0
    current_parent_children = []

    for chunk in child_chunks:
        chunk_tokens = _approximate_tokens(chunk["content"])

        if current_parent_tokens + chunk_tokens > max_parent_tokens and current_parent_parts:
            # Finalize current parent
            parent_text = "\n\n---\n\n".join(current_parent_parts)
            for child in current_parent_children:
                child["parent_content"] = parent_text
            parents.extend(current_parent_children)

            current_parent_parts = []
            current_parent_tokens = 0
            current_parent_children = []

        current_parent_parts.append(chunk["content"])
        current_parent_tokens += chunk_tokens
        current_parent_children.append(chunk)

    # Flush final parent
    if current_parent_parts:
        parent_text = "\n\n---\n\n".join(current_parent_parts)
        for child in current_parent_children:
            # Only overwrite parent_content if the chunk doesn't already have one
            # (topic-aware chunks pre-fill it with their section text)
            if not child.get("parent_content"):
                child["parent_content"] = parent_text
        parents.extend(current_parent_children)

    return parents


# ═══════════════════════════════════════════════════════════════
# TOPIC-AWARE CHUNKING PIPELINE (new)
# ═══════════════════════════════════════════════════════════════

_H1_RATIO = 1.40
_H2_RATIO = 1.20
_H3_BOLD_MAX_WORDS = 12


def _detect_heading_level(block, body_font_size=12.0):
    """Detect whether a block is a heading. Returns level 1-4 or None."""
    text = block.get("text", "").strip()
    if not text or len(text) > 200:
        return None

    # Markdown style
    md = re.match(r'^(#{1,4})\s+(.+)$', text)
    if md:
        return len(md.group(1))

    # Numbered section (e.g. "4.1 Revenue" or "1.2.3 Detail")
    nm = re.match(r'^(\d+)\.?(\d*)\.?(\d*)\s+[A-Z]', text)
    if nm:
        depth = sum(1 for g in [nm.group(1), nm.group(2), nm.group(3)] if g)
        return min(depth, 4)

    # ALL CAPS title
    words = text.split()
    if (2 <= len(words) <= 10 and len(text) <= 80
            and all(w.isupper() or not w.isalpha() for w in words)):
        return 1

    # Font size based
    fs = block.get("font_size", body_font_size)
    if fs >= body_font_size * _H1_RATIO:
        return 1
    if fs >= body_font_size * _H2_RATIO:
        return 2

    # Bold, short, no trailing period
    if (block.get("is_bold") and len(words) <= _H3_BOLD_MAX_WORDS
            and not text.endswith('.')):
        return 3

    return None


def _build_topic_hierarchy(pages):
    """
    Walk all page blocks and reconstruct a flat list of topic sections.

    Returns list of section dicts:
    {level, title, page_range, hierarchy, paragraphs, ocr_blocks, tables}

    Falls back gracefully when pages have no 'blocks' field.
    """
    all_blocks = []
    for page in pages:
        page_num = page["page_number"]
        blocks = page.get("blocks")

        if blocks:
            for blk in blocks:
                b = dict(blk)
                b["page_num"] = page_num
                all_blocks.append(b)
        else:
            text = page.get("text", "").strip()
            if text:
                all_blocks.append({
                    "type": "text", "text": text, "page_num": page_num,
                    "font_size": 12.0, "is_bold": False,
                    "bbox": [0, 0, 595, 842], "source": "native",
                })

        for tbl in page.get("tables", []):
            all_blocks.append({
                "type": "table_data", "text": tbl.get("markdown", ""),
                "table_data": tbl, "page_num": page_num,
                "font_size": 10.0, "is_bold": False,
                "bbox": [0, 0, 595, 842], "source": "pdfplumber",
            })

    if not all_blocks:
        return []

    # Estimate body font size (median of text blocks)
    fss = [b["font_size"] for b in all_blocks
           if b.get("type") in ("text", "image_ocr") and b.get("font_size")]
    body_fs = sorted(fss)[len(fss) // 2] if fss else 12.0

    def _get_hierarchy(stack, current_title):
        return [h[1] for h in stack] + [current_title]

    heading_stack = []
    sections = []
    current = {
        "level": 0, "title": "Document Root",
        "page_range": [1, 1], "hierarchy": ["Document Root"],
        "paragraphs": [], "ocr_blocks": [], "tables": [],
    }

    for blk in all_blocks:
        btype   = blk.get("type", "text")
        page_num = blk.get("page_num", 1)

        if btype == "table_data":
            tbl = dict(blk["table_data"])
            tbl["page_num"] = page_num
            current["tables"].append(tbl)
            current["page_range"][1] = page_num
            continue

        text = blk.get("text", "").strip()
        if not text:
            continue

        lvl = _detect_heading_level(blk, body_fs) if btype == "text" else None

        if lvl is not None:
            if current["paragraphs"] or current["tables"] or current["ocr_blocks"]:
                current["page_range"][1] = page_num
                sections.append(current)
            while heading_stack and heading_stack[-1][0] >= lvl:
                heading_stack.pop()
            heading_stack.append((lvl, text))
            current = {
                "level": lvl, "title": text,
                "page_range": [page_num, page_num],
                "hierarchy": _get_hierarchy(heading_stack[:-1], text),
                "paragraphs": [], "ocr_blocks": [], "tables": [],
            }
        else:
            current["page_range"][1] = page_num
            if btype == "image_ocr":
                current["ocr_blocks"].append(text)
            else:
                current["paragraphs"].append(text)

    if current["paragraphs"] or current["tables"] or current["ocr_blocks"]:
        sections.append(current)

    return sections


def _generate_table_summary(table, section_title="", page_num=None):
    """Template-based semantic summary for a table (no LLM call)."""
    headers   = table.get("headers", [])
    json_rows = table.get("json_rows") or []
    row_count = table.get("row_count", len(json_rows))

    parts = []
    ctx = f"Table in '{section_title}'" if section_title else "Table"
    if page_num:
        ctx += f" (page {page_num})"
    parts.append(ctx)
    if headers:
        parts.append(f"Columns: {', '.join(headers)}")
    parts.append(f"Rows: {row_count}")

    # Trend sentence for the first numeric column
    if json_rows and len(json_rows) >= 2:
        for col in headers:
            vals = []
            for row in json_rows:
                cleaned = re.sub(r'[,$%\s]', '', str(row.get(col, "")))
                try:
                    vals.append(float(cleaned))
                except (ValueError, TypeError):
                    pass
            if len(vals) >= 2:
                direction = "increased" if vals[-1] > vals[0] else "decreased"
                parts.append(
                    f"{col} {direction} from "
                    f"{json_rows[0].get(col, '')} to {json_rows[-1].get(col, '')}"
                )
                break

    if json_rows:
        sample = ", ".join(f"{k}: {v}" for k, v in list(json_rows[0].items())[:3])
        parts.append(f"Sample: {sample}")

    return ". ".join(parts) + "."


def _topic_chunk_section(section, document_id, chunk_index_start):
    """
    Produce DB-ready chunk dicts for one topic section (topic-first strategy).

    Text: parent_text = full section, child chunks = CHILD_CHUNK_SIZE splits.
    Tables: one chunk each; content = semantic summary; table_json = rows.

    Returns: (list_of_chunks, next_chunk_index)
    """
    chunks = []
    idx    = chunk_index_start

    title     = section.get("title", "")
    level     = section.get("level", 0)
    page_num  = section.get("page_range", [1, 1])[0]
    hierarchy = section.get("hierarchy", [title])

    # Build parent text
    parent_parts = []
    if title and level > 0:
        parent_parts.append(f"## {title}")
    for para in section.get("paragraphs", []):
        if para.strip():
            parent_parts.append(para.strip())
    for ocr in section.get("ocr_blocks", []):
        if ocr.strip():
            parent_parts.append(f"[OCR] {ocr.strip()}")

    parent_text = "\n\n".join(parent_parts)

    # Text child chunks
    if parent_parts:
        child_pieces = _split_text_into_chunks(
            parent_text, max_tokens=CHILD_CHUNK_SIZE, overlap_tokens=30
        )
        for piece in child_pieces:
            child_text = (
                piece["text"].strip() if isinstance(piece, dict) else piece.strip()
            )
            if not child_text:
                continue
            block_type   = "ocr_block" if child_text.startswith("[OCR]") else "paragraph"
            content_hash = hashlib.sha256(child_text.encode()).hexdigest()[:16]
            chunks.append({
                "document_id":    document_id,
                "content":        child_text,
                "chunk_type":     "text",
                "page_number":    page_num,
                "chunk_index":    idx,
                "section_title":  title,
                "parent_content": parent_text,
                "content_hash":   content_hash,
                "table_json":     None,
                "ocr_source":     block_type == "ocr_block",
                "metadata": {
                    "source_page":       page_num,
                    "chunk_id":          idx,
                    "section_hierarchy": hierarchy,
                    "block_type":        block_type,
                    "topic_level":       level,
                },
            })
            idx += 1

    # Table chunks
    for tbl in section.get("tables", []):
        tbl_page  = tbl.get("page_num", page_num)
        headers   = tbl.get("headers", [])
        json_rows = tbl.get("json_rows") or []

        summary = (
            _generate_table_summary(tbl, title, tbl_page)
            if TABLE_SUMMARY_ENABLED
            else f"Table in '{title}' (page {tbl_page})."
        )
        table_content = (
            f"[TABLE \u2014 {title}]\n{summary}\n\n"
            f"Columns: {', '.join(headers)}\n"
            f"{tbl.get('markdown', '')}\n[END TABLE]"
        )
        content_hash = hashlib.sha256(table_content.encode()).hexdigest()[:16]
        chunks.append({
            "document_id":    document_id,
            "content":        table_content,
            "chunk_type":     "table",
            "page_number":    tbl_page,
            "chunk_index":    idx,
            "section_title":  title,
            "parent_content": parent_text,
            "content_hash":   content_hash,
            "table_json":     json_rows if json_rows else None,
            "ocr_source":     False,
            "metadata": {
                "source_page":       tbl_page,
                "chunk_id":          idx,
                "section_hierarchy": hierarchy,
                "block_type":        "table_summary",
                "topic_level":       level,
                "table_headers":     headers,
                "table_row_count":   tbl.get("row_count", len(json_rows)),
            },
        })
        idx += 1

    return chunks, idx


def _create_chunks_topic_aware(document_id, processed_pdf):

    """
    New path: topic-hierarchy-first chunking.
    Called when processed_pdf pages include the 'blocks' field from the
    upgraded pdf_processor.
    """
    pages    = processed_pdf.get("pages", [])
    sections = _build_topic_hierarchy(pages)

    if not sections:
        # Edge case: no content at all → fall back to legacy
        logger.warning("Topic hierarchy produced 0 sections — falling back to legacy chunker")
        return _create_chunks_legacy(document_id, processed_pdf)

    all_chunks = []
    chunk_index = 0

    for section in sections:
        new_chunks, chunk_index = _topic_chunk_section(section, document_id, chunk_index)
        all_chunks.extend(new_chunks)

    # Parent-child pass is already handled inside _topic_chunk_section
    # (parent_content is set per section). We still run _build_parent_chunks
    # as a safety net so any oversized parent windows get re-grouped correctly.
    all_chunks = _build_parent_chunks(all_chunks)

    text_chunks  = sum(1 for c in all_chunks if c["chunk_type"] == "text")
    table_chunks = sum(1 for c in all_chunks if c["chunk_type"] == "table")
    logger.info(
        f"[topic-aware] Created {len(all_chunks)} chunks "
        f"({text_chunks} text, {table_chunks} table) "
        f"across {len(sections)} sections"
    )
    return all_chunks


def _create_chunks_legacy(document_id, processed_pdf):
    """
    Original chunking path — unchanged. Used when 'blocks' field is absent
    (e.g., old cached processed_pdf data) or as an explicit fallback.
    Delegates to the body of create_chunks() which runs the legacy pipeline.
    """
    all_chunks = []
    chunk_index = 0

    for page in processed_pdf["pages"]:
        page_num   = page["page_number"]
        is_scanned = page.get("is_scanned", False)

        if page["text"] and page["text"].strip():
            text_pieces = _split_text_into_chunks(page["text"])
            for piece in text_pieces:
                text_content  = piece["text"].strip() if isinstance(piece, dict) else piece.strip()
                section_title = piece.get("section_title", "") if isinstance(piece, dict) else ""
                if text_content:
                    content_hash = hashlib.sha256(text_content.encode()).hexdigest()[:16]
                    all_chunks.append({
                        "document_id": document_id, "content": text_content,
                        "chunk_type": "text", "page_number": page_num,
                        "chunk_index": chunk_index, "section_title": section_title,
                        "parent_content": "", "content_hash": content_hash,
                        "table_json": None, "ocr_source": is_scanned,
                        "metadata": {"source_page": page_num, "chunk_id": chunk_index},
                    })
                    chunk_index += 1

        for table in page["tables"]:
            headers  = table.get("headers", [])
            json_rows = table.get("json_rows", [])
            table_content = (
                f"[TABLE on page {page_num}]\n"
                f"Columns: {', '.join(headers)}\n"
                f"Rows: {table.get('row_count', 0)}\n\n"
                f"{table['markdown']}\n[END TABLE]"
            )
            content_hash = hashlib.sha256(table_content.encode()).hexdigest()[:16]
            all_chunks.append({
                "document_id": document_id, "content": table_content,
                "chunk_type": "table", "page_number": page_num,
                "chunk_index": chunk_index, "section_title": "",
                "parent_content": "", "content_hash": content_hash,
                "table_json": json_rows if json_rows else None,
                "ocr_source": is_scanned,
                "metadata": {
                    "headers": headers, "row_count": table.get("row_count", 0),
                    "col_count": table.get("col_count", 0),
                    "source_page": page_num, "chunk_id": chunk_index,
                },
            })
            chunk_index += 1

    all_chunks = _build_parent_chunks(all_chunks)
    logger.info(
        f"[legacy] Created {len(all_chunks)} chunks "
        f"({sum(1 for c in all_chunks if c['chunk_type'] == 'text')} text, "
        f"{sum(1 for c in all_chunks if c['chunk_type'] == 'table')} table)"
    )
    return all_chunks


# ── Main Entry Point ─────────────────────────────────────
def create_chunks(document_id, processed_pdf):
    """
    Convert processed PDF output into database-ready chunks.

    Dispatches to the topic-aware pipeline when the processed_pdf contains
    block-level layout data (new pdf_processor output), otherwise falls back
    to the original structure-aware chunker for full backward compatibility.

    Args:
        document_id: ID of the document in the database.
        processed_pdf: Output from pdf_processor.process_pdf().

    Returns:
        List of chunk dicts ready for db.insert_chunks().
    """
    pages = processed_pdf.get("pages", [])
    has_blocks = any(page.get("blocks") for page in pages)

    if has_blocks:
        logger.info("Using topic-aware chunker (block layout data available)")
        return _create_chunks_topic_aware(document_id, processed_pdf)
    else:
        logger.info("Using legacy chunker (no block layout data)")
        return _create_chunks_legacy(document_id, processed_pdf)

