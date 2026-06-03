"""
PDF Processor — Extracts text and tables from PDF files.

Uses a dual-engine approach:
  - PyMuPDF (fitz) for fast, accurate text block extraction
  - pdfplumber for table detection and extraction
  - Camelot as fallback for lattice-style tables (requires Ghostscript)
  - Gemma 3 4B (via OpenRouter) for scanned (image-based) PDF pages

v2 upgrades:
  - File hashing for idempotent ingestion
  - Structured JSON rows alongside markdown tables
  - OCR cache support (run OCR once, reuse permanently)
  - is_scanned flag per page

v3 upgrades:
  - ocr_all_pages flag: when True, OCR runs on EVERY page regardless of
    native text quality. Both native_text and ocr_text are returned per
    page so the caller can reconcile them.
  - Returns ocr_text and native_text separately in each page dict.

v4 upgrades:
  - EasyOCR replaced with Gemma 3 4B vision model via OpenRouter.
    Anti-hallucination prompt + repetition detector prevent model
    from generating fake content on dense/table-heavy pages.
"""
import fitz  # PyMuPDF
import pdfplumber
import base64
import hashlib
import io
import logging
import re
import os
import time

import requests
from PIL import Image

import config

logger = logging.getLogger(__name__)

# Try importing camelot — it's optional (requires Ghostscript)
try:
    import camelot
    CAMELOT_AVAILABLE = True
except (ImportError, OSError):
    CAMELOT_AVAILABLE = False
    logger.info("Camelot not available — using pdfplumber only for native tables")


# ── Gemma VLM OCR ─────────────────────────────────────────────────────────────

_OCR_PROMPT = (
    "You are a precise OCR engine. Your ONLY job is to transcribe text EXACTLY as it appears in the image.\n\n"
    "STRICT RULES:\n"
    "1. Copy text word-for-word from the image. Do NOT paraphrase, summarise, or interpret.\n"
    "2. STOP transcribing when you reach the end of the visible text. Do NOT continue beyond what is visible.\n"
    "3. NEVER invent, generate, or extrapolate content. If a word is unclear, write [unclear].\n"
    "4. NEVER repeat a sentence or paragraph pattern. If you notice yourself repeating, STOP immediately.\n"
    "5. Preserve exact paragraph numbers, spacing, and formatting as seen.\n"
    "6. Output ONLY the transcribed text — no commentary, no explanation."
)


def _prepare_page_image(fitz_page) -> str:
    """
    Render a fitz page to a JPEG data URI at the configured max resolution.
    Using JPEG keeps the payload small enough for all OpenRouter endpoints.
    """
    # Render at 150 DPI (sufficient for OCR, keeps payload small)
    pix = fitz_page.get_pixmap(dpi=150)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    max_px = config.OCR_MAX_IMAGE_PX
    if max(img.width, img.height) > max_px:
        scale = max_px / max(img.width, img.height)
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{b64}"


def _detect_repetition(text: str) -> str:
    """
    Detect and truncate repetitive patterns that indicate hallucination.
    Returns the cleaned text.
    """
    lines = text.splitlines()
    for window in (3, 2, 1):
        for i in range(len(lines) - window * 2):
            block = "\n".join(lines[i:i + window]).strip()
            if not block or len(block) < 10:
                continue
            rest = "\n".join(lines[i + window: i + window * 4])
            if block in rest:
                truncated = "\n".join(lines[:i + window])
                logger.warning("OCR repetition detected — truncating hallucinated content")
                return truncated.strip()
    return text


# Kept for backwards-compatibility with any callers that check for a reader object
def get_ocr_reader():
    """No-op shim — OCR is now handled by Gemma VLM via OpenRouter."""
    return True  # truthy so callers don't skip OCR


OCR_READER = True  # module-level shim



def compute_file_hash(filepath):
    """Compute SHA-256 hash of file contents for idempotent ingestion."""
    sha256 = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for block in iter(lambda: f.read(8192), b''):
            sha256.update(block)
    return sha256.hexdigest()


def _build_json_rows(headers, table_data):
    """Build structured list-of-dicts from table headers and data rows."""
    json_rows = []
    if not headers or len(table_data) < 2:
        return json_rows
    for row in table_data[1:]:
        row_dict = {}
        for h, v in zip(headers, row):
            key = str(h).strip() if h else ""
            val = str(v).strip() if v is not None else ""
            if key:
                row_dict[key] = val
        if row_dict:
            json_rows.append(row_dict)
    return json_rows


def _table_to_markdown(table_data):
    """
    Convert a 2D list (table rows) to a Markdown table string.

    Handles None values, strips whitespace, and creates proper alignment.
    """
    if not table_data or len(table_data) < 1:
        return ""

    # Clean cell values
    cleaned = []
    for row in table_data:
        cleaned_row = []
        for cell in row:
            val = str(cell).strip() if cell is not None else ""
            # Replace pipe characters that would break markdown table
            val = val.replace("|", "\\|")
            # Collapse multi-line cell values into single line
            val = re.sub(r'\s*\n\s*', ' ', val)
            cleaned_row.append(val)
        cleaned.append(cleaned_row)

    if not cleaned:
        return ""

    # Normalize column count (pad shorter rows)
    max_cols = max(len(row) for row in cleaned)
    for row in cleaned:
        while len(row) < max_cols:
            row.append("")

    # Build markdown table
    headers = cleaned[0]
    separator = ["-" * max(3, len(h)) for h in headers]
    data_rows = cleaned[1:] if len(cleaned) > 1 else []

    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(separator) + " |")
    for row in data_rows:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def _extract_tables_pdfplumber(page):
    """Extract tables from a pdfplumber page object."""
    tables = []
    try:
        raw_tables = page.extract_tables(
            table_settings={
                "vertical_strategy": "lines_strict",
                "horizontal_strategy": "lines_strict",
            }
        )

        # If strict mode finds nothing, try with text strategy
        if not raw_tables:
            raw_tables = page.extract_tables(
                table_settings={
                    "vertical_strategy": "text",
                    "horizontal_strategy": "text",
                    "min_words_vertical": 2,
                    "min_words_horizontal": 2,
                }
            )

        for table_data in raw_tables:
            if not table_data or len(table_data) < 2:
                continue

            md = _table_to_markdown(table_data)
            if md.strip():
                # Extract headers for metadata
                headers = [
                    str(c).strip() for c in table_data[0]
                    if c is not None and str(c).strip()
                ]
                json_rows = _build_json_rows(headers, table_data)
                tables.append({
                    "markdown": md,
                    "headers": headers,
                    "row_count": len(table_data) - 1,
                    "col_count": len(table_data[0]) if table_data else 0,
                    "json_rows": json_rows,
                })

    except Exception as e:
        logger.warning(f"pdfplumber table extraction failed: {e}")

    return tables


def _extract_tables_camelot(pdf_path, page_number):
    """Extract tables using Camelot (requires Ghostscript). Page is 1-indexed."""
    tables = []
    if not CAMELOT_AVAILABLE:
        return tables

    try:
        # Try lattice mode first (for bordered tables)
        camelot_tables = camelot.read_pdf(
            pdf_path,
            pages=str(page_number),
            flavor="lattice",
            suppress_stdout=True,
        )

        # If lattice finds nothing, try stream mode
        if len(camelot_tables) == 0:
            camelot_tables = camelot.read_pdf(
                pdf_path,
                pages=str(page_number),
                flavor="stream",
                suppress_stdout=True,
            )

        for ct in camelot_tables:
            if ct.accuracy < 50:
                continue
            df = ct.df
            table_data = [df.columns.tolist()] + df.values.tolist()
            md = _table_to_markdown(table_data)
            if md.strip():
                headers = [str(c).strip() for c in df.columns if str(c).strip()]
                json_rows = _build_json_rows(headers, table_data)
                tables.append({
                    "markdown": md,
                    "headers": headers,
                    "row_count": len(df),
                    "col_count": len(df.columns),
                    "json_rows": json_rows,
                })

    except Exception as e:
        logger.debug(f"Camelot extraction failed on page {page_number}: {e}")

    return tables


def _get_table_bboxes(page):
    """Get bounding boxes of detected tables to exclude from text extraction."""
    bboxes = []
    try:
        tables = page.find_tables(
            table_settings={
                "vertical_strategy": "lines_strict",
                "horizontal_strategy": "lines_strict",
            }
        )
        if not tables:
            tables = page.find_tables(
                table_settings={
                    "vertical_strategy": "text",
                    "horizontal_strategy": "text",
                    "min_words_vertical": 2,
                    "min_words_horizontal": 2,
                }
            )
        for t in tables:
            bboxes.append(t.bbox)
    except Exception:
        pass
    return bboxes


def _extract_text_excluding_tables(fitz_page, plumber_page):
    """
    Extract text from a native PDF page, excluding regions occupied by tables.
    """
    table_bboxes = _get_table_bboxes(plumber_page)

    if not table_bboxes:
        return fitz_page.get_text("text").strip()

    blocks = fitz_page.get_text("blocks") 
    text_parts = []

    for block in blocks:
        if block[6] != 0:  # 0 = text
            continue

        bx0, by0, bx1, by1 = block[:4]
        block_text = block[4].strip()

        if not block_text:
            continue

        is_in_table = False
        for (tx0, ty0, tx1, ty1) in table_bboxes:
            overlap_x = bx0 < tx1 and bx1 > tx0
            overlap_y = by0 < ty1 and by1 > ty0
            if overlap_x and overlap_y:
                is_in_table = True
                break

        if not is_in_table:
            text_parts.append(block_text)

    return "\n\n".join(text_parts)


def _extract_tables_ocr(pdf_path, page_num):
    """Extract tables from a scanned PDF page using img2table + EasyOCR."""
    tables = []
    try:
        from img2table.document import PDF as Img2TablePDF
        from img2table.ocr import EasyOCR
        
        ocr = EasyOCR(lang=['en'])
        doc = Img2TablePDF(pdf_path, pages=[page_num - 1]) # img2table uses 0-indexed pages
        
        extracted = doc.extract_tables(ocr=ocr, implicit_rows=False, borderless_tables=False, min_confidence=50)
        
        page_tables = extracted.get(page_num - 1, [])
        for t in page_tables:
            if t.df.empty:
                continue
                
            table_data = [t.df.columns.tolist()] + t.df.values.tolist()
            md = _table_to_markdown(table_data)
            
            if md.strip():
                headers = [str(c).strip() for c in t.df.columns if str(c).strip()]
                json_rows = _build_json_rows(headers, table_data)
                tables.append({
                    "markdown": md,
                    "headers": headers,
                    "row_count": len(t.df),
                    "col_count": len(t.df.columns),
                    "json_rows": json_rows,
                    "bbox": (t.bbox.x1, t.bbox.y1, t.bbox.x2, t.bbox.y2)
                })
    except Exception as e:
        logger.warning(f"img2table OCR extraction failed on page {page_num}: {e}")
        
    return tables


def _extract_text_ocr(fitz_page, table_bboxes=None) -> str:
    """
    Extract text from a scanned page using Gemma 3 4B vision via OpenRouter.
    table_bboxes parameter is kept for API compatibility but is unused
    (the VLM handles the full page including tables in its prompt).
    """
    if not config.OPENROUTER_API_KEY:
        logger.error("OCR skipped: OPENROUTER_API_KEY not set in .env")
        return ""

    data_uri = _prepare_page_image(fitz_page)
    body = {
        "model": config.OCR_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text",       "text": _OCR_PROMPT},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        }],
        "max_tokens": 8192,
        "temperature": 0,
    }
    headers = {
        "Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
        "HTTP-Referer": "https://localhost",
        "X-Title": "RAG-OCR",
        "Content-Type": "application/json",
    }

    for attempt in range(3):
        try:
            r = requests.post(
                config.OPENROUTER_BASE_URL,
                headers=headers, json=body,
                timeout=config.OCR_TIMEOUT_SECS,
            )
            if r.status_code == 200:
                text = r.json()["choices"][0]["message"]["content"]
                return _detect_repetition(text.strip())
            elif r.status_code == 429:
                wait = 30 * (attempt + 1)
                logger.warning(f"OCR rate-limited (429), waiting {wait}s (attempt {attempt+1}/3)")
                time.sleep(wait)
            else:
                logger.error(f"OCR failed HTTP {r.status_code}: {r.text[:200]}")
                return ""
        except requests.exceptions.Timeout:
            logger.warning(f"OCR timeout on attempt {attempt+1}/3")
            if attempt == 2:
                return ""
        except Exception as e:
            logger.error(f"OCR error: {e}")
            return ""

    return ""


# ── Block-Level Layout Extraction (PyMuPDF dict mode) ─────────────────────────


def _extract_page_blocks_dict(fitz_page):
    """
    Extract all blocks from a page using PyMuPDF dict mode.
    Returns (blocks, page_width, page_height).
    Each block: {type, bbox, text, source, font_size, is_bold} for text
                {type, bbox, width, height, source}             for image
    Blocks are sorted by (y0, x0) reading order.
    """
    page_dict = fitz_page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
    page_w = page_dict.get("width", 595)
    page_h = page_dict.get("height", 842)

    blocks = []
    for blk in page_dict.get("blocks", []):
        bbox = list(blk.get("bbox", [0, 0, 0, 0]))
        btype = blk.get("type", -1)

        if btype == 0:  # text block
            parts, max_fs, is_bold = [], 0.0, False
            for line in blk.get("lines", []):
                for span in line.get("spans", []):
                    t = span.get("text", "").strip()
                    if t:
                        parts.append(t)
                    fs = span.get("size", 12.0)
                    if fs > max_fs:
                        max_fs = fs
                    if span.get("flags", 0) & 16:   # bold flag
                        is_bold = True
            text = " ".join(parts).strip()
            if text:
                blocks.append({
                    "type": "text", "bbox": bbox, "text": text,
                    "source": "native", "font_size": max_fs, "is_bold": is_bold,
                })

        elif btype == 1:  # image block
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
            blocks.append({
                "type": "image", "bbox": bbox, "text": "",
                "source": "image", "width": w, "height": h,
            })

    # Reading order: top-to-bottom, left-to-right
    blocks.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
    return blocks, page_w, page_h


def _detect_significant_images(raw_blocks, page_w, page_h):
    """
    Return image blocks whose area + dimensions suggest they contain readable text
    (scanned inserts, screenshots, photographed text).
    Filters out logos, icons, thin decorative rules.
    """
    page_area = max(page_w * page_h, 1)
    significant = []
    for blk in raw_blocks:
        if blk["type"] != "image":
            continue
        w, h = blk.get("width", 0), blk.get("height", 0)
        if w < config.IMAGE_MIN_WIDTH_PX or h < config.IMAGE_MIN_HEIGHT_PX:
            continue
        if (w * h) / page_area < config.IMAGE_AREA_THRESHOLD:
            continue
        ratio = w / h if h > 0 else 99
        if ratio > 15 or ratio < 0.07:   # thin horizontal/vertical strips
            continue
        significant.append(blk)
    return significant


def _ocr_image_region(fitz_page, bbox):
    """
    Crop exactly the given bbox from fitz_page and run Gemma 3 OCR on it.
    Reuses the module-level _OCR_PROMPT and _detect_repetition() for consistency.
    Returns extracted text string (empty string on failure).
    """
    if not config.OPENROUTER_API_KEY:
        return ""

    x0, y0, x1, y1 = bbox
    clip = fitz.Rect(max(0, x0 - 2), max(0, y0 - 2), x1 + 2, y1 + 2)
    mat = fitz.Matrix(150 / 72, 150 / 72)
    pix = fitz_page.get_pixmap(matrix=mat, clip=clip)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    max_px = config.OCR_MAX_IMAGE_PX
    if max(img.width, img.height) > max_px:
        scale = max_px / max(img.width, img.height)
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode()
    data_uri = f"data:image/jpeg;base64,{b64}"

    body = {
        "model": config.OCR_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": _OCR_PROMPT},
            {"type": "image_url", "image_url": {"url": data_uri}},
        ]}],
        "max_tokens": 4096,
        "temperature": 0,
    }
    hdrs = {
        "Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
        "HTTP-Referer": "https://localhost",
        "X-Title": "RAG-OCR-Region",
        "Content-Type": "application/json",
    }
    for attempt in range(3):
        try:
            r = requests.post(config.OPENROUTER_BASE_URL, headers=hdrs,
                              json=body, timeout=config.OCR_TIMEOUT_SECS)
            if r.status_code == 200:
                text = r.json()["choices"][0]["message"]["content"]
                return _detect_repetition(text.strip())
            elif r.status_code == 429:
                wait = 20 * (attempt + 1)
                logger.warning(f"Region OCR rate-limited, waiting {wait}s")
                time.sleep(wait)
            else:
                logger.warning(f"Region OCR HTTP {r.status_code}: {r.text[:120]}")
                return ""
        except requests.exceptions.Timeout:
            logger.warning(f"Region OCR timeout (attempt {attempt + 1}/3)")
        except Exception as e:
            logger.warning(f"Region OCR error: {e}")
            return ""
    return ""


def _merge_blocks_by_coordinate(text_blocks, ocr_inserts, table_bboxes):
    """
    Merge native text blocks and OCR-extracted image blocks into a single
    reading-order list. Text blocks whose bbox overlaps a table region are
    excluded (pdfplumber already handles those tables separately).

    Args:
        text_blocks:  Raw blocks from _extract_page_blocks_dict().
        ocr_inserts:  List of {bbox, text} dicts from _ocr_image_region().
        table_bboxes: List of (x0,y0,x1,y1) tuples from _get_table_bboxes().

    Returns:
        List of block dicts sorted by (y0, x0).
    """
    def _in_table(bbox):
        bx0, by0, bx1, by1 = bbox
        for tx0, ty0, tx1, ty1 in table_bboxes:
            if bx0 < tx1 and bx1 > tx0 and by0 < ty1 and by1 > ty0:
                return True
        return False

    combined = []
    for blk in text_blocks:
        if blk["type"] != "text":
            continue
        if _in_table(blk["bbox"]):
            continue
        combined.append(blk)

    for ins in ocr_inserts:
        combined.append({
            "type": "image_ocr", "bbox": ins["bbox"],
            "text": ins["text"], "source": "gemma_ocr",
            "font_size": 11.0, "is_bold": False,
        })

    combined.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
    return combined


def process_pdf(pdf_path, ocr_cache_loader=None, ocr_all_pages=False):

    """
    Process a PDF file and extract structured content.

    v2: Detects scanned pages and falls back to OCR with caching.
    v3: When ocr_all_pages=True, OCR runs on every page regardless of
        native text quality. Both native_text and ocr_text are returned
        in each page dict so the caller can reconcile them.

    Args:
        pdf_path: Path to the PDF file.
        ocr_cache_loader: Optional callback(page_number) -> dict or None.
            If it returns {'ocr_text': ..., 'ocr_tables': ...}, those are
            used instead of re-running OCR.
        ocr_all_pages: If True, run OCR on every page even if native text
            was successfully extracted. Default False (legacy behavior).
    """
    results = {
        "page_count": 0,
        "pages": [],
        "ocr_pages": [],  # Pages where OCR was freshly run (for caching)
    }

    fitz_doc = fitz.open(pdf_path)
    plumber_doc = pdfplumber.open(pdf_path)

    results["page_count"] = len(fitz_doc)

    for page_idx in range(len(fitz_doc)):
        page_num = page_idx + 1
        fitz_page = fitz_doc[page_idx]
        plumber_page = plumber_doc.pages[page_idx]

        # 1. Native Table Extraction
        tables = _extract_tables_pdfplumber(plumber_page)
        if not tables and CAMELOT_AVAILABLE:
            tables = _extract_tables_camelot(pdf_path, page_num)

        # 2. Native Text Extraction
        native_text = _extract_text_excluding_tables(fitz_page, plumber_page)

        # 3. Determine if page is scanned (poor native text)
        # We check ONLY text length — not tables — because pdfplumber can
        # detect false-positive tables on scanned pages (borders/lines).
        # A genuine text PDF always has >200 chars on a content page.
        is_scanned = len(native_text.strip()) < 150

        # ── Block-level layout extraction (new pipeline) ────────────────
        # Runs for every page regardless of scanned status.
        raw_blocks, page_w, page_h = _extract_page_blocks_dict(fitz_page)
        table_bboxes_coords = _get_table_bboxes(plumber_page)

        # Detect embedded image regions worth OCR-ing
        sig_images = _detect_significant_images(raw_blocks, page_w, page_h)

        # Region OCR: only for non-scanned pages that contain significant images.
        # Fully scanned pages already go through whole-page OCR below.
        region_ocr_inserts = []
        if sig_images and not is_scanned and config.OPENROUTER_API_KEY:
            for img_blk in sig_images:
                region_text = _ocr_image_region(fitz_page, img_blk["bbox"])
                if region_text.strip():
                    logger.info(
                        f"Page {page_num}: region OCR extracted "
                        f"{len(region_text)} chars from bbox {img_blk['bbox']}"
                    )
                    region_ocr_inserts.append({
                        "bbox": img_blk["bbox"],
                        "text": region_text,
                    })

        # Build canonical block list sorted by reading order
        canonical_blocks = _merge_blocks_by_coordinate(
            raw_blocks, region_ocr_inserts, table_bboxes_coords
        )
        # ─────────────────────────────────────────────────────────────────

        # 4. OCR logic
        ocr_text = ""
        ocr_tables_from_cache = []
        should_ocr = is_scanned or ocr_all_pages

        if should_ocr:
            status = "scanned" if is_scanned else "augmenting native"
            logger.info(f"Page {page_num}: OCR ({status}). Checking cache...")

            # Check cache first
            cached_ocr = None
            if ocr_cache_loader:
                cached_ocr = ocr_cache_loader(page_num)

            if cached_ocr:
                logger.info(f"Page {page_num}: using cached OCR output")
                ocr_text = cached_ocr.get("ocr_text", "")
                cached_tables = cached_ocr.get("ocr_tables", [])
                if cached_tables and isinstance(cached_tables, list):
                    ocr_tables_from_cache = cached_tables
            else:
                logger.info(f"Page {page_num}: running fresh OCR...")

                # OCR Tables (only run full OCR table extraction on scanned pages
                # to avoid duplicates with pdfplumber tables on native pages)
                fresh_ocr_tables = []
                if is_scanned:
                    fresh_ocr_tables = _extract_tables_ocr(pdf_path, page_num)
                    table_bboxes = [t["bbox"] for t in fresh_ocr_tables if "bbox" in t]
                else:
                    # On native pages just use the already-extracted table bboxes
                    table_bboxes = _get_table_bboxes(plumber_page)

                # OCR Text
                ocr_text = _extract_text_ocr(fitz_page, table_bboxes)

                # Use OCR tables only for scanned pages
                if is_scanned and fresh_ocr_tables:
                    tables = fresh_ocr_tables

                # Mark for caching
                results["ocr_pages"].append({
                    "page_number": page_num,
                    "ocr_text": ocr_text,
                    "ocr_tables": fresh_ocr_tables if is_scanned else [],
                })

            # For scanned pages, use OCR tables from cache if available
            if is_scanned and ocr_tables_from_cache:
                tables = ocr_tables_from_cache

        # 5. Determine final text
        if is_scanned:
            # Scanned: OCR text is the only source
            final_text = ocr_text
        elif ocr_all_pages:
            # Native + OCR: both available — caller can reconcile
            # For the page dict we pass both and let conversation_manager merge
            final_text = native_text  # primary; ocr_text is extra
        else:
            final_text = native_text

        # Remove bbox from table dicts before returning
        for t in tables:
            t.pop("bbox", None)

        results["pages"].append({
            "page_number": page_num,
            "text": final_text,
            "native_text": native_text,
            "ocr_text": ocr_text if should_ocr else "",
            "tables": tables,
            "is_scanned": is_scanned,
            "ocr_augmented": ocr_all_pages and not is_scanned,
            # New field: coordinate-sorted blocks for topic-aware chunking.
            # Ignored by all existing callers; consumed by the new chunker path.
            "blocks": canonical_blocks,
        })

        logger.info(
            f"Page {page_num}: {len(final_text)} native chars, "
            f"{len(ocr_text)} OCR chars, {len(tables)} tables"
            + (" (scanned)" if is_scanned else "")
            + (" (OCR augmented)" if ocr_all_pages and not is_scanned else "")
        )

    fitz_doc.close()
    plumber_doc.close()

    return results
