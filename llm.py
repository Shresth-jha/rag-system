"""
LLM Integration — Generates grounded answers with citation support.

Upgraded from basic RAG prompting to:
  - Citation-aware system prompt ([1], [2], ... referencing context sources)
  - Grounding validation (checks if cited sources exist)
  - Insufficient evidence handling (honest fallback instead of hallucination)
  - Evidence extraction from model responses
"""
import re
import requests
import logging
from config import OPENROUTER_API_KEY, OPENROUTER_MODEL, OPENROUTER_BASE_URL

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a precise document assistant. Your job is to answer questions based ONLY on the provided document context.

RULES:
1. Answer ONLY using information from the provided context below. Do NOT use any external knowledge.
2. ALWAYS cite your sources using [1], [2], etc. corresponding to the [Source N] labels in the context.
3. If the context contains tables, interpret them carefully — pay attention to column headers, row labels, and relationships.
4. When referencing data from a table, cite the specific source: e.g. "According to [3], the revenue was..."
5. If the context does not contain a direct answer, still provide the most helpful response you can based on what IS in the context. Share related information, partial answers, or relevant context that may help the user. Never refuse to answer.
6. Be concise but thorough. Quote specific values or data exactly from the sources.
7. Format your response with proper markdown when it improves readability.
8. If the context contains conflicting information, mention both and note the discrepancy with source citations.
9. End your response with a "Sources:" section listing each source you cited.

TABLE-SPECIFIC RULES:
10. When a source contains [STRUCTURED DATA (JSON)], use the JSON data for exact values — it is more reliable than the markdown table.
11. Match column headers precisely. Do NOT guess column-to-value mappings. If unsure which column a value belongs to, say so.
12. For numeric questions, extract the EXACT number from the table cell. Do NOT approximate or round.
13. When a question asks about a specific row (e.g. "year 2010"), locate the exact row FIRST by matching the row identifier, then read the requested column value.
14. If multiple tables are relevant, specify which table (by page number and source index) each value comes from.

FORMAT EXAMPLE:
Based on [1], the company's revenue was $10M in 2024. The growth rate was 15% year-over-year according to [3].

**Sources:**
[1] annual_report.pdf — Page 12
[3] annual_report.pdf — Page 15

You are now answering questions about a user-uploaded PDF document."""


def _extract_citations(answer: str, num_sources: int) -> list[int]:
    """
    Extract citation indices from the LLM's response.

    Looks for [1], [2], etc. patterns and returns valid indices.
    """
    cited = set()
    pattern = r'\[(\d+)\]'
    matches = re.findall(pattern, answer)

    for m in matches:
        idx = int(m)
        if 1 <= idx <= num_sources:
            cited.add(idx)

    return sorted(cited)


def _build_source_list(chunks: list, cited_indices: list[int]) -> list[dict]:
    """
    Build structured source list from cited chunks.
    """
    sources = []
    for idx in cited_indices:
        if 1 <= idx <= len(chunks):
            chunk = chunks[idx - 1]
            sources.append({
                "index": idx,
                "filename": chunk.get("source_filename", "document"),
                "page": chunk.get("page_number", "?"),
                "section": chunk.get("section_title", ""),
                "chunk_type": chunk.get("chunk_type", "text"),
                "chunk_id": chunk.get("chunk_index", chunk.get("id", "?")),
                "preview": chunk["content"][:150] + "..." if len(chunk["content"]) > 150 else chunk["content"],
            })

    return sources


def generate_answer(query, context, conversation_history=None, chunks=None):
    """
    Generate a grounded answer with citations using the OpenRouter API.

    Args:
        query: The user's question
        context: Formatted context string from the retriever
        conversation_history: Optional list of previous messages for multi-turn
        chunks: Optional list of chunk dicts (for citation extraction)

    Returns:
        dict with keys:
            - answer: str (the generated response)
            - model: str (model used)
            - usage: dict (token usage info)
            - error: str or None
            - citations: list[int] (cited source indices)
            - sources: list[dict] (structured source info)
            - grounded: bool (whether answer is properly grounded)
    """
    if not OPENROUTER_API_KEY or OPENROUTER_API_KEY == "your_openrouter_api_key_here":
        return {
            "answer": "⚠️ OpenRouter API key is not configured. Please set OPENROUTER_API_KEY in the .env file.",
            "model": None,
            "usage": {},
            "error": "missing_api_key",
            "citations": [],
            "sources": [],
            "grounded": False,
        }

    # Build the messages
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    # Add conversation history if available (for multi-turn)
    if conversation_history:
        for msg in conversation_history[-6:]:  # Keep last 6 messages for context window
            messages.append(msg)

    # Build the user message with context
    user_message = f"""DOCUMENT CONTEXT:
{context}

USER QUESTION:
{query}

Answer the question based ONLY on the document context above. Cite your sources using [1], [2], etc."""

    messages.append({"role": "user", "content": user_message})

    # Call OpenRouter API
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:5000",
        "X-Title": "PDF RAG Chatbot",
    }

    payload = {
        "model": OPENROUTER_MODEL,
        "messages": messages,
        "temperature": 0.3,
        "max_tokens": 2048,
        "top_p": 0.9,
    }

    try:
        response = requests.post(
            OPENROUTER_BASE_URL,
            headers=headers,
            json=payload,
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()

        if "choices" not in data or not data["choices"]:
            return {
                "answer": "The model returned an empty response. Please try rephrasing your question.",
                "model": OPENROUTER_MODEL,
                "usage": data.get("usage", {}),
                "error": "empty_response",
                "citations": [],
                "sources": [],
                "grounded": False,
            }

        answer = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})

        # Extract citations
        num_sources = len(chunks) if chunks else 0
        citations = _extract_citations(answer, num_sources)
        sources = _build_source_list(chunks, citations) if chunks else []

        # Answer is grounded if the model cited at least one source
        grounded = len(citations) > 0

        logger.info(
            f"LLM response: {len(answer)} chars, "
            f"citations: {citations}, "
            f"grounded: {grounded}, "
            f"tokens: {usage.get('total_tokens', '?')}"
        )

        return {
            "answer": answer,
            "model": data.get("model", OPENROUTER_MODEL),
            "usage": usage,
            "error": None,
            "citations": citations,
            "sources": sources,
            "grounded": grounded,
        }

    except requests.exceptions.Timeout:
        logger.error("OpenRouter API timeout")
        return {
            "answer": "The AI model took too long to respond. Please try again.",
            "model": OPENROUTER_MODEL,
            "usage": {},
            "error": "timeout",
            "citations": [],
            "sources": [],
            "grounded": False,
        }
    except requests.exceptions.HTTPError as e:
        error_detail = ""
        try:
            error_detail = e.response.json().get("error", {}).get("message", str(e))
        except Exception:
            error_detail = str(e)

        logger.error(f"OpenRouter API error: {error_detail}")
        return {
            "answer": f"API error: {error_detail}",
            "model": OPENROUTER_MODEL,
            "usage": {},
            "error": "api_error",
            "citations": [],
            "sources": [],
            "grounded": False,
        }
    except Exception as e:
        logger.error(f"Unexpected error calling OpenRouter: {e}")
        return {
            "answer": "An unexpected error occurred while generating the answer. Please try again.",
            "model": OPENROUTER_MODEL,
            "usage": {},
            "error": str(e),
            "citations": [],
            "sources": [],
            "grounded": False,
        }
