"""
Query Processor — Pre-retrieval query enhancement.

Transforms raw user queries into retrieval-optimized queries through:
  - Query rewriting (vague → specific)
  - Query expansion (synonyms, alternate terminology)
  - Query classification (factual, summary, comparison, table-lookup)

Uses OpenRouter LLM for intelligent rewriting and a static synonym map
for fast expansion. All processing is optional and fault-tolerant.
"""
import re
import logging
import requests
from config import OPENROUTER_API_KEY, OPENROUTER_MODEL, OPENROUTER_BASE_URL

logger = logging.getLogger(__name__)

# ── Static synonym map for fast query expansion ─────────────
SYNONYM_MAP = {
    "revenue": ["income", "sales", "earnings", "turnover"],
    "profit": ["net income", "earnings", "gain", "surplus"],
    "loss": ["deficit", "negative earnings", "shortfall"],
    "cost": ["expense", "expenditure", "spending", "outlay"],
    "employee": ["staff", "workforce", "personnel", "worker"],
    "company": ["firm", "organization", "corporation", "enterprise"],
    "growth": ["increase", "expansion", "rise", "improvement"],
    "decline": ["decrease", "reduction", "drop", "fall"],
    "customer": ["client", "consumer", "buyer", "user"],
    "product": ["offering", "solution", "service", "goods"],
    "market": ["industry", "sector", "segment"],
    "strategy": ["plan", "approach", "initiative", "roadmap"],
    "risk": ["threat", "vulnerability", "exposure", "hazard"],
    "performance": ["results", "outcome", "achievement", "metrics"],
    "investment": ["funding", "capital", "allocation"],
    "regulation": ["compliance", "policy", "requirement", "standard"],
    "technology": ["tech", "digital", "IT", "system"],
    "summary": ["overview", "abstract", "synopsis", "highlights"],
}


def classify_query(query: str) -> str:
    """
    Classify query type to optimize retrieval strategy.

    Returns one of: 'factual', 'summary', 'comparison', 'table_lookup', 'general'
    """
    query_lower = query.lower().strip()

    # Summary queries
    summary_patterns = [
        r'\bsummar', r'\boverview\b', r'\bgist\b', r'\btl;?dr\b',
        r'\bwhat.{0,15}(about|document|pdf|this)',
        r'\bmain.{0,10}(point|topic|content|idea)',
        r'\bkey.{0,10}(point|takeaway|finding)',
        r'\bhighlight',
    ]
    if any(re.search(p, query_lower) for p in summary_patterns):
        return "summary"

    # Table lookup
    table_patterns = [
        r'\btable\b', r'\bfigure\b', r'\bchart\b', r'\bgraph\b',
        r'\bhow\s+much\b', r'\bhow\s+many\b',
        r'\bwhat\s+(is|are|was|were)\s+the\s+(number|amount|value|total|percentage|rate)',
        r'\blist\s+(all|the)\b',
    ]
    if any(re.search(p, query_lower) for p in table_patterns):
        return "table_lookup"

    # Comparison
    comparison_patterns = [
        r'\bcompar', r'\bdifference\b', r'\bversus\b', r'\bvs\.?\b',
        r'\bbetter\b', r'\bworse\b', r'\bmore\s+than\b', r'\bless\s+than\b',
        r'\bhigher\b', r'\blower\b', r'\bcontrast\b',
    ]
    if any(re.search(p, query_lower) for p in comparison_patterns):
        return "comparison"

    # Factual (specific question)
    factual_patterns = [
        r'^(what|who|when|where|which|how)\b',
        r'\bspecifically\b', r'\bexactly\b',
    ]
    if any(re.search(p, query_lower) for p in factual_patterns):
        return "factual"

    return "general"


def expand_query(query: str) -> str:
    """
    Expand query with synonyms from the static synonym map.

    Appends alternate terms to the query to improve recall.
    Returns the expanded query string.
    """
    query_lower = query.lower()
    expansions = set()

    for term, synonyms in SYNONYM_MAP.items():
        if term in query_lower:
            # Add 1-2 most relevant synonyms
            for syn in synonyms[:2]:
                if syn.lower() not in query_lower:
                    expansions.add(syn)

    if expansions:
        expanded = f"{query} ({', '.join(expansions)})"
        logger.debug(f"Query expanded: '{query}' → '{expanded}'")
        return expanded

    return query


def rewrite_query(query: str) -> str:
    """
    Use the LLM to rewrite a vague query into a retrieval-optimized form.

    Falls back to the original query if the LLM call fails.
    """
    if not OPENROUTER_API_KEY:
        return query

    # Skip rewriting for already specific queries
    if len(query.split()) >= 8 and classify_query(query) == "factual":
        return query

    rewrite_prompt = """You are a search query optimizer. Your task is to rewrite the user's question to be more effective for document retrieval.

Rules:
1. Make the query more specific and search-friendly
2. Expand abbreviations if obvious
3. Keep the intent identical
4. Return ONLY the rewritten query, nothing else
5. If the query is already specific enough, return it unchanged
6. Do NOT add information not implied by the original query

Examples:
- "What happened?" → "What are the key events or developments described in the document?"
- "Tell me about revenue" → "What is the total revenue, revenue breakdown, and revenue trends?"
- "How's the company doing?" → "What is the company's current financial performance and operational status?"
- "Any risks?" → "What are the identified risks, risk factors, and risk mitigation strategies?"
"""

    try:
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": OPENROUTER_MODEL,
            "messages": [
                {"role": "system", "content": rewrite_prompt},
                {"role": "user", "content": query},
            ],
            "temperature": 0.1,
            "max_tokens": 150,
        }

        response = requests.post(
            OPENROUTER_BASE_URL,
            headers=headers,
            json=payload,
            timeout=10,
        )
        response.raise_for_status()
        data = response.json()

        if "choices" in data and data["choices"]:
            rewritten = data["choices"][0]["message"]["content"].strip()
            # Sanity check: rewritten query should be reasonable length
            if 5 < len(rewritten) < 500 and not rewritten.startswith("I "):
                logger.info(f"Query rewritten: '{query}' → '{rewritten}'")
                return rewritten

    except Exception as e:
        logger.warning(f"Query rewriting failed (using original): {e}")

    return query


def process_query(query: str) -> dict:
    """
    Full query processing pipeline.

    v2: No LLM rewrite on the hot path. Rewriting is deferred to corrective_rag.py
    only when retrieval quality is low. This saves 1-2s per query.

    Args:
        query: Raw user query.

    Returns:
        dict with:
            - original: str (original query)
            - rewritten: str (same as original — rewriting moved to corrective retry)
            - expanded: str (expanded query with synonyms)
            - query_type: str (classification)
            - search_queries: list[str] (all queries to use for retrieval)
    """
    query = query.strip()

    # Classify
    query_type = classify_query(query)

    # Expand with synonyms (instant, no LLM call)
    expanded = expand_query(query)

    # Build search queries (deduplicated)
    # NOTE: No LLM rewrite here — rewritten == original
    search_queries = list(dict.fromkeys([
        expanded,
        query,  # always include original as fallback
    ]))

    return {
        "original": query,
        "rewritten": query,    # unchanged — rewriting deferred to corrective retry
        "expanded": expanded,
        "query_type": query_type,
        "search_queries": search_queries,
    }

