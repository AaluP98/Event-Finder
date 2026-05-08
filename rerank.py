"""
rerank.py — Semantic re-ranking of scraped events using local sentence-transformers.

After the keyword-based scraper returns results, this module:
  1. Embeds the original user prompt
  2. Embeds each event's title + description
  3. Ranks events by cosine similarity to the prompt

NOTE: Groq does not support embedding models (as of May 2026).
We use sentence-transformers locally instead — no API key required,
runs on CPU, downloads the model once (~90MB) and caches it.

Model: all-MiniLM-L6-v2 (fast, lightweight, good quality for English)
Docs: https://www.sbert.net/

Install:
    pip install sentence-transformers

Usage:
    from rerank import rerank_events
    events = rerank_events(prompt, events)
"""

from sentence_transformers import SentenceTransformer, util

# Model is downloaded once and cached in ~/.cache/huggingface/
# all-MiniLM-L6-v2: 90MB, 384-dim vectors, very fast on CPU
_model: SentenceTransformer | None = None

def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


# ─── Main re-ranker ──────────────────────────────────────────────────────────

def rerank_events(
    prompt: str,
    events: list[dict],
    _api_key: str = "",        # kept for signature compatibility with app.py, unused
    top_k: int | None = None,
    min_score: float = 0.0,
) -> list[dict]:
    """
    Re-rank scraped events by semantic similarity to the user's prompt.

    Args:
        prompt:     Original natural-language query from the user.
        events:     List of event dicts from search.py (must have 'title').
        top_k:      If set, return only the top K results.
        min_score:  Drop events below this cosine similarity threshold (0–1).

    Returns:
        Events sorted by descending similarity, each with a 'score' field added.
    """
    if not events:
        return []

    model = _get_model()

    # Build one text representation per event: title + description
    event_texts = [
        f"{ev.get('title', '')} {ev.get('description', '')}".strip()
        for ev in events
    ]

    # Encode everything in one batch — fast even on CPU for ~30 events
    all_texts      = [prompt] + event_texts
    all_embeddings = model.encode(all_texts, convert_to_tensor=True)

    prompt_emb = all_embeddings[0]
    event_embs = all_embeddings[1:]

    # Cosine similarity between prompt and each event
    scores = util.cos_sim(prompt_emb, event_embs)[0].tolist()

    # Attach score to each event and sort
    scored = [
        {**ev, "score": round(float(s), 4)}
        for ev, s in zip(events, scores)
    ]
    scored.sort(key=lambda x: x["score"], reverse=True)

    if min_score > 0:
        scored = [e for e in scored if e["score"] >= min_score]

    if top_k is not None:
        scored = scored[:top_k]

    return scored


# ─── CLI test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    dummy_events = [
        {"title": "AI Skills Bootcamp",      "description": "Hands-on deep learning session"},
        {"title": "City Marathon Amsterdam",  "description": "Annual running event through the city"},
        {"title": "Data Science Career Fair", "description": "Meet recruiters from top tech companies"},
        {"title": "Salsa Dancing Night",      "description": "Learn salsa with live music"},
        {"title": "NLP Paper Reading Group",  "description": "Weekly meetup to discuss recent ML papers"},
    ]

    prompt = "machine learning workshop for beginners"
    ranked = rerank_events(prompt, dummy_events)
    print(f"Query: '{prompt}'\n")
    for i, ev in enumerate(ranked, 1):
        print(f"  {i}. [{ev['score']:.3f}] {ev['title']}")