"""
llm.py — Tag extraction using an LLM API (Groq for now).

Given a natural-language event description, returns:
  - A list of short keyword tags for search
  - A short rationale sentence explaining the extraction choices
"""

import json
from groq import Groq
# ─── Prompt design ──────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a helpful assistant that extracts structured search tags 
from a user's natural-language description of an event they are looking for.

Your job is to return a JSON object with two keys:
  - "tags": a list of 5–10 short keyword tags (1–3 words each) that best capture 
            the event type, domain, format, audience, and any constraints mentioned.
            Tags should be specific enough to be useful as search terms.
  - "rationale": one sentence explaining your tagging choices.

Guidelines for good tags:
  - Prefer concrete nouns and adjectives over vague terms.
  - Include both broad (e.g. "machine learning") and specific (e.g. "beginner workshop") tags.
  - Capture logistics if mentioned: "free", "online", "in-person", city name, month.
  - Do NOT include personal opinions or filler words.

Return ONLY valid JSON, no markdown fences, no extra text."""

USER_TEMPLATE = "Event description: {prompt}"

# ─── Main function ───────────────────────────────────────────────────────────
def generate_tags(prompt: str, api_key: str) -> tuple[list[str], str]:
    """
    Call LLM to extract search tags from a user's event description.

    Args:
        prompt:  The raw user description, e.g. "hands-on ML workshop for beginners"
        api_key: API key for the LLM

    Returns:
        (tags, rationale) — list of tag strings + explanatory sentence
    """

    # client = anthropic.Anthropic(api_key=api_key)

    # message = client.messages.create(
    #     model="claude-3-5-haiku-20241022",   # fast + cheap; swap to Sonnet for richer tags
    #     max_tokens=512,
    #     temperature=0.2,                      # low temp → more consistent, reproducible tags
    #     system=SYSTEM_PROMPT,
    #     messages=[
    #         {"role": "user", "content": USER_TEMPLATE.format(prompt=prompt)}
    #     ],
    # )
    # raw = message.content[0].text.strip()

    client = Groq(api_key=api_key)  # free at console.groq.com
    message = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(prompt=prompt)}
        ],
        temperature=0.2,
        max_tokens=512,
    )
    raw = message.choices[0].message.content.strip()


    # ── Robustly parse the JSON response ──────────────────────────────────
    try:
        parsed = json.loads(raw)
        tags      = [str(t).lower().strip() for t in parsed.get("tags", [])]
        rationale = parsed.get("rationale", "No rationale provided.")
    except json.JSONDecodeError:
        # Fallback: split on newlines/commas if model returns malformed JSON
        tags      = [w.strip().lower() for w in raw.replace("\n", ",").split(",") if w.strip()]
        rationale = "Could not parse structured output; using raw token split."

    # Deduplicate while preserving order
    seen = set()
    unique_tags = []
    for t in tags:
        if t not in seen:
            seen.add(t)
            unique_tags.append(t)

    return unique_tags, rationale


# ─── CLI test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    key = os.environ.get("GROQ_API_KEY", "")
    sample = "I'm looking for a free, in-person hackathon in Amsterdam focused on AI or data science, happening sometime in May or June."
    tags, rationale = generate_tags(sample, key)
    print("Tags:", tags)
    print("Rationale:", rationale)
