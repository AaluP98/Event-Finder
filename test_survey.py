"""
test_survey.py — Batch prompt evaluation for the survey.

Reads a plain text file of prompts (one per line), runs each through
the LLM tag generator, event scraper, and semantic re-ranker, then
writes a CSV with one row per event:

    prompt | tags | rank | title | url | source | semantic_score

This format is easier to share with survey respondents than a single
cell containing all URLs — each event gets its own row with its score.

Usage:
    python test_survey.py --prompts prompts.txt --api_key YOUR_GROQ_KEY
    python test_survey.py --prompts prompts.txt  # uses GROQ_API_KEY env var

Output:
    survey_results.csv
"""

import argparse
import csv
import os
import time

from llm import generate_tags
from search import search_events
from rerank import rerank_events

# ── Config ───────────────────────────────────────────────────────────────────
OUTPUT_FILE   = "survey_results.csv"
SOURCES       = ["eventbrite", "meetup", "luma"]
MAX_RESULTS   = 10       # events per source per prompt
DELAY_BETWEEN = 2.0      # seconds between prompts (polite crawl rate)


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_prompts(path: str) -> list[str]:
    """Read prompts file — one prompt per line, skip blanks and # comments."""
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    return [l.strip() for l in lines if l.strip() and not l.startswith("#")]


def run_pipeline(prompt: str, api_key: str, sources: list[str], max_results: int) -> tuple[list[str], list[dict]]:
    """
    Run a single prompt through the full pipeline:
      tag generation → scraping → semantic re-ranking.

    Returns:
        tags:   list of keyword strings
        events: list of event dicts, each with a 'score' field added
    """
    # 1. Generate tags
    tags, rationale = generate_tags(prompt, api_key)
    print(f"    Tags:      {tags}")
    print(f"    Rationale: {rationale}")

    # 2. Scrape events
    events = search_events(
        prompt=prompt,
        tags=tags,
        sources=sources,
        max_results=max_results,
    )
    print(f"    Scraped:   {len(events)} events")

    # 3. Semantic re-ranking (local sentence-transformers, no API key needed)
    if events:
        events = rerank_events(prompt, events)
        top = events[0]
        print(f"    Top score: {top['score']:.3f} — '{top['title'][:50]}'")

    return tags, events


def write_csv(rows: list[dict], output_path: str) -> None:
    """
    Write one row per event to CSV.

    Columns:
      prompt         — the original user query
      tags           — semicolon-separated LLM tags
      rank           — position after semantic re-ranking (1 = best match)
      title          — event title
      url            — event URL
      source         — Eventbrite / Meetup / Lu.ma
      semantic_score — cosine similarity to prompt (0–1, higher = better match)
    """
    fieldnames = ["prompt", "tags", "rank", "title", "url", "source", "semantic_score"]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Batch prompt → tags + events + scores CSV")
    parser.add_argument("--prompts", default="prompts.txt",
                        help="Path to text file with one prompt per line")
    parser.add_argument("--api_key", default=os.environ.get("GROQ_API_KEY", ""),
                        help="Groq API key (or set GROQ_API_KEY env var)")
    parser.add_argument("--output", default=OUTPUT_FILE,
                        help=f"Output CSV path (default: {OUTPUT_FILE})")
    parser.add_argument("--sources", nargs="+", default=SOURCES,
                        choices=["eventbrite", "meetup", "luma"],
                        help="Which sources to scrape")
    parser.add_argument("--max_results", type=int, default=MAX_RESULTS,
                        help="Max events per source per prompt")
    args = parser.parse_args()

    if not args.api_key:
        print("Error: provide --api_key or set GROQ_API_KEY env var.")
        exit(1)

    if not os.path.exists(args.prompts):
        print(f"Error: prompts file '{args.prompts}' not found.")
        print("Create it with one prompt per line, e.g.:\n")
        print("  free AI hackathon in Amsterdam this month")
        print("  networking event for UX designers in Berlin")
        exit(1)

    prompts = load_prompts(args.prompts)
    print(f"Loaded {len(prompts)} prompts from '{args.prompts}'")
    print("Note: sentence-transformers model loads on first prompt (~5s)\n")

    rows = []
    total_events   = 0
    failed_prompts = 0

    for i, prompt in enumerate(prompts, 1):
        print(f"[{i}/{len(prompts)}] {prompt}")
        try:
            tags, events = run_pipeline(prompt, args.api_key, args.sources, args.max_results)
            tags_str = "; ".join(tags)

            if not events:
                # Still write a row so the prompt appears in the CSV with no results
                rows.append({
                    "prompt":         prompt,
                    "tags":           tags_str,
                    "rank":           "",
                    "title":          "NO RESULTS",
                    "url":            "",
                    "source":         "",
                    "semantic_score": "",
                })
            else:
                for rank, ev in enumerate(events, 1):
                    rows.append({
                        "prompt":         prompt,
                        "tags":           tags_str,
                        "rank":           rank,
                        "title":          ev.get("title", ""),
                        "url":            ev.get("url", ""),
                        "source":         ev.get("source", ""),
                        "semantic_score": ev.get("score", ""),
                    })
                total_events += len(events)

        except Exception as e:
            print(f"    ERROR: {e}")
            failed_prompts += 1
            rows.append({
                "prompt":         prompt,
                "tags":           "ERROR",
                "rank":           "",
                "title":          str(e),
                "url":            "",
                "source":         "",
                "semantic_score": "",
            })

        if i < len(prompts):
            time.sleep(DELAY_BETWEEN)
        print()

    write_csv(rows, args.output)

    # ── Summary ───────────────────────────────────────────────────────────────
    no_results = sum(1 for r in rows if r["title"] == "NO RESULTS")
    all_scores = [r["semantic_score"] for r in rows if isinstance(r["semantic_score"], float)]
    print("─" * 50)
    print(f"Done. Results saved to '{args.output}'")
    print(f"Prompts processed : {len(prompts)}")
    print(f"Successful        : {len(prompts) - failed_prompts}")
    print(f"With no results   : {no_results}")
    print(f"Errors            : {failed_prompts}")
    print(f"Total event rows  : {total_events}")
    if all_scores:
        print(f"Avg semantic score: {sum(all_scores)/len(all_scores):.3f}")
        print(f"Min / Max score   : {min(all_scores):.3f} / {max(all_scores):.3f}")


if __name__ == "__main__":
    main()