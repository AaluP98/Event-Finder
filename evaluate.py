"""
evaluate.py — Reproducibility & consistency evaluation for the NLP assignment.

Tests:
  1. Tag consistency  — run the same prompt N times; measure tag overlap across runs.
  2. Tag relevance    — given a gold-standard tag set, compute Precision/Recall/F1.
  3. Result diversity — measure source diversity and URL uniqueness across searches.

Usage:
    python evaluate.py --api_key YOUR_KEY --runs 5
"""

import argparse
import json
import os
from collections import Counter
from itertools import combinations

from llm import generate_tags


# ─── Evaluation helpers ──────────────────────────────────────────────────────

def jaccard(set_a: set, set_b: set) -> float:
    """Jaccard similarity between two sets."""
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


def prf(predicted: list[str], gold: list[str]) -> dict:
    """Compute token-level Precision, Recall, F1 against a gold tag list."""
    pred_set = set(predicted)
    gold_set = set(gold)
    tp = len(pred_set & gold_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall    = tp / len(gold_set) if gold_set else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}


# ─── Test 1: Tag consistency ─────────────────────────────────────────────────

def evaluate_consistency(prompts: list[str] | str, api_key: str, n_runs: int = 5) -> dict:
    """
    For each prompt, run it N times and compute pairwise Jaccard similarity
    across the resulting tag sets to quantify reproducibility.

    Args:
        prompts:  A single prompt string or a list of prompts.
        api_key:  Groq API key.
        n_runs:   Number of times to run each prompt.

    Returns:
        A dict with per-prompt results and an overall average Jaccard score.
    """
    # Accept a single string for backwards compatibility
    if isinstance(prompts, str):
        prompts = [prompts]

    per_prompt = []

    for prompt in prompts:
        print(f"\n[eval] Consistency test ({n_runs} runs): '{prompt}'")
        all_tag_sets = []

        for i in range(n_runs):
            tags, _ = generate_tags(prompt, api_key)
            all_tag_sets.append(set(tags))
            print(f"  Run {i+1}: {tags}")

        similarities = [
            jaccard(a, b)
            for a, b in combinations(all_tag_sets, 2)
        ]
        avg_sim = sum(similarities) / len(similarities) if similarities else 0.0

        # Tags appearing in ≥60% of runs are considered stable
        all_tags_flat = [t for s in all_tag_sets for t in s]
        freq      = Counter(all_tags_flat)
        core_tags = [t for t, c in freq.items() if c >= n_runs * 0.6]

        print(f"  → Avg Jaccard: {avg_sim:.3f} | Core tags: {core_tags}")

        per_prompt.append({
            "prompt":      prompt,
            "avg_jaccard": round(avg_sim, 3),
            "core_tags":   core_tags,
            "all_runs":    [list(s) for s in all_tag_sets],
        })

    overall_avg = round(
        sum(r["avg_jaccard"] for r in per_prompt) / len(per_prompt), 3
    ) if per_prompt else 0.0

    print(f"\n[eval] Overall avg Jaccard across {len(prompts)} prompts: {overall_avg}")

    return {
        "n_runs":      n_runs,
        "n_prompts":   len(prompts),
        "overall_avg_jaccard": overall_avg,
        "per_prompt":  per_prompt,
    }


# ─── Test 2: Tag relevance vs. gold standard ─────────────────────────────────

# A small hand-crafted test set: (prompt, expected_tags)
GOLD_STANDARD = [
    (
        "I want a free online webinar about climate change and sustainability for students",
        ["free", "online", "webinar", "climate change", "sustainability", "students"]
    ),
    (
        "Looking for a hands-on Python coding bootcamp in Amsterdam this summer",
        ["python", "coding", "bootcamp", "amsterdam", "hands-on", "summer"]
    ),
    (
        "Networking event for startup founders in the fintech space, in-person preferred",
        ["networking", "startup", "founders", "fintech", "in-person"]
    ),
    (
        "Academic conference on computational linguistics or NLP in Europe 2025",
        ["conference", "computational linguistics", "nlp", "europe", "academic", "2025"]
    ),
]


def evaluate_relevance(api_key: str) -> list[dict]:
    """
    Run each gold-standard prompt and compare LLM tags against expected tags using P/R/F1.
    """
    print("\n[eval] Relevance evaluation against gold standard:\n")
    results = []
    for prompt, gold in GOLD_STANDARD:
        tags, _ = generate_tags(prompt, api_key)
        scores = prf(tags, gold)
        result = {"prompt": prompt, "gold": gold, "predicted": tags, **scores}
        results.append(result)
        print(f"  Prompt: {prompt[:60]}…")
        print(f"  Predicted: {tags}")
        print(f"  Gold:      {gold}")
        print(f"  P={scores['precision']}  R={scores['recall']}  F1={scores['f1']}\n")
    return results


# ─── Test 3: Result diversity ─────────────────────────────────────────────────

def evaluate_diversity(events: list[dict]) -> dict:
    """
    Given a list of scraped events, report:
      - source distribution
      - unique URL rate
      - proportion with dates / descriptions
    """
    total = len(events)
    if total == 0:
        return {"total": 0}

    source_counts = Counter(e["source"] for e in events)
    unique_urls   = len({e["url"] for e in events if e.get("url")})
    with_date     = sum(1 for e in events if e.get("date"))
    with_desc     = sum(1 for e in events if e.get("description"))

    return {
        "total":              total,
        "unique_url_rate":    round(unique_urls / total, 3),
        "source_distribution": dict(source_counts),
        "pct_with_date":      round(with_date / total, 3),
        "pct_with_desc":      round(with_desc / total, 3),
    }


# ─── CLI runner ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate EventFinder consistency & relevance")
    parser.add_argument("--api_key", default=os.environ.get("ANTHROPIC_API_KEY", ""))
    parser.add_argument("--runs", type=int, default=5, help="Number of consistency runs")
    args = parser.parse_args()

    if not args.api_key:
        print("Error: provide --api_key or set ANTHROPIC_API_KEY env var.")
        exit(1)

    # 1. Consistency — run across multiple prompts
    consistency_prompts = [
        "I want a free in-person machine learning workshop in Amsterdam",
        "networking event for data scientists in Berlin",
        "open source hackathon online this month",
    ]
    consistency = evaluate_consistency(
        prompts=consistency_prompts,
        api_key=args.api_key,
        n_runs=args.runs,
    )
    print(f"\n→ Overall avg Jaccard across {consistency['n_prompts']} prompts: {consistency['overall_avg_jaccard']}")
    for r in consistency["per_prompt"]:
        print(f"  [{r['avg_jaccard']:.3f}] '{r['prompt'][:60]}' | core: {r['core_tags']}")

    # 2. Relevance
    relevance = evaluate_relevance(args.api_key)
    avg_f1 = sum(r["f1"] for r in relevance) / len(relevance)
    print(f"\n→ Mean F1 across gold-standard prompts: {round(avg_f1, 3)}")

    # 3. Save results
    output = {"consistency": consistency, "relevance": relevance}
    with open("evaluation_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n✅ Results saved to evaluation_results.json")
    print(f"   Consistency: {consistency['n_prompts']} prompts × {consistency['n_runs']} runs each")
    print(f"   Relevance:   {len(relevance)} gold-standard prompts, mean F1 = {round(avg_f1, 3)}")