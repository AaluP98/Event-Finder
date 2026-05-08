# EventFinder 🔍

**NLP Assignment 3 — LLM Application**

A natural-language event discovery app powered by LLM-based tag extraction, multi-source web scraping, and semantic re-ranking.

---

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

Get a free Groq API key at [console.groq.com](https://console.groq.com) and enter it in the sidebar (or set `GROQ_API_KEY` as an environment variable).

---

## Architecture

```
User prompt (natural language)
        │
        ▼
 [llm.py] Groq LLaMA 3.1 extracts 5–10 keyword tags + rationale
        │
        ▼
 User reviews / edits tags in Streamlit UI
        │
        ▼
 [search.py] Tags → search query → parallel scraping of:
     ├── Eventbrite  (via Google site: search proxy)
     ├── Meetup      (via LD+JSON structured data)
     └── Lu.ma       (via Google site: search proxy)
        │
        ▼
 [rerank.py] Semantic re-ranking via sentence-transformers
     └── all-MiniLM-L6-v2 (local, CPU, no API key needed)
        │
        ▼
 Ranked event cards displayed in UI with match scores
```

---

## Files

| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI — prompt input, tag editing, source selection, results display |
| `llm.py` | Groq API call (LLaMA 3.1 8B) for tag extraction |
| `search.py` | Web scrapers for Eventbrite, Meetup, and Lu.ma |
| `rerank.py` | Semantic re-ranking of results using local sentence-transformers |
| `evaluate.py` | Consistency, relevance, and diversity evaluation |
| `test_survey.py` | Batch pipeline runner — processes a prompts file and outputs a CSV |
| `prompts.txt` | Sample prompts collected from team members for survey evaluation |
| `new_prompts.txt` | Additional prompts added during testing |
| `evaluation_results.json` | Pre-computed evaluation output (20 runs, 3 prompts) |
| `requirements.txt` | Python dependencies |

---

## Evaluation

```bash
python evaluate.py --api_key YOUR_GROQ_KEY --runs 5
```

Produces `evaluation_results.json` with three metrics:

- **Tag consistency**: Pairwise Jaccard similarity across N identical runs — measures LLM reproducibility
- **Tag relevance**: Precision / Recall / F1 against a hand-crafted gold standard
- **Result diversity**: Source distribution, unique URL rate, and data completeness (date/description coverage)

### Current results (20 runs, 3 prompts)

| Prompt | Avg Jaccard | Core Tags |
|--------|-------------|-----------|
| Free in-person ML workshop, Amsterdam | 0.636 | in-person, workshop, free, amsterdam, machine learning |
| Networking event for data scientists, Berlin | 0.606 | in-person, data science, berlin, data scientists, networking event |
| Open source hackathon online this month | 0.908 | online, hackathon, open source, this month |
| **Overall average** | **0.717** | — |

Mean F1 across gold-standard relevance prompts: **0.734**

---

## Batch Survey Evaluation

```bash
python test_survey.py --prompts prompts.txt --api_key YOUR_GROQ_KEY
```

Runs every prompt in `prompts.txt` through the full pipeline (tag generation → scraping → re-ranking) and writes `survey_results.csv` with columns: `prompt`, `tags`, `rank`, `title`, `url`, `source`, `semantic_score`.

Optional flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--output` | `survey_results.csv` | Output file path |
| `--sources` | all three | Subset of `eventbrite meetup luma` |
| `--max_results` | `10` | Max events fetched per source per prompt |

---

## LLM Design Decisions

- **Model**: `llama-3.1-8b-instant` via Groq — fast and free for short extraction tasks.
- **Temperature**: `0.2` — low temperature increases tag reproducibility across runs, important for a consistent user experience.
- **Prompt structure**: System prompt encodes all task instructions; the user turn contains only the raw prompt. This improves generalisation to unseen query types.
- **Output format**: Structured JSON enforced via system prompt; a regex/split fallback handles malformed outputs gracefully.

---

## Semantic Re-ranking

Results are re-ranked locally using [`sentence-transformers`](https://www.sbert.net/) with the `all-MiniLM-L6-v2` model (~90 MB, cached after first download). The user prompt and each event's title + description are embedded, and cosine similarity is used to sort results. No API key or internet connection is required at re-ranking time.

---

## Limitations / Future Work

- Eventbrite and Lu.ma are fully JS-rendered; a headless browser (Playwright/Selenium) would improve scraping reliability and yield richer event metadata (dates, locations, prices).
- Currently English-only; extending to Dutch would require multilingual tag generation and locale-aware search queries.
- Re-ranking quality is limited by the absence of ground-truth relevance labels; human-in-the-loop annotation via the survey would enable a supervised ranking model.
- Add a button to add events to the calendar of user's choice.