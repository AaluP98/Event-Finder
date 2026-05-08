"""
search.py — Event discovery via scraping Eventbrite, Meetup, and Lu.ma.

Each scraper returns a list of dicts with keys:
  title, url, date, location, description, price, source
"""

import time
import re
import urllib.parse
import requests
from bs4 import BeautifulSoup

# ─── Shared HTTP session ─────────────────────────────────────────────────────
SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
})
TIMEOUT = 10   # seconds per request


# ─── Helper ─────────────────────────────────────────────────────────────────
def _get(url: str) -> BeautifulSoup | None:
    """Fetch a URL and return a BeautifulSoup object, or None on failure."""
    try:
        resp = SESSION.get(url, timeout=TIMEOUT)
        resp.raise_for_status()
        return BeautifulSoup(resp.text, "html.parser")
    except Exception as e:
        print(f"[search] GET failed for {url}: {e}")
        return None


def _build_query(prompt: str, tags: list[str]) -> str:
    """Combine the original prompt keywords with LLM-generated tags into one query string."""
    combined = " ".join(tags)
    return combined.strip()


# ─── Eventbrite scraper ──────────────────────────────────────────────────────
# Eventbrite is fully JS-rendered — direct scraping returns an empty shell.
# We use Google site: search as a proxy, same approach as Lu.ma.
def scrape_eventbrite(query: str, max_results: int = 10) -> list[dict]:
    """
    Discover Eventbrite events by querying Google with site:eventbrite.com.
    Falls back to parsing any eventbrite.com anchors found on the page.
    """
    encoded = urllib.parse.quote_plus(f"site:eventbrite.com {query}")
    google_url = f"https://www.google.com/search?q={encoded}&num={max_results * 2}&hl=en"

    soup = _get(google_url)
    if soup is None:
        return []

    events = []
    seen   = set()

    # Strategy 1: div.yuRUbf — Google's stable organic result wrapper
    for wrapper in soup.find_all("div", class_="yuRUbf"):
        if len(events) >= max_results:
            break
        try:
            a_tag  = wrapper.find("a", href=True)
            h3_tag = wrapper.find("h3")
            if not a_tag or not h3_tag:
                continue
            href  = a_tag["href"]
            title = h3_tag.get_text(strip=True)
            if "eventbrite.com" not in href or href in seen:
                continue
            # Skip Eventbrite homepage and non-event pages
            if not re.search(r"/e/|/events?/", href):
                continue
            parent   = wrapper.find_parent()
            snippet  = ""
            if parent:
                desc_tag = parent.find("div", class_=re.compile(r"VwiC3b|yXK7lf|s3v9rd"))
                snippet  = desc_tag.get_text(strip=True) if desc_tag else ""
            seen.add(href)
            events.append({
                "title":       title,
                "url":         href,
                "date":        "",
                "location":    "",
                "description": snippet[:300],
                "price":       None,
                "source":      "Eventbrite",
            })
        except Exception:
            continue

    # Strategy 2: h3.LC20lb fallback
    if not events:
        for h3 in soup.find_all("h3", class_=re.compile(r"LC20lb")):
            if len(events) >= max_results:
                break
            try:
                a_tag = h3.find_parent("a", href=True)
                if not a_tag:
                    continue
                href  = a_tag["href"]
                title = h3.get_text(strip=True)
                if "eventbrite.com" not in href or href in seen:
                    continue
                seen.add(href)
                events.append({
                    "title":       title,
                    "url":         href,
                    "date":        "",
                    "location":    "",
                    "description": "",
                    "price":       None,
                    "source":      "Eventbrite",
                })
            except Exception:
                continue

    # Strategy 3: any eventbrite.com href (last resort)
    if not events:
        for a in soup.find_all("a", href=re.compile(r"https?://www\.eventbrite\.com/e/"), limit=max_results * 2):
            href = a["href"]
            if href in seen:
                continue
            seen.add(href)
            events.append({
                "title":       a.get_text(strip=True) or href,
                "url":         href,
                "date":        "",
                "location":    "",
                "description": "",
                "price":       None,
                "source":      "Eventbrite",
            })
            if len(events) >= max_results:
                break

    return events[:max_results]


# ─── Meetup scraper ──────────────────────────────────────────────────────────
def scrape_meetup(query: str, max_results: int = 10) -> list[dict]:
    """
    Scrape Meetup's search endpoint directly.
    Meetup's legacy search page includes LD+JSON structured event data,
    which is reliable without needing JS execution.
    """
    encoded = urllib.parse.quote_plus(query)
    url = f"https://www.meetup.com/find/?keywords={encoded}&source=EVENTS"
    soup = _get(url)
    if soup is None:
        return []

    events = []
    import json

    # Primary: LD+JSON structured data blocks
    ld_blocks = soup.find_all("script", type="application/ld+json")
    for block in ld_blocks:
        if len(events) >= max_results:
            break
        try:
            data  = json.loads(block.string or "")
            items = data if isinstance(data, list) else [data]
            for item in items:
                if item.get("@type") not in ("Event", "SocialEvent"):
                    continue
                location = item.get("location", {})
                loc_str  = location.get("name", "") if isinstance(location, dict) else str(location)
                events.append({
                    "title":       item.get("name", ""),
                    "url":         item.get("url", ""),
                    "date":        item.get("startDate", ""),
                    "location":    loc_str,
                    "description": item.get("description", "")[:300],
                    "price":       None,
                    "source":      "Meetup",
                })
        except Exception:
            continue

    # Fallback: anchor tags pointing to event pages
    if not events:
        for a in soup.find_all("a", href=re.compile(r"/events/\d+/"), limit=max_results):
            href = a["href"]
            events.append({
                "title":       a.get_text(strip=True),
                "url":         "https://www.meetup.com" + href if href.startswith("/") else href,
                "date":        "",
                "location":    "",
                "description": "",
                "price":       None,
                "source":      "Meetup",
            })

    return events[:max_results]


# ─── Lu.ma scraper ───────────────────────────────────────────────────────────
# WHY GOOGLE SEARCH:
# Lu.ma is fully client-side rendered (React). The server returns a near-empty
# HTML shell — __NEXT_DATA__ is no longer populated with event data, and the
# /search endpoint requires JS execution to display results. Rather than
# spinning up a headless browser (Playwright/Selenium), we leverage Google's
# already-crawled index of lu.ma pages via a site: search, which is both
# faster and more reliable for a scraping-based prototype.

def scrape_luma(query: str, max_results: int = 10) -> list[dict]:
    """
    Discover Lu.ma events by querying Google with site:lu.ma.

    Strategy:
      1. Build a Google search: site:lu.ma <query terms>
      2. Parse result anchors that point to lu.ma event or calendar URLs
      3. Return structured event dicts (title + url; date/location not available
         without fetching each event page individually)
    """
    encoded = urllib.parse.quote_plus(f"site:lu.ma {query}")
    google_url = f"https://www.google.com/search?q={encoded}&num={max_results * 2}&hl=en"

    soup = _get(google_url)
    if soup is None:
        return []

    events = []
    seen = set()

    # ── Strategy 1: div.yuRUbf wraps the <a><h3> pair in modern Google HTML ──
    # Each organic result looks like:
    #   <div class="yuRUbf">
    #     <a href="https://lu.ma/...">
    #       <h3 class="LC20lb ...">Title</h3>
    #     </a>
    #   </div>
    for wrapper in soup.find_all("div", class_="yuRUbf"):
        if len(events) >= max_results:
            break
        try:
            a_tag  = wrapper.find("a", href=True)
            h3_tag = wrapper.find("h3")
            if not a_tag or not h3_tag:
                continue
            href  = a_tag["href"]
            title = h3_tag.get_text(strip=True)
            if "lu.ma" not in href or href.rstrip("/") in ("https://lu.ma", "https://www.lu.ma"):
                continue
            if href in seen:
                continue

            # Snippet lives in the sibling div — class VwiC3b is Google's current snippet class
            parent  = wrapper.find_parent()
            snippet = ""
            if parent:
                desc_tag = parent.find("div", class_=re.compile(r"VwiC3b|yXK7lf|s3v9rd"))
                snippet  = desc_tag.get_text(strip=True) if desc_tag else ""

            seen.add(href)
            events.append({
                "title":       title,
                "url":         href,
                "date":        "",
                "location":    "",
                "description": snippet[:300],
                "price":       None,
                "source":      "Lu.ma",
            })
        except Exception:
            continue

    # ── Strategy 2: h3.LC20lb — Google's stable title class ──────────────────
    # Catches results that aren't wrapped in yuRUbf (e.g. featured snippets)
    if not events:
        for h3 in soup.find_all("h3", class_=re.compile(r"LC20lb")):
            if len(events) >= max_results:
                break
            try:
                a_tag = h3.find_parent("a", href=True) or h3.find_previous_sibling("a", href=True)
                if not a_tag:
                    continue
                href  = a_tag["href"]
                title = h3.get_text(strip=True)
                if "lu.ma" not in href or href in seen:
                    continue
                seen.add(href)
                events.append({
                    "title":       title,
                    "url":         href,
                    "date":        "",
                    "location":    "",
                    "description": "",
                    "price":       None,
                    "source":      "Lu.ma",
                })
            except Exception:
                continue

    # ── Strategy 3: any lu.ma href in the page (last resort) ─────────────────
    if not events:
        for a in soup.find_all("a", href=re.compile(r"https?://lu\.ma/"), limit=max_results * 2):
            href = a["href"]
            if href in seen or href.rstrip("/") == "https://lu.ma":
                continue
            seen.add(href)
            events.append({
                "title":       a.get_text(strip=True) or href,
                "url":         href,
                "date":        "",
                "location":    "",
                "description": "",
                "price":       None,
                "source":      "Lu.ma",
            })
            if len(events) >= max_results:
                break

    return events[:max_results]


# ─── Dispatcher ─────────────────────────────────────────────────────────────
SCRAPERS = {
    "eventbrite": scrape_eventbrite,
    "meetup":     scrape_meetup,
    "luma":       scrape_luma,
}

def search_events(
    prompt: str,
    tags: list[str],
    sources: list[str],
    max_results: int = 10,
) -> list[dict]:
    """
    Search all enabled sources using the combined tag query.

    Args:
        prompt:      Original user description (for query blending)
        tags:        LLM-generated (and user-edited) keyword tags
        sources:     List of source names: 'eventbrite', 'meetup', 'luma'
        max_results: Per-source result cap

    Returns:
        Deduplicated list of event dicts sorted by source
    """
    query = _build_query(prompt, tags)
    all_events = []

    for source in sources:
        if source not in SCRAPERS:
            print(f"[search] Unknown source '{source}', skipping.")
            continue
        print(f"[search] Querying {source} with: '{query}'")
        results = SCRAPERS[source](query, max_results)
        all_events.extend(results)
        time.sleep(0.5)  # polite crawl delay

    # Deduplicate by URL
    seen_urls = set()
    deduped = []
    for ev in all_events:
        if ev["url"] and ev["url"] not in seen_urls:
            seen_urls.add(ev["url"])
            deduped.append(ev)

    # Filter out events with no title (scraping artefacts)
    deduped = [e for e in deduped if e.get("title")]

    return deduped


# ─── CLI test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    results = search_events(
        prompt="machine learning hackathon Amsterdam",
        tags=["machine learning", "hackathon", "Amsterdam", "AI", "free"],
        sources=["eventbrite", "meetup", "luma"],
        max_results=5,
    )
    for r in results:
        print(f"[{r['source']}] {r['title']} — {r['url']}")