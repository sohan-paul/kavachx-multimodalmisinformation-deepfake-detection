from __future__ import annotations

import re
from typing import Any

import requests
from bs4 import BeautifulSoup

SENSATIONAL_PHRASES = [
    "shocking", "breaking", "exposed", "secret", "miracle", "unbelievable",
    "viral", "banned", "urgent", "leaked", "hoax", "conspiracy", "coverup",
    "guaranteed", "share immediately", "before deleted",
    "they don't want you to know", "mainstream media",
]

DEBUNK_PHRASES = [
    "false", "fake", "hoax", "debunked", "fact check", "fact-check",
    "fabricated", "manipulated", "out of context", "old photo", "old video",
    "misleading", "satire", "altered", "unrelated",
]

STOPWORDS = {
    "that", "this", "with", "from", "have", "were", "they", "their", "there",
    "about", "after", "before", "which", "would", "could", "should", "into",
    "over", "under", "than", "then", "also", "been", "being", "will", "just",
    "more", "most", "some", "such", "only", "other", "what", "when", "where",
    "while", "these", "those", "said", "says", "your", "2026", "2025",
}

SENS_PATTERNS = {p: re.compile(r"\b" + re.escape(p) + r"\b") for p in SENSATIONAL_PHRASES}
DEBUNK_PATTERNS = {p: re.compile(r"\b" + re.escape(p) + r"\b") for p in DEBUNK_PHRASES}
YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
MEDIA_RE = re.compile(r"\b(photo|photos|image|picture|video|footage|clip|shot|captured|taken)\b", re.IGNORECASE)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def compute_stylometry(text: str) -> dict[str, Any]:
    """Sensational wording, repeated all-caps words, and repeated exclamation marks."""
    clean = text.strip()
    words = re.findall(r"[A-Za-z0-9']+", clean)
    if not words:
        return {
            "word_count": 0,
            "sensational_hits": [],
            "caps_ratio": 0.0,
            "punctuation_score": 0.0,
            "stylometry_risk": 0.0,
        }

    lower = clean.lower()
    hits = [p for p, rx in SENS_PATTERNS.items() if rx.search(lower)]
    sensational = min(len(hits) / 3.0, 1.0)

    # Single acronyms (WHO, NASA) are normal in news. Only repeated all-caps words count.
    long_alpha = [w for w in words if len(w) >= 4 and w.isalpha()]
    caps = [w for w in long_alpha if w.isupper()]
    caps_ratio = (len(caps) / len(long_alpha)) if (len(caps) >= 2 and long_alpha) else 0.0
    caps_component = min(caps_ratio * 2.0, 1.0)

    # One "!" is normal. Repeated "!!" is not.
    exclam = clean.count("!")
    punct = min(max(exclam - 1, 0) / 3.0, 1.0)

    risk = 0.5 * sensational + 0.3 * caps_component + 0.2 * punct
    return {
        "word_count": len(words),
        "sensational_hits": sorted(hits),
        "caps_ratio": round(caps_ratio, 4),
        "punctuation_score": round(punct, 4),
        "stylometry_risk": round(float(min(max(risk, 0.0), 1.0)), 4),
    }


def _keywords(text: str) -> set[str]:
    return {
        w for w in re.findall(r"[a-z0-9]+", text.lower())
        if len(w) >= 4 and w not in STOPWORDS
    }


def _search_duckduckgo(query: str, max_results: int = 4) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    try:
        resp = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={**HEADERS, "Referer": "https://html.duckduckgo.com/"},
            timeout=6,
        )
        if resp.status_code != 200:
            return results
        lower_body = resp.text.lower()
        if "anomaly-modal" in lower_body or "challenge-form" in lower_body:
            return results

        soup = BeautifulSoup(resp.text, "html.parser")
        for item in soup.select(".result")[:max_results]:
            title_el = item.select_one(".result__a")
            snippet_el = item.select_one(".result__snippet")
            if not title_el:
                continue
            title = title_el.get_text(" ", strip=True)
            href = str(title_el.get("href", ""))
            snippet = snippet_el.get_text(" ", strip=True) if snippet_el else ""
            if title:
                results.append({"title": title, "snippet": snippet, "url": href, "source": "Web"})
    except Exception:
        return []
    return results


def _search_wikipedia(query: str, max_results: int = 3) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    try:
        resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "format": "json",
                "srlimit": max_results,
            },
            headers=HEADERS,
            timeout=5,
        )
        if resp.status_code != 200:
            return results
        data = resp.json()
        for item in data.get("query", {}).get("search", []):
            title = item.get("title", "")
            clean_snippet = BeautifulSoup(item.get("snippet", ""), "html.parser").get_text(" ", strip=True)
            url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
            results.append({"title": title, "snippet": clean_snippet, "url": url, "source": "Wikipedia"})
    except Exception:
        return []
    return results


def retrieve_evidence(claim: str) -> list[dict[str, str]]:
    short_query = " ".join(claim.strip().split()[:18])
    if not short_query:
        return []
    sources = _search_duckduckgo(short_query, max_results=4)
    if len(sources) < 2:
        sources.extend(_search_wikipedia(short_query, max_results=3))
    return sources[:5]


def _exif_year(image_result: dict[str, Any]) -> str | None:
    exif = image_result.get("exif") or {}
    date_text = str(exif.get("datetime") or "")
    if not date_text:
        tags = exif.get("tags_preview") or {}
        date_text = str(tags.get("DateTimeOriginal") or tags.get("DateTime") or "")
    m = YEAR_RE.search(date_text)
    return m.group(1) if m else None


def _claimed_media_year(text: str) -> str | None:
    """A year counts only when a media word sits close to it, e.g. '2026 flood photo'."""
    for m in YEAR_RE.finditer(text):
        window = text[max(0, m.start() - 80): m.end() + 80]
        if MEDIA_RE.search(window):
            return m.group(1)
    return None


def analyze_text_and_crossmodal(
    text: str,
    image_result: dict[str, Any] | None = None,
    enable_live_search: bool = True,
) -> dict[str, Any]:
    clean = text.strip()
    stylo = compute_stylometry(clean)
    stylo_risk = float(stylo["stylometry_risk"] or 0.0)
    sources = retrieve_evidence(clean) if (enable_live_search and clean) else []

    # Share of the claim's meaningful words found in the best matching source.
    coverage = 0.0
    claim_kw = _keywords(clean)
    if sources and claim_kw:
        for s in sources:
            src_kw = _keywords(f"{s['title']} {s['snippet']}")
            coverage = max(coverage, len(claim_kw & src_kw) / len(claim_kw))

    debunk_hits: list[str] = []
    debunk_signal = 0.0
    grounding_risk: float | None = None

    if sources:
        source_text = " ".join(f"{s['title']} {s['snippet']}" for s in sources).lower()
        debunk_hits = sorted(p for p, rx in DEBUNK_PATTERNS.items() if rx.search(source_text))
        debunk_signal = min(len(debunk_hits) / 3.0, 1.0)
        grounding_risk = 1.0 - min(coverage / 0.5, 1.0)
        text_misinfo_prob = 0.45 * stylo_risk + 0.40 * grounding_risk + 0.15 * debunk_signal
    else:
        # No live evidence: judge only on wording. Being offline is not evidence of fakeness.
        text_misinfo_prob = stylo_risk

    text_misinfo_prob = float(min(max(text_misinfo_prob, 0.0), 1.0))

    ooc_flag = False
    crossmodal = 0.0
    ooc_reason = "No image paired for cross-modal verification."

    if image_result is not None and image_result.get("error") is None:
        img_prob_raw = image_result.get("image_manipulation_prob")
        if img_prob_raw is not None:
            img_prob = float(img_prob_raw)
            exif_year = _exif_year(image_result)
            claimed_year = _claimed_media_year(clean)

            if exif_year and claimed_year and exif_year != claimed_year:
                ooc_flag = True
                crossmodal = 0.85
                ooc_reason = (
                    f"Date conflict: the image's metadata shows {exif_year}, "
                    f"but the claim describes the media as {claimed_year}."
                )
            elif img_prob < 0.42 and text_misinfo_prob >= 0.6 and debunk_signal >= 0.34:
                ooc_flag = True
                crossmodal = float(min(max(0.55 + 0.40 * text_misinfo_prob, 0.0), 1.0))
                ooc_reason = (
                    "Possible out-of-context use: the image looks authentic, but the caption "
                    "matches debunk or fact-check language in live sources."
                )
            else:
                crossmodal = float(min(max(abs(img_prob - text_misinfo_prob) * 0.5, 0.0), 1.0))
                ooc_reason = "No strong out-of-context conflict between the image and the claim."

    return {
        "error": None,
        "stylometry": stylo,
        "sources": sources,
        "live_evidence_found": bool(sources),
        "semantic_similarity": round(coverage, 4),
        "debunk_hits": debunk_hits,
        "debunk_signal": round(debunk_signal, 4),
        "grounding_risk": None if grounding_risk is None else round(grounding_risk, 4),
        "text_misinfo_prob": round(text_misinfo_prob, 4),
        "ooc_mismatch_flag": ooc_flag,
        "crossmodal_mismatch_score": round(crossmodal, 4),
        "ooc_reason": ooc_reason,
    }