from __future__ import annotations

import re
from typing import Any

import numpy as np
import requests
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SENSATIONAL_WORDS = {
    "shocking",
    "breaking",
    "exposed",
    "secret",
    "miracle",
    "unbelievable",
    "viral",
    "banned",
    "urgent",
    "leaked",
    "hoax",
    "conspiracy",
    "coverup",
    "guaranteed",
    "100%",
    "share immediately",
    "before deleted",
    "they don't want you to know",
    "mainstream media",
}

DEBUNK_MARKERS = {
    "false",
    "hoax",
    "fake",
    "misleading",
    "debunked",
    "fact check",
    "fact-check",
    "fabricated",
    "manipulated",
    "out of context",
    "old photo",
    "old video",
    "unrelated",
    "satire",
    "altered",
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def compute_stylometry(text: str) -> dict[str, Any]:
    """Extract clickbait, punctuation, capitalization, and lexical features."""
    clean = text.strip()
    words = re.findall(r"\b[a-zA-Z0-9']+\b", clean)
    lower_text = clean.lower()

    if not words:
        return {
            "word_count": 0,
            "sensational_hits": [],
            "stylometry_risk": 0.5,
            "caps_ratio": 0.0,
            "punctuation_score": 0.0,
            "lexical_diversity": 0.0,
        }

    hits = [w for w in SENSATIONAL_WORDS if w in lower_text]
    sensational_score = float(np.clip(len(hits) / 3.0, 0.0, 1.0))

    alpha_words = [w for w in words if len(w) >= 3 and w.isalpha()]
    caps_words = [w for w in alpha_words if w.isupper()]
    caps_ratio = float(len(caps_words) / max(len(alpha_words), 1))

    exclam_q = clean.count("!") + clean.count("?")
    punctuation_score = float(np.clip(exclam_q / 4.0, 0.0, 1.0))

    unique_ratio = float(len(set(w.lower() for w in words)) / len(words))
    # Very repetitive or overly terse claims raise slight risk
    diversity_risk = float(np.clip(1.0 - unique_ratio, 0.0, 1.0)) if len(words) > 12 else 0.25

    stylometry_risk = float(
        np.clip(
            0.45 * sensational_score
            + 0.25 * min(caps_ratio * 2.5, 1.0)
            + 0.20 * punctuation_score
            + 0.10 * diversity_risk,
            0.0,
            1.0,
        )
    )

    return {
        "word_count": len(words),
        "sensational_hits": sorted(hits),
        "caps_ratio": round(caps_ratio, 4),
        "punctuation_score": round(punctuation_score, 4),
        "lexical_diversity": round(unique_ratio, 4),
        "stylometry_risk": round(stylometry_risk, 4),
    }


def _search_duckduckgo(query: str, max_results: int = 4) -> list[dict[str, str]]:
    """Zero-key static HTML search on DuckDuckGo."""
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
    """Reliable zero-key fallback using Wikipedia Search API."""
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
            raw_snippet = item.get("snippet", "")
            clean_snippet = BeautifulSoup(raw_snippet, "html.parser").get_text(" ", strip=True)
            url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
            results.append({"title": title, "snippet": clean_snippet, "url": url, "source": "Wikipedia"})
    except Exception:
        return []
    return results


def retrieve_evidence(claim: str) -> list[dict[str, str]]:
    """Query DuckDuckGo first, then Wikipedia if needed."""
    short_query = " ".join(claim.strip().split()[:18])
    if not short_query:
        return []

    sources = _search_duckduckgo(short_query, max_results=4)
    if len(sources) < 2:
        wiki = _search_wikipedia(short_query, max_results=3)
        sources.extend(wiki)
    return sources[:5]


def analyze_text_and_crossmodal(
    text: str,
    image_result: dict[str, Any] | None = None,
    enable_live_search: bool = True,
) -> dict[str, Any]:
    """Analyze claim stylometry, live web corroboration, and Image-Text out-of-context mismatch."""
    stylo = compute_stylometry(text)
    sources = retrieve_evidence(text) if (enable_live_search and text.strip()) else []

    semantic_similarity = 0.0
    debunk_signal = 0.0
    debunk_hits: list[str] = []

    if sources and text.strip():
        corpus = [text] + [f"{s['title']} {s['snippet']}" for s in sources]
        try:
            vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            tfidf = vec.fit_transform(corpus)
            sims = cosine_similarity(tfidf[0:1], tfidf[1:]).flatten()
            semantic_similarity = float(np.max(sims)) if len(sims) else 0.0
        except ValueError:
            semantic_similarity = 0.0

        combined_evidence = " ".join(f"{s['title']} {s['snippet']}" for s in sources).lower()
        debunk_hits = sorted([m for m in DEBUNK_MARKERS if m in combined_evidence])
        debunk_signal = float(np.clip(len(debunk_hits) / 2.0, 0.0, 1.0))

    # Grounding risk: low similarity to real sources or explicit debunk markers raise risk
    if sources:
        grounding_risk = float(np.clip(0.55 * (1.0 - min(semantic_similarity * 2.2, 1.0)) + 0.45 * debunk_signal, 0.0, 1.0))
    else:
        grounding_risk = 0.55  # Neutral-elevated when offline or no corroboration found

    text_misinfo_prob = float(
        np.clip(
            0.45 * stylo["stylometry_risk"]
            + 0.35 * grounding_risk
            + 0.20 * debunk_signal,
            0.0,
            1.0,
        )
    )

    # Cross-Modal Out-of-Context (OOC) Check (when paired with an image)
    ooc_mismatch_flag = False
    ooc_reason = "No image paired for cross-modal verification."
    crossmodal_mismatch_score = 0.0

    if image_result is not None:
        img_prob = float(image_result.get("image_manipulation_prob", 0.5))
        exif_tags = image_result.get("exif", {}).get("tags_preview", {})
        exif_date = str(exif_tags.get("DateTimeOriginal", exif_tags.get("DateTime", "")))
        exif_years = re.findall(r"\b(20\d{2}|19\d{2})\b", exif_date)
        claim_years = re.findall(r"\b(20\d{2}|19\d{2})\b", text)

        year_conflict = False
        if exif_years and claim_years and exif_years[0] != claim_years[0]:
            year_conflict = True

        if year_conflict:
            ooc_mismatch_flag = True
            crossmodal_mismatch_score = 0.90
            ooc_reason = (
                f"Date conflict detected: image EXIF timestamp shows {exif_years[0]}, "
                f"but the paired claim references {claim_years[0]}."
            )
        elif img_prob < 0.48 and (text_misinfo_prob >= 0.55 or debunk_signal >= 0.5):
            ooc_mismatch_flag = True
            crossmodal_mismatch_score = float(np.clip(0.55 + 0.40 * text_misinfo_prob, 0.0, 1.0))
            ooc_reason = (
                "Potential Out-of-Context (OOC) Misinformation: the image appears visually authentic, "
                "but the accompanying caption carries high misinformation or debunk signals."
            )
        else:
            crossmodal_mismatch_score = float(np.clip(abs(img_prob - text_misinfo_prob) * 0.7, 0.0, 1.0))
            ooc_reason = "Image and text signals are consistent with no strong out-of-context conflict."

    return {
        "stylometry": stylo,
        "sources": sources,
        "semantic_similarity": round(semantic_similarity, 4),
        "debunk_hits": debunk_hits,
        "debunk_signal": round(debunk_signal, 4),
        "grounding_risk": round(grounding_risk, 4),
        "text_misinfo_prob": round(text_misinfo_prob, 4),
        "ooc_mismatch_flag": ooc_mismatch_flag,
        "crossmodal_mismatch_score": round(crossmodal_mismatch_score, 4),
        "ooc_reason": ooc_reason,
    }