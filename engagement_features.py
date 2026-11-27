"""Hand-crafted features for the engagement model.

Shared by training (engagement_model.py), evaluation (evaluate.py) and the web
server, so the model always sees features computed the same way.
"""

import math
import re

import numpy as np

_URL = re.compile(r"https?://\S+|www\.\S+|\blnkd\.in/\S+", re.IGNORECASE)
_HASHTAG = re.compile(r"(?<!\w)#\w+")
_MENTION = re.compile(r"(?<!\w)@\w+")
_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿⬀-⯿]")
_NUMBERED = re.compile(r"^\s*(\d+[.)]|[-•▪➡✅👉→*])\s+", re.MULTILINE)
_SENTENCE = re.compile(r"[.!?]+(\s|$)")
_FIRST_PERSON = re.compile(r"\b(i|i'm|i’m|i've|i’ve|my|me)\b", re.IGNORECASE)
_YOU = re.compile(r"\b(you|your|you're|you’re)\b", re.IGNORECASE)
_CTA = re.compile(
    r"\b(comment|share|thoughts|what do you think|let me know|agree|repost|follow|dm me|link in)\b",
    re.IGNORECASE,
)
_ANNOUNCE = re.compile(
    r"\b(excited|thrilled|proud|happy to (share|announce)|announce|launch|joined|new role|promoted|milestone|grateful)\b",
    re.IGNORECASE,
)


def _log(value):
    return math.log1p(max(0.0, float(value)))


def text_features(text):
    text = text or ""
    words = text.split()
    lines = [line for line in text.splitlines() if line.strip()]
    first_line = lines[0] if lines else ""
    letters = [c for c in text if c.isalpha()]
    sentences = max(1, len(_SENTENCE.findall(text)))
    word_count = len(words)
    return {
        "log_chars": _log(len(text)),
        "log_words": _log(word_count),
        "lines": min(len(lines), 60),
        "blank_line_ratio": text.count("\n\n") / max(1, len(lines)),
        "avg_words_per_sentence": word_count / sentences,
        "first_line_words": len(first_line.split()),
        "hook_is_question": float(first_line.strip().endswith("?")),
        "questions": min(text.count("?"), 10),
        "ends_with_question": float(text.strip().endswith("?")),
        "exclamations": min(text.count("!"), 10),
        "hashtags": min(len(_HASHTAG.findall(text)), 30),
        "mentions": min(len(_MENTION.findall(text)), 20),
        "links": min(len(_URL.findall(text)), 10),
        "emojis": min(len(_EMOJI.findall(text)), 30),
        "list_items": min(len(_NUMBERED.findall(text)), 30),
        "first_person_rate": len(_FIRST_PERSON.findall(text)) / max(1, word_count),
        "you_rate": len(_YOU.findall(text)) / max(1, word_count),
        "has_cta": float(bool(_CTA.search(text))),
        "is_announcement": float(bool(_ANNOUNCE.search(text))),
        "uppercase_ratio": sum(c.isupper() for c in letters) / max(1, len(letters)),
    }


def post_features(post, include_days_ago=True):
    followers = post.get("followers")
    features = {
        "log_followers": _log(followers) if followers else 0.0,
        "followers_missing": float(not followers),
        "log_user_posts": _log(post.get("user_posts") or 0),
        "log_user_articles": _log(post.get("user_articles") or 0),
        "has_image": float(bool(post.get("has_image") or post.get("image_url") or post.get("image_count"))),
        "has_video": float(bool(post.get("has_video") or post.get("video_count"))),
        "is_repost": float(bool(post.get("is_repost"))),
        "tagged_people": min(post.get("tagged_people_count") or 0, 20),
        "tagged_companies": min(post.get("tagged_company_count") or 0, 20),
    }
    if include_days_ago:
        days = post.get("days_ago")
        features["log_days_ago"] = _log(days) if days is not None else 0.0
        features["days_missing"] = float(days is None)
    features.update(text_features(post.get("content", "")))
    return features


def feature_matrix(posts, include_days_ago=False):
    rows = [post_features(p, include_days_ago) for p in posts]
    names = list(rows[0])
    return np.array([[row[n] for n in names] for row in rows], dtype=float), names
