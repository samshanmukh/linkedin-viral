import math
import re


NUMERIC_FEATURES = (
    "followers",
    "days_ago",
    "user_posts",
    "user_articles",
    "content_char_count",
    "content_word_count",
    "hashtag_count",
    "embedded_link_count",
    "image_count",
    "video_count",
    "tagged_company_count",
    "tagged_people_count",
    "more_relevant_posts_count",
    "has_image",
    "has_video",
    "is_repost",
)
FEATURE_VERSION = 7

_BINARY_FEATURES = {"has_image", "has_video", "is_repost"}
_COUNT_SCALE = 10.0
_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+|\blnkd\.in/\S+", re.IGNORECASE)
_HASHTAG_PATTERN = re.compile(r"(?<!\w)#\w+")


def normalize_numeric_features(values):
    normalized = []
    observed_mask = []
    for name in NUMERIC_FEATURES:
        raw_value = values.get(name)
        is_observed = raw_value is not None and raw_value != ""
        if is_observed:
            try:
                value = float(raw_value)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Numeric feature {name!r} must be a number.") from error
            if not math.isfinite(value):
                raise ValueError(f"Numeric feature {name!r} must be finite.")
        else:
            value = 0.0
        observed_mask.append(float(is_observed))
        if name in _BINARY_FEATURES:
            normalized.append(float(value > 0))
        else:
            scale = 5.0 if name == "days_ago" else _COUNT_SCALE
            normalized.append(math.log1p(max(0.0, value)) / scale)
    return normalized, observed_mask


def prediction_feature_values(post_text, image_url="", followers=None, days_ago=None, metadata=None):
    if not isinstance(post_text, str):
        raise ValueError("Post text must be a string.")
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError("Prediction metadata must be a JSON object.")
    values = dict(metadata or {})
    image_url = image_url or values.get("image_url", "")
    if image_url is None:
        image_url = ""
    if not isinstance(image_url, str):
        raise ValueError("Image URL must be a string.")
    if followers is not None:
        values.setdefault("followers", followers)
    if days_ago is not None:
        values.setdefault("days_ago", days_ago)
    values.setdefault("content_char_count", len(post_text))
    values.setdefault("content_word_count", len(post_text.split()))
    values.setdefault("hashtag_count", len(_HASHTAG_PATTERN.findall(post_text)))
    link_count = len(_URL_PATTERN.findall(post_text))
    values.setdefault("embedded_link_count", link_count)
    if image_url:
        values.setdefault("image_count", 1)
        values.setdefault("has_image", 1)
    return values
