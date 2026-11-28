import argparse
from datetime import datetime, timezone
import html
import json
import math
import os
import re
import tempfile


_REMOVED = object()
_DEFAULTS = {
    "content": "",
    "author_url": "",
    "image_url": "",
    "followers": None,
    "days_ago": None,
    "likes": None,
    "comments": None,
    "is_repost": None,
    "user_posts": None,
    "user_articles": None,
    "content_char_count": None,
    "content_word_count": None,
    "hashtag_count": None,
    "embedded_link_count": None,
    "image_count": None,
    "video_count": None,
    "visible_comment_count": None,
    "visible_comment_reactions": None,
    "tagged_company_count": None,
    "tagged_people_count": None,
    "more_relevant_posts_count": None,
    "has_image": None,
    "has_video": None,
}
_STRING_FIELDS = ("content", "author_url", "image_url")
_NUMERIC_FIELDS = tuple(key for key in _DEFAULTS if key not in _STRING_FIELDS)
_OPTIONAL_PROFILE_FIELDS = ("user_posts", "user_articles")
_SPARSE_FIELDS = {
    "author",
    "reposts",
    "num_connections",
    "video_duration",
    "document_page_count",
    "more_articles_by_user_count",
    "external_link_count",
    "repost_attachment_count",
    "repost_hashtag_count",
    "repost_tagged_company_count",
    "repost_tagged_people_count",
    "comments_available",
    "user_posts_available",
    "user_articles_available",
}


def _clean_value(value, removed_count):
    if isinstance(value, str):
        if "*" in value:
            removed_count[0] += 1
            return _REMOVED
        value = value.strip()
        return value if value else _REMOVED
    if isinstance(value, list):
        cleaned = []
        for item in value:
            item = _clean_value(item, removed_count)
            if item is not _REMOVED:
                cleaned.append(item)
        return cleaned
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            if not isinstance(key, str) or "*" in key:
                removed_count[0] += 1
                continue
            item = _clean_value(item, removed_count)
            if item is not _REMOVED:
                cleaned[key] = item
        return cleaned
    if isinstance(value, float) and not math.isfinite(value):
        return _REMOVED
    return value


def _first_url(value):
    if isinstance(value, str):
        return value if value.startswith(("https://", "http://")) else ""
    if isinstance(value, list):
        for item in value:
            result = _first_url(item)
            if result:
                return result
    if isinstance(value, dict):
        for item in value.values():
            result = _first_url(item)
            if result:
                return result
    return ""


def _number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) if math.isfinite(value) else None
    return None


def _integer(value):
    number = _number(value)
    if number is None:
        return None
    return int(number) if number.is_integer() else number


def _item_count(value):
    if value is _REMOVED or value is None:
        return None
    if isinstance(value, (list, dict)):
        return len(value)
    return None


def _contains_censored(value):
    if isinstance(value, str):
        return "*" in value
    if isinstance(value, list):
        return any(_contains_censored(item) for item in value)
    if isinstance(value, dict):
        return any(
            "*" in str(key) or _contains_censored(item)
            for key, item in value.items()
        )
    return False


def _count_field(source, cleaned, key):
    if not isinstance(source, dict) or key not in source:
        return None
    raw_value = source[key]
    if raw_value is None or _contains_censored(raw_value):
        return None
    return _item_count(cleaned.get(key, _REMOVED))


def _visible_comment_reactions(source_comments, cleaned_comments):
    if source_comments is None or _contains_censored(source_comments):
        return None
    if not isinstance(source_comments, list) or not isinstance(cleaned_comments, list):
        return None
    total = 0
    for comment in cleaned_comments:
        if not isinstance(comment, dict):
            return None
        reactions = _integer(comment.get("num_reactions"))
        if reactions is None:
            return None
        total += reactions
    return total


def _post_days_ago(post):
    posted_at = post.get("date_posted") or post.get("timestamp")
    if not isinstance(posted_at, str):
        return None
    try:
        posted = datetime.fromisoformat(posted_at.replace("Z", "+00:00"))
    except ValueError:
        return None
    if posted.tzinfo is None:
        posted = posted.replace(tzinfo=timezone.utc)
    delta = datetime.now(timezone.utc) - posted.astimezone(timezone.utc)
    return max(0.0, delta.total_seconds() / 86400.0)


def _content_from(post):
    for key in ("post_text", "original_post_text"):
        content = post.get(key)
        if isinstance(content, str) and content:
            return content
    markup = post.get("post_text_html")
    if isinstance(markup, str):
        markup = re.sub(r"(?i)<br\s*/?>", "\n", markup)
        content = re.sub(r"<[^>]*>", "", markup)
        content = html.unescape(content).strip()
        if content:
            return content
    return ""


def _to_training_post(source, removed_count=None):
    if removed_count is None:
        removed_count = [0]
    clean_source = _clean_value(source, removed_count)
    if clean_source is _REMOVED:
        clean_source = {}

    content = _content_from(clean_source)
    post = dict(_DEFAULTS)
    post["content"] = content
    has_content_value = any(
        key in source and source[key] is not None and not _contains_censored(source[key])
        for key in ("post_text", "original_post_text", "post_text_html")
    )
    if has_content_value:
        post["content_char_count"] = len(content)
        post["content_word_count"] = len(content.split())

    author_url = clean_source.get("use_url")
    if isinstance(author_url, str) and author_url.startswith(("https://", "http://")):
        post["author_url"] = author_url

    image_url = (
        _first_url(clean_source.get("images"))
        or _first_url(clean_source.get("video_thumbnail"))
        or _first_url(clean_source.get("document_cover_image"))
    )
    if image_url:
        post["image_url"] = image_url

    post["followers"] = _number(clean_source.get("user_followers"))

    days_ago = _post_days_ago(clean_source)
    if days_ago is not None:
        post["days_ago"] = days_ago

    post["likes"] = _integer(clean_source.get("num_likes"))
    post["comments"] = _integer(clean_source.get("num_comments"))

    for source_key in _OPTIONAL_PROFILE_FIELDS:
        value = _integer(clean_source.get(source_key))
        if value is not None:
            post[source_key] = value

    count_fields = {
        "hashtag_count": "hashtags",
        "embedded_link_count": "embedded_links",
        "image_count": "images",
        "video_count": "videos",
        "visible_comment_count": "top_visible_comments",
        "tagged_company_count": "tagged_companies",
        "tagged_people_count": "tagged_people",
        "more_relevant_posts_count": "more_relevant_posts",
    }
    for output_key, source_key in count_fields.items():
        post[output_key] = _count_field(source, clean_source, source_key)

    source_comments = source.get("top_visible_comments")
    clean_comments = clean_source.get("top_visible_comments")
    post["visible_comment_reactions"] = _visible_comment_reactions(
        source_comments, clean_comments
    )

    source_repost = source.get("repost")
    repost = clean_source.get("repost")
    if isinstance(source_repost, dict) and isinstance(repost, dict):
        repost_fields = (
            "repost_id",
            "repost_url",
            "repost_text",
            "repost_user_id",
            "repost_user_name",
        )
        known_repost = any(
            source_repost.get(key)
            and (
                not isinstance(source_repost[key], str)
                or source_repost[key].strip()
            )
            and not _contains_censored(source_repost[key])
            for key in repost_fields
        )
        censored_repost = any(
            _contains_censored(source_repost.get(key))
            for key in repost_fields
            if source_repost.get(key) is not None
        )
        if known_repost:
            post["is_repost"] = 1
        elif not censored_repost:
            post["is_repost"] = 0

    if image_url:
        post["has_image"] = 1
    elif post["image_count"] is not None:
        post["has_image"] = int(post["image_count"] > 0)

    if post["video_count"] is not None:
        post["has_video"] = int(post["video_count"] > 0)
    elif _first_url(clean_source.get("video_thumbnail")):
        post["has_video"] = 1
    return post


def _post_identity(post):
    content = post.get("content", "")
    if isinstance(content, str):
        content = " ".join(content.split())
    return (
        content,
        post.get("author_url", ""),
        post.get("image_url", ""),
        post.get("followers"),
        post.get("likes"),
    )


def _load_posts(path, source_file=False):
    with open(path, "r", encoding="utf-8-sig") as input_file:
        data = json.load(input_file)
    if source_file:
        if not isinstance(data, list):
            raise ValueError(f"{path} must contain a JSON list of posts.")
        if any(not isinstance(item, dict) for item in data):
            raise ValueError(f"Every item in {path} must be a JSON object.")
        return data
    if not isinstance(data, dict) or not isinstance(data.get("posts"), list):
        raise ValueError(f"{path} must contain a 'posts' list.")
    if any(not isinstance(item, dict) for item in data["posts"]):
        raise ValueError(f"Every item in {path}'s 'posts' list must be an object.")
    return data["posts"]


def _save_posts(path, posts):
    output_dir = os.path.dirname(os.path.abspath(path))
    file_descriptor, temporary_path = tempfile.mkstemp(
        dir=output_dir,
        prefix=os.path.basename(path) + ".",
        suffix=".tmp",
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as output_file:
            json.dump({"posts": posts}, output_file, indent=2, ensure_ascii=False, allow_nan=False)
            output_file.write("\n")
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def merge_posts(source_json, output_json, dry_run=False):
    source_posts = _load_posts(source_json, source_file=True)
    removed_count = [0]
    incoming_posts = [
        _to_training_post(source, removed_count) for source in source_posts
    ]
    source_identities = {_post_identity(post) for post in incoming_posts}

    loaded_posts = _load_posts(output_json)
    existing_posts = []
    for post in loaded_posts:
        normalized_post = {
            key: value
            for key, value in post.items()
            if key != "source_data" and key not in _SPARSE_FIELDS
        }
        for key, value in _DEFAULTS.items():
            normalized_post.setdefault(key, value)
        for key in _STRING_FIELDS:
            if not isinstance(normalized_post.get(key), str):
                normalized_post[key] = ""
        for key in _NUMERIC_FIELDS:
            value = _number(normalized_post.get(key))
            normalized_post[key] = value if value is not None else _DEFAULTS[key]
        if _post_identity(normalized_post) in source_identities:
            existing_posts.append(normalized_post)
    identity_indexes = {
        _post_identity(post): index for index, post in enumerate(existing_posts)
    }

    additions = []
    updated_count = 0
    for post in incoming_posts:
        identity = _post_identity(post)
        if identity in identity_indexes:
            index = identity_indexes[identity]
            # A repeat within the incoming batch points into additions, not existing_posts.
            target = (existing_posts[index] if index < len(existing_posts)
                      else additions[index - len(existing_posts)])
            target.update(post)
            updated_count += 1
            continue
        additions.append(post)
        identity_indexes[identity] = len(existing_posts) + len(additions) - 1

    print(
        f"Found {len(source_posts)} source posts; "
        f"discarding {len(loaded_posts) - len(existing_posts)} non-export posts; "
        f"{len(additions)} new posts; "
        f"{updated_count} existing posts enriched; "
        f"{removed_count[0]} masked values removed."
    )
    if dry_run:
        print(f"Dry run: {len(existing_posts)} existing posts would become "
              f"{len(existing_posts) + len(additions)} posts in {output_json}.")
        return

    _save_posts(output_json, existing_posts + additions)
    print(f"Saved {len(existing_posts) + len(additions)} posts to {output_json}.")


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description="Merge a LinkedIn post export into the training posts.json file."
    )
    parser.add_argument(
        "--input",
        default=os.path.join(script_dir, "LinkedIn posts.json"),
        help="Source export JSON.",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(script_dir, "posts.json"),
        help="Destination posts JSON.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report changes without writing.")
    arguments = parser.parse_args()
    merge_posts(arguments.input, arguments.output, dry_run=arguments.dry_run)


if __name__ == "__main__":
    main()
