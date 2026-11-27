import os
import json
import time
import re
import tempfile
from urllib.parse import urljoin
from playwright.sync_api import (
    Error as PlaywrightError,
    TimeoutError as PlaywrightTimeoutError,
    sync_playwright,
)

POST_CARD_SELECTOR = (
    "div.feed-shared-update-v2, "
    "div.occludable-update, "
    "div[data-urn*='urn:li:activity:'], "
    "div[data-id*='urn:li:activity:'], "
    "div[role='listitem'][componentkey^='update-card-focus']"
)

POST_TEXT_SELECTOR = (
    "[data-testid='expandable-text-box'], "
    ".feed-shared-update-v2__commentary, "
    ".update-components-text, "
    ".feed-shared-inline-show-more-text"
)

FOLLOWER_COUNT_PATTERN = re.compile(
    r"(?<![\w])([\d][\d,.]*(?:\s*[KMB])?\+?)\s+followers\b",
    re.IGNORECASE
)
REACTION_COUNT_PATTERN = re.compile(
    r"^\s*([\d,.]+)\s*([KMB]?)\s+reactions?\s*$",
    re.IGNORECASE
)
REACTION_COUNT_IN_TEXT_PATTERN = re.compile(
    r"(?<![\d,.])([\d,.]+)\s*([KMB]?)\s+reactions?\b",
    re.IGNORECASE
)
LIKE_BUTTON_SELECTOR = "button[aria-label^='Reaction button state:']"

SCROLL_FEED_SCRIPT = """(selector) => {
    const root = document.scrollingElement || document.documentElement;
    const card = document.querySelector(selector);
    const canScroll = (element) => {
        const overflowY = getComputedStyle(element).overflowY;
        return /^(auto|scroll|overlay)$/.test(overflowY)
            && element.scrollHeight > element.clientHeight + 1;
    };

    let target = card;
    while (target && target !== document.body && target !== document.documentElement) {
        if (canScroll(target)) break;
        target = target.parentElement;
    }
    if (!target || target === document.body || target === document.documentElement) {
        target = root;
    }

    const before = target.scrollTop;
    const maxScroll = Math.max(0, target.scrollHeight - target.clientHeight);
    const jitter = (Math.random() - 0.5) * 40; // random in [-20, +20]
    const step = Math.max(
    400,
    Math.floor(target.clientHeight * 1.25 + jitter)
    );
    target.scrollTop = Math.min(maxScroll, before + step);
    if (target === root) window.scrollTo(0, target.scrollTop);

    return {
        moved: target.scrollTop > before,
        target: target.id || target.getAttribute('aria-label') || target.tagName,
        scrollTop: target.scrollTop,
        maxScroll
    };
}"""

def parse_relative_time(time_str):
    """Convert LinkedIn relative time strings (e.g., '2h', '3d', '1w', '1mo') to approximate days_ago."""
    time_str = time_str.strip().lower()
    if not time_str:
        return 1.0
    
    match = re.search(
        r"(\d+(?:[.,]\d+)?)\s*(mo|months?|m|minutes?|mins?|h|hours?|d|days?|w|weeks?|y|years?)\b",
        time_str
    )
    if not match:
        return 1.0
        
    val = float(match.group(1).replace(",", "."))
    unit = match.group(2)
    
    if unit.startswith("mo") or unit.startswith("month"):
        return val * 30.4375
    if unit in ("m", "minute", "minutes", "min", "mins"):
        return max(0.01, val / 1440.0)
    if unit == "h" or unit.startswith("hour"):
        return max(0.05, val / 24.0)
    if unit == "d" or unit.startswith("day"):
        return val
    if unit == "w" or unit.startswith("week"):
        return val * 7
    if unit == "y" or unit.startswith("year"):
        return val * 365
    return 1.0

def parse_count(count_str):
    """Parse social count strings like '1.2K', '45', '3M' into integers."""
    if not count_str:
        return 0.0
    count_str = count_str.strip().upper().replace(',', '')
    match = re.search(r'([\d\.]+)\s*([KMB]?)', count_str)
    if not match:
        try:
            return float(count_str)
        except ValueError:
            return 0.0
    val = float(match.group(1))
    suffix = match.group(2)
    if suffix == 'K':
        val *= 1000.0
    elif suffix == 'M':
        val *= 1000000.0
    elif suffix == 'B':
        val *= 1000000000.0
    return val

def parse_follower_count(text):
    """Return a visible LinkedIn follower count, or None when it is not shown."""
    match = FOLLOWER_COUNT_PATTERN.search(text)
    if not match:
        return None
    return parse_count(match.group(1).replace("+", ""))

def extract_likes(post):
    """Read the post's Like button count, then fall back to reaction totals."""
    for button_text in post.locator(LIKE_BUTTON_SELECTOR).all_inner_texts():
        count_match = re.search(r"[\d,.]+\s*[KMB]?", button_text, re.IGNORECASE)
        if count_match:
            return parse_count(count_match.group(0))

    for link_text in post.locator("a").all_inner_texts():
        reaction_match = REACTION_COUNT_PATTERN.fullmatch(link_text)
        if reaction_match:
            return parse_count("".join(reaction_match.groups()))

    legacy_likes_locator = post.locator(
        "span.social-details-social-counts__reactions-count, "
        "button[aria-label*='reactions'] span, "
        "span.social-details-social-counts__item--right-aligned"
    )
    if legacy_likes_locator.count() > 0:
        return parse_count(legacy_likes_locator.first.inner_text())

    reaction_match = REACTION_COUNT_IN_TEXT_PATTERN.search(post.inner_text())
    if reaction_match:
        return parse_count("".join(reaction_match.groups()))
    return 0.0

def find_author(post):
    """Return a post author's visible name and profile link."""
    profile_links = post.locator("a[href*='/in/'], a[href*='/company/']")
    follow_button = post.locator("button[aria-label^='Follow ']")

    if follow_button.count() > 0:
        follow_label = follow_button.first.get_attribute("aria-label") or ""
        author_name = follow_label[len("Follow "):].strip()
        if author_name:
            matching_link = profile_links.filter(has_text=author_name)
            if matching_link.count() > 0:
                link = matching_link.first
                return author_name, link.get_attribute("href") or ""

    for index in range(profile_links.count()):
        link = profile_links.nth(index)
        aria_label = (link.get_attribute("aria-label") or "").lower()
        if "profile" in aria_label and not aria_label.startswith("view "):
            return link.inner_text().strip(), link.get_attribute("href") or ""
    return "", ""

def scrape_profile_followers(profile_page, profile_url):
    """Open an author's profile and read its visible follower count."""
    try:
        profile_page.goto(profile_url, wait_until="commit")
    except PlaywrightError as error:
        if "net::ERR_ABORTED" not in str(error):
            raise
        print(f"Profile navigation redirected while opening {profile_url}; waiting for it to settle.")

    try:
        profile_page.wait_for_load_state("domcontentloaded", timeout=15000)
    except PlaywrightTimeoutError:
        return None
    profile_page.wait_for_timeout(1500)

    for paragraph_text in profile_page.locator("p").all_inner_texts():
        followers = parse_follower_count(paragraph_text)
        if followers is not None:
            return followers

    main = profile_page.locator("main")
    if main.count() > 0:
        profile_text = main.first.inner_text(timeout=5000)
    else:
        profile_text = profile_page.locator("body").inner_text(timeout=5000)
    return parse_follower_count(profile_text)

def save_posts_checkpoint(output_json, posts):
    """Atomically save the latest scrape progress."""
    output_dir = os.path.dirname(os.path.abspath(output_json))
    prefix = os.path.basename(output_json) + "."
    file_descriptor, temporary_path = tempfile.mkstemp(
        dir=output_dir,
        prefix=prefix,
        suffix=".tmp"
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as output_file:
            json.dump({"posts": posts}, output_file, indent=2, ensure_ascii=False)
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary_path, output_json)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)

def scrape_linkedin_feed(output_json="posts.json", scroll_count=10, headless=False):
    """
    Launches Playwright, navigates to LinkedIn feed, scrolls to load posts,
    extracts content, image URLs, follower counts, recency, and likes,
    and saves them in the posts.json schema expected by LinkedInDataset.
    """
    print("Launching Playwright browser...")
    with sync_playwright() as p:
        # Launch browser (persistent context or standard context with user data dir for login session)
        user_data_dir = os.path.expanduser("~/.playwright_linkedin_profile")
        os.makedirs(user_data_dir, exist_ok=True)
        
        browser = p.chromium.launch_persistent_context(
            user_data_dir=user_data_dir,
            headless=headless,
            viewport={"width": 1280, "height": 800}
        )
        
        page = browser.pages[0] if browser.pages else browser.new_page()
        
        print("Navigating to LinkedIn feed (https://www.linkedin.com/feed/)...")
        page.goto("https://www.linkedin.com/feed/", wait_until="domcontentloaded")
        page.wait_for_timeout(2000)
        
        # Check if login is needed
        if "login" in page.url or "uas/login" in page.url or page.locator("input[id='username']").count() > 0:
            print("\n[!] LinkedIn login required.")
            print("Please log in manually in the browser window that just opened.")
            print("Once logged in and your feed is visible, press Enter here to resume scraping...\n")
            input("Press Enter after logging in...")
            page.wait_for_timeout(3000)
            if "login" in page.url.lower() or "uas/login" in page.url.lower():
                raise RuntimeError(
                    "LinkedIn is still showing the login page. Log in and wait for the feed "
                    "to appear before resuming the scraper."
                )

        try:
            page.locator(POST_CARD_SELECTOR).first.wait_for(state="attached", timeout=15000)
        except PlaywrightTimeoutError:
            pass

        print(f"Scrolling feed {scroll_count} times to load posts...")
        posts_data = {}
        next_feed_checkpoint = 10
        
        for i in range(scroll_count):
            print(f"Scroll iteration {i+1}/{scroll_count}...")
            
            # Extract posts currently rendered in the DOM
            post_elements = page.locator(POST_CARD_SELECTOR).all()
            print(f"Found {len(post_elements)} posts in DOM.")
            
            for post in post_elements:
                try:
                    # Extract post text content
                    text_locator = post.locator(POST_TEXT_SELECTOR)
                    content = text_locator.first.inner_text().strip() if text_locator.count() > 0 else ""
                    
                    if not content or len(content) < 5:
                        continue

                    post_key = content[:100]
                    if post_key in posts_data:
                        continue

                    author_name, author_href = find_author(post)
                    author_url = urljoin(page.url, author_href) if author_href else ""
                        
                    # Extract image URL if present
                    img_locator = post.locator(
                        "img.feed-shared-image__image, "
                        "img.update-components-image__image, "
                        "div.feed-shared-image img, "
                        "img[alt='View image'], "
                        "img[src*='/feedshare-'], "
                        "img[src*='/videocover-']"
                    )
                    image_url = ""
                    if img_locator.count() > 0:
                        image_url = img_locator.first.get_attribute("src") or ""
                        # Clean up blurry or data URIs if needed
                        if image_url.startswith("data:"):
                            image_url = ""
                            
                    likes = extract_likes(post)
                        
                    days_ago = parse_relative_time(post.inner_text())
                    posts_data[post_key] = {
                        "content": content,
                        "author": author_name,
                        "author_url": author_url,
                        "image_url": image_url,
                        "followers": 1000.0,
                        "days_ago": days_ago,
                        "likes": likes
                    }
                except Exception as e:
                    print(f"Could not read one feed post: {e}")
                    continue
                    
            scroll_result = page.evaluate(SCROLL_FEED_SCRIPT, POST_CARD_SELECTOR)
            if not scroll_result["moved"]:
                print(
                    "Feed did not scroll "
                    f"({scroll_result['target']}: {scroll_result['scrollTop']}/"
                    f"{scroll_result['maxScroll']})."
                )

            progress = (i + 1) * 100 / scroll_count
            if posts_data and progress >= next_feed_checkpoint:
                save_posts_checkpoint(output_json, list(posts_data.values()))
                print(
                    f"Feed checkpoint saved at {progress:.0f}% "
                    f"({len(posts_data)} posts)."
                )
                next_feed_checkpoint = (int(progress // 10) + 1) * 10
            time.sleep(3.5)
            
        posts_list = list(posts_data.values())
        print(f"Extracted {len(posts_list)} unique posts successfully.")

        if not posts_list:
            current_url = page.url
            page_title = page.title()
            browser.close()
            raise RuntimeError(
                "No LinkedIn posts could be extracted. The feed may still be loading, "
                "the session may need login/verification, or LinkedIn may have changed "
                f"its page markup (URL: {current_url!r}, title: {page_title!r}). "
                "Existing output was left unchanged."
            )

        author_urls = list(dict.fromkeys(
            post["author_url"] for post in posts_list if post["author_url"]
        ))
        follower_cache = {}
        profile_page = browser.new_page()
        next_profile_checkpoint = 10
        for index, author_url in enumerate(author_urls, start=1):
            author_name = next(
                post["author"] for post in posts_list if post["author_url"] == author_url
            )
            print(f"Looking up author {index}/{len(author_urls)}: {author_name or author_url}")
            try:
                follower_cache[author_url] = scrape_profile_followers(
                    profile_page, author_url
                )
            except PlaywrightTimeoutError as e:
                print(f"Timed out reading follower count at {author_url}: {e}")
                follower_cache[author_url] = None

            followers = follower_cache[author_url]
            if followers is None:
                print(
                    f"Follower count unavailable for {author_url}; "
                    "using the 1000 fallback."
                )
                followers = 1000.0
            for post in posts_list:
                if post["author_url"] == author_url:
                    post["followers"] = followers

            progress = index * 100 / len(author_urls)
            if progress >= next_profile_checkpoint:
                save_posts_checkpoint(output_json, posts_list)
                print(f"Author lookup checkpoint saved at {progress:.0f}%.")
                next_profile_checkpoint = (int(progress // 10) + 1) * 10

        if not author_urls:
            for post in posts_list:
                if not post["author_url"]:
                    print("Could not identify a post author; using 1000 followers.")

        print(f"Saved scraped posts to {output_json} successfully.")
        browser.close()

if __name__ == "__main__":
    import sys
    scrolls = 10
    headless = False
    for arg in sys.argv[1:]:
        if arg.startswith("--scrolls="):
            try:
                scrolls = int(arg.split("=")[1])
            except ValueError:
                pass
        elif arg == "--headless":
            headless = True
            
    scrape_linkedin_feed(output_json="posts.json", scroll_count=scrolls, headless=headless)
