import argparse
import json
import os
from urllib.parse import urlparse

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError, sync_playwright

from scrape_linkedin import save_posts_checkpoint, scrape_profile_followers


def _login_required(page):
    login_path_parts = ("/login", "/uas/login", "/checkpoint", "/challenge")
    current_path = urlparse(page.url).path.lower()
    if any(part in current_path for part in login_path_parts):
        return True

    login_fields = page.locator(
        "input[id='username'], input[name='session_key'], "
        "input[id='password'], input[name='session_password']"
    )
    return login_fields.count() > 0


def is_linkedin_profile_url(url):
    if not isinstance(url, str):
        return False
    parsed = urlparse(url)
    hostname = parsed.hostname or ""
    is_linkedin_host = hostname == "linkedin.com" or hostname.endswith(".linkedin.com")
    is_profile_path = parsed.path.startswith(("/in/", "/company/"))
    return parsed.scheme == "https" and is_linkedin_host and is_profile_path


def update_followers(posts_json="posts.json", headless=False):
    with open(posts_json, "r", encoding="utf-8") as input_file:
        data = json.load(input_file)
    posts = data.get("posts")
    if not isinstance(posts, list):
        raise ValueError(f"{posts_json} must contain a 'posts' list.")

    author_urls = list(dict.fromkeys(
        post.get("author_url")
        for post in posts
        if isinstance(post, dict) and is_linkedin_profile_url(post.get("author_url"))
    ))
    if not author_urls:
        raise ValueError(f"No valid LinkedIn author URLs were found in {posts_json}.")

    user_data_dir = os.path.expanduser("~/.playwright_linkedin_profile")
    os.makedirs(user_data_dir, exist_ok=True)

    updated_count = 0
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch_persistent_context(
            user_data_dir=user_data_dir,
            headless=headless,
            viewport={"width": 1280, "height": 800}
        )
        try:
            login_page = browser.pages[0] if browser.pages else browser.new_page()
            login_page.goto("https://www.linkedin.com/feed/", wait_until="domcontentloaded")
            login_page.wait_for_timeout(2000)

            if _login_required(login_page):
                if headless:
                    raise RuntimeError(
                        "This LinkedIn session is not logged in. Run without --headless "
                        "once to sign in, then retry."
                    )
                print("\n[!] LinkedIn login required.")
                print("Log in in the browser, wait for the feed, then press Enter here.\n")
                input("Press Enter after logging in...")
                login_page.goto("https://www.linkedin.com/feed/", wait_until="domcontentloaded")
                login_page.wait_for_timeout(3000)
                if _login_required(login_page):
                    raise RuntimeError(
                        "LinkedIn login was not completed. Finish signing in or verification "
                        "in the browser, then run this script again."
                    )

            profile_page = browser.new_page()
            next_checkpoint = 10
            for index, author_url in enumerate(author_urls, start=1):
                author_name = next(
                    (
                        post.get("author", "")
                        for post in posts
                        if isinstance(post, dict) and post.get("author_url") == author_url
                    ),
                    ""
                )
                print(
                    f"Looking up follower count {index}/{len(author_urls)}: "
                    f"{author_name or author_url}"
                )

                try:
                    followers = scrape_profile_followers(profile_page, author_url)
                except PlaywrightTimeoutError as error:
                    print(f"Timed out reading {author_url}: {error}")
                    followers = None

                if followers is None:
                    print(f"No follower count found for {author_url}; keeping saved value.")
                else:
                    for post in posts:
                        if isinstance(post, dict) and post.get("author_url") == author_url:
                            post["followers"] = followers
                    updated_count += 1

                progress = index * 100 / len(author_urls)
                if progress >= next_checkpoint:
                    save_posts_checkpoint(posts_json, posts)
                    print(f"Checkpoint saved at {progress:.0f}%.")
                    next_checkpoint = (int(progress // 10) + 1) * 10

            save_posts_checkpoint(posts_json, posts)
            print(
                f"Updated follower counts for {updated_count} of "
                f"{len(author_urls)} unique authors in {posts_json}."
            )
        finally:
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Refresh follower counts for authors already saved in posts.json."
    )
    parser.add_argument("--posts", default="posts.json", help="Path to the posts JSON file.")
    parser.add_argument("--headless", action="store_true", help="Run the browser without a window.")
    arguments = parser.parse_args()
    update_followers(arguments.posts, headless=arguments.headless)
