"""Collect more LinkedIn posts through Bright Data's Web Scraper API, within a hard budget.

Seeds are the author/company URLs already in "LinkedIn posts.json". For each batch
of seeds it triggers "discover posts by profile URL", waits for the snapshot,
and appends the records to brightdata_raw/*.json. Spending is tracked from the
number of records actually returned, and the run stops before the budget cap.

Token: set BRIGHTDATA_API_TOKEN in your shell or in a .env file next to this script.

    .venv/bin/python brightdata_scrape.py --smoke          # 1 profile, ~5 posts (~$0.01)
    .venv/bin/python brightdata_scrape.py --budget 100     # full run
    .venv/bin/python brightdata_scrape.py --combine        # write "LinkedIn posts (all).json"
"""

import argparse
import glob
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(PROJECT_DIR, "brightdata_raw")
LEDGER = os.path.join(RAW_DIR, "ledger.json")
SEED_FILE = os.path.join(PROJECT_DIR, "LinkedIn posts.json")
API = "https://api.brightdata.com/datasets/v3"
DATASET_ID = os.environ.get("BRIGHTDATA_POSTS_DATASET_ID", "gd_lyy3tktm25m4avu764")
PRICE_PER_RECORD = 1.5 / 1000  # pay-as-you-go list price; a safety margin is applied below


def _token():
    token = os.environ.get("BRIGHTDATA_API_TOKEN")
    env_path = os.path.join(PROJECT_DIR, ".env")
    if not token and os.path.exists(env_path):
        for line in open(env_path, encoding="utf-8"):
            key, _, value = line.strip().partition("=")
            if key == "BRIGHTDATA_API_TOKEN":
                token = value.strip().strip('"').strip("'")
    if not token:
        sys.exit("Set BRIGHTDATA_API_TOKEN (shell or .env) first.")
    return token


def _request(method, path, token, body=None, params=None):
    url = f"{API}/{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def _clean_seed(url):
    parts = urllib.parse.urlsplit(url)
    host = "www.linkedin.com"
    return urllib.parse.urlunsplit(("https", host, parts.path.rstrip("/"), "", ""))


def load_seeds():
    """Authors from the original file plus every author found in earlier snapshots."""
    posts = json.load(open(SEED_FILE, encoding="utf-8"))
    for path in glob.glob(os.path.join(RAW_DIR, "sd_*.json")):
        posts += [r for r in json.load(open(path, encoding="utf-8")) if isinstance(r, dict)]
    seeds = {_clean_seed(p["use_url"]) for p in posts
             if p.get("use_url") and "*" not in p["use_url"]
             and ("/in/" in p["use_url"] or "/company/" in p["use_url"])}
    seeds = sorted(seeds)
    random.Random(0).shuffle(seeds)
    return seeds


def load_ledger():
    if os.path.exists(LEDGER):
        return json.load(open(LEDGER))
    return {"records": 0, "done_seeds": [], "snapshots": []}


def save_ledger(ledger):
    with open(LEDGER, "w") as f:
        json.dump(ledger, f, indent=1)


def run_batch(seeds, token, limit_per_input, start_date):
    inputs = [{"url": s, "start_date": start_date, "end_date": ""} for s in seeds]
    status, body = _request("POST", "trigger", token, inputs, {
        "dataset_id": DATASET_ID, "include_errors": "true", "type": "discover_new",
        "discover_by": "profile_url", "limit_per_input": limit_per_input})
    if status != 200:
        raise RuntimeError(f"trigger failed ({status}): {body[:500]!r}")
    snapshot = json.loads(body)["snapshot_id"]
    print(f"  snapshot {snapshot} triggered for {len(seeds)} profiles", flush=True)

    while True:
        time.sleep(20)
        status, body = _request("GET", f"progress/{snapshot}", token)
        state = json.loads(body).get("status") if status == 200 else f"http {status}"
        if state == "ready":
            break
        if state == "failed":
            raise RuntimeError(f"snapshot {snapshot} failed: {body[:500]!r}")
        print(f"  ...{state}", flush=True)

    for _ in range(10):
        status, body = _request("GET", f"snapshot/{snapshot}", token, params={"format": "json"})
        if status == 200:
            break
        time.sleep(15)  # 202 = still building the file
    else:
        raise RuntimeError(f"download failed for {snapshot} ({status})")
    records = json.loads(body)
    good = [r for r in records if isinstance(r, dict) and not r.get("error") and r.get("post_text")]
    with open(os.path.join(RAW_DIR, f"{snapshot}.json"), "w", encoding="utf-8") as f:
        json.dump(records, f)
    return snapshot, len(records), good


def combine():
    """Merge original + scraped raw records, de-duplicated by post id/url."""
    merged, seen = [], set()
    files = [SEED_FILE] + sorted(glob.glob(os.path.join(RAW_DIR, "sd_*.json")))
    for path in files:
        for r in json.load(open(path, encoding="utf-8")):
            if not isinstance(r, dict) or r.get("error") or not r.get("post_text"):
                continue
            key = r.get("id") or r.get("url")
            if key in seen:
                continue
            seen.add(key)
            merged.append(r)
    out = os.path.join(PROJECT_DIR, "LinkedIn posts (all).json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(merged, f)
    print(f"{len(merged)} unique posts -> {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=float, default=100.0, help="Hard cap in USD.")
    parser.add_argument("--batch", type=int, default=100, help="Profiles per snapshot.")
    parser.add_argument("--limit-per-input", type=int, default=40, help="Max posts per profile.")
    parser.add_argument("--start-date", default="2025-06-01T00:00:00.000Z",
                        help="Only posts after this date (older posts have settled engagement).")
    parser.add_argument("--smoke", action="store_true", help="1 profile, 5 posts, to check the setup.")
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()

    os.makedirs(RAW_DIR, exist_ok=True)
    if args.combine:
        return combine()

    token = _token()
    seeds = load_seeds()
    ledger = load_ledger()
    if args.smoke:
        snap, n, good = run_batch(seeds[:1], token, 5, args.start_date)
        ledger["records"] += n
        ledger["snapshots"].append(snap)
        save_ledger(ledger)
        print(f"smoke test: {n} records ({len(good)} usable), ~${n * PRICE_PER_RECORD:.3f}")
        if good:
            sample = good[0]
            print("fields:", sorted(sample))
            print({k: sample.get(k) for k in ("num_likes", "num_comments", "user_followers", "date_posted")})
        return

    cap_records = int(args.budget * 0.95 / PRICE_PER_RECORD)  # 5% margin under the cap
    todo = [s for s in seeds if s not in set(ledger["done_seeds"])]
    print(f"{len(todo)} seed profiles left; {ledger['records']} records used of a {cap_records} cap "
          f"(${args.budget:.0f} budget)")
    while todo:
        remaining = cap_records - ledger["records"]
        worst_case = args.batch * args.limit_per_input
        batch_size = min(args.batch, remaining // args.limit_per_input)
        if batch_size < 1:
            print("Budget cap reached; stopping.")
            break
        batch, todo = todo[:batch_size], todo[batch_size:]
        try:
            snap, n, good = run_batch(batch, token, args.limit_per_input, args.start_date)
        except RuntimeError as error:
            print(f"  batch error: {error}")
            break
        ledger["records"] += n
        ledger["done_seeds"] += batch
        ledger["snapshots"].append(snap)
        save_ledger(ledger)
        print(f"  +{len(good)} usable posts; total records {ledger['records']} "
              f"(~${ledger['records'] * PRICE_PER_RECORD:.2f}; worst case per batch {worst_case})", flush=True)
    combine()


if __name__ == "__main__":
    main()
