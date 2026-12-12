import time
from datetime import datetime, timedelta, timezone
from getpass import getpass
from pathlib import Path

import pandas as pd
import requests

# Project paths
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "data" / "raw" / "issues.csv"
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Configuration
REPO = "openai/codex"
MONTHS_BACK = 6
WAIT_DAYS = 7
WINDOW_DAYS = 30

TOKEN = getpass("Paste your GitHub token and press Enter: ").strip()
headers = {"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}

newest = datetime.now(timezone.utc).date() - timedelta(days=WAIT_DAYS)
oldest = newest - timedelta(days=MONTHS_BACK * 30)

windows = []
end = newest

while end >= oldest:
    start = max(end - timedelta(days=WINDOW_DAYS - 1), oldest)
    windows.append(f"{start}..{end}")
    end = start - timedelta(days=1)

print(f"Collecting {REPO} issues from {oldest} to {newest}")

rows = []

for window in windows:
    url = "https://api.github.com/search/issues"

    params = {
        "q": f"repo:{REPO} is:issue created:{window}",
        "sort": "created",
        "order": "desc",
        "per_page": 100,
    }

    count = 0
    waits = 0

    while url and count < 1000:
        response = requests.get(
            url,
            params=params,
            headers=headers,
            timeout=30
        )

        if response.status_code in (403, 429) and waits < 3:
            waits += 1
            print("GitHub says slow down. Waiting 1 minute...")
            time.sleep(60)
            continue

        if response.status_code != 200:
            print("GitHub stopped us:", response.status_code, response.text[:200])
            break

        for item in response.json()["items"]:
            rows.append({
                "number": item["number"],
                "title": item["title"],
                "body": item["body"] or "",
                "author": item["user"]["login"],
                "created_at": item["created_at"],
                "closed_at": item["closed_at"],
                "state_reason": item.get("state_reason"),
            })
            count += 1

        url = response.links.get("next", {}).get("url")
        params = None
        time.sleep(2)

    print(window, "->", count, "issues")

pd.DataFrame(rows).to_csv(OUTPUT_PATH, index=False)

print(f"Saved {len(rows)} issues to {OUTPUT_PATH}")