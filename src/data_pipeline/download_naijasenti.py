# download_naijasenti.py
# Purpose: Fetch real Nigerian Pidgin text for tokenizer + tone study.
# Why NaijaSenti pcm (Pidgin) split:
#   - Human-written Pidgin tweets with sentiment labels, open licensed.
#   - Gives you natural code-mixed spelling ("wetin", "sef", "na wahala")
#     that English sets like multi-domain-support never show.
# Why NOT MasakhaNER / speech sets here:
#   - NER sets are entity tags, not full utterances (bad for fertility).
#   - Speech sets need audio pipelines (out of scope for eval lab).
# What this script does:
#   1. Downloads the 3 Pidgin TSV splits (train/dev/test) from GitHub raw.
#   2. Parses "tweet<TAB>label" rows with csv (safe for embedded commas).
#   3. Merges them and saves data/raw/pidgin_prompts.json for your code.

import csv  # TSV parsing: handles tabs and quotes inside tweet text.
import json  # Output writer: produces the clean file your eval code loads.
import pathlib  # Paths that work on Windows and Linux.
import urllib.request  # Stdlib download: no extra dependency to install.

# Direct raw files inside the public NaijaSenti repo.
# pcm = Nigerian Pidgin code. train/dev/test = standard ML splits.
BASE_URL = "https://raw.githubusercontent.com/hausanlp/NaijaSenti/main/data/annotated_tweets/pcm"
SPLITS = ("train.tsv", "dev.tsv", "test.tsv")

# Blueprint path: raw Pidgin inputs live here, untouched after download.
OUTPUT_FILE = pathlib.Path("data/raw/pidgin_prompts.json")


def fetch_tsv(name):
    # Download one TSV split and return (text, label, split) rows.
    url = f"{BASE_URL}/{name}"
    split = name.replace(".tsv", "")  # Keep origin so you can stratify later.
    with urllib.request.urlopen(url) as resp:
        # Decode as UTF-8, ignore rare bad bytes so one tweet never kills the run.
        text = resp.read().decode("utf-8", errors="ignore").splitlines()
    reader = csv.DictReader(text, delimiter="\t")  # Header is tweet<TAB>label.
    rows = []
    for r in reader:
        tweet = (r.get("tweet") or "").strip()
        if tweet:  # Skip blank lines; keep everything else verbatim.
            rows.append({"text": tweet, "label": r.get("label", ""), "split": split})
    return rows


def main():
    # Step 1: fetch all three splits so you see full Pidgin variety.
    all_rows = []
    for name in SPLITS:
        rows = fetch_tsv(name)
        print(f"{name}: {len(rows)} tweets")
        all_rows.extend(rows)

    # Step 2: write one merged, reviewable JSON file into data/raw/.
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        json.dump(all_rows, out, ensure_ascii=False, indent=2)

    # Step 3: report totals so you can confirm the download is complete.
    print(f"Total Pidgin tweets: {len(all_rows)}")
    print(f"Wrote: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
