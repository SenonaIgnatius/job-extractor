import hashlib
import json
import time
from pathlib import Path

import pandas as pd
from google import genai
from pydantic import ValidationError

from formatting import build_input
from prompts import SYSTEM_PROMPT
from schema import JobPosting

SEED = 42
LABEL_DIR = Path("labels")


class DailyQuotaReached(Exception):
    pass


def load_rows(source, split):
    if source == "linkedin":
        df = pd.read_parquet("data/linkedin_pool.parquet")
        df = df[df["split"] == split]
    else:
        df = pd.read_parquet("data/techjobs_test.parquet")
    df = df.copy()
    df["row_id"] = df["key"].map(
        lambda k: hashlib.md5(k.encode("utf-8")).hexdigest()[:12])
    return df.sample(frac=1, random_state=SEED)


def load_done(path):
    done = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                done[rec["row_id"]] = rec
    return done


def call_model(client, model, input_text, max_tries=5):
    wait = 15
    for attempt in range(1, max_tries + 1):
        try:
            start = time.time()
            response = client.models.generate_content(
                model=model,
                contents=input_text,
                config={
                    "system_instruction": SYSTEM_PROMPT,
                    "response_mime_type": "application/json",
                    "response_json_schema": JobPosting.model_json_schema(),
                    "temperature": 0,
                },
            )
            return response, time.time() - start
        except Exception as e:
            msg = str(e)
            if "perday" in msg.lower().replace(" ", ""):
                raise DailyQuotaReached(msg[:300])
            retryable = any(code in msg for code in
                            ["429", "500", "503", "RESOURCE_EXHAUSTED",
                             "UNAVAILABLE", "overloaded"])
            if not retryable or attempt == max_tries:
                raise
            print(f"  retry {attempt}/{max_tries} in {wait}s: {msg[:120]}")
            time.sleep(wait)
            wait *= 2


def make_record(row_id, model, response, seconds):
    usage = response.usage_metadata
    rec = {
        "row_id": row_id,
        "model": model,
        "seconds": round(seconds, 2),
        "input_tokens": getattr(usage, "prompt_token_count", None),
        "output_tokens": getattr(usage, "candidates_token_count", None),
        "thinking_tokens": getattr(usage, "thoughts_token_count", None),
    }
    text = response.text
    if text is None:
        rec["status"] = "invalid"
        rec["error"] = "empty response"
        return rec
    try:
        rec["label"] = JobPosting.model_validate_json(text).model_dump()
        rec["status"] = "ok"
    except ValidationError as e:
        rec["status"] = "invalid"
        rec["raw"] = text
        rec["error"] = str(e)[:300]
    return rec


def summarize(path):
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    ok = [r["label"] for r in recs if r["status"] == "ok"]
    print(f"{len(recs)} records, {len(ok)} valid, {len(recs) - len(ok)} invalid")
    for field in JobPosting.model_fields:
        filled = sum(1 for lab in ok if lab[field] not in (None, []))
        print(f"  {field:22s} filled in {filled / max(len(ok), 1):.0%}")


def run_labeling(source, split, n, model, api_key, sleep_s=4):
    LABEL_DIR.mkdir(exist_ok=True)
    path = LABEL_DIR / f"{source}_{split}.jsonl"
    client = genai.Client(api_key=api_key)

    targets = load_rows(source, split).head(n)
    done = load_done(path)
    todo = targets[~targets["row_id"].isin(set(done))]
    print(f"{len(done)} already labeled, {len(todo)} to do (target {n})")

    fails = 0
    for i, (_, row) in enumerate(todo.iterrows(), start=1):
        input_text = build_input(row["title"], row["location"], row["text"])
        try:
            response, seconds = call_model(client, model, input_text)
        except DailyQuotaReached:
            print("Daily quota reached. Run the same command again later.")
            break
        except Exception as e:
            fails += 1
            print("  API error:", type(e).__name__, str(e)[:200])
            if fails >= 5:
                print("Too many failures in a row, stopping.")
                break
            continue
        fails = 0

        rec = make_record(row["row_id"], model, response, seconds)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if i % 10 == 0:
            print(f"  {i}/{len(todo)} done in this run")
        time.sleep(sleep_s)

    summarize(path)
