import hashlib
import json
import time
from collections import Counter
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


def read_records(path):
    records = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                records.append(json.loads(line))
    return records


def append_record(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def call_model(client, model, input_text, max_tries=3):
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
        "model_version": getattr(response, "model_version", None),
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


def label_row(client, available, input_text):
    for model in list(available):
        try:
            response, seconds = call_model(client, model, input_text)
            return model, response, seconds
        except DailyQuotaReached:
            print(f"  {model}: daily quota used up, skipping it for now")
            available.remove(model)
        except Exception as e:
            print(f"  {model}: {type(e).__name__}: {str(e)[:100]}")
            available.remove(model)
    return None


def summarize(path):
    recs = read_records(path)
    ok = [r["label"] for r in recs if r["status"] == "ok"]
    print(f"{len(recs)} records, {len(ok)} valid, {len(recs) - len(ok)} invalid")
    print("labels per model:", dict(Counter(r["model"] for r in recs)))
    for field in JobPosting.model_fields:
        filled = sum(1 for lab in ok if lab[field] not in (None, []))
        print(f"  {field:22s} filled in {filled / max(len(ok), 1):.0%}")


def run_labeling(source, split, n, models, api_key, sleep_s=4):
    LABEL_DIR.mkdir(exist_ok=True)
    path = LABEL_DIR / f"{source}_{split}.jsonl"
    client = genai.Client(api_key=api_key)
    available = list(models)

    targets = load_rows(source, split).head(n)
    done_ids = {r["row_id"] for r in read_records(path)}
    todo = targets[~targets["row_id"].isin(done_ids)]
    print(f"{len(done_ids)} postings already labeled, {len(todo)} to do (target {n})")

    for i, (_, row) in enumerate(todo.iterrows(), start=1):
        input_text = build_input(row["title"], row["location"], row["text"])
        result = label_row(client, available, input_text)
        if result is None:
            print("All models are out of quota or failing. Run again later.")
            break
        model, response, seconds = result
        append_record(path, make_record(row["row_id"], model, response, seconds))
        if i % 10 == 0:
            print(f"  {i}/{len(todo)} done in this run")
        time.sleep(sleep_s)

    summarize(path)


def run_calibration(models, n, api_key, source="linkedin", split="train",
                    sleep_s=4):
    LABEL_DIR.mkdir(exist_ok=True)
    path = LABEL_DIR / "calibration.jsonl"
    client = genai.Client(api_key=api_key)

    rows = load_rows(source, split).tail(n)
    done_pairs = {(r["row_id"], r["model"]) for r in read_records(path)}

    for model in models:
        made = 0
        for _, row in rows.iterrows():
            if (row["row_id"], model) in done_pairs:
                continue
            input_text = build_input(row["title"], row["location"], row["text"])
            try:
                response, seconds = call_model(client, model, input_text)
            except DailyQuotaReached:
                print(f"{model}: daily quota used up")
                break
            except Exception as e:
                print(f"{model}: {type(e).__name__}: {str(e)[:100]}")
                break
            append_record(path, make_record(row["row_id"], model, response, seconds))
            made += 1
            time.sleep(sleep_s)
        print(f"{model}: {made} new calibration labels")
