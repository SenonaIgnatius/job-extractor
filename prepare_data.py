import re
import numpy as np
import pandas as pd
from pathlib import Path
from huggingface_hub import hf_hub_download

MIN_CHARS = 300
MAX_CHARS = 8000
SEED = 42
OUT_DIR = Path("data")


def clean_text(s):
    s = str(s).replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def dedupe_key(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())[:600]


def tidy(df, name):
    df = df.dropna(subset=["text"]).copy()
    df["text"] = df["text"].map(clean_text)
    n_start = len(df)

    length = df["text"].str.len()
    df = df[(length >= MIN_CHARS) & (length <= MAX_CHARS)].copy()
    n_length = len(df)

    df["key"] = df["text"].map(dedupe_key)
    df = df.drop_duplicates(subset="key").reset_index(drop=True)

    print(f"{name}: {n_start} start -> {n_length} after length filter "
          f"-> {len(df)} after dedupe")
    return df


def load_linkedin():
    path = hf_hub_download("xanderios/linkedin-job-postings",
                           "job_postings.csv", repo_type="dataset")
    raw = pd.read_csv(path)
    return pd.DataFrame({
        "source": "linkedin",
        "title": raw["title"],
        "location": raw["location"],
        "company": raw["company_id"],
        "text": raw["description"],
        "ref_employment": raw["formatted_work_type"],
        "ref_min_salary": raw["min_salary"],
        "ref_max_salary": raw["max_salary"],
        "ref_pay_period": raw["pay_period"],
    })


def load_techjobs():
    path = hf_hub_download("Sundaydream/tech-jobs-dataset-2026",
                           "jobs.json", repo_type="dataset")
    try:
        raw = pd.read_json(path)
    except ValueError:
        raw = pd.read_json(path, lines=True)
    return pd.DataFrame({
        "source": "techjobs",
        "title": raw["title"],
        "location": raw["location"],
        "company": raw["company"],
        "text": raw["description"],
        "ref_employment": raw["employment_type"],
        "ref_workmode": raw["workplace_type"],
        "ref_salary_text": raw["salary_range"],
    })


def group_split(df, seed=SEED, val_frac=0.1, test_frac=0.1):
    df = df.copy()
    df["group"] = df["company"].map(
        lambda c: f"c{int(c)}" if pd.notna(c) else None)
    missing = df["group"].isna()
    df.loc[missing, "group"] = [f"unknown{i}" for i in df.index[missing]]

    rng = np.random.default_rng(seed)
    groups = df["group"].unique()
    rng.shuffle(groups)
    n_test = int(len(groups) * test_frac)
    n_val = int(len(groups) * val_frac)
    test_groups = set(groups[:n_test])
    val_groups = set(groups[n_test:n_test + n_val])

    def which(g):
        if g in test_groups:
            return "test"
        if g in val_groups:
            return "val"
        return "train"

    df["split"] = df["group"].map(which)
    return df


def main():
    OUT_DIR.mkdir(exist_ok=True)

    li = tidy(load_linkedin(), "linkedin")
    li = group_split(li)

    tj = tidy(load_techjobs(), "techjobs")
    overlap = tj["key"].isin(set(li["key"]))
    print(f"techjobs postings also found in linkedin: {overlap.sum()}")
    tj = tj[~overlap].reset_index(drop=True)

    li.to_parquet(OUT_DIR / "linkedin_pool.parquet", index=False)
    tj.to_parquet(OUT_DIR / "techjobs_test.parquet", index=False)

    print(li["split"].value_counts())
    print(f"techjobs test set: {len(tj)}")


if __name__ == "__main__":
    main()
