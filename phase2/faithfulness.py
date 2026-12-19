"""How much of each generated answer its source guideline supports.

Answers are split into claims, each claim checked against the guideline by the same judge used  in
Stage 1, so the numbers are comparable. It runs on common questions.
"""
import os
import sys
import json
import time
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_here))
import config as C
from pipeline_utils import load_prompt, ResponseCache, chat_completion

DATA_DIR = os.path.join(_here, "data")
OUT_PATH = os.path.join(DATA_DIR, "faithfulness_test.json")
ALL_CONDITIONS = ["base", "prompted", "shared", "separate", "grounded", "grounded_reminder"]

# The judge repeats each claim's text in its JSON, so config's 4000 truncates
# longer answers and the reply cannot be parsed. Raised here only.
MAX_TOKENS = 32000

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def load_all():
    """Every setup's test answers, so the common set never shifts."""
    by_condition = {}
    for c in ALL_CONDITIONS:
        path = os.path.join(DATA_DIR, f"generated_test_{c}.jsonl")
        if os.path.exists(path):
            by_condition[c] = read_jsonl(path)
    if not by_condition:
        raise SystemExit(f"no generated_test_*.jsonl in {DATA_DIR}")
    return by_condition

def guideline_text(doc_title, cache):
    """The enriched guideline for a document, or None if it is not there."""
    if doc_title not in cache:
        path = os.path.join(C.ENRICHED_DIR, doc_title + ".txt")
        cache[doc_title] = (open(path, encoding="utf-8").read()
                            if os.path.exists(path) else None)
    return cache[doc_title]

def parse_claims(raw):
    """The claim list from the judge's JSON, or None if unreadable.

    An empty list returns None too: no claims found means unscored, not perfectly faithful.
    """
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        claims = json.loads(text).get("claims")
    except json.JSONDecodeError:
        return None
    return claims if isinstance(claims, list) and claims else None

def judge_client():
    from openai import OpenAI
    from dotenv import load_dotenv

    load_dotenv()
    client = OpenAI(api_key=os.getenv(C.JUDGE_API_KEY_ENV),
                    base_url=C.JUDGE_BASE_URL)
    cache = ResponseCache(os.path.join(C.CACHE_DIR, "responses"))
    system, _ = load_prompt(
        os.path.join(C.ROOT_DIR, C.PROMPT_FILES["judge_faithfulness_claims"]))
    return client, cache, system

def score_condition(records, client, cache, system, texts, workers):
    """One judge call per answer, run several at a time.

    A call takes about a minute, nearly all of it waiting on the API, and each answer is independent, so they overlap.
    """
    for rec in records:                        # read each guideline once
        guideline_text(rec["doc_title"], texts)
    jobs = [(rec, role) for rec in records for role in C.ROLES
            if texts.get(rec["doc_title"])]

    def judge(job):
        rec, role = job
        try:
            raw, _ = chat_completion(
                client, model=C.JUDGE_MODEL, system=system,
                user=f"CONTEXT:\n{texts[rec['doc_title']]}\n\n"
                     f"ANSWER:\n{rec['generated'][role]}",
                temperature=C.TEMPERATURE, seed=C.SEED,
                max_tokens=MAX_TOKENS, cache=cache)
        except Exception as e:
            # Keep going on one failure, but print it: if the API has stopped
            # answering, silent failures look like everything working.
            print(f"    judge call failed: {type(e).__name__}: {str(e)[:200]}",
                  flush=True)
            return role, None
        return role, parse_claims(raw)

    scores, unreadable, started = defaultdict(list), 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(judge, job) for job in jobs]
        for n, fut in enumerate(as_completed(futures), 1):
            role, claims = fut.result()
            if claims is None:
                unreadable += 1
            else:
                scores[role].append(
                    sum(1 for c in claims if c.get("supported")) / len(claims))
            if n % 100 == 0 or n == len(futures):
                left = (time.time() - started) / n * (len(futures) - n) / 60
                print(f"    {n}/{len(futures)}   {left:.0f} min left", flush=True)

    out = {}
    for role in C.ROLES:
        values = scores.get(role, [])
        if values:
            out[role] = {"mean": sum(values) / len(values),
                         "fully_supported": sum(1 for v in values if v == 1.0),
                         "scored": len(values)}
    flat = [v for values in scores.values() for v in values]
    if flat:
        out["overall"] = {"mean": sum(flat) / len(flat), "scored": len(flat)}
    if unreadable:
        out["unreadable_verdicts"] = unreadable
    return out

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--conditions", nargs="+", default=["shared", "grounded"], choices=ALL_CONDITIONS)
    p.add_argument("--workers", type=int, default=8, help="judge calls at once; lower it if rate limited")
    args = p.parse_args()

    by_condition = load_all()
    common = set.intersection(*({r["id"] for r in recs}
                                for recs in by_condition.values()))
    print(f"  common set: {len(common)} questions")

    client, cache, system = judge_client()
    texts = {}

    results = (json.load(open(OUT_PATH, encoding="utf-8"))
               if os.path.exists(OUT_PATH) else {})
    results.setdefault("split", "test")
    results["common_questions"] = len(common)
    results.setdefault("conditions", {})

    for condition in args.conditions:
        if condition not in by_condition:
            print(f"  {condition}: no answers - skipped")
            continue
        records = [r for r in by_condition[condition] if r["id"] in common]
        print(f"\n  {condition}: {len(records)} questions")
        results["conditions"][condition] = score_condition(
            records, client, cache, system, texts, args.workers)
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    print(f"\n  wrote {OUT_PATH}")

if __name__ == "__main__":
    main()
