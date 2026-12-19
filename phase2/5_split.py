"""
Stratified train/dev/test split, by question.

Every guideline gives its own questions to all three sets in the same
proportions, so no guideline is missing from any set and the domain balance
follows by itself.

Writes train_triples.jsonl, dev_triples.jsonl, test_triples.jsonl and
split_report.txt to phase2/data/.
"""
import os
import sys
import json
import random
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

PARTITIONS = ["open"]        # CC BY only
DEV_FRACTION = 0.1
TEST_FRACTION = 0.2
SEED = 42

def load_triples():
    """The master dataset, keeping the fields the Phase 2 scripts expect."""
    triples = []
    with open(C.MASTER_PATH, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            triples.append({
                "id": rec["id"],
                "question": rec["question"],
                "answers": rec["answers"],
                "doc_title": rec.get("doc_title", "unknown"),
                "source_partition": rec.get("source_partition", "UNKNOWN"),
                "question_type": rec.get("metadata", {}).get("question_type"),
            })
    return triples

def domain_of(doc_title):
    """Domain prefix: 'Sepsis_jsscg_2024' -> 'sepsis'."""
    return doc_title.split("_")[0].lower()

def split_one(doc_title, triples):
    """Split one guideline's questions into train, dev and test.

    Dev and test each take at least one question, so a small guideline is still
    represented everywhere. The seed is mixed with the document name, so adding
    a guideline later does not reshuffle the ones already split.
    """
    items = list(triples)
    random.Random(f"{SEED}-{doc_title}").shuffle(items)

    n = len(items)
    if n < 3:
        raise SystemExit(f"{doc_title} has only {n} question(s); cannot fill "
                         f"three sets. Remove it or merge it before splitting.")

    n_test = max(1, round(n * TEST_FRACTION))
    n_dev = max(1, round(n * DEV_FRACTION))
    if n_test + n_dev >= n:
        n_test, n_dev = 1, 1
    return items[n_test + n_dev:], items[n_test:n_test + n_dev], items[:n_test]

def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

def build_report(all_triples, used, by_doc, train, dev, test):
    lines = []
    add = lines.append

    add("STRATIFIED SPLIT (by question, every guideline in all three sets)")
    add(f"  partitions      : {', '.join(PARTITIONS)}")
    add(f"  target fractions: train {1 - DEV_FRACTION - TEST_FRACTION:.0%}, "
        f"dev {DEV_FRACTION:.0%}, test {TEST_FRACTION:.0%}")
    add(f"  seed            : {SEED}")
    add("")
    add(f"  triples available : {len(all_triples)}")
    add(f"  excluded by partition policy : {len(all_triples) - len(used)}")
    add(f"  triples used      : {len(used)}  across {len(by_doc)} guidelines")
    total = len(used)
    add(f"    training        : {len(train):>5}  ({len(train) / total:.0%})")
    add(f"    dev             : {len(dev):>5}  ({len(dev) / total:.0%})")
    add(f"    test            : {len(test):>5}  ({len(test) / total:.0%})")
    add("")

    add("  by domain")
    add(f"    {'domain':<14}{'train':>8}{'dev':>7}{'test':>7}{'test %':>9}")
    counts = defaultdict(Counter)
    for name, part in (("train", train), ("dev", dev), ("test", test)):
        for t in part:
            counts[domain_of(t["doc_title"])][name] += 1
    for domain in sorted(counts):
        c = counts[domain]
        n = c["train"] + c["dev"] + c["test"]
        add(f"    {domain:<14}{c['train']:>8}{c['dev']:>7}{c['test']:>7}"
            f"{c['test'] / n:>8.0%}")
    add("")

    add("  by guideline")
    add(f"    {'guideline':<56}{'train':>7}{'dev':>5}{'test':>6}")
    per_doc = defaultdict(Counter)
    for name, part in (("train", train), ("dev", dev), ("test", test)):
        for t in part:
            per_doc[t["doc_title"]][name] += 1
    for doc in sorted(per_doc):
        c = per_doc[doc]
        add(f"    {doc:<56}{c['train']:>7}{c['dev']:>5}{c['test']:>6}")
    add("")

    if PARTITIONS == ["open"]:
        add("  Training data is CC BY only: the adapters are not derived from")
        add("  any NonCommercial material.")
    return "\n".join(lines)

def main():
    if not os.path.exists(C.MASTER_PATH):
        raise SystemExit(f"No dataset at {C.MASTER_PATH}")
    os.makedirs(OUT_DIR, exist_ok=True)

    all_triples = load_triples()
    used = [t for t in all_triples if t["source_partition"] in PARTITIONS]
    if not used:
        raise SystemExit(
            f"No triples in partition(s) {PARTITIONS}. Found: "
            f"{Counter(t['source_partition'] for t in all_triples)}")

    by_doc = defaultdict(list)
    for t in used:
        by_doc[t["doc_title"]].append(t)

    train, dev, test = [], [], []
    for doc in sorted(by_doc):
        a, b, c = split_one(doc, by_doc[doc])
        train += a
        dev += b
        test += c

    # Nothing may be lost or counted twice.
    ids = [t["id"] for t in train + dev + test]
    if len(ids) != len(used) or len(set(ids)) != len(used):
        raise SystemExit(f"split produced {len(ids)} triples "
                         f"({len(set(ids))} unique) from {len(used)}")

    write_jsonl(os.path.join(OUT_DIR, "train_triples.jsonl"), train)
    write_jsonl(os.path.join(OUT_DIR, "dev_triples.jsonl"), dev)
    write_jsonl(os.path.join(OUT_DIR, "test_triples.jsonl"), test)

    report = build_report(all_triples, used, by_doc, train, dev, test)
    with open(os.path.join(OUT_DIR, "split_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)

if __name__ == "__main__":
    main()
