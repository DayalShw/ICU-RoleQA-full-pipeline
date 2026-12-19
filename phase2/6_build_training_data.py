"""
Turn the split QA pairs into training files.

Each triple becomes three training rows, one per role. No guideline text is
included: the guidelines run to tens of thousands of tokens, and what the
adapters learn is role structure rather than guideline facts.

Separate adapters get one file per role, with no role tag. The shared adapter
gets a single file with all three roles, each question prefixed with its tag.

The dev split is built too. It is never trained on; it is there to watch the
validation loss and choose the checkpoint.
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

SPLITS = ["train", "dev", "test"]

ROLE_TAGS = {
    "physician": "[Role: Physician]",
    "nurse": "[Role: Nurse]",
    "student": "[Role: Student]",
}

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def chat_row(question, answer, triple_id, role):
    """One training example in the chat format trl expects.

    The id and role are carried alongside so a generated answer can be traced
    back to its source QA pairs during evaluation.
    """
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
        "triple_id": triple_id,
        "target_role": role,
    }

def build_separate(triples, split):
    """One file per role. Question in, role's answer out."""
    counts = {}
    for role in C.ROLES:
        rows = [
            chat_row(t["question"], t["answers"][role], t["id"], role)
            for t in triples
            if t["answers"].get(role)
        ]
        write_jsonl(os.path.join(DATA_DIR, f"{split}_{role}.jsonl"), rows)
        counts[role] = len(rows)
    return counts

def build_shared(triples, split):
    """A single file holding all three roles, each tagged in the question."""
    rows = []
    for t in triples:
        for role in C.ROLES:
            answer = t["answers"].get(role)
            if not answer:
                continue
            tagged = f"{ROLE_TAGS[role]} {t['question']}"
            rows.append(chat_row(tagged, answer, t["id"], role))
    write_jsonl(os.path.join(DATA_DIR, f"{split}_shared.jsonl"), rows)
    return len(rows)

def show_lengths(triples):
    """Rough token counts, to check the sequence length setting for training."""
    print("\n  Answer length (words):")
    for role in C.ROLES:
        lengths = sorted(len(t["answers"][role].split())
                         for t in triples if t["answers"].get(role))
        if not lengths:
            continue
        median = lengths[len(lengths) // 2]
        p90 = lengths[int(len(lengths) * 0.9)]
        print(f"    {role:10} median {median:>4}   90th {p90:>4}   max {lengths[-1]:>4}")

    questions = sorted(len(t["question"].split()) for t in triples)
    print(f"    {'question':10} median {questions[len(questions)//2]:>4}"
          f"   90th {questions[int(len(questions)*0.9)]:>4}   max {questions[-1]:>4}")

def main():
    paths = {name: os.path.join(DATA_DIR, f"{name}_triples.jsonl")
             for name in SPLITS}
    for name, path in paths.items():
        if not os.path.exists(path):
            raise SystemExit(f"{path} not found. Run 5_split.py first.")

    splits = {name: read_jsonl(path) for name, path in paths.items()}

    print("BUILDING TRAINING FILES")

    for split in SPLITS:
        triples = splits[split]
        separate_counts = build_separate(triples, split)
        shared_count = build_shared(triples, split)

        print(f"\n  {split}  ({len(triples)} triples)")
        print("    Separate adapters - one file per role:")
        for role, n in separate_counts.items():
            print(f"      {split}_{role}.jsonl{'':<10} {n:>5} rows")
        print("    Shared adapter - one file:")
        print(f"      {split}_shared.jsonl{'':<11} {shared_count:>5} rows")

    show_lengths(splits["train"])
    print(f"\n  Files written to {DATA_DIR}")

if __name__ == "__main__":
    main()
