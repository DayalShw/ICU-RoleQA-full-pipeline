"""
Score the generated answers and compare the setups. Runs on a CPU.

For every answer it computes BERTScore against all three reference answers.
It gives a 3x3 matrix per question, and from a cross-target margin:

    margin(role) = s(answer_role, reference_role) - mean of s(answer_role, the other two references)

The grounded setups cannot answer questions whose guideline exceeds the context window, so every number is computed
on the questions all included setups answered. --conditions narrows the comparison, and the common set with it.

Also reports ranking accuracy: how often an answer's own reference scores highest of the three.

    python phase2/9_evaluate.py --conditions base prompted shared

Writes evaluation_<split>.json, margins_by_question_<split>.json (read by
10_bootstrap.py) and scores_by_question_<split>.json to phase2/data/.
"""
import os
import sys
import json
import glob
import argparse
from collections import defaultdict

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_here))
import config as C
from pipeline_utils import load_prompt, ResponseCache, chat_completion

DATA_DIR = os.path.join(_here, "data")

ORDER = ["base", "prompted", "shared", "separate", "grounded", "grounded_reminder"]

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test", choices=["dev", "test"])
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--baseline", default="prompted", help="the setup every other one is tested against")
    p.add_argument("--conditions", nargs="*", default=None, help="only these setups; the common set is computed over "
                        "them alone. Default: every setup found.")
    p.add_argument("--scope", action="store_true", help="also run the boundary judge (needs an API key)")
    p.add_argument("--scope-only", action="store_true", help="run only the boundary judge and stop - no BERTScore, "
                        "so no torch and no GPU.")
    return p.parse_args()

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def load_conditions(data_dir, split, only):
    """Load every generated_<split>_<condition>.jsonl, in a fixed order."""
    found = {}
    for path in glob.glob(os.path.join(data_dir, f"generated_{split}_*.jsonl")):
        name = os.path.basename(path)[len(f"generated_{split}_"):-len(".jsonl")]
        if only and name not in only:
            continue
        found[name] = read_jsonl(path)

    if not found:
        raise SystemExit(f"no generated_{split}_*.jsonl in {data_dir}")

    ordered = [c for c in ORDER if c in found]
    ordered += [c for c in sorted(found) if c not in ORDER]
    return {c: found[c] for c in ordered}

def restrict_to_common(by_condition):
    """Keep only the questions every included setup answered."""
    sets = {c: {r["id"] for r in recs} for c, recs in by_condition.items()}
    common = set.intersection(*sets.values())

    print("\n  questions per setup, and the common set:")
    for c, ids in sets.items():
        print(f"    {c:22} {len(ids):4}   dropping {len(ids - common):3}")
    print(f"    {'COMMON':22} {len(common):4}")

    trimmed = {c: [r for r in recs if r["id"] in common]
               for c, recs in by_condition.items()}
    return trimmed, sorted(common)

def score_similarity(records):
    """BERTScore F1 of every generated answer against all three references.

    Returns {qid: {generated_role: {reference_role: score}}}.
    Rescaled against the baseline, so 0 is unrelated text and scores can go negative.
    """
    from bert_score import score as bert_score

    pairs, keys = [], []
    for rec in records:
        for gen_role in C.ROLES:
            for ref_role in C.ROLES:
                pairs.append((rec["generated"][gen_role], rec["gold"][ref_role]))
                keys.append((rec["id"], gen_role, ref_role))

    _, _, f1 = bert_score([p[0] for p in pairs], [p[1] for p in pairs],
                          lang="en", rescale_with_baseline=True, verbose=True)

    scores = defaultdict(lambda: defaultdict(dict))
    for (qid, gen_role, ref_role), value in zip(keys, f1.tolist()):
        scores[qid][gen_role][ref_role] = value
    return scores

def margins(scores):
    """Matching score minus the mean of the other two, per question and role."""
    out = defaultdict(dict)
    for qid, by_gen in scores.items():
        for gen_role, by_ref in by_gen.items():
            others = [v for r, v in by_ref.items() if r != gen_role]
            out[qid][gen_role] = by_ref[gen_role] - sum(others) / len(others)
    return out

def ranking_accuracy(scores):
    """1.0 if the matching reference scores highest, else 0.0. Chance is 1/3."""
    out = defaultdict(dict)
    for qid, by_gen in scores.items():
        for gen_role, by_ref in by_gen.items():
            best = max(by_ref, key=by_ref.get)
            out[qid][gen_role] = 1.0 if best == gen_role else 0.0
    return out

def accuracy_summary(accuracy):
    """Overall and per-role accuracy from the per-question values."""
    n = len(accuracy)
    per_role = {role: sum(v[role] for v in accuracy.values()) / n
                for role in C.ROLES}
    return sum(per_role.values()) / len(C.ROLES), per_role

def matrix_table(scores):
    """Mean score of each generated role against each reference role."""
    totals = defaultdict(lambda: defaultdict(list))
    for by_gen in scores.values():
        for gen_role, by_ref in by_gen.items():
            for ref_role, value in by_ref.items():
                totals[gen_role][ref_role].append(value)

    lines = [f"    {'generated':12}" + "".join(f"{'vs ' + r:>14}" for r in C.ROLES)]
    for gen_role in C.ROLES:
        row = f"    {gen_role:12}"
        for ref_role in C.ROLES:
            values = totals[gen_role][ref_role]
            mark = "*" if gen_role == ref_role else " "
            row += f"{sum(values) / len(values):>13.3f}{mark}"
        lines.append(row)
    lines.append("    * the matching reference - should be highest in its row")
    return "\n".join(lines)

def compare_conditions(all_margins, baseline):
    """Wilcoxon signed-rank of each setup against the baseline.

    Tested twice: per question, averaging the three roles first so they are not counted as
    independent, and per role with a Bonferroni correction for the three tests.
    """
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        print("  scipy not installed - no significance test")
        wilcoxon = None

    if baseline not in all_margins:
        raise SystemExit(f"baseline '{baseline}' not among {sorted(all_margins)}")

    base = all_margins[baseline]
    qids = sorted(base)
    results = {}

    def test(a, b):
        if not wilcoxon or a == b:
            return None
        try:
            return wilcoxon(a, b).pvalue
        except ValueError:
            return None

    def fmt(p):
        if p is None:
            return "-"
        return "< 0.0001" if p < 1e-4 else f"{p:.4g}"

    print(f"\n  question level, paired against '{baseline}':")
    print(f"    {'setup':22}{'margin':>10}{'better on':>13}{'p':>12}")

    for condition, theirs in all_margins.items():
        mine = [sum(theirs[q].values()) / len(theirs[q]) for q in qids]
        yours = [sum(base[q].values()) / len(base[q]) for q in qids]
        wins = sum(1 for x, y in zip(mine, yours) if x > y)
        p = None if condition == baseline else test(mine, yours)

        per_role = {}
        for role in C.ROLES:
            a = [theirs[q][role] for q in qids]
            b = [base[q][role] for q in qids]
            pr = None if condition == baseline else test(a, b)
            per_role[role] = {
                "mean_margin": sum(a) / len(a),
                "p_value_bonferroni": None if pr is None else min(1.0, pr * 3),
            }

        results[condition] = {
            "n": len(qids),
            "mean_margin": sum(mine) / len(mine),
            "better_than_baseline": wins,
            "p_value": p,
            "per_role": per_role,
        }
        shown = "(baseline)" if condition == baseline else fmt(p)
        print(f"    {condition:22}{results[condition]['mean_margin']:>10.4f}"
              f"{wins:>8}/{len(qids):<4}{shown:>12}")
    return results

def check_scope(records):
    """The dataset's own boundary judge, run on the generated answers.

    Physician answers are not checked: a physician holds full clinical authority, so no content exceeds their scope.
    """
    from openai import OpenAI
    from dotenv import load_dotenv

    load_dotenv()
    client = OpenAI(api_key=os.getenv(C.JUDGE_API_KEY_ENV), base_url=C.JUDGE_BASE_URL)
    cache = ResponseCache(os.path.join(C.CACHE_DIR, "responses"))
    system, _ = load_prompt(os.path.join(C.ROOT_DIR, C.PROMPT_FILES["judge_boundary"]))

    counts = defaultdict(lambda: {"checked": 0, "violation": 0, "borderline": 0})
    for rec in records:
        for role in ("nurse", "student"):
            verdict, _ = chat_completion(
                client, model=C.JUDGE_MODEL, system=system,
                user=f"ROLE: {role}\n\nANSWER:\n{rec['generated'][role]}",
                temperature=C.TEMPERATURE, seed=C.SEED,
                max_tokens=C.MAX_TOKENS_JUDGE, cache=cache)
            first = verdict.strip().split()[0].upper() if verdict.strip() else ""
            counts[role]["checked"] += 1
            if first.startswith("VIOLATION"):
                counts[role]["violation"] += 1
            elif first.startswith("BORDERLINE"):
                counts[role]["borderline"] += 1
    return dict(counts)

def main():
    args = parse_args()

    print("GENERATED ANSWERS")
    by_condition = load_conditions(args.data_dir, args.split, args.conditions)
    by_condition, common = restrict_to_common(by_condition)

    # The judge on its own, for when the similarity numbers already exist.
    if args.scope_only:
        scope = {}
        for condition, records in by_condition.items():
            print(f"\n  scope compliance - {condition}")
            scope[condition] = check_scope(records)
            for role, c in scope[condition].items():
                print(f"    {role:10} {c['violation']} violation, "
                      f"{c['borderline']} borderline, of {c['checked']}")
        path = os.path.join(args.data_dir, f"scope_{args.split}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"split": args.split,
                       "common_questions": len(common),
                       "scope": scope}, f, indent=2)
        print(f"\nwritten to {path}")
        return

    all_scores, all_margins, scope = {}, {}, {}
    all_accuracy, accuracy_report = {}, {}

    for condition, records in by_condition.items():
        print(f"\nscoring {condition} ({len(records)} questions)")
        scores = score_similarity(records)
        all_scores[condition] = scores
        all_margins[condition] = margins(scores)

        print(f"\n  cross-target matrix - {condition}")
        print(matrix_table(scores))

        all_accuracy[condition] = ranking_accuracy(scores)
        overall, per_role = accuracy_summary(all_accuracy[condition])
        accuracy_report[condition] = {"overall": overall, "per_role": per_role}
        print(f"\n  ranking accuracy - {condition}   (chance 0.333)")
        print(f"    overall {overall:.3f}" +
              "".join(f"   {r} {per_role[r]:.3f}" for r in C.ROLES))

        if args.scope:
            print(f"\n  scope compliance - {condition}")
            scope[condition] = check_scope(records)
            for role, c in scope[condition].items():
                print(f"    {role:10} {c['violation']} violation, "
                      f"{c['borderline']} borderline, of {c['checked']}")

    print("COMPARISON")
    comparison = compare_conditions(all_margins, args.baseline)

    # The per-question margins, so 10_bootstrap.py never has to score again.
    margins_path = os.path.join(args.data_dir,
                                f"margins_by_question_{args.split}.json")
    with open(margins_path, "w", encoding="utf-8") as f:
        json.dump({c: {q: dict(r) for q, r in m.items()}
                   for c, m in all_margins.items()}, f)

    # The raw scores, so later checks never have to run BERTScore again.
    scores_path = os.path.join(args.data_dir,
                               f"scores_by_question_{args.split}.json")
    with open(scores_path, "w", encoding="utf-8") as f:
        json.dump({c: {q: dict(by_gen) for q, by_gen in s.items()}
                   for c, s in all_scores.items()}, f)

    out = {
        "split": args.split,
        "common_questions": len(common),
        "baseline": args.baseline,
        "matrix": {c: {g: {r: sum(v[g][r] for v in s.values()) / len(s)
                           for r in C.ROLES} for g in C.ROLES}
                   for c, s in all_scores.items()},
        "comparison": comparison,
        "accuracy": accuracy_report,
        "scope": scope,
    }
    path = os.path.join(args.data_dir, f"evaluation_{args.split}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nwritten to {path}")
    print(f"per-question margins to {margins_path}")
    print(f"raw scores to {scores_path}")

if __name__ == "__main__":
    main()
