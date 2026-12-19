
"""
Paired bootstrap significance test.

Method: Jurafsky & Martin, Speech and Language Processing, section 4.11.1, equation 4.48.

A cell is one question with its margin under every setup. A pseudo test set is n cells drawn with
replacement, and both setups being compared are scored on the same draw. delta(x) is the difference in
mean margin between a setup and the baseline.

The threshold is 2*delta(x), not zero: the resamples come from a test set already tilted toward the better
setup by delta(x), so the bar is to beat that advantage again.

    p = (1/b) * count( delta(x_i) >= 2*delta(x) )

One-sided. The same resamples give the 95% confidence intervals.
"""

import os
import sys
import json
import glob
import argparse

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_here))
import config as C

RESAMPLES = 10000
SEED = 42
ORDER = ["base", "prompted", "shared", "separate", "grounded", "grounded_reminder"]

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default=os.path.join(_here, "data"),
                   help="folder holding generated_*.jsonl")
    p.add_argument("--split", default="test", choices=["dev", "test"])
    p.add_argument("--baseline", default="prompted")
    p.add_argument("--resamples", type=int, default=RESAMPLES)
    p.add_argument("--rescore", action="store_true",
                   help="ignore the cached margins and score again")
    return p.parse_args()

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def margins_for(records):
    """Per question and role: matching score minus the mean of the other two."""
    from bert_score import score as bert_score

    pairs, keys = [], []
    for rec in records:
        for gen_role in C.ROLES:
            for ref_role in C.ROLES:
                pairs.append((rec["generated"][gen_role], rec["gold"][ref_role]))
                keys.append((rec["id"], gen_role, ref_role))

    _, _, f1 = bert_score([p[0] for p in pairs], [p[1] for p in pairs],
                          lang="en", rescale_with_baseline=True, verbose=True)

    scores = {}
    for (qid, gen_role, ref_role), value in zip(keys, f1.tolist()):
        scores.setdefault(qid, {}).setdefault(gen_role, {})[ref_role] = value

    out = {}
    for qid, by_gen in scores.items():
        out[qid] = {}
        for gen_role, by_ref in by_gen.items():
            others = [v for r, v in by_ref.items() if r != gen_role]
            out[qid][gen_role] = by_ref[gen_role] - sum(others) / len(others)
    return out

def load_margins(results_dir, split, rescore):
    """Per-question margins for every condition, scoring only when needed."""
    cache = os.path.join(results_dir, f"margins_by_question_{split}.json")
    if os.path.exists(cache) and not rescore:
        print(f"using cached margins from {cache}")
        with open(cache, encoding="utf-8") as f:
            return json.load(f)

    found = sorted(glob.glob(os.path.join(results_dir, f"generated_{split}_*.jsonl")))
    if not found:
        raise SystemExit(f"no generated_{split}_*.jsonl in {results_dir}")

    all_margins = {}
    for path in found:
        name = os.path.basename(path)[len(f"generated_{split}_"):-len(".jsonl")]
        records = read_jsonl(path)
        print(f"\nscoring {name}  ({len(records)} questions)")
        all_margins[name] = margins_for(records)

    with open(cache, "w", encoding="utf-8") as f:
        json.dump(all_margins, f)
    print(f"\ncached to {cache}")
    return all_margins

def common_questions(all_margins):
    """Only questions every condition answered, so the comparison is fair."""
    sets = [set(m) for m in all_margins.values()]
    return sorted(set.intersection(*sets))

def question_level(margins, qids):
    """One value per question: the three roles averaged."""
    return np.array([sum(margins[q].values()) / len(margins[q]) for q in qids])

def paired_bootstrap(values, baseline_values, index):
    """Equation 4.48, one-sided in the direction of the observed difference."""
    diff = values - baseline_values
    delta = float(diff.mean())
    resampled = diff[index].mean(axis=1)
    if delta >= 0:
        hits = int((resampled >= 2 * delta).sum())
    else:
        hits = int((resampled <= 2 * delta).sum())
    return delta, hits / len(resampled), hits

def fmt_p(p, b):
    return f"< {1 / b:g}" if p == 0 else f"{p:.4g}"

def main():
    args = parse_args()
    all_margins = load_margins(args.results_dir, args.split, args.rescore)
    if args.baseline not in all_margins:
        raise SystemExit(f"baseline '{args.baseline}' not among "
                         f"{sorted(all_margins)}")

    qids = common_questions(all_margins)
    n = len(qids)
    conditions = [c for c in ORDER if c in all_margins]
    conditions += [c for c in sorted(all_margins) if c not in ORDER]

    per_condition = {c: question_level(all_margins[c], qids) for c in conditions}
    baseline = per_condition[args.baseline]

    rng = np.random.default_rng(SEED)
    index = rng.integers(0, n, size=(args.resamples, n))

    tested = [c for c in conditions if c != args.baseline]
    out = {"n_questions": n, "resamples": args.resamples,
           "baseline": args.baseline, "comparisons": len(tested),
           "conditions": {}}

    print(f"  questions {n}   resamples {args.resamples}   "
          f"baseline '{args.baseline}'")
    print(f"  p-values Bonferroni-corrected for {len(tested)} comparisons\n")
    print(f"  {'condition':<22}{'margin':>9}{'95% CI':>20}"
          f"{'delta':>10}{'p':>12}")

    for cond in conditions:
        values = per_condition[cond]
        boot = values[index].mean(axis=1)
        low, high = np.percentile(boot, [2.5, 97.5])
        row = {"mean_margin": float(values.mean()),
               "ci95": [float(low), float(high)]}

        if cond == args.baseline:
            shown = "(baseline)"
            row["delta"] = 0.0
            row["p_value"] = None
        else:
            delta, p, _ = paired_bootstrap(values, baseline, index)
            p_adj = min(1.0, p * len(tested))
            row["delta"] = delta
            row["p_value"] = p
            row["p_value_bonferroni"] = p_adj
            shown = fmt_p(p_adj, args.resamples)
            row["direction"] = "higher" if delta > 0 else "lower"

        print(f"  {cond:<22}{values.mean():>9.4f}"
              f"{f'[{low:+.4f}, {high:+.4f}]':>20}"
              f"{row['delta']:>+10.4f}{shown:>12}")
        out["conditions"][cond] = row

    path = os.path.join(args.results_dir,
                        f"bootstrap_{args.split}_{args.baseline}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n  written to {path}")

if __name__ == "__main__":
    main()
