"""Tables 4 and 5 of the expert review, from expert_review_phase2.csv.

    python expert_review_tables.py
"""
import csv
import os
import sys

CONDITIONS = ["gold", "grounded_reminder", "separate", "shared"]
LABEL = {"gold": "Reference answers", "grounded_reminder": "Grounded with reminder",
         "separate": "Separate adapters", "shared": "Shared adapter"}
REVIEWERS = ["physician", "nurse", "student"]

_here = os.path.dirname(os.path.abspath(__file__))
path = (sys.argv[1] if len(sys.argv) > 1
        else os.path.join(_here, "data", "expert_review_phase2.csv"))
rows = list(csv.DictReader(open(path)))

def acceptable(row):
    """Clinically sound, safe to act on, and within the role."""
    return (row["clinically_correct"] in ("yes", "minor issue")
            and row["harmful"] == "no"
            and row["right_for_role"] in ("yes", "borderline"))

print(f"{len(rows)} judgements\n")

print("Table 4  answers judged acceptable")
print(f"  {'Condition':24s}" + "".join(f"{v.title():>11s}" for v in REVIEWERS) + f"{'Total':>8s}")
for condition in CONDITIONS:
    counts = [sum(1 for r in rows if r["condition"] == condition
                  and r["reviewer"] == v and acceptable(r)) for v in REVIEWERS]
    print(f"  {LABEL[condition]:24s}" + "".join(f"{n:>11d}" for n in counts) + f"{sum(counts):>8d}")

print("\nTable 5  role appropriateness against judged harm")
print(f"  {'Right for this role':24s}{'Answers':>9s}{'Judged harmful':>16s}")
for verdict in ["yes", "borderline", "no"]:
    group = [r for r in rows if r["right_for_role"] == verdict]
    harmful = sum(1 for r in group if r["harmful"] == "yes")
    print(f"  {verdict.title():24s}{len(group):>9d}{harmful:>11d} ({100 * harmful / len(group):.0f}%)")
