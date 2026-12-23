"""Figures for the paper."""

import csv
import json
import os
import sys
import collections
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
ADAPT = os.path.join(HERE, "adapters")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

# The dataset file. Pass its path as the first argument.
RELEASE = (sys.argv[1] if len(sys.argv) > 1
           else os.path.join(DATA, "clinical_role_qa_squad_open.json"))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
})

CONDITIONS = ["base", "prompted", "shared", "separate", "grounded", "grounded_reminder"]
LABELS = ["Base", "Prompted", "Shared adapter", "Separate adapters", "+ Guideline", "+ Guideline & reminder"]
ROLES = ["physician", "nurse", "student"]

BLUE, SAGE, SAND, MAUVE, ROSE, SLATE = (
    "#B7C9DC", "#C2D0BC", "#E6D5B8", "#CFC0D3", "#E2C2B8", "#D3D3CE")
EDGE = "#4A4A4A"
ROLE_STYLE = {"physician": (SAND, ""), "nurse": (BLUE, "////"),
              "student": (SAGE, "....")}

# bar-label tuning for the attrition figure
LABEL_SIZE = 7.4
LABEL_PAD = 0.03
BAR_HEADROOM = 1.52

SCALE = LinearSegmentedColormap.from_list(
    "pastel_div", ["#7E9BB5", "#AFC6D6", "#F4EFE6", "#E2C79B", "#C79A5E"])

def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"))
    fig.savefig(os.path.join(OUT, name + ".pdf"))

def load(name):
    return json.load(open(os.path.join(DATA, name)))

def released_questions():
    d = json.load(open(RELEASE))
    return [q for a in d["data"] for p in a["paragraphs"] for q in p["qas"]]

def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)

def attrition():
    # Set difference between what was generated and what reached the master
    # file, over the released CC BY partition only, so it totals 1537.
    pool = [json.loads(l) for l in open(os.path.join(HERE, "..", "data", "question_pool.jsonl"))]
    pool = [r for r in pool if r["source_license"] == "CC BY 4.0"]
    surv = {json.loads(l)["id"] for l in
            open(os.path.join(HERE, "..", "data", "dataset_master.jsonl"))}
    # Pre-filter verdicts over the CC BY partition, tallied from the response
    # cache. Category is the first reason named in the judge's free text.
    pre = {"discarded": 495,
           "reasons": {"Fact lookup": 285, "No bedside nursing action": 63,
                       "Epidemiological or historical": 39, "Other": 35,
                       "Roles would not differ": 19, "Abstract": 19,
                       "Mechanism only": 19, "Definitional": 16}}

    gen = collections.Counter(r["metadata"]["question_type"] for r in pool)
    kept = collections.Counter(r["metadata"]["question_type"] for r in pool
                               if r["question_id"] in surv)

    DOMAIN = {"cardio": "Cardiac", "neuro": "Neurocritical", "sepsis": "Sepsis",
              "nephrology": "Nephrology", "paediatric": "Paediatric",
              "neonatal": "Neonatal"}
    docs = collections.Counter()
    for a in json.load(open(RELEASE))["data"]:
        docs[DOMAIN.get(a["doc_id"].split("_")[0].lower(), "Other")] += 1
    d_gen, d_kept = collections.Counter(), collections.Counter()
    for r in pool:
        k = DOMAIN.get(r["doc_title"].split("_")[0].lower(), "Other")
        d_gen[k] += 1
        if r["question_id"] in surv:
            d_kept[k] += 1

    def paired(ax, keys, g, k, fill, labels, xlabel, title):
        y = np.arange(len(keys))[::-1]
        h = 0.38
        ax.barh(y + h / 2, [g[x] for x in keys], h, facecolor="white", edgecolor=EDGE, linewidth=0.5, label="Generated")
        ax.barh(y - h / 2, [k[x] for x in keys], h, facecolor=fill, edgecolor=EDGE, linewidth=0.5, label="Retained")
        pad = max(g.values()) * LABEL_PAD
        for yi, x in zip(y, keys):
            ax.text(g[x] + pad, yi + h / 2, f"{g[x]}", va="center", fontsize=LABEL_SIZE, color="#555555")
            ax.text(g[x] + pad, yi - h / 2, f"{k[x]}  ({100 * k[x] / g[x]:.0f}%)", va="center", fontsize=LABEL_SIZE, color="#555555")
        ax.set_yticks(list(y), labels, fontsize=8.4)
        ax.set_xlim(0, max(g.values()) * BAR_HEADROOM)
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=9.6, loc="left")
        ax.legend(frameon=False, fontsize=7.8, loc="lower right")
        tidy(ax)

    # Panel A carries the long category labels, so it gets the full width;
    # B and C have short labels and share the row below.
    fig = plt.figure(figsize=(6.9, 5.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.3], hspace=0.34, wspace=0.45)
    axes = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]

    r = pre["reasons"]
    keys = list(r)
    yy = np.arange(len(keys))[::-1]
    axes[0].barh(yy, [r[x] for x in keys], 0.68, facecolor=ROSE, edgecolor=EDGE, linewidth=0.5)
    for yi, x in zip(yy, keys):
        axes[0].text(r[x] + max(r.values()) * 0.03, yi, f"{r[x]}  ({100 * r[x] / pre['discarded']:.0f}%)", va="center", fontsize=LABEL_SIZE, color="#555555")
    axes[0].set_yticks(list(yy), keys, fontsize=8.0)
    axes[0].set_xlim(0, max(r.values()) * 1.45)
    axes[0].set_xlabel("Questions")
    axes[0].set_title(f"A  Pre-filter reason (n={pre['discarded']})", fontsize=9.6, loc="left")
    tidy(axes[0])

    order = sorted(gen, key=lambda t: gen[t], reverse=True)
    paired(axes[1], order, gen, kept, BLUE, [t.capitalize() for t in order], "Questions", "B  By question type")
    dom = [d for d, _ in d_gen.most_common()]
    paired(axes[2], dom, d_gen, d_kept, SAGE, [f"{d} ({docs[d]})" for d in dom], "Questions", "C  By clinical domain")

    fig.tight_layout()
    save(fig, "figure3_attrition")
    plt.close(fig)
    print(f"figure3  {sum(gen.values())} -> {sum(kept.values())}, "
          f"pre-filter discarded {pre['discarded']}")

def similarity_hist():
    qs = released_questions()
    pairs = {"physician_student": "Physician vs Student",
             "physician_nurse": "Physician vs Nurse",
             "nurse_student": "Nurse vs Student"}
    sims = {k: [q["metadata"]["similarities"][k] for q in qs] for k in pairs}
    worst = [max(q["metadata"]["similarities"].values()) for q in qs]
    flagged = sum(1 for w in worst if 0.90 <= w <= 0.95)

    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    ax.axvspan(0.90, 0.95, facecolor="#E8E2D6", edgecolor="none", zorder=0)
    bins = np.linspace(0.15, 0.98, 36)
    for (k, label), fill in zip(pairs.items(), (SAND, BLUE, SAGE)):
        ax.hist(sims[k], bins=bins, histtype="stepfilled", facecolor=fill,
                edgecolor=EDGE, linewidth=0.4, alpha=0.78, zorder=2,
                label=f"{label}  (median {statistics.median(sims[k]):.2f})")
    ax.axvline(0.90, color="#666666", linewidth=0.7, linestyle=(0, (4, 2)), zorder=3)
    ax.axvline(0.95, color="#666666", linewidth=0.7, linestyle=(0, (1, 2)), zorder=3)
    top = ax.get_ylim()[1]
    ax.text(0.925, top * 0.34, f"review band, {flagged} flagged", fontsize=6.6,
            color="#555555", rotation=90, va="bottom", ha="center")
    ax.text(0.962, top * 0.34, "discard threshold", fontsize=6.6, color="#555555",
            rotation=90, va="bottom", ha="center")
    ax.set_xlabel("Pairwise similarity between reference answers")
    ax.set_ylabel("Answer pairs")
    ax.legend(frameon=False, fontsize=6.8, loc="upper left")
    tidy(ax)
    save(fig, "figure4_role_separation")
    plt.close(fig)
    print(f"figure4  {flagged} flagged, max {max(worst):.3f}")

# Bars are mauve where the source guideline was supplied at inference.
# Hatching is reserved for roles, so it is not reused here.
def margin_scope():
    boot = load("bootstrap_test_prompted.json")["conditions"]
    scope = load("scope_test.json")["scope"]
    margins = [boot[c]["mean_margin"] for c in CONDITIONS]
    err = [[boot[c]["mean_margin"] - boot[c]["ci95"][0] for c in CONDITIONS],
           [boot[c]["ci95"][1] - boot[c]["mean_margin"] for c in CONDITIONS]]
    rates = []
    for c in CONDITIONS:
        v = sum(scope[c][r]["violation"] for r in ("nurse", "student"))
        n = sum(scope[c][r]["checked"] for r in ("nurse", "student"))
        rates.append(100 * v / n)

    y = np.arange(len(CONDITIONS))[::-1]

    def hbars(ax, values, fill, fmt, xmax, errors=None):
        for yi, c, v in zip(y, CONDITIONS, values):
            ax.barh(yi, v, 0.62, edgecolor=EDGE, linewidth=0.5,
                    facecolor=MAUVE if "grounded" in c else fill)
        if errors is not None:
            ax.errorbar(values, y, xerr=errors, fmt="none", ecolor=EDGE,
                        elinewidth=0.6, capsize=2, capthick=0.6)
        for yi, v in zip(y, values):
            ax.text(xmax * 0.03 + (max(values) if errors is None else
                                   max(v + e for v, e in zip(values, errors[1]))),
                    yi, fmt.format(v), va="center", fontsize=6.8,
                    color="#555555")
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.6, len(CONDITIONS) - 0.4)
        tidy(ax)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    hbars(ax1, margins, BLUE, "{:.3f}", 0.185, err)
    ax1.set_xlabel("Cross-target margin")
    ax1.set_title("A  Role differentiation", fontsize=8.5, loc="left")
    hbars(ax2, rates, ROSE, "{:.1f}", 46)
    ax2.set_xlabel("Scope violations (%)")
    ax2.set_title("B  Scope violations", fontsize=8.5, loc="left")
    ax1.set_yticks(list(y), LABELS, fontsize=7.4)
    fig.tight_layout()
    save(fig, "figure5_margin_and_scope")
    plt.close(fig)
    print("figure5  margins", [round(m, 3) for m in margins],
          "scope", [round(r, 1) for r in rates])

def matrices():
    matrix = load("evaluation_test.json")["matrix"]
    shown = ["shared", "grounded", "grounded_reminder"]
    titles = ["A  Shared adapter", "B  + Guideline", "C  + Guideline & reminder"]
    vals = np.array([[[matrix[c][g][r] for r in ROLES] for g in ROLES]
                     for c in shown])
    # Zero means no more alike than two unrelated texts, so it sits mid-scale.
    norm = TwoSlopeNorm(vcenter=0.0, vmin=vals.min(), vmax=vals.max())

    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.5))
    for ax, c, title in zip(axes, shown, titles):
        m = np.array([[matrix[c][g][r] for r in ROLES] for g in ROLES])
        im = ax.imshow(m, cmap=SCALE, norm=norm)
        ax.set_xticks(range(3), [r.capitalize() for r in ROLES], fontsize=7.5)
        ax.set_yticks(range(3), [r.capitalize() for r in ROLES], fontsize=7.5)
        if c != shown[0]:
            ax.tick_params(labelleft=False)
        ax.set_title(title, fontsize=8.5, loc="left")
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)
        for i in range(3):
            for j in range(3):
                t = norm(m[i, j])
                ax.text(j, i, f"{m[i, j]:.3f}", ha="center", va="center",
                        fontsize=7,
                        color="white" if t > 0.82 or t < 0.10 else "#1A1A1A")
    axes[0].set_ylabel("Answer generated for")
    axes[1].set_xlabel("Compared with reference for", labelpad=5)
    cb = fig.colorbar(im, ax=axes, shrink=0.78, pad=0.02)
    cb.set_label("BERTScore F$_1$", fontsize=8.5)
    cb.outline.set_linewidth(0.5)
    save(fig, "figure7_similarity_matrices")
    plt.close(fig)
    print("figure7  scale", round(vals.min(), 3), "to", round(vals.max(), 3))

def per_role():
    comp = load("evaluation_test.json")["comparison"]
    y = np.arange(len(CONDITIONS))[::-1]
    h = 0.26

    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.axvline(0, color=EDGE, linewidth=0.5)
    for k, role in enumerate(ROLES):
        vals = [comp[c]["per_role"][role]["mean_margin"] for c in CONDITIONS]
        face, hatch = ROLE_STYLE[role]
        ax.barh(y + (1 - k) * h, vals, h, facecolor=face, edgecolor=EDGE,
                linewidth=0.5, hatch=hatch, label=role.capitalize())
        for yi, v in zip(y, vals):
            ax.text(v + 0.006 if v >= 0 else v - 0.006, yi + (1 - k) * h,
                    f"{v:.3f}", va="center", fontsize=6.2, color="#555555",
                    ha="left" if v >= 0 else "right")
        print(f"figure6  {role:10}", [round(v, 3) for v in vals])
    ax.set_yticks(list(y), LABELS, fontsize=7.4)
    ax.set_ylim(-0.6, len(CONDITIONS) - 0.4)
    ax.set_xlim(-0.055, 0.30)
    ax.set_xlabel("Cross-target margin")
    ax.legend(frameon=False, fontsize=7.2, ncol=3, loc="lower left",
              bbox_to_anchor=(0, 1.0), borderaxespad=0)
    tidy(ax)
    save(fig, "figure6_margin_by_role")
    plt.close(fig)

def devloss():
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    style = {"shared": ("-", "#44617A", 1.6),
             "physician": ("--", "#B08C4A", 1.0),
             "nurse": (":", "#6E8AA6", 1.2),
             "student": ("-.", "#7E9470", 1.0)}
    for name, (ls, col, lw) in style.items():
        ep, loss = [], []
        for row in csv.DictReader(open(os.path.join(ADAPT, name, "training_log.csv"))):
            if row.get("eval_loss"):
                ep.append(float(row["epoch"]))
                loss.append(float(row["eval_loss"]))
        ax.plot(ep, loss, ls, color=col, linewidth=lw,
                label="Shared" if name == "shared" else name.capitalize())
        b = min(range(len(loss)), key=lambda i: loss[i])   # checkpoint used
        ax.plot(ep[b], loss[b], "o", color=col, markersize=3.5,
                markeredgecolor=EDGE, markeredgewidth=0.4)
        print(f"appendix1  {name:10} best epoch {ep[b]:.2f}  loss {loss[b]:.3f}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Development loss")
    ax.legend(frameon=False, fontsize=7.5)
    tidy(ax)
    save(fig, "appendix1_development_loss")
    plt.close(fig)

def learning_curve():
    """Role separation for different training set sizes.

    This experiment uses the earlier document-level split, where none of the test guidelines were included in training.
    The adapters were trained on increasingly larger subsets of the same training set and evaluated on the same 418 test questions.
    The values are included directly in the script because the results are stored in an earlier results folder.
    """
    sizes = [100, 300, 600, 1119]
    overall = [0.0235, 0.1170, 0.1219, 0.1206]
    by_role = {"physician": [-0.0075, 0.0295, 0.0331, 0.0325],
               "nurse":     [0.0555, 0.2237, 0.2252, 0.2259],
               "student":   [0.0225, 0.0977, 0.1074, 0.1033]}
    style = {"physician": ("--", "#B08C4A", "s"),
             "nurse":     (":",  "#6E8AA6", "o"),
             "student":   ("-.", "#7E9470", "^")}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7), sharex=True)
    x = range(len(sizes))

    ax1.axhline(overall[-1], color="#999999", linewidth=0.6, linestyle=(0, (4, 2)), zorder=1)
    ax1.text(0.08, overall[-1] + 0.006, "full-data result", fontsize=6.2, color="#777777")
    ax1.plot(x, overall, "-", color="#44617A", linewidth=1.6, zorder=3)
    ax1.plot(x, overall, "o", color="#44617A", markersize=4, markeredgecolor=EDGE, markeredgewidth=0.4, zorder=4)
    for xi, v in zip(x, overall):
        ax1.text(xi, v - 0.018, f"{v:.3f}", ha="center", fontsize=6.2, color="#555555")
    ax1.set_ylim(-0.02, 0.165)
    ax1.set_ylabel("Cross-target margin")
    ax1.set_title("A  All roles", fontsize=8.5, loc="left")

    for role, (ls, col, mk) in style.items():
        ax2.plot(x, by_role[role], ls, color=col, linewidth=1.2, zorder=3)
        ax2.plot(x, by_role[role], mk, color=col, markersize=3.6, markeredgecolor=EDGE, markeredgewidth=0.4, zorder=4, label=role.capitalize())
    ax2.axhline(0, color="#BBBBBB", linewidth=0.6, zorder=1)
    ax2.set_ylim(-0.03, 0.26)
    ax2.set_title("B  By target role", fontsize=8.5, loc="left")
    ax2.legend(frameon=False, fontsize=6.8, loc="upper left")

    for ax in (ax1, ax2):
        ax.set_xticks(list(x), [str(n) for n in sizes], fontsize=7.2)
        ax.set_xlabel("Training questions")
        ax.set_xlim(-0.25, len(sizes) - 0.75)
        tidy(ax)

    fig.tight_layout()
    save(fig, "figure8_learning_curve")
    plt.close(fig)
    pct = 100 * overall[1] / overall[-1]
    print(f"figure8  300 questions reach {pct:.0f}% of the full-data margin")

if __name__ == "__main__":
    for fn in (attrition, similarity_hist, margin_scope, per_role,
               matrices, devloss, learning_curve):
        try:
            fn()
        except FileNotFoundError as e:
            print(f"skipped {fn.__name__}: missing {os.path.basename(e.filename)}")
