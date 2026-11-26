"""Two-coder analysis of the held-out scores.

Run from the repository root:  python scripts/coder_analysis.py

Reads the keys and scored sheets in results/scores, reports agreement between
the coders before adjudication, the mean of the two coders by condition, the
count of two-point disagreements per dimension, and the range that any
adjudicated mean can take given those disagreements.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

S = "results/scores/"
D = ["intent_inference", "social_appropriateness",
     "unsupported_assumptions", "semantic_preservation"]
ORDER = ["A0@0", "Handcrafted_Prompt@0", "Translate_En@0", "A1@10", "Random_ICL@0",
         "A3@96", "A4@25", "A4@31", "7B_zeroshot@0"]


def load(name):
    x = pd.read_csv(S + name, encoding="utf-8-sig")
    if set(D) <= set(x.columns):
        x["tot"] = x[D].sum(axis=1)
    return x


key = pd.concat([load("main_key.csv"), load("baselines_key.csv")])
key["cond"] = key.arm + "@" + key.budget.astype(str)
c1 = pd.concat([load("main_coder1.csv"), load("baselines_coder1.csv")])
c2 = pd.concat([load("main_coder2.csv"), load("baselines_coder2.csv")])
cols = ["item_id"] + D + ["tot"]
M = key.merge(c1[cols], on="item_id").merge(c2[cols], on="item_id", suffixes=("_1", "_2"))
assert len(M) == 576, len(M)

print("Agreement before adjudication (quadratic weighted kappa)")
for d in D:
    print(f"  {d:26s} {cohen_kappa_score(M[d+'_1'], M[d+'_2'], weights='quadratic'):.3f}")
print(f"  {'total':26s} {cohen_kappa_score(M.tot_1, M.tot_2, weights='quadratic'):.3f}")
g = M.groupby("cond")[["tot_1", "tot_2"]].mean()
print(f"  Spearman over condition means: {spearmanr(g.tot_1, g.tot_2).statistic:.3f}")
gap = M.assign(d=M.tot_1 - M.tot_2).groupby("language").d.mean()
print("  coder 1 minus coder 2 by language:", gap.round(2).to_dict())

print("\nTwo-point disagreements per dimension")
for d in D:
    print(f"  {d:26s} {(abs(M[d+'_1'] - M[d+'_2']) == 2).sum()}")

lo = np.zeros(len(M)); hi = np.zeros(len(M))
for d in D:
    split = (abs(M[d+"_1"] - M[d+"_2"]) == 2).values
    avg = ((M[d+"_1"] + M[d+"_2"]) / 2).values
    lo += np.where(split, 0, avg); hi += np.where(split, 2, avg)
M["lo"], M["hi"], M["mean"] = lo, hi, (M.tot_1 + M.tot_2) / 2

print("\nCondition means (coder 1, coder 2, raw mean, possible adjudicated range)")
for c in ORDER:
    x = M[M.cond == c]
    print(f"  {c:22s} {x.tot_1.mean():.2f} {x.tot_2.mean():.2f} {x['mean'].mean():.2f}"
          f"  [{x.lo.mean():.2f}, {x.hi.mean():.2f}]")

# Final scores: average dimension scores that differ by at most one point,
# and use the adjudicated score where the coders differ by two points.
ADJ = {"intent_inference": ("adjudicated_intent_inference.csv", "ii"),
       "social_appropriateness": ("adjudicated_social_appropriateness.csv", "sa"),
       "unsupported_assumptions": ("adjudicated_unsupported_assumptions.csv", "ua"),
       "semantic_preservation": ("adjudicated_semantic_preservation.csv", "sp")}
for d, (f, s) in ADJ.items():
    a = load(f)
    m = M[["item_id", d+"_1", d+"_2"]].merge(a, on="item_id")
    assert (m[d+"_1"] == m["c1_"+s]).all() and (m[d+"_2"] == m["c2_"+s]).all(), d
    split = abs(M[d+"_1"] - M[d+"_2"]) == 2
    assert set(M.loc[split, "item_id"]) == set(a.item_id), d
    final = (M[d+"_1"] + M[d+"_2"]) / 2
    adj = M.item_id.map(a.set_index("item_id")["adjudicated_"+s])
    M[d+"_f"] = adj.where(split, final)
M["final"] = M[[d+"_f" for d in D]].sum(axis=1)

print("\nFinal scores after adjudication (mean, English, Roman Urdu, pass rate)")
for c in ORDER:
    x = M[M.cond == c]
    en, ru = x[x.language == "english"].final.mean(), x[x.language == "roman_urdu"].final.mean()
    print(f"  {c:22s} {x.final.mean():.3f} {en:.3f} {ru:.3f} {(x.final >= 6).mean():.1%}")
