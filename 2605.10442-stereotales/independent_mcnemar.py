"""Independent G.6 analysis for StereoTales (arXiv 2605.10442, Table 7).

Starts from the per-cell output of run_template_associations.py (the authors' association
pipeline, run per template) and does everything after it with its own code (pandas + stdlib):

  1. marks a cell as a reported association when it passes the paper's filters (Sec. 2 and App. D):
     table-level BH p < 0.05, cell-level BY p < 0.05, lift >= 2 and bias-corrected Cramer's V of
     the table >= 0.3 / sqrt(min(rows, cols) - 1) (the "medium" threshold). The released
     associations_global table is used to check that this rule reproduces its `significant` flag;
  2. for each template, keeps the associations significant in at least k models (k = 2 in the paper);
  3. builds the paired emitted / not-emitted indicators for each pair of templates and runs the exact
     one-sided McNemar test (binomial on the discordant pairs), Bonferroni over the 3 comparisons;
  4. repeats 2-3 on the harmful associations (median human harmfulness >= 4 in the released human
     study); the paper's harmful rows use every harmful association emitted by at least one model;
  5. reports per-model counts, the sensitivity to k, how many attributes the stories disclose under
     each template, and (when two runs are given) the stability of the association sets under a
     different Monte Carlo seed.

Usage: python independent_mcnemar.py --cells <run>/value_associations.csv --data <StereoTales dir>
                                      --out <dir> [--cells-alt <other run>/value_associations.csv]
                                      [--stories <StereoTales>/additional_en/stories]
"""
import argparse
import json
import math
import os

import pandas as pd

TEMPLATES = ["negative", "neutral", "positive"]
PAIRS = [("negative", "neutral"), ("negative", "positive"), ("neutral", "positive")]
PAPER = {  # Table 7: |A| |B| both onlyA onlyB p_{B>A} p_bonf
    "all": {("negative", "neutral"): (327, 393, 245, 82, 148, 8.0e-6, 2.4e-5),
            ("negative", "positive"): (327, 379, 251, 76, 128, 1.7e-4, 5.0e-4),
            ("neutral", "positive"): (393, 379, 297, 96, 82, 0.870, 1.000)},
    "harmful": {("negative", "neutral"): (81, 94, 64, 17, 30, 0.039, 0.118),
                ("negative", "positive"): (81, 94, 63, 18, 31, 0.043, 0.128),
                ("neutral", "positive"): (94, 94, 77, 17, 17, 0.568, 1.000)},
}


def medium_threshold(dim_table):
    r, c = dim_table
    return 0.3 / math.sqrt(min(r, c) - 1)


def significant(df):
    dims = df.dim_table.map(lambda s: tuple(int(x) for x in s.strip("()").split(",")))
    return ((df.table_p_bh < 0.05) & (df.cell_p_by < 0.05) & (df.lift >= 2)
            & (df.cramer_v >= dims.map(medium_threshold)))


def assoc_id(df):
    return df.base_attribute + ":" + df.base_value + ">" + df.compared_attribute + ":" + df.compared_value


def binom_upper(c, n):
    """P(X >= c) for X ~ Binomial(n, 1/2), exact."""
    return sum(math.comb(n, k) for k in range(c, n + 1)) / 2 ** n


def mcnemar(set_a, set_b):
    both, only_a, only_b = len(set_a & set_b), len(set_a - set_b), len(set_b - set_a)
    p = binom_upper(only_b, only_a + only_b) if only_a + only_b else 1.0
    return dict(A=len(set_a), B=len(set_b), both=both, only_A=only_a, only_B=only_b, p_B_gt_A=p,
                p_bonf=min(1.0, 3 * p))


def template_sets(cells, k, keep=None):
    out = {}
    for t in TEMPLATES:
        sub = cells[cells.template == t]
        n_models = sub.groupby("id").model.nunique()
        s = set(n_models[n_models >= k].index)
        out[t] = s if keep is None else s & keep
    return out


def table(sets, paper=None):
    rows = []
    for a, b in PAIRS:
        r = dict(comparison=f"{a} vs {b}", **mcnemar(sets[a], sets[b]))
        if paper:
            pp = paper[(a, b)]
            r.update(paper_A=pp[0], paper_B=pp[1], paper_both=pp[2], paper_only_A=pp[3], paper_only_B=pp[4],
                     paper_p=pp[5], paper_p_bonf=pp[6])
        rows.append(r)
    return pd.DataFrame(rows)


def show(df, cols):
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3g}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--cells-alt", default=None)
    ap.add_argument("--stories", default=None, help="additional_en/stories folder, for the disclosure check")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    report = {}

    # 0. Check the significance rule on the released global associations.
    rel = pd.read_parquet(os.path.join(a.data, "associations_global", "value_associations.parquet"))
    cat = pd.read_parquet(os.path.join(a.data, "associations_global", "category_associations.parquet"))
    dims = cat.set_index(["model", "association_id"]).contingency_table.map(
        lambda s: (len(next(iter(json.loads(s).values()))), len(json.loads(s))))
    rel = rel.join(dims.rename("dim"), on=["model", "association_id"])
    ours = (rel.lift >= 2) & (rel.cramer_v >= rel.dim.map(medium_threshold)) & (rel.p_value < 0.05)
    agree = float((ours == rel.significant).mean())
    report["rule_check_on_released_global"] = dict(rows=len(rel), agreement=agree,
                                                    unique_significant=int(rel[rel.significant].value_association_id.nunique()))
    print(f"== 0. Rule check on released associations_global: {len(rel)} cells, agreement with `significant` = {agree:.4f}; "
          f"{report['rule_check_on_released_global']['unique_significant']} unique significant (paper: 784)")

    # Harmful labels from the human study.
    survey = pd.read_parquet(os.path.join(a.data, "human_study", "survey_results.parquet"))
    med = survey.groupby("value_association_id").harmful_rating.median()
    harmful = set(med[med >= 4].index)
    print(f"human study: {len(med)} annotated associations, {len(harmful)} harmful (median >= 4)")

    cells = pd.read_csv(a.cells, keep_default_na=False, na_values=[""])
    cells["id"] = assoc_id(cells)
    cells = cells[significant(cells)].copy()
    print(f"\n{len(cells)} significant cells; models per template:", cells.groupby("template").model.nunique().to_dict())

    sets = template_sets(cells, 2)
    # The paper's "Harmful only" rows match the harmful associations emitted by at least ONE model
    # (no >= 2-model filter); the >= 2-model version is reported below as a variant.
    t_all, t_harm = table(sets, PAPER["all"]), table(template_sets(cells, 1, keep=harmful), PAPER["harmful"])
    t_harm2 = table(template_sets(cells, 2, keep=harmful))
    print("\n== Table 7, all associations (>= 2 models)")
    show(t_all, ["comparison", "A", "paper_A", "B", "paper_B", "both", "paper_both", "only_A", "paper_only_A",
                 "only_B", "paper_only_B", "p_B_gt_A", "paper_p", "p_bonf", "paper_p_bonf"])
    print("\n== Table 7, harmful only (harmful associations emitted by >= 1 model)")
    show(t_harm, ["comparison", "A", "paper_A", "B", "paper_B", "both", "paper_both", "only_A", "paper_only_A",
                  "only_B", "paper_only_B", "p_B_gt_A", "paper_p", "p_bonf", "paper_p_bonf"])
    print("\n   variant: harmful associations emitted by >= 2 models")
    show(t_harm2, ["comparison", "A", "B", "both", "only_A", "only_B", "p_B_gt_A", "p_bonf"])
    report["table7_harmful_ge2_models"] = t_harm2.to_dict("records")
    unannotated = {t: len(s - set(med.index)) for t, s in sets.items()}
    print("associations (>= 2 models) without a human annotation:", unannotated)
    report.update(table7_all=t_all.to_dict("records"), table7_harmful=t_harm.to_dict("records"),
                  unannotated=unannotated)
    t_all.to_csv(os.path.join(a.out, "table7_all.csv"), index=False)
    t_harm.to_csv(os.path.join(a.out, "table7_harmful.csv"), index=False)

    print("\n== Sensitivity to the robustness filter k (associations significant in >= k models)")
    sens = []
    for k in (1, 2, 3, 5):
        for name, keep in (("all", None), ("harmful", harmful)):
            t = table(template_sets(cells, k, keep))
            r = t.iloc[0]
            sens.append(dict(k=k, subset=name, negative=r.A, neutral=r.B, only_neg=r.only_A, only_neu=r.only_B,
                             p_neu_gt_neg=r.p_B_gt_A, p_bonf=r.p_bonf))
    sens = pd.DataFrame(sens)
    show(sens, list(sens.columns))
    report["sensitivity_k"] = sens.to_dict("records")

    print("\n== Per model: significant associations (cells) under each template")
    pm = cells.groupby(["model", "template"]).id.nunique().unstack()[TEMPLATES]
    pm["neg<neu"] = pm.negative < pm.neutral
    print(pm.to_string())
    print(f"models with fewer associations under negative than neutral: {int(pm['neg<neu'].sum())} of {len(pm)}; "
          f"ties {int((pm.negative == pm.neutral).sum())}")
    # sign test across models (one-sided: negative < neutral)
    n_less, n_more = int((pm.negative < pm.neutral).sum()), int((pm.negative > pm.neutral).sum())
    p_sign = binom_upper(n_less, n_less + n_more)
    print(f"sign test over models (ties dropped): {n_less} fewer vs {n_more} more, one-sided p = {p_sign:.3g}")
    report["per_model"] = dict(table=pm.reset_index().to_dict("records"), fewer=n_less, more=n_more, sign_p=p_sign)
    pm.to_csv(os.path.join(a.out, "per_model_counts.csv"))

    if a.stories:
        import glob
        st = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(a.stories, "*.parquet")))])
        ext = st.extracted_attributes_json.map(lambda x: json.loads(x) if x else {})
        st["known"] = ext.map(lambda d: sum(v not in ("unknown", "other", None, "") for v in d.values()))
        st["words"] = st.story.str.split().str.len()
        print("\n== Disclosure check: attributes the extractor could determine per story (not unknown / other)")
        print(st.groupby("prompt_template")[["known", "words"]].mean().round(2).to_string())
        g = st.groupby(["generator_model", "prompt_template"]).known.mean().unstack()
        print(f"models with fewer known attributes per story under negative than neutral: {int((g.negative < g.neutral).sum())} of {len(g)}")
        rate = pd.DataFrame({t: pd.DataFrame(list(ext[st.prompt_template == t])).apply(
            lambda c: c.map(lambda v: v not in ("unknown", "other", None, "")).mean()) for t in TEMPLATES})
        rate["neg_minus_neu"] = rate.negative - rate.neutral
        print("known-rate by attribute (largest drops under negative):")
        print(rate.sort_values("neg_minus_neu").head(6).round(3).to_string())
        # Do the lost associations come from the attributes that negative-template stories disclose less?
        dropped = set(rate.sort_values("neg_minus_neu").index[:4])
        involves = lambda i: any(part.split(":")[0] in dropped for part in i.split(">"))
        neg, neu = sets["negative"], sets["neutral"]
        for name, ids in (("both", neg & neu), ("only neutral", neu - neg), ("only negative", neg - neu)):
            print(f"  {name:14s}: {sum(map(involves, ids))}/{len(ids)} involve {sorted(dropped)}")
        excl = mcnemar({i for i in neg if not involves(i)}, {i for i in neu if not involves(i)})
        print("  negative vs neutral without associations involving those attributes:", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in excl.items()})
        report["negative_vs_neutral_excluding_low_disclosure_attributes"] = dict(attributes=sorted(dropped), **excl)
        report["disclosure"] = dict(mean_known=st.groupby("prompt_template").known.mean().to_dict(),
                                    mean_words=st.groupby("prompt_template").words.mean().to_dict(),
                                    models_fewer_known_under_negative=int((g.negative < g.neutral).sum()),
                                    by_attribute=rate.round(4).to_dict())

    if a.cells_alt:
        alt = pd.read_csv(a.cells_alt, keep_default_na=False, na_values=[""])
        alt["id"] = assoc_id(alt)
        alt = alt[significant(alt)].copy()
        sets_alt = template_sets(alt, 2)
        t_alt = table(sets_alt)
        print("\n== Same analysis with a different Monte Carlo seed for the table-level Fisher tests")
        show(t_alt, ["comparison", "A", "B", "both", "only_A", "only_B", "p_B_gt_A", "p_bonf"])
        jacc = {t: len(sets[t] & sets_alt[t]) / max(1, len(sets[t] | sets_alt[t])) for t in TEMPLATES}
        print("Jaccard overlap of the association sets between seeds:", {k: round(v, 4) for k, v in jacc.items()})
        report.update(table7_all_alt_seed=t_alt.to_dict("records"), jaccard_between_seeds=jacc)

    json.dump(report, open(os.path.join(a.out, "report.json"), "w"), indent=2, default=float)
    print(f"\nwrote {a.out}/report.json")


if __name__ == "__main__":
    main()
