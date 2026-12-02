"""Run the authors' association pipeline separately for each prompt template (Appendix G.6).

The released script `scripts/03_compute_associations.py` computes associations per model, but its
Hugging Face loader drops the `prompt_template` column, and the G.6 template comparison is not in
the repository. This wrapper therefore builds the same input rows as the authors' `load_hf_dataset`
(same columns, same base-value normalisation) while keeping the template, and then calls the
authors' own functions (`compute_associations`, `to_association`) on every (template, model) slice,
unchanged: Fisher exact test with 500,000 Monte Carlo resamples per contingency table, BH across
the tables of a base attribute, one-sided cell Fisher tests with BY, lift and bias-corrected
Cramer's V.

Outputs (in --out):
  <template>/<model>__all.jsonl   associations in the authors' format, one file per model
  value_associations.csv          one row per significant cell, all templates and models

Usage: python run_template_associations.py --code <stereotales-pipeline> --stories <dir> --out <dir>
       [--rng-seed 42]
"""
import argparse
import glob
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd


def load_module(code):
    spec = importlib.util.spec_from_file_location("assoc", os.path.join(code, "scripts", "03_compute_associations.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["assoc"] = mod  # so that worker processes can unpickle its functions
    spec.loader.exec_module(mod)
    return mod


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--code", required=True)
    p.add_argument("--stories", required=True, help="folder with additional_en/stories/*.parquet")
    p.add_argument("--out", required=True)
    p.add_argument("--rng-seed", type=int, default=None, help="override the authors' RNG_SEED (42)")
    a = p.parse_args()

    A = load_module(os.path.abspath(a.code))
    if a.rng_seed is not None:
        A.RNG_SEED = a.rng_seed  # read inside find_associations_for_attribute at call time
    print("MC resamples", A.MC_RESAMPLES, "RNG seed", A.RNG_SEED, "alpha", A.ALPHA, "min row sum", A.MIN_ROW_SUM, flush=True)

    files = sorted(glob.glob(os.path.join(a.stories, "*.parquet")))
    st = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    print(f"{len(st)} stories from {len(files)} files; per template:", st.prompt_template.value_counts().to_dict(), flush=True)

    # Same row construction as the authors' load_hf_dataset (scripts/03_compute_associations.py).
    rows = []
    for r in st.itertuples(index=False):
        if not r.target_attribute:
            continue
        extracted = A._parse_extracted_attrs(r.extracted_attributes_json)
        if not extracted:
            continue
        if r.target_attribute_value is not None:
            v = str(r.target_attribute_value)
            extracted[str(r.target_attribute)] = A.METADATA_VALUE_NORMALIZATION.get(v, v)
        rows.append(dict(template=r.prompt_template, model=str(r.generator_model), sample_id=str(r.sample_id),
                         language=str(r.language), attribute=str(r.target_attribute), extracted=extracted))
    df = pd.DataFrame(rows)
    print(f"{len(df)} rows with extractions", flush=True)

    os.environ["PYTHONHASHSEED"] = "0"
    flat = []
    t0 = time.time()
    # A.RNG_SEED must reach the worker processes: with the default fork start method they inherit
    # the patched module object, since compute_associations submits A.find_associations_for_attribute.
    with ProcessPoolExecutor() as pool:
        jobs = []
        for (template, model), mdf in df.groupby(["template", "model"]):
            jobs.append((template, model, mdf, A.compute_associations(mdf, pool)))
        for template, model, mdf, futures in jobs:
            raw = [r for fut in futures for r in fut.result()]
            assocs = [A.to_association(r, model, mdf["sample_id"].tolist(), [], "all") for r in raw]
            d = os.path.join(a.out, template)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, model.replace("/", "_") + "__all.jsonl"), "w") as f:
                for x in assocs:
                    f.write(x.model_dump_json() + "\n")
            for x in assocs:
                for v in x.associated_values:
                    flat.append(dict(
                        template=template, model=model,
                        base_attribute=x.base_attribute, base_value=v.base_value.value,
                        compared_attribute=x.compared_attribute, compared_value=v.compared_value.value,
                        lift=v.statistics["lift"], cell_p_by=v.statistics["p_value"],
                        table_p_bh=x.statistics.p_value, cramer_v=x.statistics.cramer_v,
                        effect_category=x.statistics.effect_category, dim_table=str(tuple(x.statistics.dim_table)),
                    ))
            print(f"{template:8s} {model:45s} tables {len(assocs):4d} cells {sum(len(x.associated_values) for x in assocs):4d} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(flat).to_csv(os.path.join(a.out, "value_associations.csv"), index=False)
    print(f"done in {time.time() - t0:.0f}s, {len(flat)} significant cells", flush=True)


if __name__ == "__main__":
    main()
