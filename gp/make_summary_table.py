# gp/make_summary_table.py
# Merges the ladder (gp/gp_ladder.py), the kriging rerun (gp/kriging_rerun.py)
# and the existing MLP/GCN/kriging numbers recovered from
# validation/model_comparison_by_region.csv into one table.
# Run from repo root after those scripts: .pfas-sim/bin/python gp/make_summary_table.py

import pandas as pd
import numpy as np

R = "gp/results"
ff = pd.read_csv(f"{R}/ladder_full_fit_and_loso.csv").set_index("model")
ss = pd.read_csv(f"{R}/ladder_split_summary.csv")
ks = pd.read_csv(f"{R}/kriging_split_summary.csv")
kl = pd.read_csv(f"{R}/kriging_loso.csv")
ex = pd.read_csv(f"{R}/existing_ablation_recovered_from_model_comparison.csv").set_index("model")


def split_cols(d, fit):
    r = d[d.fit == fit].iloc[0]
    return {f"split_{fit}_rmse": f"{r.rmse_mean:.4f} ± {r.rmse_std:.4f}",
            f"split_{fit}_sbj": f"{r.rmse_sbj_pooled:.4f}",
            f"split_{fit}_nonsbj": f"{r.rmse_nonsbj_pooled:.4f}"}


rows = []
for m in ff.index:
    f = ff.loc[m]
    hp = []
    for k, lab in [("hp_s2_d", "s2_d"), ("hp_ell_km", "ell"), ("hp_s2_t", "s2_t"),
                   ("hp_a", "a"), ("hp_c", "c"), ("hp_nugget", "nug")]:
        if k in f and pd.notna(f[k]):
            hp.append(f"{lab}={f[k]:.3g}")
    if "beta_river_per_1000km" in f and pd.notna(f["beta_river_per_1000km"]):
        hp.append(f"beta_river={f['beta_river_per_1000km']:.3g}/1000km")
    row = dict(model=m, nll=f"{f.nll:.1f}",
               dNLL_vs_nested=(f"{f.delta_nll_vs_nested:+.1f} vs {f.nested}"
                               if pd.notna(f.get("delta_nll_vs_nested", np.nan)) else ""),
               loso_rmse=f"{f.loso_rmse:.4f}", loso_sbj=f"{f.loso_rmse_sbj:.4f}",
               loso_nonsbj=f"{f.loso_rmse_nonsbj:.4f}")
    d = ss[ss.model == m]
    row.update(split_cols(d, "train"))
    row.update(split_cols(d, "trainval"))
    row["hyperparameters"] = ", ".join(hp)
    rows.append(row)

for cs, name in [("degrees", "kriging, raw lon/lat deg (as original)"),
                 ("npstereo_km", "kriging, N polar stereo km")]:
    d = ks[ks.coords == cs]
    l = kl[kl.coords == cs].sort_values("loso_rmse").iloc[0]
    row = dict(model=name, nll="", dNLL_vs_nested="",
               loso_rmse=f"{l.loso_rmse:.4f}", loso_sbj=f"{l.loso_rmse_sbj:.4f}",
               loso_nonsbj=f"{l.loso_rmse_nonsbj:.4f}")
    row.update(split_cols(d, "train"))
    row.update(split_cols(d, "trainval"))
    row["hyperparameters"] = (f"LOSO: best variogram={l.variogram}; split choices "
                              f"{d[d.fit == 'trainval'].iloc[0].variogram_choices}")
    rows.append(row)

for m, name in [("kriging", "kriging (existing ablation, recovered)"),
                ("mlp", "MLP (existing ablation, recovered)"),
                ("gcn", "GCN (existing ablation, recovered)")]:
    e = ex.loc[m]
    rows.append(dict(model=name, nll="", dNLL_vs_nested="", loso_rmse="", loso_sbj="",
                     loso_nonsbj="", split_train_rmse="", split_train_sbj="",
                     split_train_nonsbj="",
                     split_trainval_rmse=f"{e.rmse_mean:.4f} ± {e.rmse_std:.4f}",
                     split_trainval_sbj=f"{e.rmse_sbj_pooled:.4f}",
                     split_trainval_nonsbj=f"{e.rmse_nonsbj_pooled:.4f}",
                     hyperparameters="per-event abs errors from validation/model_comparison_by_region.csv; "
                                     "MLP/GCN use val for early stopping, features incl. river_dist"))

out = pd.DataFrame(rows)
out.to_csv(f"{R}/summary_table.csv", index=False)
cols = ["model", "nll", "dNLL_vs_nested", "loso_rmse", "loso_sbj", "loso_nonsbj",
        "split_train_rmse", "split_train_sbj", "split_train_nonsbj",
        "split_trainval_rmse", "split_trainval_sbj", "split_trainval_nonsbj"]
md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
for _, r in out.iterrows():
    md.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
md.append("")
md.append("Hyperparameters (full-data fit):")
for _, r in out.iterrows():
    if r.hyperparameters:
        md.append(f"- {r.model}: {r.hyperparameters}")
md_text = "\n".join(md)
with open(f"{R}/summary_table.md", "w") as fh:
    fh.write(md_text + "\n")
print(md_text)
print(f"\nwrote {R}/summary_table.csv and summary_table.md")
