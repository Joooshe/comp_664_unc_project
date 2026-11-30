# %% [markdown]
# # RQ3: Do classifiers benefit from large-scale pre-training?
#
# Compares each pre-trained model with the same architecture trained from scratch,
# for image (ViT 86M / 307M / 632M) and text (DeBERTa 86M / 304M / 710M), on the
# held-out California-wildfires test event.
#
# * Quantitative: accuracy and macro-F1 on the images every model was evaluated on,
#   exact McNemar test per pre-trained/scratch pair (Holm-corrected over the 6 pairs),
#   and a paired-bootstrap 95% CI for the macro-F1 difference.
# * Qualitative sampling: per modality, misclassified posts in three groups that are
#   consistent across all three sizes (so the effect is pre-training, not one model's noise):
#     fixed_by_pretraining : every pre-trained size right, every scratch size wrong
#     hurt_by_pretraining  : every scratch size right, every pre-trained size wrong
#     both_fail            : all six models wrong
#   30 posts are sampled per group (all of them if fewer than 30).
# %%
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score

p = argparse.ArgumentParser()
p.add_argument("--csv_dir", default="CSV")
p.add_argument("--manifest", default="data/informative_agreed_eventsplit_manifest.csv")
p.add_argument("--out_dir", default="rq3_output")
p.add_argument("--n_sample", type=int, default=30)
p.add_argument("--n_boot", type=int, default=2000)
p.add_argument("--seed", type=int, default=664)
args, _ = p.parse_known_args()  # tolerant of Jupyter's own argv
os.makedirs(args.out_dir, exist_ok=True)

MODALITIES = {
    "image": ["86M", "307M", "632M"],   # ViT-B/16, ViT-L/16, ViT-H/14
    "text": ["86M", "304M", "710M"],    # DeBERTa base / large / xlarge
}
LABEL_MAP = {"informative": 1, "not_informative": 0, "1": 1, "0": 0}

# %% [markdown]
# ## Load ground truth and predictions
# Ground truth = the team manifest (test split). Files use different label formats
# ("informative"/"not_informative" strings, or 0/1 with either encoding), so each file's
# encoding is detected by comparing its true_label column with the manifest.

# %%
man = pd.read_csv(args.manifest, dtype=str)
test = man[man["split"] == "test"].drop_duplicates("image_id").set_index("image_id")
y_true_all = (test["label"] == "informative").astype(int)


def load_predictions(name):
    path = os.path.join(args.csv_dir, f"{name}_predictions.csv")
    df = pd.read_csv(path, dtype={"image_id": str}).drop_duplicates("image_id").set_index("image_id")
    t = df["true_label"].astype(str).str.strip().str.lower().map(LABEL_MAP)
    pr = df["pred_label"].astype(str).str.strip().str.lower().map(LABEL_MAP)
    shared = t.index.intersection(y_true_all.index)
    agree = (t[shared] == y_true_all[shared]).mean()
    flipped = agree < 0.5  # file uses 0 = informative
    if flipped:
        pr = 1 - pr
        agree = 1 - agree
    print(f"  {name:22s} rows={len(df):5d}  in test manifest={len(shared):5d}  "
          f"label agreement={agree:.3f}{'  (0=informative, flipped)' if flipped else ''}")
    return pr.astype(int), df["prob_informative"].astype(float)


MODELS = [f"{m}_{k}_{s}" for m, sizes in MODALITIES.items() for k in ("pretrain", "scratch") for s in sizes]
print("Loading predictions:")
preds, probs = {}, {}
for name in MODELS:
    preds[name], probs[name] = load_predictions(name)

common = y_true_all.index
for name in MODELS:
    common = common.intersection(preds[name].index)
common = common.sort_values()
y = y_true_all[common]
P = pd.DataFrame({m: preds[m][common] for m in MODELS})
PROB = pd.DataFrame({m: probs[m][common] for m in MODELS})
C = P.eq(y, axis=0)  # correct?
print(f"\nCommon evaluation set: {len(common)} test images "
      f"({int(y.sum())} informative, {int((1 - y).sum())} not informative); "
      f"{len(y_true_all) - len(common)} manifest test images are missing from at least one model and excluded.")

# %% [markdown]
# ## Metrics on the common set

# %%
def metric_row(name, pred):
    mod, kind, size = name.split("_")
    return {
        "model": name, "modality": mod, "pretraining": kind, "size": size, "n": len(pred),
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0),
        "f1_informative": f1_score(y, pred, pos_label=1, zero_division=0),
        "f1_not_informative": f1_score(y, pred, pos_label=0, zero_division=0),
        "pred_informative_rate": float(np.mean(pred)),
    }


rows = [metric_row(m, P[m].values) for m in MODELS]
maj = np.ones(len(y), dtype=int)
rows.append({**metric_row("baseline_majority_0", maj), "model": "majority_class_baseline",
             "modality": "-", "pretraining": "-", "size": "-"})
metrics = pd.DataFrame(rows)
metrics.to_csv(os.path.join(args.out_dir, "rq3_metrics.csv"), index=False)
print(metrics.to_string(index=False, float_format="%.4f"))

# %% [markdown]
# ## Pre-trained vs scratch: McNemar (Holm) and bootstrap CI for the macro-F1 gap

# %%
rng = np.random.default_rng(args.seed)
yv = y.values
boot_idx = rng.integers(0, len(yv), size=(args.n_boot, len(yv)))


def macro_f1_fast(yt, yp):
    out = []
    for pos in (1, 0):
        tp = np.sum((yp == pos) & (yt == pos), axis=-1)
        fp = np.sum((yp == pos) & (yt != pos), axis=-1)
        fn = np.sum((yp != pos) & (yt == pos), axis=-1)
        denom = 2 * tp + fp + fn
        out.append(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0))
    return (out[0] + out[1]) / 2


comp = []
for mod, sizes in MODALITIES.items():
    for s in sizes:
        a, b = f"{mod}_pretrain_{s}", f"{mod}_scratch_{s}"
        pa, pb = P[a].values, P[b].values
        n_pre_only = int((C[a] & ~C[b]).sum())
        n_scr_only = int((~C[a] & C[b]).sum())
        pval = binomtest(n_pre_only, n_pre_only + n_scr_only, 0.5).pvalue if n_pre_only + n_scr_only else 1.0
        d_boot = macro_f1_fast(yv[boot_idx], pa[boot_idx]) - macro_f1_fast(yv[boot_idx], pb[boot_idx])
        ra, rb = metrics.set_index("model").loc[a], metrics.set_index("model").loc[b]
        comp.append({
            "modality": mod, "size": s,
            "acc_pretrain": ra.accuracy, "acc_scratch": rb.accuracy, "delta_acc": ra.accuracy - rb.accuracy,
            "macro_f1_pretrain": ra.macro_f1, "macro_f1_scratch": rb.macro_f1,
            "delta_macro_f1": ra.macro_f1 - rb.macro_f1,
            "delta_macro_f1_ci_low": np.percentile(d_boot, 2.5), "delta_macro_f1_ci_high": np.percentile(d_boot, 97.5),
            "only_pretrain_correct": n_pre_only, "only_scratch_correct": n_scr_only,
            "mcnemar_p": pval,
        })
comp = pd.DataFrame(comp)
# Holm correction over the 6 comparisons
order = np.argsort(comp["mcnemar_p"].values)
m = len(comp)
holm = np.empty(m)
running = 0.0
for rank, i in enumerate(order):
    running = max(running, min(1.0, (m - rank) * comp["mcnemar_p"].values[i]))
    holm[i] = running
comp["mcnemar_p_holm"] = holm
comp.to_csv(os.path.join(args.out_dir, "rq3_pretrain_vs_scratch.csv"), index=False)
with pd.option_context("display.float_format", "{:.4g}".format):
    print(comp.to_string(index=False))

# %% [markdown]
# ## Figure

# %%
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
groups = [(mod, s) for mod, sizes in MODALITIES.items() for s in sizes]
xlabels = [f"{mod.capitalize()}\n{s}" for mod, s in groups]
x = np.arange(len(groups)) + np.array([0, 0, 0, 0.6, 0.6, 0.6])  # gap between modalities
w = 0.36
base = metrics.set_index("model").loc["majority_class_baseline"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
for ax, col, title in zip(axes, ["macro_f1", "accuracy"], ["Macro-F1", "Accuracy"]):
    mi = metrics.set_index("model")
    pre = [mi.loc[f"{m}_pretrain_{s}", col] for m, s in groups]
    scr = [mi.loc[f"{m}_scratch_{s}", col] for m, s in groups]
    ax.bar(x - w / 2 - 0.01, pre, w, color=BLUE, label="Pre-trained", zorder=3)
    ax.bar(x + w / 2 + 0.01, scr, w, color=ORANGE, label="From scratch", zorder=3)
    ax.axhline(base[col], color=INK2, lw=1.2, ls="--", zorder=2,
               label="Always predict 'informative'")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=9, color=INK)
    ax.set_ylim(0, 1)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(axis="y", colors=INK2, labelsize=8.5, length=0)
    ax.tick_params(axis="x", length=0)
axes[0].legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
axes[1].legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
fig.suptitle(f"Pre-trained vs from-scratch on the held-out California wildfires (n = {len(y)})",
             x=0.01, ha="left", fontsize=12, color=INK)
fig_path = os.path.join(args.out_dir, "rq3_pretrain_vs_scratch.png")
fig.savefig(fig_path, dpi=200)
print("saved", fig_path)

# %% [markdown]
# ## Qualitative samples
# Groups are defined consistently across all three sizes. Text models see only the tweet,
# and a tweet with several images appears once per image, so text samples are de-duplicated
# by tweet_id before sampling.

# %%
counts, sampled = [], []
for mod, sizes in MODALITIES.items():
    pre = [f"{mod}_pretrain_{s}" for s in sizes]
    scr = [f"{mod}_scratch_{s}" for s in sizes]
    groups_def = {
        "fixed_by_pretraining": C[pre].all(axis=1) & (~C[scr]).all(axis=1),
        "hurt_by_pretraining": C[scr].all(axis=1) & (~C[pre]).all(axis=1),
        "both_fail": (~C[pre]).all(axis=1) & (~C[scr]).all(axis=1),
    }
    for gname, mask in groups_def.items():
        ids = mask[mask].index
        info = test.loc[ids, ["tweet_id", "event_name", "tweet_text", "image_path"]].copy()
        if mod == "text":
            info = info.reset_index().drop_duplicates("tweet_id").set_index("image_id")
        n_avail = len(info)
        take = info.sample(n=min(args.n_sample, n_avail), random_state=args.seed) if n_avail else info
        counts.append({"modality": mod, "group": gname, "n_posts": int(mask.sum()), "n_unique_for_sampling": n_avail,
                       "n_sampled": len(take),
                       "n_informative": int(y[ids].sum()), "n_not_informative": int((1 - y[ids]).sum())})
        for iid, r in take.iterrows():
            row = {"modality": mod, "group": gname, "image_id": iid, "tweet_id": r.tweet_id,
                   "true_label": "informative" if y[iid] == 1 else "not_informative"}
            for mname in pre + scr:
                row[f"prob_inf_{mname.split('_', 1)[1]}"] = round(float(PROB.at[iid, mname]), 3)
            row["tweet_text"] = r.tweet_text
            row["image_path"] = r.image_path
            sampled.append(row)

counts = pd.DataFrame(counts)
counts.to_csv(os.path.join(args.out_dir, "rq3_group_counts.csv"), index=False)
print(counts.to_string(index=False))

sampled = pd.DataFrame(sampled)
for mod in MODALITIES:
    s = sampled[sampled.modality == mod].dropna(axis=1, how="all").copy()
    s.insert(0, "sample_no", range(1, len(s) + 1))
    out = os.path.join(args.out_dir, f"rq3_samples_{mod}.csv")
    s.to_csv(out, index=False)
    print("saved", out, f"({len(s)} posts)")
