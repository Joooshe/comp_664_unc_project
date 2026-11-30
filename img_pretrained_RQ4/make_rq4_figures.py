"""
RQ4 qualitative figures: test images classified correctly by only one model size.

Run from your project root (same place as the notebook):
    python make_rq4_figures.py

What it does
1. Maps short IDs (e.g. 307M_0_24) -> image_id via the export metadata.
2. Reads P(informative) for small / medium / large from the per-model prediction CSVs
   (falls back to the metadata probabilities if a prediction file is missing) and
   cross-checks the two sources.
3. Verifies each panel: the named model is the only one correct, the label is informative,
   and the real scores are within 0.02 of the values claimed in the text.
4. Checks the appendix pair (307M_0_01 / 307M_0_03) for a shared image_id or near-identical
   pixels (perceptual hash, if imagehash is installed).
5. Saves full-resolution copies of every panel image to output/figures/check/ so they can
   be reviewed (identifying info, description vs. claim).
6. Draws the main figure (1x4) and appendix figure (1x3) as PDF + 300 dpi PNG.
"""

import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

# ============================== CONFIG ==============================
META_CSV = "export_informative/metadata/all_metadata.csv"  # short_id -> image_id
PRED_GLOB = "results/*image*pretrain*.csv"  # per-model prediction CSVs (edit)
MANIFEST_CSV = "data/informative_agreed_eventsplit_manifest.csv"
EXPORT_IMG_DIR = "export_informative/images"  # fallback image source
HF_REPO = "QCRI/CrisisMMD"
OUT_DIR = "output/figures"
EXPECTED_TEST_N = 1195
TOLERANCE = 0.02

MODELS = [("small", "86M"), ("medium", "307M"), ("large", "632M")]

# (short_id, expected (small, medium, large); None = no claim made in the text)
MAIN_PANELS = [
    ("307M_0_24", (0.179, 0.970, 0.318)),
    ("86M_0_17", (None, None, 0.002)),
    ("307M_0_13", (None, None, 0.003)),
    ("632M_0_21", (None, None, 0.509)),
]
APPENDIX_PANELS = [
    ("86M_0_29", (None, None, None)),
    ("307M_0_01", (None, None, None)),
    ("307M_0_03", (None, None, None)),
]

# ============================== STYLE ===============================
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "pdf.fonttype": 42,  # editable text in the PDF
        "ps.fonttype": 42,
    }
)
TEXT = "#1a1a1a"
MUTED = "#6b6b6b"
SHADE = "#e3e3e3"  # background behind scores > 0.5


# ============================== LOADING =============================
def load_meta():
    if not os.path.exists(META_CSV):
        sys.exit(f"Missing {META_CSV}. Edit META_CSV at the top of the script.")
    meta = pd.read_csv(META_CSV, dtype={"image_id": str}).drop_duplicates("short_id")
    print(f"[files] short_id -> image_id mapping: {META_CSV} ({len(meta)} rows)")
    return meta.set_index("short_id")


def load_predictions():
    """Return {size_tag: DataFrame indexed by image_id} from the per-model prediction CSVs."""
    files = sorted(glob.glob(PRED_GLOB))
    preds = {}
    for f in files:
        df = pd.read_csv(f, dtype={"image_id": str})
        tag_source = " ".join(
            [os.path.basename(f)]
            + df.get("model", pd.Series([""])).astype(str).unique().tolist()
        )
        for _, tag in MODELS:
            if tag in tag_source and tag not in preds:
                preds[tag] = df.drop_duplicates("image_id").set_index("image_id")
                print(f"[files] {tag} predictions: {f} ({len(df)} rows)")
    for _, tag in MODELS:
        if tag not in preds:
            print(
                f"[files] WARNING: no prediction file matched {tag} with PRED_GLOB='{PRED_GLOB}'; "
                f"using metadata probabilities for {tag}"
            )
    n = {t: len(d) for t, d in preds.items()}
    if n and any(v != EXPECTED_TEST_N for v in n.values()):
        print(
            f"[check] test-set sizes {n} != {EXPECTED_TEST_N} "
            f"(fine if MISSING_IMAGE_IDS were dropped; otherwise check the files)"
        )
    return preds


def meta_prob(row, tag):
    col = next(
        (c for c in row.index if c.startswith("prob_") and c.endswith(tag)), None
    )
    return float(row[col]) if col else np.nan


def meta_correct(row, tag):
    col = next(
        (c for c in row.index if c.startswith("correct_") and c.endswith(tag)), None
    )
    if col is None:
        return None
    v = row[col]
    return v if isinstance(v, (bool, np.bool_)) else str(v).strip().lower() == "true"


def image_path_for(image_id, short_id):
    try:
        from huggingface_hub import try_to_load_from_cache

        manifest = pd.read_csv(MANIFEST_CSV, dtype=str).set_index("image_id")
        p = try_to_load_from_cache(
            HF_REPO, manifest.loc[image_id, "image_path"], repo_type="dataset"
        )
        if isinstance(p, str):
            return p, "hf-cache (original)"
    except Exception:
        pass
    hits = glob.glob(
        os.path.join(EXPORT_IMG_DIR, "**", f"{short_id}.jpg"), recursive=True
    )
    return (hits[0], "export (512px)") if hits else (None, "missing")


# ============================== CHECKS ==============================
def build_panel(short_id, expected, meta, preds):
    if short_id not in meta.index:
        sys.exit(f"{short_id} not found in {META_CSV}")
    row = meta.loc[short_id]
    image_id = str(row["image_id"])
    group = short_id.split("_")[0]
    issues = []

    scores = {}
    for _, tag in MODELS:
        p_meta = meta_prob(row, tag)
        if tag in preds and image_id in preds[tag].index:
            p_pred = float(preds[tag].loc[image_id, "prob_informative"])
            if not np.isnan(p_meta) and abs(p_pred - p_meta) > 1e-3:
                issues.append(
                    f"{tag}: prediction file {p_pred:.4f} != metadata {p_meta:.4f}"
                )
            scores[tag] = p_pred
        else:
            scores[tag] = p_meta

    for (name, tag), exp in zip(MODELS, expected):
        if exp is not None and abs(scores[tag] - exp) > TOLERANCE:
            issues.append(f"{name} ({tag}) is {scores[tag]:.3f}, text says ~{exp}")

    label = str(row.get("true_label", "")).strip().lower()
    if label != "informative":
        issues.append(f"true_label is '{label}', not informative")

    correct = {
        tag: (scores[tag] >= 0.5) == (label == "informative") for _, tag in MODELS
    }
    for _, tag in MODELS:
        mc = meta_correct(row, tag)
        if mc is not None and mc != correct[tag]:
            issues.append(
                f"{tag}: 'correct' column says {mc} but P>=0.5 rule says {correct[tag]}"
            )
    winners = [t for t, c in correct.items() if c]
    if winners != [group]:
        issues.append(
            f"models correct at 0.5 threshold: {winners or 'none'} (expected only {group})"
        )

    path, source = image_path_for(image_id, short_id)
    if path is None:
        issues.append("image file not found")

    return dict(
        short_id=short_id,
        image_id=image_id,
        group=group,
        label=label,
        scores=scores,
        path=path,
        source=source,
        issues=issues,
    )


def check_appendix_pair(a, b):
    print(f"\n[appendix pair] {a['short_id']} vs {b['short_id']}")
    print(
        f"  image_ids: {a['image_id']} / {b['image_id']} -> "
        f"{'SAME image_id' if a['image_id'] == b['image_id'] else 'different image_ids'}"
    )
    same_scores = all(abs(a["scores"][t] - b["scores"][t]) < 1e-4 for _, t in MODELS)
    print(f"  identical score triples: {same_scores}")
    try:
        import imagehash

        if a["path"] and b["path"]:
            d = imagehash.phash(Image.open(a["path"])) - imagehash.phash(
                Image.open(b["path"])
            )
            print(
                f"  perceptual-hash distance: {d} ({'near-duplicate' if d <= 5 else 'visually different'})"
            )
    except ImportError:
        print("  imagehash not installed; skipping pixel comparison")


# ============================== DRAWING =============================
PANEL_ASPECT = 4 / 3  # width / height of every panel frame


def load_square(path, bg=(255, 255, 255)):
    """Letterbox into a fixed 4:3 frame on white so panels align without cropping (keeps text in images)."""
    img = Image.open(path).convert("RGB")
    w = max(img.width, int(round(img.height * PANEL_ASPECT)))
    h = int(round(w / PANEL_ASPECT))
    canvas = Image.new("RGB", (w, h), bg)
    canvas.paste(img, ((w - img.width) // 2, (h - img.height) // 2))
    return canvas


def draw_panel(ax, panel, letter):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if panel["path"]:
        ax.imshow(load_square(panel["path"]))
    ax.text(
        0.0,
        1.03,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="bottom",
        color=TEXT,
    )

    xs = [1 / 6, 1 / 2, 5 / 6]
    for x, (name, tag) in zip(xs, MODELS):
        p = panel["scores"][tag]
        is_winner = tag == panel["group"]
        ax.text(
            x,
            -0.05,
            name,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7,
            color=MUTED,
        )
        ax.text(
            x,
            -0.15,
            f"{p:.3f}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8.5,
            color=TEXT,
            fontweight="bold" if is_winner else "normal",
            bbox=(
                dict(boxstyle="round,pad=0.25", facecolor=SHADE, edgecolor="none")
                if p > 0.5
                else dict(boxstyle="round,pad=0.25", facecolor="none", edgecolor="none")
            ),
        )


def make_figure(panels, fname, width_in):
    n = len(panels)
    fig, axes = plt.subplots(
        1, n, figsize=(width_in, width_in / n / PANEL_ASPECT + 0.55)
    )
    axes = np.atleast_1d(axes)
    for ax, panel, letter in zip(axes, panels, "abcdefgh"):
        draw_panel(ax, panel, letter)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.2, wspace=0.08)
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        out = os.path.join(OUT_DIR, f"{fname}.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.02)
        print(f"[saved] {out}")
    plt.close(fig)


# ============================== MAIN ================================
def main():
    meta = load_meta()
    preds = load_predictions()

    main_panels = [build_panel(s, e, meta, preds) for s, e in MAIN_PANELS]
    app_panels = [build_panel(s, e, meta, preds) for s, e in APPENDIX_PANELS]

    print("\n[panels] P(informative) small / medium / large")
    for p in main_panels + app_panels:
        sc = " / ".join(f"{p['scores'][t]:.3f}" for _, t in MODELS)
        print(
            f"  {p['short_id']:<10} {p['image_id']:<22} {sc}   only-correct={p['group']}   img: {p['source']}"
        )
        for msg in p["issues"]:
            print(f"      ! {msg}")

    check_appendix_pair(app_panels[1], app_panels[2])

    # full-resolution copies for manual review
    check_dir = os.path.join(OUT_DIR, "check")
    os.makedirs(check_dir, exist_ok=True)
    for p in main_panels + app_panels:
        if p["path"]:
            Image.open(p["path"]).convert("RGB").save(
                os.path.join(check_dir, f"{p['short_id']}.jpg"), quality=95
            )
    print(
        f"\n[review] panel images copied to {check_dir}/ (check descriptions and identifying info)"
    )

    make_figure(
        main_panels, "rq4_qualitative_main", width_in=7.0
    )  # full width, two-column paper
    make_figure(app_panels, "rq4_qualitative_appendix", width_in=5.25)

    pd.DataFrame(
        [
            {
                **{k: v for k, v in p.items() if k not in ("scores", "issues")},
                **{f"p_{n}": p["scores"][t] for n, t in MODELS},
                "issues": "; ".join(p["issues"]),
            }
            for p in main_panels + app_panels
        ]
    ).to_csv(os.path.join(OUT_DIR, "rq4_qualitative_panels.csv"), index=False)
    print(f"[saved] {OUT_DIR}/rq4_qualitative_panels.csv")


if __name__ == "__main__":
    main()
