"""
Build labeled image grids ("contact sheets") for the RQ3 image samples

Each tile shows: sample number, group, true label, P(informative) from the three
pre-trained and three from-scratch ViTs, and the tweet text (for context only; the
image models never saw it).

"""

import argparse
import os
import textwrap

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

p = argparse.ArgumentParser()
p.add_argument("--samples", default="rq3_output/rq3_samples_image.csv")
p.add_argument("--image_dir", required=True)
p.add_argument("--out_dir", default="rq3_output/sheets")
p.add_argument("--per_sheet", type=int, default=10)
p.add_argument("--cols", type=int, default=5)
args = p.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

TILE_W, IMG_H, CAP_H, PAD, HEAD_H = 360, 300, 175, 14, 46
SHORT = {"fixed_by_pretraining": "FIXED by pre-training (pre right x3, scratch wrong x3)",
         "hurt_by_pretraining": "HURT by pre-training (scratch right x3, pre wrong x3)",
         "both_fail": "BOTH FAIL (all six models wrong)"}


def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


F_HEAD, F_BOLD, F_TXT = font(22), font(16), font(14)


def find_image(row):
    cand = [os.path.join(args.image_dir, f"{row.image_id}.jpg"),
            os.path.join(args.image_dir, str(row.image_path))]
    for c in cand:
        if os.path.exists(c):
            return c
    return None


def fit(im, w, h):
    im = im.convert("RGB")
    im.thumbnail((w, h))
    canvas = Image.new("RGB", (w, h), (240, 240, 240))
    canvas.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return canvas


df = pd.read_csv(args.samples, dtype={"image_id": str, "tweet_id": str})
pre_cols = [c for c in df.columns if c.startswith("prob_inf_pretrain") and df[c].notna().any()]
scr_cols = [c for c in df.columns if c.startswith("prob_inf_scratch") and df[c].notna().any()]
missing, sheet_no = 0, 0

for group, g in df.groupby("group", sort=False):
    g = g.reset_index(drop=True)
    for start in range(0, len(g), args.per_sheet):
        chunk = g.iloc[start:start + args.per_sheet]
        rows = -(-len(chunk) // args.cols)
        W = args.cols * TILE_W + (args.cols + 1) * PAD
        H = HEAD_H + rows * (IMG_H + CAP_H) + (rows + 1) * PAD
        sheet = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(sheet)
        d.text((PAD, 12), f"RQ3 image samples - {SHORT.get(group, group)}   (P(inf) listed for 86M / 307M / 632M)",
               fill="black", font=F_HEAD)
        for k, (_, r) in enumerate(chunk.iterrows()):
            x = PAD + (k % args.cols) * (TILE_W + PAD)
            y = HEAD_H + PAD + (k // args.cols) * (IMG_H + CAP_H + PAD)
            path = find_image(r)
            if path:
                sheet.paste(fit(Image.open(path), TILE_W, IMG_H), (x, y))
            else:
                missing += 1
                d.rectangle([x, y, x + TILE_W, y + IMG_H], fill=(230, 230, 230))
                d.text((x + 10, y + IMG_H // 2), "image not found", fill="gray", font=F_TXT)
            cy = y + IMG_H + 6
            true = "INFORMATIVE" if r.true_label == "informative" else "NOT informative"
            d.text((x, cy), f"#{r.sample_no}   true: {true}", fill="black", font=F_BOLD)
            pre = " ".join(f"{r[c]:.2f}" for c in pre_cols)
            scr = " ".join(f"{r[c]:.2f}" for c in scr_cols)
            d.text((x, cy + 22), f"P(inf) pre-trained: {pre}", fill=(25, 100, 190), font=F_TXT)
            d.text((x, cy + 40), f"P(inf) scratch:     {scr}", fill=(190, 80, 20), font=F_TXT)
            tweet = " ".join(str(r.tweet_text).split())
            for i, line in enumerate(textwrap.wrap(tweet, 46)[:6]):
                d.text((x, cy + 62 + i * 17), line, fill=(60, 60, 60), font=F_TXT)
        sheet_no += 1
        out = os.path.join(args.out_dir, f"sheet_{sheet_no:02d}_{group}.png")
        sheet.save(out)
        print("saved", out)

if missing:
    print(f"WARNING: {missing} images not found under {args.image_dir}")
