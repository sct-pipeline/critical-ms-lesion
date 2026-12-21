"""
Review one by one the axial T2w images listed by find_critical_level_in_ax_t2w.py.
Each image opens in FSLeyes with the predicted lesion (red) and discs. The terminal prints the critical level(s)
and the slice of each disc. After closing FSLeyes, type:
    y / n  -> critical lesion visible or not (optionally followed by a comment, e.g. "n motion artefact")
    s      -> skip for now
    q      -> quit
Answers are saved after each image, so the review can be stopped and resumed.
By default, images with contains = yes or partial are reviewed, plus all images of subjects that have none
(their disc labels may be wrong). Use --all to review every image.

Usage:
    python review_critical_level.py -d /path/to/ms-mayo-critical-lesions-2026 -i critical_level_coverage.csv -o critical_level_review.csv

Author: Pierre-Louis Benveniste
"""
import argparse
import subprocess
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("-d", "--dataset", required=True, help="Path to the BIDS dataset")
parser.add_argument("-i", "--input", required=True, help="CSV from find_critical_level_in_ax_t2w.py")
parser.add_argument("-o", "--output", required=True, help="Review CSV (created or resumed)")
parser.add_argument("--all", action="store_true", help="Review all images")
args = parser.parse_args()
root = Path(args.dataset)

df = pd.read_csv(args.input)
if not args.all:
    found = df.contains.isin(["yes", "partial"])
    df = df[found | ~df.subject.isin(df[found].subject)]
out = Path(args.output)
review = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["image", "critical_visible", "comment"])
todo = df[~df.image.isin(review.image)]
names = {**{i: f"C{i}" for i in range(1, 8)}, **{i + 7: f"T{i}" for i in range(1, 13)}, **{i + 19: f"L{i}" for i in range(1, 6)}}

for i, r in enumerate(todo.itertuples(), 1):
    img = root / r.image
    pred = root / "derivatives" / "preds" / Path(r.image).parent / img.name.replace(".nii.gz", "")
    lesion, discs = f"{pred}_label-lesion_seg.nii.gz", f"{pred}_label-discs_dlabel.nii.gz"
    d = np.asanyarray(nib.load(discs).dataobj) if Path(discs).exists() else np.zeros((1, 1, 1))  # "no_discs" with --all
    print(f"\n[{i}/{len(todo)}] {r.image}\n  critical: {r.detail}")
    for v in np.unique(d)[1:].astype(int):
        print(f"  top of {names.get(v, v)}: slice {np.argwhere(d == v)[0][2]}")
    overlays = [[lesion, "-cm", "red", "-a", "60"], [discs, "-cm", "hsv", "-dr", "0", "25"]]
    subprocess.run(["fsleyes", str(img), *sum([o for o in overlays if Path(o[0]).exists()], [])])
    ans = input("Critical lesion visible? [y/n + comment, s=skip, q=quit]: ").strip()
    if ans[:1] == "q":
        break
    if ans[:1] in ("y", "n"):
        review.loc[len(review)] = [r.image, ans[0] == "y", ans[1:].strip()]
        review.to_csv(out, index=False)
