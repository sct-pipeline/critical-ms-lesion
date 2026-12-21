"""
For each axial spine T2w image, use the predicted discs (derivatives/preds) to check whether the image covers the
vertebral level(s) of the subject's critical lesion(s) listed in critical_lesions.csv.

Disc label n marks the top of vertebra n (C1=1 ... C7=7, T1=8 ... T12=19). For a lesion at vertebra V:
    yes     -> discs V and V+1 are both in the image
    partial -> only one of them is
    no      -> none of them
The "contains" column is the best status over the subject's critical lesions ("no_discs" if no disc prediction).

Usage:
    python find_critical_level_in_ax_t2w.py -d /path/to/ms-mayo-critical-lesions-2026 -o critical_level_coverage.csv

Author: Pierre-Louis Benveniste
"""
import argparse
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("-d", "--dataset", required=True, help="Path to the BIDS dataset")
parser.add_argument("-o", "--output", required=True, help="Output CSV file")
args = parser.parse_args()
root = Path(args.dataset)

# Critical lesions per subject, e.g. {"sub-005": ["C4", "C6"]} (columns 4-5: lesion 1, columns 12-13: lesion 2)
csv = pd.read_csv(root / "critical_lesions.csv", encoding="utf-8-sig")
lesions = {r.iloc[0]: [f"{t}{int(l)}" for t, l in [(r.iloc[4], r.iloc[5]), (r.iloc[12], r.iloc[13])] if isinstance(t, str)]
           for _, r in csv.iterrows()}
vertebra = lambda lvl: int(lvl[1:]) + (7 if lvl[0] == "T" else 0)
status = ["no", "partial", "yes"]

rows = []
for img in sorted(root.glob("sub-*/ses-*/anat/*acq-ax*_T2w.nii.gz")):
    sub = img.name.split("_")[0]
    if sub not in lesions or not any(k in img.name.lower() for k in ["cerv", "thor", "lumb", "spine"]):
        continue
    rel = img.relative_to(root)
    discs_file = root / "derivatives" / "preds" / rel.parent / img.name.replace(".nii.gz", "_label-discs_dlabel.nii.gz")
    discs = set(np.unique(np.asanyarray(nib.load(discs_file).dataobj)).astype(int).tolist()) - {0} if discs_file.exists() else set()
    n = {lvl: (vertebra(lvl) in discs) + (vertebra(lvl) + 1 in discs) for lvl in lesions[sub]}
    regions = {lvl[0] for lvl in lesions[sub]}
    rows.append({
        "subject": sub,
        "session": img.name.split("_")[1],
        "image": str(rel),
        "critical_levels": ";".join(lesions[sub]),
        "region": "both" if len(regions) == 2 else {"C": "cervical", "T": "thoracic"}[regions.pop()],
        "discs": ";".join(map(str, sorted(discs))),
        "detail": ";".join(f"{lvl}:{status[k]}" for lvl, k in n.items()),
        "contains": status[max(n.values())] if discs else "no_discs",
    })

df = pd.DataFrame(rows)
df.to_csv(args.output, index=False)
print(df.contains.value_counts())
