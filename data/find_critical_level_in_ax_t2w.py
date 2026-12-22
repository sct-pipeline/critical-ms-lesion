"""
For each critical lesion of critical_lesions.csv (one row per lesion) and each axial spine T2w image of that subject,
use the predicted discs (derivatives/preds) to check whether the image covers the vertebral level of the lesion.

Disc label n marks the top of vertebra n (C1=1 ... C7=7, T1=8 ... T12=19). For a lesion at vertebra V:
    yes     -> discs V and V+1 are both in the image
    partial -> only one of them is
    no      -> none of them
The status is in the "contains" column ("no_discs" if no disc prediction). Output: one row per lesion x image.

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

# critical_lesions.csv has one row per critical lesion
csv = pd.read_csv(root / "critical_lesions.csv", encoding="utf-8-sig")
csv = csv.rename(columns={"Subject ID": "subject", "Type  T=Thoracic C=Cevical": "type"})
csv["lesion"] = csv.groupby("subject").cumcount() + 1
locations = {"Rventral": "R ventral", "Lventral": "L ventral", "Rdorsal": "R dorsal", "Ldorsal": "L dorsal",
             "Rlateral": "R lateral", "Llateral": "L lateral"}

rows = []
for img in sorted(root.glob("sub-*/ses-*/anat/*acq-ax*_T2w.nii.gz")):
    sub = img.name.split("_")[0]
    if not any(k in img.name.lower() for k in ["cerv", "thor", "lumb", "spine"]):
        continue
    rel = img.relative_to(root)
    discs_file = root / "derivatives" / "preds" / rel.parent / img.name.replace(".nii.gz", "_label-discs_dlabel.nii.gz")
    discs = set(np.unique(np.asanyarray(nib.load(discs_file).dataobj)).astype(int).tolist()) - {0} if discs_file.exists() else set()
    for _, les in csv[csv.subject == sub].iterrows():
        v = les.Level + (7 if les.type == "T" else 0)
        rows.append({
            "subject": sub,
            "lesion": les.lesion,
            "critical_level": f"{les.type}{les.Level}",
            "region": {"C": "cervical", "T": "thoracic"}[les.type],
            "location": ", ".join(name for col, name in locations.items() if les[col] == 1),
            "session": img.name.split("_")[1],
            "image": str(rel),
            "discs": ";".join(map(str, sorted(discs))),
            "contains": ["no", "partial", "yes"][(v in discs) + (v + 1 in discs)] if discs else "no_discs",
        })

df = pd.DataFrame(rows).sort_values(["subject", "lesion", "image"])
df.to_csv(args.output, index=False)
print(df.contains.value_counts())
