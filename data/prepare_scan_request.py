"""
Prepare the folder to send to the collaborators to ask for the missing or better axial T2w scans.

A critical lesion is in the request if:
    - its image has a grade of 1 (poor quality)  -> request = "better scan"
    - it has no image                            -> request = "missing scan"
The images come from reference_images.yml (review page) and unmatched_lesions.csv (lesions reviewed by hand afterwards).
The output folder contains scan_request.csv (one row per critical lesion) and scans/ (copy of the poor quality images).

Usage:
    python prepare_scan_request.py -d /path/to/ms-mayo-critical-lesions-2026 -i reference_images.yml -m unmatched_lesions.csv -o /path/to/output_folder

Author: Pierre-Louis Benveniste
"""
import argparse
import shutil
from pathlib import Path
import pandas as pd
import yaml

parser = argparse.ArgumentParser()
parser.add_argument("-d", "--dataset", required=True, help="Path to the BIDS dataset")
parser.add_argument("-i", "--input", required=True, help="reference_images.yml (from the review page)")
parser.add_argument("-m", "--manual", required=True, help="unmatched_lesions.csv (matching_scan, grade and comment filled by hand)")
parser.add_argument("-o", "--output", required=True, help="Output folder to zip and send")
args = parser.parse_args()
root, out = Path(args.dataset), Path(args.output)
(out / "scans").mkdir(parents=True, exist_ok=True)

# critical_lesions.csv has one row per critical lesion
df = pd.read_csv(root / "critical_lesions.csv", encoding="utf-8-sig")
df = df.rename(columns={"Subject ID": "subject", "MRI Date": "mri_date"})
df["lesion"] = df.groupby("subject").cumcount() + 1
df["level"] = df["Type  T=Thoracic C=Cevical"] + df.Level.astype(str)
sides = ["Rventral", "Lventral", "Rdorsal", "Ldorsal", "Rlateral", "Llateral"]
df["location"] = df.apply(lambda r: ", ".join(f"{s[0]} {s[1:]}" for s in sides if r[s] == 1), axis=1)

participants = pd.read_csv(root / "participants.tsv", sep="\t").rename(columns={"participant_id": "subject"})
refs = pd.DataFrame(yaml.safe_load(open(args.input))["FILES_SEG"])[["subject", "lesion", "image", "grade"]]
manual = pd.read_csv(args.manual)
manual["image"] = manual.matching_scan.str.replace(r"^(sub-\d+)_(ses-\d+)_.*", r"\1/\2/anat/\g<0>", regex=True)
refs = pd.concat([refs, manual[["subject", "lesion", "image", "grade", "comment"]]])
df = df.merge(participants[["subject", "source_id"]], on="subject", how="left").merge(refs, on=["subject", "lesion"], how="left")

df = df[df.image.isna() | (df.grade == 1)]
df["request"] = df.image.isna().map({True: "missing scan", False: "better scan"})
for image in df.image.dropna().unique():
    print(f"Copying {image}")
    shutil.copy(root / image, out / "scans")
df["current_scan"] = df.image.str.split("/").str[-1]
df = df.sort_values(["request", "subject", "lesion"])
df[["request", "subject", "source_id", "mri_date", "lesion", "level", "location", "current_scan", "comment"]].to_csv(out / "scan_request.csv", index=False)
print(df.request.value_counts().to_string())
