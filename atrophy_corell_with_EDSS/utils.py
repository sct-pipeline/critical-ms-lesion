"""
Shared helpers for the atrophy_corell_with_EDSS pipeline:
    - listing the axial spinal cord scans of a BIDS dataset,
    - parsing BIDS entities from a filename,
    - reading the disc labels predicted by discslabel (discs-labeling-multicontrast),
    - naming the disc labels.

Disc label convention (discslabel / SCT): value n is the intervertebral disc
below vertebra n-1, with the anchors 3 = C2-C3, 8 = C7-T1, 20 = T12-L1, 25 = L5-S1
(1 = top of C1, 2 = C1-C2).

Author: Pierre-Louis Benveniste
"""
import re
from pathlib import Path

import nibabel as nib
import numpy as np


NIFTI_EXT = ".nii.gz"


# --------------------------------------------------------------------------------------
# BIDS helpers
# --------------------------------------------------------------------------------------
def strip_nifti_ext(name):
    """Return the filename without its .nii.gz / .nii extension."""
    name = Path(name).name
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def parse_bids_name(filename):
    """
    Parse a BIDS filename into its entities.

    e.g. "sub-007_ses-20250318_acq-axLumb_run-02_T1w.nii.gz" ->
        {"sub": "sub-007", "ses": "ses-20250318", "acq": "axLumb", "run": "02", "contrast": "T1w"}

    The contrast is the BIDS suffix (last "_"-separated element of the name).
    """
    stem = strip_nifti_ext(filename)
    parts = stem.split("_")
    entities = {"sub": None, "ses": None, "acq": None, "run": None, "contrast": parts[-1]}
    for part in parts[:-1]:
        if "-" not in part:
            continue
        key, value = part.split("-", 1)
        if key == "sub":
            entities["sub"] = part
        elif key == "ses":
            entities["ses"] = part
        elif key in ("acq", "run"):
            entities[key] = value
    return entities


def session_sort_key(session):
    """Sort key for a session label: chronological when the label is a date (ses-YYYYMMDD)."""
    match = re.fullmatch(r"ses-(\d{8})", session or "")
    if match:
        return (0, match.group(1))
    return (1, session or "")


def is_axial_spinal_cord_scan(filename):
    """True if the filename has an acq-ax* entity that does not refer to the brain (same rule as create_include_json.py)."""
    match = re.search(r"acq-(ax[A-Za-z]*)", filename)
    if match is None:
        return False
    return "brain" not in match.group(1).lower()


def read_exclude_file(path):
    """Read a text file with one scan filename per line (empty lines and '#' comments are ignored)."""
    if path is None:
        return set()
    excluded = set()
    with open(path, "r") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                excluded.add(Path(line).name)
    return excluded


def list_axial_scans(dataset_path, contrasts=None, subjects=None, exclude=None):
    """
    List the axial spinal cord scans of a BIDS dataset.

    Same selection as acute_atrophy_9_subjects/data_preprocessing/create_include_json.py:
        - files in */anat/*.nii.gz, outside derivatives/ and sourcedata/
        - no contrast-enhanced scans (ce-Gad)
        - acq-ax* entity, excluding acq-axBrain

    Args:
        dataset_path: path to the BIDS dataset
        contrasts: optional list of contrasts (BIDS suffix, e.g. ["T2w"]) to keep
        subjects: optional list of subjects (e.g. ["sub-001"]) to keep
        exclude: optional set of filenames to drop

    Returns:
        list of dicts with keys: path, name, stem, sub, ses, acq, run, contrast
    """
    dataset_path = Path(dataset_path)
    exclude = exclude or set()
    scans = []
    for f in sorted(dataset_path.rglob(f"anat/*{NIFTI_EXT}")):
        if "derivatives" in f.parts or "sourcedata" in f.parts:
            continue
        if "ce-Gad" in f.name or not is_axial_spinal_cord_scan(f.name) or f.name in exclude:
            continue
        entities = parse_bids_name(f.name)
        # Subject / session from the folder structure (more robust than the filename)
        entities["sub"] = next((p for p in f.parts if p.startswith("sub-")), entities["sub"])
        entities["ses"] = next((p for p in f.parts if p.startswith("ses-")), entities["ses"])
        if contrasts and entities["contrast"] not in contrasts:
            continue
        if subjects and entities["sub"] not in subjects:
            continue
        scans.append({"path": str(f), "name": f.name, "stem": strip_nifti_ext(f.name), **entities})
    return scans


# --------------------------------------------------------------------------------------
# Disc labels
# --------------------------------------------------------------------------------------
def disc_label_name(label):
    """Name of a disc label value (1 -> 'C1', 2 -> 'C1-C2', 3 -> 'C2-C3', 8 -> 'C7-T1', 20 -> 'T12-L1', 25 -> 'L5-S1')."""
    label = int(label)
    if label == 1:
        return "C1"
    if 2 <= label <= 7:
        return f"C{label - 1}-C{label}"
    if label == 8:
        return "C7-T1"
    if 9 <= label <= 19:
        return f"T{label - 8}-T{label - 7}"
    if label == 20:
        return "T12-L1"
    if 21 <= label <= 24:
        return f"L{label - 20}-L{label - 19}"
    if label == 25:
        return "L5-S1"
    return f"disc{label}"


def disc_range_name(labels):
    """Readable name for a set of disc labels, e.g. {3, 4, 5, 6} -> 'C2-C3_to_C5-C6'."""
    labels = sorted(int(label) for label in labels)
    if not labels:
        return "no-discs"
    if len(labels) == 1:
        return disc_label_name(labels[0])
    return f"{disc_label_name(labels[0])}_to_{disc_label_name(labels[-1])}"


def read_disc_labels(discs_path, canonical=False):
    """
    Read a disc label file (single-voxel labels).

    Args:
        discs_path: path to the <name>_discs.nii.gz file predicted by discslabel
        canonical: if True, the voxel coordinates are given in the RAS canonical
            orientation (nib.as_closest_canonical) of the image

    Returns:
        dict {label (int): voxel coordinates (np.ndarray of shape (3,), float)}.
        If a label has several voxels, their centroid is returned.
    """
    img = nib.load(discs_path)
    if canonical:
        img = nib.as_closest_canonical(img)
    data = np.rint(np.asarray(img.dataobj)).astype(np.int32)
    while data.ndim > 3:
        data = data[..., 0]
    labels = {}
    for label in np.unique(data):
        if label <= 0:
            continue
        coords = np.argwhere(data == label)
        labels[int(label)] = coords.mean(axis=0)
    return labels
