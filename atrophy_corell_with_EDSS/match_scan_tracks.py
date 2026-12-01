"""
Match, for each subject, the axial spinal cord scans that image the same region
with the same contrast across sessions ("tracks").

Steps:
    1. List the axial spinal cord scans of the BIDS dataset (acq-ax*, no axBrain, no ce-Gad),
       same selection as acute_atrophy_9_subjects/data_preprocessing/create_include_json.py.
    2. Predict the intervertebral disc labels of every scan with the discslabel model
       (discs-labeling-multicontrast, `discslabel_inference`). Predictions already present
       in the discs folder are reused.
    3. For each subject and each contrast (BIDS suffix: T2w, T1w, ...), build the tracks:
       scans are processed in chronological order and each scan is assigned to the
       existing track it overlaps best with. A scan can join a track only if its overlap
       coefficient
           |discs_scan ∩ discs_other| / min(|discs_scan|, |discs_other|)
       with EVERY scan already in the track is >= --overlap-threshold. Scans that cannot
       join any track start a new one. A track can hold several scans of the same session.
    4. Save the tracks (json + csv) and, for each subject and each track, a QC png with
       one column per session (several scans of a session are stacked in its column) showing
       a sagittal panel of each scan, centered on the disc labels the scans of the track
       have in common, all panels at the same scale.

Input:
    -d / --dataset: path to the BIDS dataset
    -o / --output-folder: path to the output folder
    --contrasts: (optional) contrasts to keep, e.g. T2w T1w
    --subjects: (optional) subjects to process, e.g. sub-001 sub-007
    --exclude: (optional) text file with one scan filename per line to exclude
    --overlap-threshold: (optional) minimum disc overlap coefficient to match two scans (default: 0.5)
    --discs-dir: (optional) folder for the disc label predictions (default: <output-folder>/discs)
    --model-dir: (optional) discslabel model folder (default: discslabel pretrained weights)
    --skip-inference: (optional) do not run discslabel, only use the predictions in --discs-dir

Output (in --output-folder):
    - discs/<scan>_discs.nii.gz (+ .json, .png preview, _qc.json): discslabel predictions
    - scans_discs.csv: one row per scan with its detected disc labels
    - tracks.json: {subject: {track_id: {contrast, region, common_discs, scans: [...]}}}
    - tracks.csv: one row per (track, scan)
    - qc/<subject>/<subject>_<track_id>_<contrast>.png: QC figure of each track
    - match_scan_tracks.log

Author: Pierre-Louis Benveniste
"""
import os
import sys
import json
import shutil
import logging
import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import (
    list_axial_scans,
    read_exclude_file,
    read_disc_labels,
    disc_label_name,
    disc_range_name,
    session_sort_key,
)


logger = logging.getLogger("match_scan_tracks")

# Score added when two scans share the same acq entity (e.g. axCerv): only used to break ties
SAME_ACQ_BONUS = 1e-3


def parse_args():
    parser = argparse.ArgumentParser(description="Match the axial spinal cord scans of a subject imaging the same region with the same contrast across sessions, based on the disc labels predicted by discslabel.")
    parser.add_argument("-d", "--dataset", type=str, required=True, help="Path to the BIDS dataset.")
    parser.add_argument("-o", "--output-folder", type=str, required=True, help="Path to the output folder.")
    parser.add_argument("--contrasts", type=str, nargs="+", default=None, help="Contrasts (BIDS suffix) to keep, e.g. T2w T1w. Default: all.")
    parser.add_argument("--subjects", type=str, nargs="+", default=None, help="Subjects to process, e.g. sub-001 sub-007. Default: all.")
    parser.add_argument("--exclude", type=str, default=None, help="Text file with one scan filename per line to exclude ('#' for comments).")
    parser.add_argument("--overlap-threshold", type=float, default=0.5, help="Minimum disc overlap coefficient |A∩B|/min(|A|,|B|) for two scans to image the same region (default: 0.5).")
    parser.add_argument("--discs-dir", type=str, default=None, help="Folder for the discslabel predictions (default: <output-folder>/discs).")
    parser.add_argument("--model-dir", type=str, default=None, help="discslabel model folder passed to discslabel_inference (default: pretrained weights downloaded by discslabel).")
    parser.add_argument("--skip-inference", action="store_true", help="Do not run discslabel_inference; only use the predictions already in --discs-dir.")
    parser.add_argument("--margin-mm", type=float, default=20.0, help="Margin (mm) above/below the disc labels in the QC figures (default: 20).")
    parser.add_argument("--width-mm", type=float, default=80.0, help="Anterior-posterior width (mm) of the QC panels (default: 80).")
    return parser.parse_args()


def setup_logging(output_folder):
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(os.path.join(output_folder, "match_scan_tracks.log"), mode="w")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)


# --------------------------------------------------------------------------------------
# 1. Disc labeling
# --------------------------------------------------------------------------------------
def discs_path_of(scan, discs_dir):
    """Path of the discslabel prediction of a scan."""
    return os.path.join(discs_dir, f"{scan['stem']}_discs.nii.gz")


def run_discs_inference(scans, discs_dir, model_dir=None):
    """
    Run discslabel_inference once on all scans that do not have a prediction yet.

    discslabel_inference takes a flat folder of images, so the scans are symlinked
    into a temporary folder (BIDS filenames are unique across the dataset).
    """
    todo = [scan for scan in scans if not os.path.exists(discs_path_of(scan, discs_dir))]
    logger.info(f"Disc labeling: {len(scans) - len(todo)} scans already labeled, {len(todo)} to label.")
    if not todo:
        return
    if shutil.which("discslabel_inference") is None:
        raise RuntimeError("discslabel_inference not found: activate the environment where discs-labeling-multicontrast is installed (see README.md).")

    tmp_input = os.path.join(discs_dir, "_tmp_inputs")
    shutil.rmtree(tmp_input, ignore_errors=True)
    os.makedirs(tmp_input)
    try:
        names = set()
        for scan in todo:
            if scan["name"] in names:
                raise ValueError(f"Two scans have the same filename: {scan['name']}")
            names.add(scan["name"])
            os.symlink(os.path.abspath(scan["path"]), os.path.join(tmp_input, scan["name"]))
        cmd = ["discslabel_inference", "-i", tmp_input, "-o", discs_dir, "--save-preview", "--save-qc"]
        if model_dir is not None:
            cmd += ["--model-dir", model_dir]
        logger.info("Running: " + " ".join(cmd))
        subprocess.run(cmd, check=True)
    finally:
        shutil.rmtree(tmp_input, ignore_errors=True)


# --------------------------------------------------------------------------------------
# 2. Track matching
# --------------------------------------------------------------------------------------
def overlap_coefficient(discs_a, discs_b):
    """|A∩B| / min(|A|, |B|) (1 when the smaller set is included in the larger one)."""
    if not discs_a or not discs_b:
        return 0.0
    return len(discs_a & discs_b) / min(len(discs_a), len(discs_b))


def jaccard(discs_a, discs_b):
    if not discs_a or not discs_b:
        return 0.0
    return len(discs_a & discs_b) / len(discs_a | discs_b)


def track_score(scan, track, threshold):
    """
    Score of adding `scan` to `track` (list of scans), or None if it cannot be added.

    The scan must overlap every scan of the track by at least `threshold` (overlap coefficient).
    Score = mean overlap coefficient, with the mean Jaccard index and the same-acq bonus as tie-breakers.
    """
    overlaps = [overlap_coefficient(scan["discs"], other["discs"]) for other in track]
    if min(overlaps) < threshold:
        return None
    jaccards = [jaccard(scan["discs"], other["discs"]) for other in track]
    same_acq = any(scan["acq"] == other["acq"] for other in track)
    return float(np.mean(overlaps)) + 0.01 * float(np.mean(jaccards)) + SAME_ACQ_BONUS * same_acq


def scan_sort_key(scan):
    """Chronological order, then acq / run / filename within a session."""
    return (session_sort_key(scan["ses"]), scan["acq"] or "", scan["run"] or "", scan["name"])


def build_tracks(scans, threshold):
    """
    Group the scans of one subject and one contrast into tracks. A track can hold several
    scans of the same session (e.g. run-01 / run-02, or overlapping axThorUpper / axThorLower).

    Scans are processed in chronological order (then by acq / run); each scan joins the
    eligible track (see track_score) with the highest score, otherwise it starts a new track.
    """
    tracks = []
    for scan in sorted(scans, key=scan_sort_key):
        eligible = [(score, j) for j, track in enumerate(tracks) if (score := track_score(scan, track, threshold)) is not None]
        if eligible:
            # max() keeps the first (oldest) track in case of equal scores
            _, best = max(eligible, key=lambda item: item[0])
            tracks[best].append(scan)
        else:
            tracks.append([scan])
    return tracks


def describe_track(track):
    """Summary of a track: union / common disc labels and the min overlap of each scan with the others."""
    union = set().union(*(scan["discs"] for scan in track))
    common = set.intersection(*(set(scan["discs"]) for scan in track))
    for scan in track:
        others = [overlap_coefficient(scan["discs"], other["discs"]) for other in track if other is not scan]
        scan["min_overlap_in_track"] = round(min(others), 3) if others else None
    return union, common


# --------------------------------------------------------------------------------------
# 3. QC figure
# --------------------------------------------------------------------------------------
def load_sagittal_panel(scan, center_discs):
    """
    Load a scan and its disc labels in RAS canonical orientation and extract the sagittal
    slice going through the disc labels.

    Returns a dict with the sagittal slice (A-P x S-I), the voxel sizes (mm), the disc
    positions in that slice (mm) and the panel center (mm).
    """
    img = nib.as_closest_canonical(nib.load(scan["path"]))
    data = np.asarray(img.dataobj, dtype=np.float32)
    while data.ndim > 3:
        data = data[..., 0]
    zooms = img.header.get_zooms()[:3]
    discs = read_disc_labels(scan["discs_path"], canonical=True)

    # Sagittal slice through the disc labels (they all lie on the same R-L plane)
    x = int(np.clip(np.rint(np.median([c[0] for c in discs.values()])), 0, data.shape[0] - 1))
    sag = data[x, :, :]  # (A-P, S-I)

    discs_mm = {label: (c[1] * zooms[1], c[2] * zooms[2]) for label, c in discs.items()}
    used = [label for label in center_discs if label in discs_mm] or list(discs_mm)
    center_y = float(np.mean([discs_mm[label][0] for label in used]))
    center_z = float(np.mean([discs_mm[label][1] for label in used]))
    return {"sag": sag, "zooms": zooms, "x": x, "n_x": data.shape[0], "discs_mm": discs_mm, "center": (center_y, center_z)}


def plot_track(subject, contrast, track_id, track, union, common, out_png, margin_mm=20.0, width_mm=80.0):
    """
    One column per session (chronological, left to right). When a session has several
    scans in the track, they are stacked in that column (one row per scan, cranial scan
    on top). Each panel shows the sagittal slice of the scan through its disc labels,
    centered on the discs shared by all scans of the track, with the same field of view
    (mm) in every panel so the panels are directly comparable.
    Common discs are drawn in red, the others in orange.
    """
    panels = [load_sagittal_panel(scan, common) for scan in track]

    # Grid layout: columns = sessions, rows = scans of the same session (cranial -> caudal)
    sessions = sorted({scan["ses"] for scan in track}, key=session_sort_key)
    scans_per_session = {
        ses: sorted((i for i, scan in enumerate(track) if scan["ses"] == ses),
                    key=lambda i: (min(track[i]["discs"]), scan_sort_key(track[i])))
        for ses in sessions
    }
    n_rows = max(len(indices) for indices in scans_per_session.values())

    # Same vertical field of view for every panel: large enough to show all discs of all scans
    half_height = max(
        max(abs(z - p["center"][1]) for _, z in p["discs_mm"].values()) for p in panels
    ) + margin_mm
    half_width = width_mm / 2
    # Shift the center posteriorly so that the spinal cord (posterior to the discs) is visible
    posterior_shift = 0.15 * width_mm

    panel_h = 9.0 if n_rows == 1 else 7.0
    panel_w = max(2.8, panel_h * half_width / half_height)
    fig, axes = plt.subplots(n_rows, len(sessions), figsize=(panel_w * len(sessions), panel_h * n_rows + 1.2), squeeze=False)
    cells = []
    for col, ses in enumerate(sessions):
        indices = scans_per_session[ses]
        for row in range(n_rows):
            if row < len(indices):
                cells.append((axes[row, col], track[indices[row]], panels[indices[row]]))
            else:
                axes[row, col].axis("off")  # this session has fewer scans than the others
    for ax, scan, panel in cells:
        sag, (_, dy, dz) = panel["sag"], panel["zooms"]
        cy, cz = panel["center"]
        cy -= posterior_shift
        extent = [-0.5 * dy, (sag.shape[0] - 0.5) * dy, -0.5 * dz, (sag.shape[1] - 0.5) * dz]

        # Intensity window on the displayed field of view
        y_mm = np.arange(sag.shape[0]) * dy
        z_mm = np.arange(sag.shape[1]) * dz
        in_fov = sag[np.ix_(np.abs(y_mm - cy) <= half_width, np.abs(z_mm - cz) <= half_height)]
        values = in_fov[in_fov > 0] if np.any(in_fov > 0) else sag.ravel()
        vmin, vmax = np.percentile(values, [1, 99]) if values.size else (0, 1)

        ax.set_facecolor("black")
        ax.imshow(sag.T, cmap="gray", origin="lower", extent=extent, vmin=vmin, vmax=vmax, interpolation="nearest")
        for label, (y, z) in sorted(panel["discs_mm"].items()):
            color = "red" if label in common else "orange"
            ax.plot(y, z, "o", color=color, markersize=6, markeredgecolor="black", markeredgewidth=0.6)
            ax.annotate(disc_label_name(label), (y, z), xytext=(-7, 0), textcoords="offset points",
                        color=color, fontsize=9, fontweight="bold", ha="right", va="center")
        # Anterior on the left, superior up (same convention as discslabel previews)
        ax.set_xlim(cy + half_width, cy - half_width)
        ax.set_ylim(cz - half_height, cz + half_height)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        overlap = "" if scan["min_overlap_in_track"] is None else f" | min overlap {scan['min_overlap_in_track']:.2f}"
        ax.set_title(
            f"{scan['ses']}\nacq-{scan['acq']}{' run-' + scan['run'] if scan['run'] else ''}\n"
            f"{len(scan['discs'])} discs ({disc_range_name(scan['discs'])}){overlap}\n"
            f"sagittal slice {panel['x']}/{panel['n_x'] - 1} | voxel {dy:.2f}x{dz:.2f} mm",
            fontsize=8,
        )
    fig.suptitle(
        f"{subject} | {contrast} | {track_id} | {len(track)} scan(s) in {len({s['ses'] for s in track})} session(s)\n"
        f"union: {disc_range_name(union)} | common ({len(common)}): {disc_range_name(common)}  "
        f"[red = common discs, orange = other discs]",
        fontsize=10,
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    args = parse_args()
    output_folder = os.path.abspath(args.output_folder)
    os.makedirs(output_folder, exist_ok=True)
    setup_logging(output_folder)
    discs_dir = os.path.abspath(args.discs_dir) if args.discs_dir else os.path.join(output_folder, "discs")
    os.makedirs(discs_dir, exist_ok=True)

    # 1. List the scans
    scans = list_axial_scans(args.dataset, contrasts=args.contrasts, subjects=args.subjects, exclude=read_exclude_file(args.exclude))
    logger.info(f"Found {len(scans)} axial spinal cord scans in {len(set(s['sub'] for s in scans))} subjects.")
    if not scans:
        return

    # 2. Disc labels
    if not args.skip_inference:
        run_discs_inference(scans, discs_dir, model_dir=args.model_dir)
    rows = []
    for scan in scans:
        scan["discs_path"] = discs_path_of(scan, discs_dir)
        if os.path.exists(scan["discs_path"]):
            scan["discs"] = set(read_disc_labels(scan["discs_path"]))
        else:
            logger.warning(f"No disc prediction for {scan['name']}")
            scan["discs"] = set()
        rows.append({
            "subject": scan["sub"], "session": scan["ses"], "contrast": scan["contrast"], "acq": scan["acq"], "run": scan["run"],
            "scan": scan["name"], "scan_path": scan["path"], "discs_path": scan["discs_path"],
            "n_discs": len(scan["discs"]), "discs": " ".join(str(d) for d in sorted(scan["discs"])),
            "region": disc_range_name(scan["discs"]),
        })
    pd.DataFrame(rows).to_csv(os.path.join(output_folder, "scans_discs.csv"), index=False)

    # 3. Tracks, per subject and contrast
    tracks_json = {}
    track_rows = []
    for subject in sorted({s["sub"] for s in scans}):
        subject_scans = [s for s in scans if s["sub"] == subject]
        no_discs = [s for s in subject_scans if not s["discs"]]
        for s in no_discs:
            logger.warning(f"{subject}: no disc detected in {s['name']}; it is left out of the tracks.")
        tracks_json[subject] = {"scans_without_discs": [s["path"] for s in no_discs], "tracks": {}}

        subject_tracks = []
        for contrast in sorted({s["contrast"] for s in subject_scans}):
            with_discs = [s for s in subject_scans if s["contrast"] == contrast and s["discs"]]
            for track in build_tracks(with_discs, args.overlap_threshold):
                subject_tracks.append((contrast, track))
        # Stable numbering: by contrast, then cranial -> caudal
        subject_tracks.sort(key=lambda ct: (ct[0], min(set().union(*(s["discs"] for s in ct[1]))), -len(ct[1])))

        for idx, (contrast, track) in enumerate(subject_tracks, start=1):
            track_id = f"track-{idx:02d}"
            union, common = describe_track(track)
            region = disc_range_name(common if common else union)
            n_sessions = len({s["ses"] for s in track})
            tracks_json[subject]["tracks"][track_id] = {
                "contrast": contrast,
                "n_sessions": n_sessions,
                "n_scans": len(track),
                "region": region,
                "union_discs": sorted(union),
                "common_discs": sorted(common),
                "scans": [
                    {"session": s["ses"], "scan": s["name"], "scan_path": s["path"], "discs_path": s["discs_path"],
                     "discs": sorted(s["discs"]), "min_overlap_in_track": s["min_overlap_in_track"]}
                    for s in track
                ],
            }
            for s in track:
                track_rows.append({
                    "subject": subject, "track_id": track_id, "contrast": contrast, "n_sessions": n_sessions, "n_scans": len(track), "region": region,
                    "common_discs": " ".join(map(str, sorted(common))), "session": s["ses"], "acq": s["acq"], "run": s["run"],
                    "scan": s["name"], "scan_path": s["path"], "discs_path": s["discs_path"],
                    "discs": " ".join(map(str, sorted(s["discs"]))), "min_overlap_in_track": s["min_overlap_in_track"],
                })
            logger.info(f"{subject} {track_id} {contrast} {region}: " + ", ".join(f"{s['ses']} ({s['acq']})" for s in track))

            # 4. QC figure
            out_png = os.path.join(output_folder, "qc", subject, f"{subject}_{track_id}_{contrast}.png")
            try:
                plot_track(subject, contrast, track_id, track, union, common, out_png, margin_mm=args.margin_mm, width_mm=args.width_mm)
            except Exception as e:  # do not stop the whole run for one figure
                logger.error(f"QC figure failed for {subject} {track_id}: {e}")

    with open(os.path.join(output_folder, "tracks.json"), "w") as f:
        json.dump(tracks_json, f, indent=4)
    pd.DataFrame(track_rows).to_csv(os.path.join(output_folder, "tracks.csv"), index=False)

    n_tracks = sum(len(v["tracks"]) for v in tracks_json.values())
    n_long = sum(1 for v in tracks_json.values() for t in v["tracks"].values() if t["n_sessions"] > 1)
    logger.info(f"Done: {n_tracks} tracks ({n_long} with >= 2 sessions). Outputs in {output_folder}")


if __name__ == "__main__":
    main()
