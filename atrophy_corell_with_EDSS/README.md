# Atrophy at critical lesions vs. EDSS

Pipeline to measure spinal cord atrophy at the level of critical MS lesions, compared to
atrophy at C1-C2 and to atrophy above and below the lesion, across a subject's timepoints.

Unlike `acute_atrophy_9_subjects/` (which uses totalspineseg through `sct_deepseg spine`), the
intervertebral discs are labeled with the **discslabel** model from
[discs-labeling-multicontrast](../../discs-labeling-multicontrast).

## Folder content

| File | Role |
| --- | --- |
| `match_scan_tracks.py` | Step 1: labels the discs of every axial scan and matches, per subject, the scans imaging the same region with the same contrast across sessions ("tracks"). Saves one QC png per track. |
| `utils.py` | Shared helpers (BIDS scan listing, disc label reading and naming). |
| `exclude.txt` | Scans excluded from the analysis (one filename per line). |

The atrophy computation at critical lesions (step 2) will be added next.

## Environment

All commands below are run from the `code/` folder, in one conda environment containing the discslabel package. The
expected layout is the one of this repository's parent folder:

```
code/
├── critical-ms-lesion/
│   └── atrophy_corell_with_EDSS/   <- this folder
└── discs-labeling-multicontrast/
```

1. Create and activate the environment:

```bash
conda create -n atrophy_edss python=3.10 -y
```

```bash
conda activate atrophy_edss
```

2. Install PyTorch following [pytorch.org](https://pytorch.org/get-started/locally/), with the CUDA version of the
   machine (on CPU only, `pip install torch` is enough; the inference is slower but works). For example, for CUDA 11.8:

```bash
python3 -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu118 --upgrade
```

3. Install discslabel (inference only) from the local clone; it also brings numpy, pandas,
   nibabel, scipy and matplotlib, which are the only other dependencies of these scripts:

```bash
pip install -e discs-labeling-multicontrast
```

4. Check the installation:

```bash
discslabel_inference --help
```

The first call of `discslabel_inference` without `--model-dir` downloads the pretrained weights from the
GitHub release into `discs-labeling-multicontrast/data/weights/` (the machine needs internet access once).
On a machine without internet, download the weights zip elsewhere, unzip it, and pass the folder with
`--model-dir`.

The next steps (spinal cord / lesion segmentation, CSA) will also need the
[Spinal Cord Toolbox](https://spinalcordtoolbox.com/stable/user_section/installation.html) installed, as
for `acute_atrophy_9_subjects/`. SCT runs in its own environment and is called from the command line.

## Step 1: match the scans into tracks

```bash
python critical-ms-lesion/atrophy_corell_with_EDSS/match_scan_tracks.py -d <path/to/BIDS/dataset> -o <path/to/output_folder> --exclude critical-ms-lesion/atrophy_corell_with_EDSS/exclude.txt
```

Useful options:

- `--contrasts T2w`: only process some contrasts (BIDS suffix). Default: all.
- `--subjects sub-001 sub-007`: only process some subjects. Default: all.
- `--overlap-threshold 0.5`: minimum disc overlap to consider that two scans image the same region (see below).
- `--discs-dir <folder>`: where the disc predictions are written / read (default: `<output_folder>/discs`).
  Predictions already in this folder are reused, so the script can be re-run (e.g. with another
  threshold) without re-running the model. A wrong prediction can be fixed by hand in this folder
  (single-voxel labels, same convention as discslabel) before re-running the script.
- `--skip-inference`: never call `discslabel_inference`, only use the predictions in `--discs-dir`.
- `--model-dir <folder>`: discslabel weights folder (default: pretrained weights).
- `--margin-mm`, `--width-mm`: field of view of the QC panels.

### What it does

1. **Scan selection**: every `sub-*/ses-*/anat/*.nii.gz` with an `acq-ax*` entity (no `acq-axBrain`),
   no `ce-Gad`, outside `derivatives/` and `sourcedata/`, minus the scans of `--exclude`
   (same selection as `acute_atrophy_9_subjects/data_preprocessing/create_include_json.py`).
   The contrast is the BIDS suffix (last `_` element of the filename, e.g. `T2w`).
2. **Disc labeling**: `discslabel_inference` is run once on all the scans without a prediction. It
   predicts the discs on the mid-sagittal plane of the image resampled to 1 mm iso, and writes single-voxel
   labels (1 = C1, 2 = C1-C2, 3 = C2-C3, ..., 8 = C7-T1, ..., 20 = T12-L1, ..., 25 = L5-S1) on the native grid.
   Note: on axial scans with thick slices, the sagittal reconstruction is coarse along S-I, so check the
   per-scan previews (`discs/<scan>_discs.png`) and the track QC figures.
3. **Track matching**, per subject and per contrast: scans are processed chronologically (then by `acq` /
   `run` within a session). A scan can join an existing track if its overlap coefficient
   `|discs_A ∩ discs_B| / min(|discs_A|, |discs_B|)` with **every** scan already in the track is
   `>= --overlap-threshold`; among the eligible tracks it joins the one with the highest mean overlap (ties are
   broken with the Jaccard index, then by preferring the same `acq` entity, then the oldest track). Scans that
   cannot join a track start a new one. A track can hold several scans of the same session (e.g. `run-01` /
   `run-02`, or overlapping `axThorUpper` / `axThorLower`). Scans where no disc was detected cannot be matched
   and are listed in `tracks.json` (`scans_without_discs`) and in the log.
4. **QC figures**: for each subject and each track, one column per session (chronological order, left to
   right). When a session has several scans in the track, they are stacked in its column (one row per scan,
   most cranial scan on top). Each panel shows the sagittal slice of the scan through its disc labels. All panels of a figure have the same field
   of view (mm) and are centered on the discs common to all scans of the track, so the same discs appear
   at the same height. Common discs are in red, the other discs in orange.

### Outputs

```
<output_folder>/
├── discs/                          # discslabel predictions (+ .json sidecar, .png preview, _discs_qc.json, qc_summary.csv)
├── qc/<subject>/<subject>_<track_id>_<contrast>.png
├── scans_discs.csv                 # one row per scan: subject, session, contrast, acq, run, path, detected discs, region
├── tracks.csv                      # one row per (track, scan)
├── tracks.json                     # {subject: {"scans_without_discs": [...], "tracks": {track_id: {...}}}}
└── match_scan_tracks.log
```

Each track in `tracks.json` has its `contrast`, `n_sessions`, `n_scans`, `region` (range of the discs common to
all its scans), `union_discs`, `common_discs` and the list of its `scans` (session, path, disc prediction path,
detected discs, minimum overlap with the other scans of the track). Tracks are numbered per subject,
by contrast and then from cranial to caudal. Tracks with a single session are kept (they appear in the QC)
but cannot be used for longitudinal atrophy.

### Checking the results

- Look at the QC figures in `qc/`: within a figure, the same disc labels should be at the same anatomical
  level in every column, and the columns should show the same region.
- If a scan is in the wrong track or alone in its track, check its disc prediction (`discs/<scan>_discs.png`):
  a missing or shifted label (e.g. C2-C3 anchor not detected) changes the disc numbering and therefore the matching.
