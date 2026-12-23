"""
Build an HTML report showing all the slices of the poor quality scans listed in scan_request.csv (from prepare_scan_request.py).

One PNG per scan, slices from superior to inferior, cropped around the predicted spinal cord (wider crop at the image centre
if there is no prediction), in radiological view (patient right on the left). The critical vertebral level, from the predicted discs, is in orange.
index.html and the PNGs are saved in report/ in the request folder.

Usage:
    python generate_poor_scan_report.py -d /path/to/ms-mayo-critical-lesions-2026 -r /path/to/request_folder

Author: Pierre-Louis Benveniste
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

CROP_MM = 80
COLS = 6
SLICE_INCH = 3  # displayed size of one slice (300 px at dpi 100)

parser = argparse.ArgumentParser()
parser.add_argument("-d", "--dataset", required=True, help="Path to the BIDS dataset")
parser.add_argument("-r", "--request", required=True, help="Folder made by prepare_scan_request.py")
args = parser.parse_args()
root, out = Path(args.dataset), Path(args.request) / "report"
out.mkdir(exist_ok=True)


def load(path):
    return nib.as_closest_canonical(nib.load(path))


df = pd.read_csv(Path(args.request) / "scan_request.csv")
html = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Poor quality scans</title><style>
body{font-family:sans-serif;margin:20px} section{border-top:1px solid #ccc;padding:10px 0} img{max-width:100%}
</style></head><body><h1>Poor quality scans</h1>
<p>All slices of each scan, from superior to inferior (patient right on the left), cropped around the spinal cord.
Slice numbers in orange: approximate level of the critical lesion, when it could be estimated.</p>"""
for (scan, sub, source_id), g in df.dropna(subset="current_scan").groupby(["current_scan", "subject", "source_id"]):
    print(scan)
    image = Path(sub) / scan.split("_")[1] / "anat" / scan
    im = load(root / image)
    data, nz = im.get_fdata(), im.shape[2]
    pred = str(root / "derivatives" / "preds" / image).replace(".nii.gz", "")
    sc, discs = (np.asanyarray(load(f"{pred}_label-{s}.nii.gz").dataobj) if Path(f"{pred}_label-{s}.nii.gz").exists()
                 else np.zeros(im.shape) for s in ["SC_seg", "discs_dlabel"])
    cen = {z: np.argwhere(sc[:, :, z]).mean(0).astype(int) for z in range(nz) if sc[:, :, z].any()}
    hx, hy = ((CROP_MM if cen else 120) / 2 / np.array(im.header.get_zooms()[:2])).astype(int)
    # Slices of the critical levels: between the disc above and the disc below (both needed)
    dz = {int(v): int(np.argwhere(discs == v)[0][2]) for v in np.unique(discs)[1:]}
    crit = set()
    for level in g.level:
        v = int(level[1:]) + (7 if level[0] == "T" else 0)
        if v in dz and v + 1 in dz:
            crit |= set(range(dz[v + 1], dz[v] + 1))

    padded = np.pad(data, ((hx, hx), (hy, hy), (0, 0)))
    rows = -(-nz // COLS)
    fig, axes = plt.subplots(rows, COLS, figsize=(COLS * SLICE_INCH, rows * SLICE_INCH * 1.12), squeeze=False, layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for z, ax in zip(range(nz)[::-1], axes.flat):
        x, y = cen[min(cen, key=lambda k: abs(k - z))] if cen else np.array(im.shape[:2]) // 2
        crop = padded[x:x + 2 * hx, y:y + 2 * hy, z][::-1]
        ax.imshow(crop.T, cmap="gray", origin="lower", vmin=np.percentile(crop, 1), vmax=np.percentile(crop, 99))
        ax.set_title(z, fontsize=16, color="darkorange" if z in crit else "black")
    fig.savefig(out / scan.replace(".nii.gz", ".png"), dpi=100)
    plt.close(fig)
    lesions = "; ".join(f"{r.level} ({r.location})" for r in g.itertuples())
    comment = "".join(f"<br>comment: {c}" for c in g.comment.dropna().unique())
    html += f"""<section><h3>{sub} - {lesions}</h3><p>source_id: {source_id}<br>scan: {scan}{comment}</p>
<img src="{scan.replace('.nii.gz', '.png')}"></section>"""
(out / "index.html").write_text(html + "</body></html>")
print(f"Open {out / 'index.html'}")
