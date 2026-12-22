"""
Build a visual review to pick, for each critical lesion, one reference axial T2w image showing the critical lesion.

For each critical lesion, a PNG shows one numbered row per candidate image (critical level covered by the predicted discs:
contains = yes/partial in the CSV of find_critical_level_in_ax_t2w.py) showing the slices of the critical vertebral
level +/- 3 slices (superior -> inferior), cropped around the predicted spinal cord (radiological view: patient right on the left), with:
    - predicted lesions as a thin red contour
    - the disc label above the slice where it is (e.g. "C4" = top of C4)
    - slice numbers of the critical vertebral level in orange
    - A/P/R/L around the first slice of each row, and the lesion location (R/L, ventral/dorsal/lateral) in the title
index.html shows every PNG with one choice per row. "Download selection" saves reference_images.yml
(FILES_SEG: one image per critical lesion, with its subject, lesion number, level, location and scan quality grade:
1 = poor, 2 = acceptable, 3 = good). Changing the selected image clears its grade.

Usage:
    python generate_critical_review.py -d /path/to/ms-mayo-critical-lesions-2026 -i critical_level_coverage.csv -o /path/to/output_folder

Author: Pierre-Louis Benveniste
"""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

CROP_MM = 30
MARGIN = 3  # slices shown above and below the critical zone
SLICE_INCH = 3  # displayed size of one slice (300 px at dpi 100)
NAMES = {**{i: f"C{i}" for i in range(1, 8)}, **{i + 7: f"T{i}" for i in range(1, 13)}, **{i + 19: f"L{i}" for i in range(1, 6)}}
vertebra = lambda lvl: int(lvl[1:]) + (7 if lvl[0] == "T" else 0)

parser = argparse.ArgumentParser()
parser.add_argument("-d", "--dataset", required=True, help="Path to the BIDS dataset")
parser.add_argument("-i", "--input", required=True, help="CSV from find_critical_level_in_ax_t2w.py")
parser.add_argument("-o", "--output", required=True, help="Output folder for the PNGs and index.html")
args = parser.parse_args()
root, out = Path(args.dataset), Path(args.output)
out.mkdir(parents=True, exist_ok=True)


def load_row(image, level):
    im = nib.as_closest_canonical(nib.load(root / image))
    pred = str(root / "derivatives" / "preds" / image).replace(".nii.gz", "")
    sc, lesion, discs = (np.asanyarray(nib.as_closest_canonical(nib.load(f"{pred}_label-{s}.nii.gz")).dataobj)
                         for s in ["SC_seg", "lesion_seg", "discs_dlabel"])
    data, nz = im.get_fdata(), im.shape[2]
    # Crop CROP_MM around the cord centre of each slice (nearest slice with cord if none on that slice),
    # then flip to radiological view and superior -> inferior
    hx, hy = (CROP_MM / 2 / np.array(im.header.get_zooms()[:2])).astype(int)
    cen = {z: np.argwhere(sc[:, :, z]).mean(0).astype(int) for z in range(nz) if sc[:, :, z].any()}
    centre = lambda z: cen[min(cen, key=lambda k: abs(k - z))] if cen else np.array(im.shape[:2]) // 2

    def crop(a):
        a = np.pad(a, ((hx, hx), (hy, hy), (0, 0)))  # padded, so the window [c, c + 2h] is centred on c
        return np.stack([a[x:x + 2 * hx, y:y + 2 * hy, z] for z, (x, y) in enumerate(map(centre, range(nz)))], -1)[::-1, :, ::-1]

    # Disc positions (in displayed order) and slices of the critical vertebral level
    dz = {int(v): nz - 1 - int(np.argwhere(discs == v)[0][2]) for v in np.unique(discs)[1:]}
    v = vertebra(level)
    crit = range(dz.get(v, 0), dz.get(v + 1, nz - 1) + 1)
    zs = range(max(min(crit) - MARGIN, 0), min(max(crit) + MARGIN, nz - 1) + 1)
    return crop(data), crop(lesion), dz, crit, zs


df = pd.read_csv(args.input).fillna({"location": "location not specified"})
lesions = []
for (sub, num, level, location), g in df.groupby(["subject", "lesion", "critical_level", "location"]):
    g = g[g.contains.isin(["yes", "partial"])]
    name, title = f"{sub}_lesion-{num}", f"{sub} - lesion {num} - {level} - {location}"
    lesions.append({"id": name, "title": title, "subject": sub, "lesion": int(num), "level": level, "location": location,
                    "images": g.image.tolist()})
    if g.empty:
        continue
    print(title)
    rows = [load_row(img, level) for img in g.image]
    n = max(len(r[4]) for r in rows)
    fig, axes = plt.subplots(len(rows), n, figsize=(n * SLICE_INCH, len(rows) * SLICE_INCH * 1.25 + 1), squeeze=False, layout="constrained")
    for i, (img, lesion, dz, crit, zs) in enumerate(rows):
        vmin, vmax = np.percentile(img[:, :, zs], [1, 99])
        for ax in axes[i]:
            ax.axis("off")
        for z, ax in zip(zs, axes[i]):
            ax.imshow(img[:, :, z].T, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
            if lesion[:, :, z].any():
                ax.contour(lesion[:, :, z].T, levels=[0.5], colors="red", linewidths=0.8)
            disc = " ".join(NAMES.get(v, str(v)) for v, d in dz.items() if d == z)
            ax.set_title(f"{img.shape[2] - 1 - z} {disc}", fontsize=16, color="darkorange" if z in crit else "black", pad=24)
        for x, y, t, ha, va in [(0.5, 1.01, "A", "center", "bottom"), (0.5, -0.01, "P", "center", "top"),
                                (-0.02, 0.5, "R", "right", "center"), (1.02, 0.5, "L", "left", "center")]:
            axes[i, 0].text(x, y, t, transform=axes[i, 0].transAxes, ha=ha, va=va, fontsize=16, color="blue", weight="bold")
        axes[i, 0].text(-0.15, 0.5, str(i + 1), transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=28, weight="bold")
    fig.suptitle(title + "\n", fontsize=20, x=0.01, ha="left")
    fig.savefig(out / f"{name}.png", dpi=100, bbox_inches="tight")
    plt.close(fig)

html = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Critical lesion reference images</title><style>
body{font-family:sans-serif;margin:20px} section{border-top:1px solid #ccc;padding:10px 0}
.fig{overflow-x:auto} .fig img{max-width:none} label{display:block;margin:2px 0} .grade{margin-top:8px} .grade label{display:inline;margin-left:12px}
#bar{position:sticky;top:0;background:#fff;padding:8px 0;z-index:1} #yml{width:100%;height:200px}
</style></head><body><div id="bar"><button id="save">Download selection</button> <span id="count"></span>
<details><summary>Show selection as text (to copy if the download is blocked)</summary><textarea id="yml" readonly></textarea></details></div>
<div id="list"></div><script>
const L = __LESIONS__;
const $ = id => document.getElementById(id);
const GRADES = {1: "poor (motion/artefacts, hard to read)", 2: "acceptable", 3: "good"};
let sel = {};  // lesion id -> image, lesion id + "_grade" -> 1-3; also stored in the browser when allowed, but works without
try { sel = JSON.parse(localStorage.getItem("critical_reference")) || {}; } catch (e) {}
$("list").innerHTML = L.map(l => `<section><h3>${l.title}</h3>` + (l.images.length ?
  `<div class="fig"><img src="${l.id}.png"></div>` + ["", ...l.images].map((im, i) =>
    `<label><input type="radio" name="${l.id}" value="${im}" ${im === (sel[l.id] || "") ? "checked" : ""}> ${i ? i + ". " + im : "none"}</label>`).join("") +
    `<div class="grade"><b>Quality of the selected scan:</b>` + Object.entries(GRADES).map(([g, text]) =>
    `<label><input type="radio" name="${l.id}_grade" value="${g}" ${g === sel[l.id + "_grade"] ? "checked" : ""}> ${g} = ${text}</label>`).join("") + "</div>"
  : "<p>No image covers the critical level according to the predicted discs.</p>") + "</section>").join("");
function update() {
  const chosen = L.filter(l => l.images.includes(sel[l.id]));
  $("count").textContent = `${chosen.length} / ${L.filter(l => l.images.length).length} lesions selected, ${chosen.filter(l => sel[l.id + '_grade']).length} graded`;
  $("yml").value = "FILES_SEG:\\n" + chosen.map(l =>
    `- image: ${sel[l.id]}\\n  subject: ${l.subject}\\n  lesion: ${l.lesion}\\n  level: ${l.level}\\n  location: ${l.location}\\n  grade: ${sel[l.id + "_grade"] || ""}\\n`).join("");
}
$("list").addEventListener("change", e => {
  const {name, value} = e.target;
  sel[name] = value;
  if (!name.endsWith("_grade")) {  // new image selected: its grade must be given again
    delete sel[name + "_grade"];
    document.getElementsByName(name + "_grade").forEach(r => r.checked = false);
  }
  update();
  try { localStorage.setItem("critical_reference", JSON.stringify(sel)); } catch (err) {}
});
$("save").addEventListener("click", () => {
  const a = document.createElement("a");
  a.href = "data:text/yaml;charset=utf-8," + encodeURIComponent($("yml").value);
  a.download = "reference_images.yml";
  document.body.appendChild(a);
  a.click();
  a.remove();
});
update();
</script></body></html>"""
(out / "index.html").write_text(html.replace("__LESIONS__", json.dumps(lesions)))
print(f"Open {out / 'index.html'}")
