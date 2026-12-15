"""
SMOS RFI mitigation -- end-to-end pipeline.

    contaminated visibilities --(your method)--> denoised visibilities
                     |                                   |
                visibility_to_bt                    visibility_to_bt
                     |                                   |
                contaminated BT          denoised BT  <-- RMSE / SSIM in AF-FOV -->  reference BT

Usage
-----
    python run_pipeline.py                     # first sample: metrics + figure
    python run_pipeline.py --index 25          # pick a sample by position
    python run_pipeline.py --id 691824267HHH   # pick a sample by ID
    python run_pipeline.py --eval-all          # metrics over the whole dataset -> CSV

For the snapshot-disjoint comparison of all methods, run study.py.
"""
import argparse
import csv
import os
import time

import numpy as np

from smos_pipeline import (HERE, load_geometry, tensor_to_visibility, visibility_to_bt,
                           rmse_affov, ssim_affov, plot_bt_comparison)
from vfdm import data as load_dataset
from mitigation import Clean

OUTPUT_DIR = os.path.join(HERE, "outputs")


# ===========================================================================
# Cache the long-baseline geometry for repeated single-method evaluations.
# ===========================================================================
_clean = None


def denoise(V_contaminated, sample):
    """Estimate the RFI-free visibility matrix.

    Parameters
    ----------
    V_contaminated : (69, 69) complex128 ndarray, Hermitian, RFI-contaminated visibilities
    sample         : dict with the sample metadata (ID, NIR, RFI_Num, RFI_Intensity, RFI_Mode).
                     Do NOT use sample["D_original_tensor"] -- it is the ground truth.

    Returns
    -------
    (69, 69) complex ndarray, the denoised visibility matrix.
    """
    global _clean
    if _clean is None:
        _clean = Clean(load_geometry())
    return _clean(V_contaminated)
# ===========================================================================


def evaluate_sample(sample, geom):
    V_cont = tensor_to_visibility(sample["D_tensor"])
    V_ref = tensor_to_visibility(sample["D_original_tensor"])
    V_den = np.asarray(denoise(V_cont.copy(), {k: v for k, v in sample.items() if k != "D_original_tensor"}))

    bt = {
        "contaminated": visibility_to_bt(V_cont, geom),
        "original": visibility_to_bt(V_ref, geom),
        "denoised": visibility_to_bt(V_den, geom),
    }
    m = geom["affov_mask"]
    metrics = {
        name: {"RMSE": rmse_affov(bt["original"], bt[name], m), "SSIM": ssim_affov(bt["original"], bt[name], m)}
        for name in ("contaminated", "denoised")
    }
    return bt, metrics


def run_single(dataset, geom, index):
    sample = dataset[index]
    nir = float(sample["NIR"])
    bt, metrics = evaluate_sample(sample, geom)

    print(f"Sample #{index}  ID={sample['ID']}  RFI_Mode={sample['RFI_Mode']}  "
          f"RFI_Num={sample['RFI_Num']}  NIR={nir:.2f} K")
    for name, mm in metrics.items():
        print(f"  {name:<13s} RMSE = {mm['RMSE']:9.4f} K   SSIM = {mm['SSIM']:.4f}")

    mc, md = metrics["contaminated"], metrics["denoised"]
    ref = bt["original"][geom["affov_mask"]] + nir  # shared color scale = reference range in the AF-FOV
    path = plot_bt_comparison(
        {
            f"Contaminated\nRMSE={mc['RMSE']:.2f} K, SSIM={mc['SSIM']:.4f}": bt["contaminated"],
            "Original (RFI-free reference)": bt["original"],
            f"Denoised\nRMSE={md['RMSE']:.2f} K, SSIM={md['SSIM']:.4f}": bt["denoised"],
        },
        geom, nir, clim=(ref.min(), ref.max()),
        save_path=os.path.join(OUTPUT_DIR, f"{sample['ID']}_bt_comparison.png"),
        title=f"{sample['ID']}  |  RFI mode: {sample['RFI_Mode']}  |  metrics computed inside the AF-FOV "
              f"(non-faded pixels)",
    )
    print(f"Figure saved to {path}")


def run_all(dataset, geom):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUTPUT_DIR, "metrics_all.csv")
    rows, t0 = [], time.time()
    for i, s in enumerate(dataset):
        _, m = evaluate_sample(s, geom)
        rows.append({"ID": s["ID"], "RFI_Mode": s["RFI_Mode"], "RFI_Num": s["RFI_Num"],
                     "RMSE_contaminated": m["contaminated"]["RMSE"], "SSIM_contaminated": m["contaminated"]["SSIM"],
                     "RMSE_denoised": m["denoised"]["RMSE"], "SSIM_denoised": m["denoised"]["SSIM"]})
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(dataset)}  ({time.time() - t0:.0f} s)")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nPer-sample metrics saved to {csv_path}\n")
    print(f"{'RFI_Mode':<12s} {'N':>6s} {'RMSE_cont':>10s} {'SSIM_cont':>10s} {'RMSE_den':>10s} {'SSIM_den':>10s}")
    modes = sorted({r["RFI_Mode"] for r in rows}) + ["ALL"]
    for mode in modes:
        sel = [r for r in rows if mode == "ALL" or r["RFI_Mode"] == mode]
        mean = lambda k: np.mean([r[k] for r in sel])
        print(f"{mode:<12s} {len(sel):>6d} {mean('RMSE_contaminated'):>10.3f} {mean('SSIM_contaminated'):>10.4f} "
              f"{mean('RMSE_denoised'):>10.3f} {mean('SSIM_denoised'):>10.4f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--index", type=int, default=0, help="sample position in the dataset (default 0)")
    g.add_argument("--id", type=str, help="sample ID, e.g. 691824267HHH")
    g.add_argument("--eval-all", action="store_true", help="evaluate every sample and write a CSV")
    args = p.parse_args()

    print("Loading data ...")
    geom = load_geometry()
    dataset = load_dataset()
    print(f"{len(dataset)} samples, {geom['F'].shape[0]} pixels ({int(geom['affov_mask'].sum())} in AF-FOV)\n")

    if args.eval_all:
        run_all(dataset, geom)
        return
    index = args.index
    if args.id is not None:
        ids = [s["ID"] for s in dataset]
        if args.id not in ids:
            raise SystemExit(f"ID {args.id} not found in the dataset")
        index = ids.index(args.id)
    run_single(dataset, geom, index)


if __name__ == "__main__":
    main()
