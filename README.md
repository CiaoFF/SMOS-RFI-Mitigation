# SMOS RFI Mitigation Pipeline

English | [中文](README_zh.md)

Radio-frequency interference (RFI) corrupts the visibilities measured by the SMOS/MIRAS
interferometric radiometer. Your task is to remove the RFI from the **visibility matrix**. The
pipeline in this folder converts visibilities into brightness-temperature (BT) images and scores
your result against an RFI-free reference.

## Folder layout

```
SMOS_Pipeline/
├── run_pipeline.py        # entry point -- implement denoise() here
├── smos_pipeline.py       # inversion, metrics and plotting (no need to modify)
├── SMOS_en.ipynb          # background notes on the SMOS system model (English)
├── SMOS.ipynb             # the same notes in Chinese
├── LICENSE
├── Data/
│   ├── SMOS_Evaluation_Datasets.pt   # 12,796 samples
│   └── smos_geometry.npz             # imaging matrix, pixel coordinates, AF-FOV mask
└── outputs/               # figures and CSV files are written here
```

The two data files are not included in the git repository. Obtain them from the course
instructor and put them in `Data/` (see [Data/README.md](Data/README.md)).

For your convenience, the compiled 
SMOS.ipynb is available at https://lyklbw.github.io/blog/tech/SMOS.

## Requirements

Python 3.9+, `numpy`, `torch`, `matplotlib`. About 4 GB of free RAM is needed to load the dataset.

## Quick start

```bash
python run_pipeline.py                     # first sample: metrics + figure
python run_pipeline.py --index 25          # sample by position
python run_pipeline.py --id 691834737HVV   # sample by ID
python run_pipeline.py --eval-all          # whole dataset -> outputs/metrics_all.csv
```

The single-sample mode prints the metrics and saves `outputs/<ID>_bt_comparison.png` with three
panels: **Contaminated | Original (reference) | Denoised**. All three panels share one color scale.

## Your task

Edit `denoise()` in `run_pipeline.py`:

```python
def denoise(V_contaminated, sample):
    # V_contaminated: (69, 69) complex Hermitian visibility matrix with RFI
    # sample: metadata (ID, NIR, RFI_Num, RFI_Intensity, RFI_Mode)
    return V_denoised   # (69, 69) complex visibility matrix
```

The placeholder returns the input unchanged, so "Denoised" currently equals "Contaminated".
The ground truth (`D_original_tensor`) is not passed to `denoise()`. Do not use it.

## Dataset

`Data/SMOS_Evaluation_Datasets.pt` is a list of dicts. Load it with
`torch.load(path, weights_only=False)` or `smos_pipeline.load_dataset()`.

| key | type | meaning |
|---|---|---|
| `ID` | str | snapshot ID + polarization, e.g. `691824267HHH` |
| `NIR` | float | noise-injection radiometer temperature (K) |
| `RFI_Num` | int | number of RFI sources |
| `RFI_Intensity` | ndarray (RFI_Num,) | intensity of each RFI source |
| `RFI_Mode` | str | `weak`, `medium`, `strong`, `very strong`, `hybrid` |
| `D_tensor` | Tensor (2, 69, 69) | **RFI-contaminated** visibilities, channel 0 = real, 1 = imag |
| `D_original_tensor` | Tensor (2, 69, 69) | **RFI-free** visibilities (ground truth) |

Convert a tensor to a complex matrix with `tensor_to_visibility()`, which computes `D[0] + 1j * D[1]`.

## How the BT image is formed (`visibility_to_bt`)

1. Take the upper triangle of the 69×69 matrix. This gives 2,346 baselines.
2. Append the conjugate baselines, V(−u,−v) = V(u,v)*. This gives 4,692 values.
3. Average the redundant baselines that share the same (u, v) point. This gives 2,790 values.
4. Apply the DFT matrix `F`, then BT = Re(F · v). No window (apodization) is applied.

The result is the BT **relative to NIR**. The figures show the absolute BT, BT + NIR.

## Alias-free field of view (AF-FOV) and metrics

The hexagonal sampling of the instrument replicates the image at six alias positions. Pixels
outside the envelope of the six dashed circles in the figures are corrupted by aliasing. These
pixels are drawn faded, and **all metrics use the AF-FOV pixels only** (8,461 pixels).

* **RMSE** (K): `sqrt(mean((BT_ref - BT_test)^2))` over AF-FOV pixels. Lower is better.
* **SSIM**: the SSIM formula evaluated once over all AF-FOV pixels (single global window, because
  the pixels lie on a hexagonal grid). The data range is max−min of the reference inside the
  AF-FOV, and the computation uses BT relative to NIR. Higher is better, with a maximum of 1.

Both metrics are available as `rmse_affov()` and `ssim_affov()` in `smos_pipeline.py`.

## Reference numbers (no mitigation, i.e. the placeholder)

| RFI_Mode | N | RMSE (K) | SSIM |
|---|---:|---:|---:|
| weak | 5087 | 12.513 | 0.6512 |
| medium | 3236 | 28.184 | 0.3397 |
| strong | 2440 | 141.068 | 0.0453 |
| hybrid | 1355 | 187.514 | 0.1798 |
| very strong | 678 | 847.377 | 0.0013 |
| **ALL** | 12796 | 103.756 | 0.3725 |

## License and data source

| Content | License |
|---|---|
| Code (`*.py`) | [MIT License](LICENSE), © 2026 Yuankai Luo |
| Notes and documentation (`SMOS.ipynb`, `SMOS_en.ipynb`, `README*.md`) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), © 2026 Yuankai Luo |
| Data (`Data/`) | Derived from ESA SMOS data, © ESA. Not covered by the licenses above; subject to [ESA's terms and conditions for Earth observation data](https://earth.esa.int/eogateway/documents/d/earth-online/esa-eo-data-policy). |

The SMOS data used in this project are provided by the European Space Agency (ESA).


