# SMOS RFI 缓解 Pipeline

[English](README.md) | 中文

射频干扰（RFI）会污染 SMOS/MIRAS 综合孔径辐射计测得的可见度（visibility）。你的任务是从**可见度矩阵**中去除 RFI。本目录中的 pipeline 会把可见度反演成亮温（BT）图像，并将你的结果与无 RFI 的参考图像进行比较打分。

## 目录结构

```
SMOS_Pipeline/
├── run_pipeline.py        # 入口文件 —— 在这里实现 denoise()
├── smos_pipeline.py       # 反演、指标计算和绘图（无需修改）
├── SMOS.ipynb             # SMOS 系统模型背景笔记（中文）
├── SMOS_en.ipynb          # 同一份笔记的英文版
├── LICENSE
├── Data/
│   ├── SMOS_Evaluation_Datasets.pt   # 12,796 个样本
│   └── smos_geometry.npz             # 成像矩阵、像素坐标、AF-FOV 掩码
└── outputs/               # 生成的图片和 CSV 文件保存在这里
```

两个数据文件不包含在 git 仓库中，请向课程老师获取，并放到 `Data/` 目录下（见 [Data/README.md](Data/README.md)）。

## 环境要求

Python 3.9+，`numpy`、`torch`、`matplotlib`。加载数据集大约需要 4 GB 可用内存。

## 快速开始

```bash
python run_pipeline.py                     # 第一个样本：输出指标并画图
python run_pipeline.py --index 25          # 按序号选择样本
python run_pipeline.py --id 691834737HVV   # 按 ID 选择样本
python run_pipeline.py --eval-all          # 评测整个数据集 -> outputs/metrics_all.csv
```

单样本模式会打印指标，并保存 `outputs/<ID>_bt_comparison.png`。图中有三个子图：**污染图（Contaminated）| 原始参考图（Original）| 降噪图（Denoised）**，三者共用同一个色标。

## 你的任务

修改 `run_pipeline.py` 中的 `denoise()`：

```python
def denoise(V_contaminated, sample):
    # V_contaminated: (69, 69) 复数共轭对称矩阵，含 RFI 的可见度
    # sample: 元信息（ID, NIR, RFI_Num, RFI_Intensity, RFI_Mode）
    return V_denoised   # (69, 69) 复数可见度矩阵
```

目前的占位实现直接返回输入，所以"降噪图"和"污染图"完全相同。真值 `D_original_tensor` 不会传入 `denoise()`，请不要使用它。

## 数据集

`Data/SMOS_Evaluation_Datasets.pt` 是一个由 dict 组成的 list。可以用 `torch.load(path, weights_only=False)` 或 `smos_pipeline.load_dataset()` 加载。

| 字段 | 类型 | 含义 |
|---|---|---|
| `ID` | str | 快照编号 + 极化方式，例如 `691824267HHH` |
| `NIR` | float | 噪声注入辐射计温度（K） |
| `RFI_Num` | int | RFI 源的个数 |
| `RFI_Intensity` | ndarray (RFI_Num,) | 每个 RFI 源的强度 |
| `RFI_Mode` | str | `weak`、`medium`、`strong`、`very strong`、`hybrid` |
| `D_tensor` | Tensor (2, 69, 69) | **含 RFI** 的可见度，通道 0 为实部，通道 1 为虚部 |
| `D_original_tensor` | Tensor (2, 69, 69) | **无 RFI** 的可见度（真值） |

用 `tensor_to_visibility()` 把张量转成复数矩阵，即 `D[0] + 1j * D[1]`。

## 亮温图像如何生成（`visibility_to_bt`）

1. 取 69×69 矩阵的上三角部分，得到 2,346 条基线。
2. 补上共轭基线 V(−u,−v) = V(u,v)*，得到 4,692 个值。
3. 对落在同一 (u, v) 点上的冗余基线取平均，得到 2,790 个值。
4. 乘以 DFT 矩阵 `F`：BT = Re(F · v)。不加窗（不做 apodization）。

得到的是**相对于 NIR** 的亮温。图中显示的是绝对亮温，即 BT + NIR。

## 非混叠视场（AF-FOV）与评价指标

仪器的六边形采样会让图像在六个方向上产生混叠副本。图中六个虚线圆的包络以外的像素受到混叠影响，这些像素在图中被调暗显示，**所有指标只在 AF-FOV 像素上计算**（共 8,461 个像素）。

* **RMSE**（K）：在 AF-FOV 像素上计算 `sqrt(mean((BT_ref - BT_test)^2))`，越小越好。
* **SSIM**：在全部 AF-FOV 像素上整体计算一次 SSIM 公式（由于像素位于六边形网格上，不使用滑动窗口，相当于单一全局窗口）。动态范围取参考图在 AF-FOV 内的 max−min，计算时使用相对于 NIR 的亮温。越大越好，最大值为 1。

两个指标分别对应 `smos_pipeline.py` 中的 `rmse_affov()` 和 `ssim_affov()`。

## 参考分数（不做任何处理，即占位实现）

| RFI_Mode | 样本数 | RMSE (K) | SSIM |
|---|---:|---:|---:|
| weak | 5087 | 12.513 | 0.6512 |
| medium | 3236 | 28.184 | 0.3397 |
| strong | 2440 | 141.068 | 0.0453 |
| hybrid | 1355 | 187.514 | 0.1798 |
| very strong | 678 | 847.377 | 0.0013 |
| **ALL** | 12796 | 103.756 | 0.3725 |

## 许可证与数据来源

| 内容 | 许可 |
|---|---|
| 代码（`*.py`） | [MIT License](LICENSE)，© 2026 Yuankai Luo |
| 笔记与文档（`SMOS.ipynb`、`SMOS_en.ipynb`、`README*.md`） | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.zh-hans)，© 2026 Yuankai Luo |
| 数据（`Data/`） | 来源于 ESA SMOS 数据，© ESA。不适用上述许可证，使用需遵守 [ESA 地球观测数据条款](https://earth.esa.int/eogateway/documents/d/earth-online/esa-eo-data-policy)。 |

本项目使用的 SMOS 数据由欧洲航天局（ESA）提供。
