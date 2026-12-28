# fusion-metrics（中文）

[English](README.md) · [Tiếng Việt](README.vi.md)

**图像融合客观评价指标：从 MATLAB 逐行移植，并与原版逐值核对到舍入误差级别。**

作者：**[Vu Viet Anh（武越英）](https://vuvietanh2309.github.io/)**，AI 工程师，越南河内百科大学（HUST）计算机科学硕士在读

[![tests](https://github.com/VuVietAnh2309/fusion-metrics/actions/workflows/test.yml/badge.svg)](https://github.com/VuVietAnh2309/fusion-metrics/actions/workflows/test.yml)
[![PyPI](https://img.shields.io/pypi/v/fusion-metrics?color=3775A9&logo=pypi&logoColor=white)](https://pypi.org/project/fusion-metrics/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24536175.svg)](https://doi.org/10.5281/zenodo.24536175)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10–3.13-3776AB?logo=python&logoColor=white)
![Metrics](https://img.shields.io/badge/metrics-36-8957e5)
![Agreement with MATLAB](https://img.shields.io/badge/agreement_with_MATLAB-%E2%89%A41e--12-2ea043)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VuVietAnh2309/fusion-metrics/blob/main/examples/quickstart.ipynb)

[快速上手](#快速上手) · [在 Colab 中试用](https://colab.research.google.com/github/VuVietAnh2309/fusion-metrics/blob/main/examples/quickstart.ipynb) · [指标](#指标) · [API 文档](docs/API.md) · [命令行](#命令行) · [验证](#验证) · [引用](#引用)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/VuVietAnh2309/fusion-metrics/main/assets/verification-dark.svg">
  <img alt="验证流程：测试图像分别由原版 MATLAB 文件和 Python 移植版打分，两者相差不超过 1e-12" src="https://raw.githubusercontent.com/VuVietAnh2309/fusion-metrics/main/assets/verification.svg">
</picture>

## 为什么需要这个库

图像融合论文通常报告 Q<sup>AB/F</sup>、MI、NCIE、FMI、VIF 等指标，但计算它们的是零散的 MATLAB 脚本和临时改写的 Python
版本，彼此之间悄悄地不一致：灰度转换不同、`conv2(...,'same')` 错位一个像素、直方图中的 `uint8` 饱和、边缘细化规则不同……
结果是同一个方法在不同论文里得到不同的分数。

`fusion-metrics` 提供一个任何人都可以 `pip install` 的参考实现：

- **忠实于 MATLAB。** 每个函数都从一个参考 `.m` 文件逐行移植，保留其函数名、参数顺序和数值上的特殊行为。
- **经过验证，而非假定。** 自检脚本把每个指标与原版 `.m` 文件算出的值逐一比较，一致到舍入误差级别（≤ 1e-12）。它在 CI 中于
  Python 3.10–3.13 上运行。
- **可直接用于基准测试。** 既可以在 Python 中为单张图像打分，也可以用命令行为一个方法的整个文件夹打分并导出 CSV。

## 快速上手

```bash
pip install fusion-metrics
```

```python
import fusion_metrics as fm

A = fm.read_gray("MRI.png")     # MATLAB imread + rgb2gray -> uint8
B = fm.read_gray("PET.png")     # 伪彩色图像会被转换为灰度
F = fm.read_gray("fused.png")

fm.Q_ABF(A, B, F)                       # 单个指标
fm.evaluate(A, B, F, "information")     # 一个预设 -> {"Q_MI": ..., "Q_NCIE": ..., ...}
fm.evaluate(A, B, F)                    # 全部 36 个指标
```

## 指标

完整的 API 参考（每个函数都附有可运行的示例）：[docs/API.md](docs/API.md)。

`Q_X(A, B, F)` 接收两张源图像和融合图像；无参考（no-reference）指标只接收 `F`。
输入为 [0, 255] 范围内的灰度 `uint8` 或 `double` 图像。

大多数指标越高越好，但 **`Q_CE`、`Q_NABF`、`Q_H` 和 `Q_CV` 越低越好**，`Q_SF` 越接近 0 越好。`fm.DIRECTION` 记录了每个
指标的方向，`fm.rank({method: value}, name)` 按某个指标把方法从好到差排序。与其他工具（例如许多融合仓库使用的
`Evaluator.py`）结果不同的原因见 [docs/COMPARING.md](docs/COMPARING.md)。

| 函数 | 指标 | 原始文献 |
|---|---|---|
| `Q_MLI(F)` | 平均局部强度（mean local intensity），[0, 1] | — |
| `Q_En(F)` | 熵（entropy） | Roberts et al., *J. Appl. Remote Sens.* 2008 |
| `SF(F)` | 空间频率（spatial frequency，4 个方向） | Eskicioglu & Fisher, *IEEE TCOM* 1995 |
| `Q_AG(F)` | 平均梯度（average gradient，前向差分，[0, 1]） | — |
| `AG_VIFB(F)` | 平均梯度，VIFB 定义（0–255） | Zhang et al., VIFB, *CVPRW* 2020 |
| `Q_CI(F)` | 对比度指数 = [0, 1] 上的标准差（SD） | Rao, *Int. J. Remote Sens.* 1997 |
| `Q_EI(F)` | 边缘强度（Sobel），√Σ(Sx²+Sy²) / (M·N) | Rajalingam & Priya, *IJESI* 2018 |
| `Q_MI(A,B,F)` | 互信息 MI(A,F) + MI(B,F)，单位为 bit | Qu et al., *Electron. Lett.* 2002 |
| `Q_NMI(A,B,F)` | 归一化互信息（normalized mutual information） | Hossny et al., *Electron. Lett.* 2008 |
| `Q_CE(A,B,F)` | 直方图交叉熵（越低越好） | Bulanon et al., *Biosyst. Eng.* 2009 |
| `Q_NCIE(A,B,F)` | 非线性相关信息熵（nonlinear correlation information entropy） | Wang, Shen & Jin, 2008 |
| `Q_TE(A,B,F)` | 基于 Tsallis 熵的互信息，q = 1.85 | Cvejic et al., *Electron. Lett.* 2006 |
| `Q_TE_Nava(A,B,F)` | Tsallis 熵，q = 0.43137 | Nava et al., *Proc. SPIE* 2007 |
| `Q_FMI(A,B,F)` | 边缘图上的特征互信息（feature mutual information），w = 3 | Haghighat et al., *Comput. Electr. Eng.* 2011 |
| `Q_ABF(A,B,F)` | 基于边缘的 Q<sup>AB/F</sup> | Xydeas & Petrović, *Electron. Lett.* 2000 |
| `Q_NABF(A,B,F)` | 融合伪影 N<sup>AB/F</sup>（修正定义，越低越好） | Shreyamsha Kumar, *SIViP* 2013 |
| `Q_P(A,B,F)` | 相位一致性与矩（三个相关系数之积） | Zhao, Laganière & Liu, *IJICIC* 2007 |
| `Q_M(A,B,F)` | 多尺度边缘保持（Haar，2 层） | Wang & Liu, *ICSP* 2008 |
| `Q_SF(A,B,F)` | 空间频率的相对误差 | Zheng et al., *Inf. Fusion* 2007 |
| `Q_FSIM(A,B,F)` | 特征相似性，(FSIM(A,F) + FSIM(B,F)) / 2 | Zhang et al., *IEEE TIP* 2011 |
| `MS_SSIM(A,B,F)` | SSIM，(SSIM(A,F) + SSIM(B,F)) / 2；文件名虽为 MS_SSIM，实为单尺度 | Wang et al., *IEEE TIP* 2004 |
| `Q_UIQI(A,B,F)` | 通用图像质量指数（UIQI），(UIQI(A,F) + UIQI(B,F)) / 2 | Wang & Bovik, *IEEE SPL* 2002 |
| `Q_S(A,B,F)` | Piella 融合质量指数 Q<sub>S</sub>（`Q_S.m`，sw = 1） | Piella & Heijmans, *ICIP* 2003 |
| `Q_Sw(A,B,F)` | Piella 加权指数 Q<sub>W</sub>（`Q_S.m`，sw = 2） | Piella & Heijmans, *ICIP* 2003 |
| `Q_Se(A,B,F)` | Piella 边缘相关指数 Q<sub>E</sub>（`Q_S.m`，sw = 3，α = 1） | Piella & Heijmans, *ICIP* 2003 |
| `Q_C(A,B,F)` | 协方差加权的 SSIM | Cvejic et al., *Int. J. Signal Process.* 2005 |
| `Q_Y(A,B,F)` | 带冗余区域判别的 SSIM 类指标 | Yang et al., *Inf. Fusion* 2008 |
| `Q_H(A,B,F)` | 1 − 7×7 局部熵特征图上的熵加权 SSIM（**越低越好**） | Hossny, Nahavandi & Creighton, *ICIRA* 2008 |
| `Q_CV(A,B,F)` | CSF 滤波后的区域差异能量（越低越好） | Chen & Varshney, *Inf. Fusion* 2007 |
| `Q_CB(A,B,F)` | 基于 CSF 滤波器的局部对比度保持 | Chen & Blum, *Image Vis. Comput.* 2009 |
| `Q_PSNR(A,B,F)` | PSNR(F,A) 与 PSNR(F,B) 的平均值 | — |
| `Q_CC(A,B,F)` | 平均相关系数 | — |
| `Q_SCD(A,B,F)` | 差异相关之和（sum of the correlations of differences） | Aslantas & Bendes, *AEU* 2015 |
| `VIF_Sheikh(A,B,F)` | VIF(A,F) + VIF(B,F) | Sheikh & Bovik, *IEEE TIP* 2006 |
| `Q_VIFF(A,B,F)` | 面向融合的视觉信息保真度（visual information fidelity for fusion） | Han et al., *Inf. Fusion* 2013 |
| `WLC(A,B,F)` | **实验性。** F 在红外图像最热目标上（默认红外源为 `A`，用 `ir="B"` 切换）相对于其周围 5×5 环带的 Weber 局部对比度 | Wang, Xie & Li, arXiv:2512.15211 (preprint) |

分类方式沿用 Liu et al., *“Objective assessment of multiresolution image fusion algorithms for context
enhancement in night vision”*, IEEE TPAMI 2012。**报告任何指标时，请同时引用该指标的原始论文。**

> [!NOTE]
> 有两对指标看起来相似，但其实是不同的指标：`Q_AG` 与 `AG_VIFB`（差分方式和尺度不同），以及 `Q_VIFF`（Han et al.）与
> `VIF_Sheikh`（Sheikh & Bovik）。请注明你使用的是哪一个。
> `WLC` 是**实验性**指标（`fm.EXPERIMENTAL`）：其论文没有公开代码，因此 `matlab_added/WLC.m` 是为本库编写的参考实现，并列出了
> 论文没有明确的选择（百分位数的计算方法、5×5 方形结构元素、ε = 1e-6）。它的定义可能在次版本（minor）中改变；报告 WLC
> 数值时请注明 fusion-metrics 的版本。
> `Q_CI`（SD）与 `Q_EI` 的尺度不同：`Q_CI` 在 [0, 1] 上计算，`Q_EI` 在输入图像的尺度上计算。
> `Q_UIQI` 遵循 `UIQI.m`，该文件不会把输入转换为 double：对 `uint8` 图像，其内部的乘积会像 MATLAB 一样在 255 处饱和。
> 如需教科书定义的 UIQI，请传入 `float64` 图像。

### 预设

| 预设 | 指标 |
|---|---|
| `image` | `Q_MLI`、`Q_En`、`Q_CI`、`SF`、`AG_VIFB`、`Q_EI` |
| `information` | `Q_MI`、`Q_NMI`、`Q_NCIE`、`Q_TE`、`Q_TE_Nava`、`Q_FMI`、`Q_CE` |
| `feature` | `Q_ABF`、`Q_NABF`、`Q_M`、`Q_SF`、`Q_P`、`Q_FSIM` |
| `structural` | `MS_SSIM`、`Q_UIQI`、`Q_S`、`Q_Sw`、`Q_Se`、`Q_C`、`Q_Y` |
| `perception` | `Q_CV`、`Q_CB` |
| `liu2012` | Liu et al., *TPAMI* 2012 比较的十二个指标：`Q_NMI`、`Q_TE`、`Q_NCIE`、`Q_ABF`、`Q_M`、`Q_SF`、`Q_P`、`Q_S`、`Q_C`、`Q_Y`、`Q_CV`、`Q_CB` |
| `similarity` | `Q_PSNR`、`Q_CC`、`Q_SCD`、`VIF_Sheikh`、`Q_VIFF` |
| `ivif` | `Q_En`（EN）、`Q_CI`（SD）、`SF`、`Q_MI`（MI）、`Q_SCD`（SCD）、`VIF_Sheikh`（VIF）、`Q_ABF`（Qabf）、`MS_SSIM`（SSIM）：大多数红外–可见光融合论文报告的表格（CDDFuse、DDFM 等） |
| `all` | 全部 36 个 |

## 命令行

```bash
# 单张融合图像
fusion-metrics MRI.png PET.png fused.png --preset feature

# 整个方法：按文件名在三个文件夹中配对 -> 逐图像 CSV + mean ± std
fusion-metrics --dirs data/MRI data/PET results/MyMethod --preset all --csv mymethod.csv

# 同上，同时处理 4 张图像（数值完全相同；-j 0 = 每个 CPU 核心一个 worker）
fusion-metrics --dirs data/MRI data/PET results/MyMethod --preset all --csv mymethod.csv -j 4

fusion-metrics --list        # 列出指标和预设
```

比较多个方法：每个方法一个 `--csv` 文件（文件名即方法名）→ 一张表格，包含 mean ± 样本标准差、来自 `DIRECTION` 的 ↑/↓，
最优值加粗。若各 CSV 评估的图像不同，命令会拒绝生成表格。

```bash
fusion-metrics table avg.csv max.csv --metrics Q_En Q_MI Q_ABF -d 3   # markdown（默认），输出如下
fusion-metrics table avg.csv gff.csv mymethod.csv -f latex -o table.tex --metrics Q_ABF Q_MI VIF_Sheikh
```

| Method | Q_En ↑ | Q_MI ↑ | Q_ABF ↑ |
|:--|--:|--:|--:|
| avg | 5.703 ± 0.118 | 2.612 ± 0.214 | 0.380 ± 0.015 |
| max | **6.107 ± 0.092** | **6.591 ± 0.189** | **0.495 ± 0.010** |

`-f csv` 保留完整精度，`--no-std` 只输出均值。格式有误的 CSV 会被拒绝，并指出出错单元格所在的文件、行和列（缺失的分数请写
`nan`）；不是每个文件都有的指标列会被略去，并在 stderr 上给出说明。在 Python 中：`fm.table.compare({method: rows})` 和
`fm.table.render(summary, "latex")`；[`examples/compare_methods.py`](examples/compare_methods.py) 演示了从文件夹到表格的
完整流程。

用 `--metrics Q_ABF Q_MI` 代替 `--preset` 可以只计算所选指标（默认为 `all`）。加上 `--json` 可得到机器可读的输出，
`--reader cv` 则改用 OpenCV 的灰度转换，而不是 MATLAB 的。在 Python 中，
`fm.evaluate_dirs("data/MRI", "data/PET", "results/MyMethod", "all", jobs=4)` 返回同样的逐图像结果。

1.4.0 版本的全部 35 个指标（加入 `WLC` 之前）在 16 张 PET–MRI 切片（256×256，Apple M 系列）上的耗时：1.3.0 为 59 秒 →
串行 49 秒 → **`-j 4` 时 17 秒**。

## PyTorch 批量计算（GPU）

用于训练中的验证循环：`ivif` 预设的 8 个指标（EN、SD、SF、MI、SCD、VIF、Qabf、SSIM）另有 PyTorch 批量版本。它们接收任意
设备上形状为 `(N, H, W)` 或 `(N, 1, H, W)` 的张量，并为每张图像返回一个值。

```bash
pip install "fusion-metrics[torch]"
```

```python
from fusion_metrics.torch import evaluate

scores = evaluate(A, B, F)          # dict：指标名 -> 形状为 (N,) 的张量
scores["Q_ABF"].mean()
```

- **与 NumPy 版本数值一致。** 在 float64（CPU 和 CUDA 上的默认精度）下，每个值都与 `fusion_metrics` 一致到舍入误差；
  `tests/test_torch.py` 在七个 MATLAB/Octave 参考用例上检查全部 8 个指标。在 float32 下（`dtype=torch.float32`；Apple MPS
  不支持 float64，因此总是 float32），数值相差约 1e-5。
- **更快。** 16 对 480×640 的红外–可见光图像、全部 8 个指标（Apple M 系列）：NumPy 23.8 秒，PyTorch CPU 2.4 秒，Mac GPU
  （MPS，float32）0.46 秒。
- **用于评估，而非损失函数。** 直方图（EN、MI）和 Qabf 的分支规则不可微，因此这些函数在 `torch.no_grad()` 下运行。
- 计算 MI 时请传入原始的 `uint8` 张量：与 `fm.Q_MI` 一样，它遵循 MATLAB 的饱和 `uint8` 运算。

各函数的完整说明见 [docs/API.md](docs/API.md#pytorch-fusion_metricstorch)。

## 会改变数值的约定

- **灰度转换。** `read_gray` 复现 MATLAB `imread` + `rgb2gray`（0.298936、0.587043、0.114021，并四舍五入），要与 MATLAB
  一致请使用它。`read_gray_cv` 使用 OpenCV 的 0.299 / 0.587 / 0.114，这在 Python 代码中很常见。直接用
  `cv2.imread(path, 0)` 读取又会得到另一种结果。
- **这些影响有多大？** 尺度不一致的影响最大（只有 F 在 [0, 1] 时，Q<sup>AB/F</sup> 从 0.40 变为 0.0004）；灰度转换几乎没有
  影响（在伪彩色图像上约 0.1% 的像素相差一个灰度级）。详见（英文）：
  [Why your image-fusion metrics don't match the paper](https://vuvietanh2309.github.io/blog/fusion-metrics-mismatch/)。
  当图像看起来被归一化到 [0, 1]（max ≤ 1）时，`evaluate()` 会发出 `ScaleMismatchWarning`；可用 `check=False` 关闭，或自行
  调用 `fm.check_range(A, B, F)`。
- **黑色背景上不出现 NaN。** 原版 `metricYang.m` / `metricCvejic.m`（`Q_Y`、`Q_C`）在两张源图像都局部平坦的地方计算 0 / 0，
  在真实医学切片（黑色背景）上会使整个分数变成 NaN：在我们检查的 304 组 PET/SPECT/CT–MRI 三元组中有 280 组如此。本移植版
  对这些窗口做了保护（精确计算），在全部 304 组上都返回有限值；`tests/test_nan.py` 确保每个指标在黑色背景图像上都是有限值。
  与 MATLAB 一样，当某张图像**完全恒定**时仍可能出现 NaN（此时相关类指标没有定义），`evaluate()` 会发出
  `ConstantImageWarning`；如果输入本身已含 NaN / Inf，它会抛出 `ValueError`。
- **数据类型影响 `Q_MI`。** 对 `uint8` 输入，MATLAB 会把 `255 + 1` 饱和为 255，使最高灰度级并入前一个直方图区间。本移植版
  根据数组的 dtype 复现这一点，因此请以 `uint8` 读取图像。
- **`Q_S`、`Q_Sw`、`Q_Se` 来自同一个 `.m` 文件。** `Q_S.m` 即 `metricPeilla(A, B, F, sw)`；本移植版提供
  `Q_S(A, B, F, sw=1)`，并为方便起见提供 `Q_Sw`（sw = 2）和 `Q_Se`（sw = 3）。
- **`Q_CV` 在 MATLAB 中是复数。** 其 CSF 滤波器在偶数频率网格上不满足 Hermite 对称，因此 `.m` 文件返回一个虚部为舍入误差
  （~1e-14）的复数；本移植版返回实部。
- **数据类型影响 `Q_UIQI`。** `UIQI.m` 不会把输入转换为 double，因此对 `uint8` 图像，其中的平方和乘积在 MATLAB 中都是
  `uint8`（四舍五入并在 255 处饱和）。本移植版根据数组的 dtype 复现这一点；如需教科书定义的 UIQI，请传入 `float64` 图像。
- **`Q_FMI` 的边缘图。** MATLAB 的 `edge()` 在编译好的 mex 文件中细化边缘。本移植版复现了它的规则（非极大值抑制，对左/上
  邻居用 `<=`，对右/下邻居用 `<`），结果与 MATLAB 中计算的值一致。
- **求和顺序。** `Q_FMI` 依据精确的零值判断进行分支，因此其求和按 MATLAB 从左到右的顺序进行；NumPy 的成对求和（pairwise
  summation）会使结果偏差达 5e-3。

## 验证

```bash
python verify/selftest.py        # 不到一分钟，输出 "ALL OK"；无需 MATLAB/Octave
```

自检脚本对 7 个固定随机种子的合成用例打分，这些用例覆盖每条代码路径：结构化图像、噪声、0/255 饱和、窄范围 [0, 40]、
{0, 1} 图像、奇数尺寸 255×257 以及 512×512；然后把 Python 的值与原版 `.m` 文件在 GNU Octave 中算出的值进行比较：

- **所有检查都一致。** 36 个指标（实验性的 `WLC` 与其自身的参考 `matlab_added/WLC.m` 比较，红外源图像分别作为 `A` 和 `B`；
  `Q_FMI` 在保存的边缘图上比较），以及 `float64` 和 [0, 1] 输入下的 `Q_UIQI` 和 `Q_CE`，相对误差 ≤ 2.1e-12（大多数
  ≈ 1e-15；最大的是 `Q_H`，它随 NumPy/SciPy 的构建版本略有变化）；`edge_sobel` 逐像素复现保存的边缘图。
- **四个病态（ill-conditioned）检查使用较宽的容差**，每一个都在 `verify/selftest.py` 的 `RELAXED` 中说明了理由：`Q_CB`
  在饱和、窄范围和 {0, 1} 用例上（FFT 舍入误差，见下文），以及 `Q_VIFF` 在饱和用例上（那里的局部方差是恰好落在 `.m` 文件
  1e-10 阈值处的舍入误差；在真实图像上 `Q_VIFF` 一致到 1e-14）。

在公开的 Harvard Whole Brain Atlas 中 194 个真实 PET/SPECT–MRI 用例上的交叉检查得出相同的结论：在相同的像素数组上，每个
指标与 `.m` 文件的差异都在 7e-12 以内（`Q_H` 在 7e-9 以内），只有下面记录的两个例外。

**有三个指标在其参考文件中本身就是数值病态的**（与本移植无关）：

- **`Q_C` 和 `Q_Y`** 使用 C₁ = C₂ = 2e-16 的 SSIM。在图像于 7×7 窗口内恒定且非零的地方（例如饱和区域），局部方差在精确运算
  中为 0，但在 `filter2` 中是舍入误差（±1e-11），`.m` 文件在那里的结果取决于求和顺序：MATLAB、Octave 和 NumPy 给出不同的值
  （某个窗口在 Octave 中为 0.67，在 NumPy 中为 1.5e5，精确值为 0.9986）。本移植版用精确运算计算这些窗口；参考值来自一份
  仅用于验证、采用相同规则的 `.m` 文件副本（`verify/octave_exactflat/`）。在 42 个没有非零平坦窗口的真实用例上，原版 `.m`
  与该副本完全一致；在其余 152 个用例上，原版 `.m` 与精确值相差最多约 1e-2。
- **`Q_CB`** 对一张经 CSF 带通滤波的图像取两个高斯滤波版本相除；在分母穿过零的地方，这个比值会把 FFT 舍入误差（~1e-16）
  放大到约 1e13 倍。给定 Octave 自己的 FFT 输出时，本移植版与 Octave 一致到 1e-15；但各库使用各自的 FFT 时，真实图像上的
  总分相差的中位数为 2e-5（最大 5e-3）：MATLAB、Octave 和 NumPy 在这个指标上无法一致到更多位数。

**`Q_H` 是一个差异度量（越低越好）。** Liu 的 `metricHossny.m` 是 Hossny 等人指标唯一已知的实现，但无法运行，因此 `Q_H.m`
根据论文重建了该指标。在该文件中，`E = p .* SSIM(...)` 用特征重要性对一个*相似度*加权，因此返回的 `mean(1 − E)` 随 F 偏离
源图像而增大：相同的图像得到较小的值（≈ mean(1 − p)），不相关的图像接近 1。本移植版保持参考输出不变，并注明其方向；`Q_H`
不在 `structural` 预设中，因为该预设的其他成员都是越高越好。

<details>
<summary><b>重新生成参考值（需要 GNU Octave）</b></summary>

```bash
conda create -p ./octave -c conda-forge octave octave-image octave-signal
cd verify
python make_reference_cases.py && octave-cli run_reference.m \
  && python selftest.py --export && python selftest.py
```

`verify/octave_shims/` 提供 `dwt2`（Haar，MATLAB 默认的 `'sym'` 模式；Octave 没有 Wavelet Toolbox）、采用 MATLAB 边界约定的
`imgradientxy`、`blkproc`（已从 Octave 的 image 包中移除）和 `freqspace`（Octave 未实现）。它们只在 Octave 中运行 `.m` 文件
时使用。

</details>

## 仓库结构

```
fusion-metrics/
├── fusion_metrics/      # Python 包（CLI 在 cli.py，对比表在 table.py，PyTorch 在 torch.py）
├── matlab/              # 参考 .m 实现
├── matlab_added/        # AG_VIFB、VIF_Sheikh 和 WLC 的 MATLAB 参考
├── verify/              # 自检脚本、参考用例与参考值、Octave 脚本和 shim
├── tests/               # pytest 测试集，在 CI 中运行
├── docs/                # API 参考（API.md，由 make_api.py 生成）和 COMPARING.md
├── examples/            # Colab 快速上手、score_images.py（单张图像）、compare_methods.py（对比表）
└── assets/              # README 插图
```

## 路线图

`matlab/` 和 `matlab_added/` 中的每个参考 `.m` 文件都已移植：共 36 个指标，包括实验性的 `WLC`（路线图 issue #1–#15 已关闭）。
接下来：

- 欢迎贡献新指标，只要它有参考实现；移植版通过与其 `.m` 文件对比的自检后即可被接受（见 [CONTRIBUTING.md](CONTRIBUTING.md)）。

## 引用

如果 `fusion-metrics` 对你的工作有帮助，请引用它（GitHub 的 **“Cite this repository”** 按钮给出相同的条目），**并**引用你所
报告的每个指标的原始论文：

```bibtex
@software{vu2026fusionmetrics,
  author  = {Vu, Viet Anh},
  title   = {fusion-metrics: MATLAB-faithful objective quality metrics for image fusion},
  year    = {2026},
  version = {1.6.1},
  doi     = {10.5281/zenodo.24536175},
  url     = {https://github.com/VuVietAnh2309/fusion-metrics}
}
```

## 作者

**Vu Viet Anh（武越英）**：Python 包、命令行和验证套件的作者与维护者。<br/>
邮箱：[vietanhresearcher@gmail.com](mailto:vietanhresearcher@gmail.com) · ORCID：[0009-0006-6977-5922](https://orcid.org/0009-0006-6977-5922) · 网站：[vuvietanh2309.github.io](https://vuvietanh2309.github.io/) · GitHub：[@VuVietAnh2309](https://github.com/VuVietAnh2309)

## 许可证

本包采用 MIT 许可证。`Q_FSIM`、`Q_VIFF` 和 `VIF_Sheikh` 译自第三方代码，仍遵循原作者的条款（仅限教育与科研用途），详见
[NOTICE](NOTICE)。参考 `.m` 文件保留其原始版权声明。

`matlab/` 中的 `.m` 文件是用于验证的参考实现；来自已发表工具箱的文件保留其原始文件头。

问题：[Discussions](https://github.com/VuVietAnh2309/fusion-metrics/discussions) · 错误报告与新指标移植：
[Issues](https://github.com/VuVietAnh2309/fusion-metrics/issues)（可以用中文；如果某个值与 MATLAB 不一致，请附上图像和
MATLAB 的结果）· 贡献指南：[CONTRIBUTING.md](CONTRIBUTING.md)。
