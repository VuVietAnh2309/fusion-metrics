# fusion-metrics (Tiếng Việt)

[English](README.md) · [中文](README.zh.md)

**Bộ chỉ số đánh giá chất lượng dung hợp ảnh (image fusion), dịch từng dòng từ MATLAB và kiểm chứng khớp đến sai số làm tròn.**

Tác giả: **[Vũ Việt Anh](https://vuvietanh2309.github.io/)**, AI Engineer, học viên Thạc sĩ Khoa học Máy tính, Đại học Bách khoa Hà Nội (HUST)

[![tests](https://github.com/VuVietAnh2309/fusion-metrics/actions/workflows/test.yml/badge.svg)](https://github.com/VuVietAnh2309/fusion-metrics/actions/workflows/test.yml)
[![PyPI](https://img.shields.io/pypi/v/fusion-metrics?color=3775A9&logo=pypi&logoColor=white)](https://pypi.org/project/fusion-metrics/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24536175.svg)](https://doi.org/10.5281/zenodo.24536175)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10–3.13-3776AB?logo=python&logoColor=white)
![Metrics](https://img.shields.io/badge/metrics-36-8957e5)
![Agreement with MATLAB](https://img.shields.io/badge/agreement_with_MATLAB-%E2%89%A41e--12-2ea043)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VuVietAnh2309/fusion-metrics/blob/main/examples/quickstart.ipynb)

[Bắt đầu nhanh](#bắt-đầu-nhanh) · [Chạy thử trên Colab](https://colab.research.google.com/github/VuVietAnh2309/fusion-metrics/blob/main/examples/quickstart.ipynb) · [Metric](#các-metric) · [Tài liệu API](docs/API.md) · [CLI](#dòng-lệnh-cli) · [Kiểm chứng](#kiểm-chứng) · [Trích dẫn](#trích-dẫn)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/VuVietAnh2309/fusion-metrics/main/assets/verification-dark.svg">
  <img alt="Quy trình kiểm chứng: các ảnh thử được chấm bằng file MATLAB gốc và bằng bản port Python; hai bên khớp nhau trong phạm vi 1e-12" src="https://raw.githubusercontent.com/VuVietAnh2309/fusion-metrics/main/assets/verification.svg">
</picture>

## Vì sao cần thư viện này

Các bài báo về image fusion thường báo cáo Q<sup>AB/F</sup>, MI, NCIE, FMI, VIF… nhưng mỗi nhóm tính bằng một bộ script
MATLAB hoặc một bản Python tự viết, và các bản này lệch nhau mà không ai để ý. Nguyên nhân thường là hệ số đổi ảnh xám
khác nhau, `conv2(...,'same')` lệch một pixel, `uint8` bị bão hoà trong histogram, hay quy tắc làm mảnh cạnh khác nhau.
Kết quả là cùng một phương pháp nhưng mỗi bài ra một số.

`fusion-metrics` cung cấp **một bản cài đặt chuẩn** mà ai cũng `pip install` được:

- **Trung thành với MATLAB.** Mỗi hàm dịch từng dòng từ một file `.m` tham chiếu, giữ nguyên tên hàm, thứ tự tham số và
  các chi tiết số học.
- **Đã kiểm chứng.** Self-test so từng giá trị với kết quả của chính file `.m`; độ lệch ≤ 1e-12. Test chạy tự động trên
  Python 3.10–3.13.
- **Dùng được ngay cho benchmark.** Gọi từ Python cho một ảnh, hoặc chấm cả thư mục kết quả của một phương pháp bằng dòng
  lệnh và xuất CSV.

## Bắt đầu nhanh

```bash
pip install fusion-metrics
```

```python
import fusion_metrics as fm

A = fm.read_gray("MRI.png")     # giống MATLAB imread + rgb2gray -> uint8
B = fm.read_gray("PET.png")     # ảnh màu giả (pseudo-colour) cũng được đổi sang ảnh xám
F = fm.read_gray("fused.png")

fm.Q_ABF(A, B, F)                       # một metric
fm.evaluate(A, B, F, "information")     # một preset -> {"Q_MI": ..., "Q_NCIE": ..., ...}
fm.evaluate(A, B, F)                    # cả 36 metric
```

## Các metric

Tài liệu API đầy đủ nằm ở [docs/API.md](docs/API.md), và mỗi hàm trong đó có một ví dụ chạy thật.

`Q_X(A, B, F)` nhận hai ảnh nguồn và ảnh đã dung hợp; các metric không tham chiếu (no-reference) chỉ nhận `F`.
Ảnh đầu vào là ảnh xám `uint8` hoặc `double` trong [0, 255].

Đa số metric cao là tốt, nhưng **`Q_CE`, `Q_NABF`, `Q_H`, `Q_CV` thấp mới tốt**, còn `Q_SF` tốt nhất khi gần 0.
`fm.DIRECTION` ghi chiều tốt của từng metric; `fm.rank({method: value}, name)` xếp các phương pháp từ tốt đến kém
theo một metric. Nếu số của bạn khác với bộ chấm khác (ví dụ `Evaluator.py` mà nhiều repo fusion dùng),
[docs/COMPARING.md](docs/COMPARING.md) giải thích lý do.

| Hàm | Metric | Tài liệu gốc |
|---|---|---|
| `Q_MLI(F)` | Cường độ trung bình cục bộ (mean local intensity), [0, 1] | — |
| `Q_En(F)` | Entropy | Roberts et al., *J. Appl. Remote Sens.* 2008 |
| `SF(F)` | Spatial frequency (4 hướng) | Eskicioglu & Fisher, *IEEE TCOM* 1995 |
| `Q_AG(F)` | Average gradient (sai phân tiến, thang [0, 1]) | — |
| `AG_VIFB(F)` | Average gradient theo định nghĩa của VIFB (thang 0–255) | Zhang et al., VIFB, *CVPRW* 2020 |
| `Q_CI(F)` | Contrast index = độ lệch chuẩn (SD) trên [0, 1] | Rao, *Int. J. Remote Sens.* 1997 |
| `Q_EI(F)` | Edge intensity (Sobel), √Σ(Sx²+Sy²) / (M·N) | Rajalingam & Priya, *IJESI* 2018 |
| `Q_MI(A,B,F)` | Mutual information MI(A,F) + MI(B,F), đơn vị bit | Qu et al., *Electron. Lett.* 2002 |
| `Q_NMI(A,B,F)` | Normalized mutual information | Hossny et al., *Electron. Lett.* 2008 |
| `Q_CE(A,B,F)` | Cross entropy giữa các histogram (thấp hơn = tốt hơn) | Bulanon et al., *Biosyst. Eng.* 2009 |
| `Q_NCIE(A,B,F)` | Nonlinear correlation information entropy | Wang, Shen & Jin, 2008 |
| `Q_TE(A,B,F)` | Mutual information dựa trên Tsallis entropy, q = 1.85 | Cvejic et al., *Electron. Lett.* 2006 |
| `Q_TE_Nava(A,B,F)` | Tsallis entropy, q = 0.43137 | Nava et al., *Proc. SPIE* 2007 |
| `Q_FMI(A,B,F)` | Feature mutual information trên bản đồ cạnh, w = 3 | Haghighat et al., *Comput. Electr. Eng.* 2011 |
| `Q_ABF(A,B,F)` | Q<sup>AB/F</sup> dựa trên cạnh | Xydeas & Petrović, *Electron. Lett.* 2000 |
| `Q_NABF(A,B,F)` | Fusion artifacts N<sup>AB/F</sup> (định nghĩa sửa đổi, thấp hơn = tốt hơn) | Shreyamsha Kumar, *SIViP* 2013 |
| `Q_P(A,B,F)` | Phase congruency và moment (tích của ba hệ số tương quan) | Zhao, Laganière & Liu, *IJICIC* 2007 |
| `Q_M(A,B,F)` | Bảo toàn cạnh đa thang (Haar, 2 mức) | Wang & Liu, *ICSP* 2008 |
| `Q_SF(A,B,F)` | Sai số tương đối của spatial frequency | Zheng et al., *Inf. Fusion* 2007 |
| `Q_FSIM(A,B,F)` | Feature similarity, (FSIM(A,F) + FSIM(B,F)) / 2 | Zhang et al., *IEEE TIP* 2011 |
| `MS_SSIM(A,B,F)` | SSIM, (SSIM(A,F) + SSIM(B,F)) / 2 — chỉ một thang, dù tên file là MS_SSIM | Wang et al., *IEEE TIP* 2004 |
| `Q_UIQI(A,B,F)` | Universal image quality index, (UIQI(A,F) + UIQI(B,F)) / 2 | Wang & Bovik, *IEEE SPL* 2002 |
| `Q_S(A,B,F)` | Chỉ số chất lượng dung hợp Q<sub>S</sub> của Piella (`Q_S.m`, sw = 1) | Piella & Heijmans, *ICIP* 2003 |
| `Q_Sw(A,B,F)` | Chỉ số có trọng số Q<sub>W</sub> của Piella (`Q_S.m`, sw = 2) | Piella & Heijmans, *ICIP* 2003 |
| `Q_Se(A,B,F)` | Chỉ số phụ thuộc cạnh Q<sub>E</sub> của Piella (`Q_S.m`, sw = 3, α = 1) | Piella & Heijmans, *ICIP* 2003 |
| `Q_C(A,B,F)` | SSIM có trọng số theo hiệp phương sai (covariance) | Cvejic et al., *Int. J. Signal Process.* 2005 |
| `Q_Y(A,B,F)` | Metric dựa trên SSIM, có phép kiểm tra vùng dư thừa (redundancy) | Yang et al., *Inf. Fusion* 2008 |
| `Q_H(A,B,F)` | 1 − SSIM có trọng số entropy trên bản đồ đặc trưng entropy cục bộ 7×7 (**thấp hơn = tốt hơn**) | Hossny, Nahavandi & Creighton, *ICIRA* 2008 |
| `Q_CV(A,B,F)` | Năng lượng sai khác theo vùng sau bộ lọc CSF (thấp hơn = tốt hơn) | Chen & Varshney, *Inf. Fusion* 2007 |
| `Q_CB(A,B,F)` | Bảo toàn tương phản cục bộ với bộ lọc CSF | Chen & Blum, *Image Vis. Comput.* 2009 |
| `Q_PSNR(A,B,F)` | Trung bình của PSNR(F,A) và PSNR(F,B) | — |
| `Q_CC(A,B,F)` | Hệ số tương quan trung bình | — |
| `Q_SCD(A,B,F)` | Sum of the correlations of differences | Aslantas & Bendes, *AEU* 2015 |
| `VIF_Sheikh(A,B,F)` | VIF(A,F) + VIF(B,F) | Sheikh & Bovik, *IEEE TIP* 2006 |
| `Q_VIFF(A,B,F)` | Visual information fidelity for fusion | Han et al., *Inf. Fusion* 2013 |
| `WLC(A,B,F)` | **Thử nghiệm.** Tương phản cục bộ Weber của F trên các mục tiêu nóng nhất trong ảnh hồng ngoại (mặc định là nguồn `A`, đổi bằng `ir="B"`) so với vành 5×5 bao quanh chúng | Wang, Xie & Li, arXiv:2512.15211 (preprint) |

Cách phân nhóm này dựa theo Liu et al., *“Objective assessment of multiresolution image fusion algorithms for context
enhancement in night vision”*, IEEE TPAMI 2012. **Khi báo cáo metric nào, hãy trích dẫn bài báo gốc của metric đó.**

> [!NOTE]
> Hai cặp metric trông giống nhau nhưng là hai metric khác nhau: `Q_AG` khác `AG_VIFB` (khác cách lấy sai phân và thang
> đo), và `Q_VIFF` (Han et al.) khác `VIF_Sheikh` (Sheikh & Bovik). Khi báo cáo, hãy ghi rõ bạn dùng metric nào.
> `WLC` là metric **thử nghiệm** (`fm.EXPERIMENTAL`): bài báo không công bố code, nên file tham chiếu `matlab_added/WLC.m`
> do thư viện tự viết và ghi rõ các lựa chọn mà bài báo bỏ ngỏ (cách tính percentile, phần tử cấu trúc vuông 5×5,
> ε = 1e-6). Định nghĩa của nó có thể thay đổi ở một bản minor; khi báo cáo WLC, hãy ghi kèm phiên bản fusion-metrics.
> `Q_CI` (SD) và `Q_EI` dùng thang đo khác nhau: `Q_CI` tính trên [0, 1], còn `Q_EI` tính trên thang của ảnh đầu vào.
> `Q_UIQI` theo đúng `UIQI.m`, file này không đổi ảnh sang double: với ảnh `uint8`, các tích bên trong bị bão hoà ở 255
> giống hệt MATLAB. Muốn có UIQI theo định nghĩa gốc thì hãy truyền ảnh `float64`.

### Preset

| Preset | Metric |
|---|---|
| `image` | `Q_MLI`, `Q_En`, `Q_CI`, `SF`, `AG_VIFB`, `Q_EI` |
| `information` | `Q_MI`, `Q_NMI`, `Q_NCIE`, `Q_TE`, `Q_TE_Nava`, `Q_FMI`, `Q_CE` |
| `feature` | `Q_ABF`, `Q_NABF`, `Q_M`, `Q_SF`, `Q_P`, `Q_FSIM` |
| `structural` | `MS_SSIM`, `Q_UIQI`, `Q_S`, `Q_Sw`, `Q_Se`, `Q_C`, `Q_Y` |
| `perception` | `Q_CV`, `Q_CB` |
| `liu2012` | mười hai metric mà Liu et al. so sánh trong *TPAMI* 2012: `Q_NMI`, `Q_TE`, `Q_NCIE`, `Q_ABF`, `Q_M`, `Q_SF`, `Q_P`, `Q_S`, `Q_C`, `Q_Y`, `Q_CV`, `Q_CB` |
| `similarity` | `Q_PSNR`, `Q_CC`, `Q_SCD`, `VIF_Sheikh`, `Q_VIFF` |
| `ivif` | `Q_En` (EN), `Q_CI` (SD), `SF`, `Q_MI` (MI), `Q_SCD` (SCD), `VIF_Sheikh` (VIF), `Q_ABF` (Qabf), `MS_SSIM` (SSIM): bảng mà phần lớn bài báo dung hợp ảnh hồng ngoại–khả kiến báo cáo (CDDFuse, DDFM, …) |
| `all` | cả 36 metric |

## Dòng lệnh (CLI)

```bash
# một ảnh đã dung hợp
fusion-metrics MRI.png PET.png fused.png --preset feature

# cả một phương pháp: ghép các file cùng tên trong ba thư mục -> CSV từng ảnh + mean ± std
fusion-metrics --dirs data/MRI data/PET results/MyMethod --preset all --csv mymethod.csv

# như trên, chấm 4 ảnh cùng lúc (số liệu giống hệt; -j 0 = mỗi lõi CPU một worker)
fusion-metrics --dirs data/MRI data/PET results/MyMethod --preset all --csv mymethod.csv -j 4

fusion-metrics --list        # liệt kê metric và preset
```

So sánh các phương pháp: lệnh `table` nhận mỗi phương pháp một file `--csv` (tên file là tên phương pháp) và in ra một
bảng với mean ± std mẫu, ↑/↓ lấy từ `DIRECTION` và giá trị tốt nhất in đậm. Lệnh từ chối các CSV chấm trên bộ ảnh khác
nhau.

```bash
fusion-metrics table avg.csv max.csv --metrics Q_En Q_MI Q_ABF -d 3   # markdown (mặc định), kết quả ở dưới
fusion-metrics table avg.csv gff.csv mymethod.csv -f latex -o table.tex --metrics Q_ABF Q_MI VIF_Sheikh
```

| Method | Q_En ↑ | Q_MI ↑ | Q_ABF ↑ |
|:--|--:|--:|--:|
| avg | 5.703 ± 0.118 | 2.612 ± 0.214 | 0.380 ± 0.015 |
| max | **6.107 ± 0.092** | **6.591 ± 0.189** | **0.495 ± 0.010** |

`-f csv` giữ đủ độ chính xác, còn `--no-std` chỉ in mean. Với CSV hỏng, lệnh báo rõ file, dòng và cột của ô lỗi (ô thiếu
điểm thì hãy ghi `nan`); các cột metric không có trong mọi file sẽ bị bỏ qua, kèm một dòng ghi chú trên stderr. Từ Python,
bạn dùng `fm.table.compare({method: rows})` và `fm.table.render(summary, "latex")`;
[`examples/compare_methods.py`](examples/compare_methods.py) chạy trọn quy trình, từ thư mục ảnh đến bảng.

Dùng `--metrics Q_ABF Q_MI` thay cho `--preset` để chấm các metric tự chọn (mặc định là `all`). Thêm `--json` để có đầu
ra cho máy đọc, hoặc `--reader cv` để đổi ảnh xám theo OpenCV thay vì theo MATLAB. Từ Python,
`fm.evaluate_dirs("data/MRI", "data/PET", "results/MyMethod", "all", jobs=4)` trả về đúng các dòng theo từng ảnh như trên.

Thời gian chấm đủ 35 metric của bản 1.4.0 (trước khi có `WLC`) trên 16 lát cắt PET–MRI (256×256, Apple M-series) giảm
từ 59 s ở bản 1.3.0 xuống 49 s khi chạy tuần tự, và còn **17 s với `-j 4`**.

## Tính theo batch bằng PyTorch (GPU)

Tám metric của preset `ivif` (EN, SD, SF, MI, SCD, VIF, Qabf, SSIM) có thêm bản PyTorch tính cả batch một lúc, dùng
trong vòng validation khi train. Các hàm này nhận tensor `(N, H, W)` hoặc `(N, 1, H, W)` trên thiết bị bất kỳ và trả về
một giá trị cho mỗi ảnh.

```bash
pip install "fusion-metrics[torch]"
```

```python
from fusion_metrics.torch import evaluate

scores = evaluate(A, B, F)          # dict: tên -> tensor có shape (N,)
scores["Q_ABF"].mean()
```

- **Cùng số với bản NumPy.** Ở float64 (mặc định trên CPU và CUDA), mọi giá trị khớp `fusion_metrics` tới sai số làm
  tròn; `tests/test_torch.py` kiểm tra cả tám metric trên bảy trường hợp tham chiếu MATLAB/Octave. Ở float32
  (`dtype=torch.float32`, và luôn là float32 trên Apple MPS vì MPS không có float64), giá trị lệch khoảng 1e-5.
- **Nhanh hơn.** Với 16 cặp ảnh hồng ngoại–khả kiến 480×640 và đủ tám metric (Apple M-series), NumPy mất 23.8 s, PyTorch
  trên CPU mất 2.4 s, còn trên GPU của Mac (MPS, float32) chỉ mất 0.46 s.
- **Dùng để đánh giá, không phải hàm loss.** Histogram (EN, MI) và các nhánh điều kiện của Qabf không lấy đạo hàm được,
  nên các hàm chạy trong `torch.no_grad()`.
- Hãy truyền tensor `uint8` gốc cho MI: giống `fm.Q_MI`, hàm này theo đúng phép tính `uint8` bão hoà của MATLAB.

Mô tả đầy đủ từng hàm có trong [docs/API.md](docs/API.md#pytorch-fusion_metricstorch).

## Các quy ước làm thay đổi kết quả

- **Đổi ảnh xám.** `read_gray` tái hiện MATLAB `imread` + `rgb2gray` (0.298936, 0.587043, 0.114021, có làm tròn); hãy
  dùng hàm này để ra đúng số của MATLAB. `read_gray_cv` dùng hệ số 0.299 / 0.587 / 0.114 của OpenCV, vốn phổ biến trong
  code Python. Đọc trực tiếp bằng `cv2.imread(path, 0)` lại cho một kết quả khác nữa.
- **Các khác biệt này lớn đến đâu?** Lệch thang đo gây chênh lệch lớn nhất (Q<sup>AB/F</sup> từ 0.40 còn 0.0004 khi chỉ
  riêng F nằm trong [0, 1]); khác biệt do đổi ảnh xám thì rất nhỏ (lệch một mức xám trên khoảng 0.1% số pixel của một ảnh
  màu giả). Phân tích chi tiết (tiếng Anh):
  [Why your image-fusion metrics don't match the paper](https://vuvietanh2309.github.io/blog/fusion-metrics-mismatch/).
  `evaluate()` phát `ScaleMismatchWarning` khi có ảnh trông như đã chuẩn hoá về [0, 1] (max ≤ 1); bạn có thể tắt cảnh báo
  bằng `check=False`, hoặc tự gọi `fm.check_range(A, B, F)`.
- **Không ra NaN trên nền đen.** Các file gốc `metricYang.m` / `metricCvejic.m` (`Q_Y`, `Q_C`) chia 0 / 0 ở mọi chỗ cả hai
  ảnh nguồn đều phẳng cục bộ. Trên lát cắt y tế thật (nền đen), lỗi này làm cả điểm số thành NaN: 280 trên 304 bộ ba
  PET/SPECT/CT–MRI trong lần kiểm tra của chúng tôi. Bản port xử lý riêng các cửa sổ đó (tính chính xác) và trả về giá trị
  hữu hạn cho cả 304 bộ; `tests/test_nan.py` giữ cho mọi metric hữu hạn trên ảnh nền đen. NaN vẫn có thể xuất hiện, giống
  MATLAB, khi một ảnh **hoàn toàn không đổi** (các metric dạng tương quan khi đó không xác định); lúc đó `evaluate()` phát
  `ConstantImageWarning`. Nếu ảnh đầu vào đã chứa NaN / Inf, `evaluate()` báo lỗi `ValueError`.
- **Kiểu dữ liệu ảnh hưởng đến `Q_MI`.** Với đầu vào `uint8`, MATLAB bão hoà `255 + 1` thành 255, làm mức xám cao nhất
  gộp vào bin histogram liền trước. Bản port tái hiện điều này dựa trên dtype của mảng, nên hãy đọc ảnh dưới dạng `uint8`.
- **`Q_S`, `Q_Sw`, `Q_Se` là một file `.m`.** `Q_S.m` là `metricPeilla(A, B, F, sw)`; bản port cung cấp
  `Q_S(A, B, F, sw=1)` cùng `Q_Sw` (sw = 2) và `Q_Se` (sw = 3) cho tiện.
- **`Q_CV` là số phức trong MATLAB.** Bộ lọc CSF của nó không đối xứng Hermite trên lưới tần số chẵn, nên file `.m` trả về
  số phức có phần ảo cỡ sai số làm tròn (~1e-14); bản port trả về phần thực.
- **Kiểu dữ liệu ảnh hưởng đến `Q_UIQI`.** `UIQI.m` không đổi ảnh sang double, nên với ảnh `uint8` các phép bình phương và
  phép nhân bên trong là `uint8` trong MATLAB (bị làm tròn và bão hoà ở 255). Bản port tái hiện điều này dựa trên dtype
  của mảng; muốn có UIQI theo định nghĩa gốc thì hãy truyền ảnh `float64`.
- **Bản đồ cạnh cho `Q_FMI`.** Hàm `edge()` của MATLAB làm mảnh cạnh bên trong một file mex đã biên dịch. Bản port tái
  hiện quy tắc của nó (non-maximum suppression với `<=` về phía láng giềng trái/trên và `<` về phía láng giềng phải/dưới),
  và kết quả khớp với giá trị tính trong MATLAB.
- **Thứ tự cộng.** `Q_FMI` rẽ nhánh theo các phép so sánh bằng 0 tuyệt đối, nên các tổng của nó cộng từ trái sang phải
  như MATLAB; phép cộng từng cặp (pairwise summation) của NumPy sẽ làm kết quả lệch tới 5e-3.

## Kiểm chứng

```bash
python verify/selftest.py        # chưa tới một phút, in "ALL OK"; không cần MATLAB/Octave
```

Self-test chấm 7 trường hợp tổng hợp có seed cố định, được chọn để đi qua mọi nhánh code: ảnh có cấu trúc, nhiễu, bão hoà
0/255, dải hẹp [0, 40], ảnh {0, 1}, kích thước lẻ 255×257 và 512×512. Sau đó nó so giá trị Python với giá trị do chính
các file `.m` gốc tính trong GNU Octave:

- **Mọi phép kiểm tra đều khớp.** Cả 36 metric (`WLC` thử nghiệm được so với tham chiếu riêng `matlab_added/WLC.m`, với
  ảnh hồng ngoại là `A` và là `B`; `Q_FMI` được so trên bản đồ cạnh đã lưu), cộng thêm `Q_UIQI` và `Q_CE` trên đầu vào
  `float64` và [0, 1], đều có sai số tương đối ≤ 2.1e-12 (phần lớn ≈ 1e-15; giá trị lớn nhất là của `Q_H`, và nó thay đổi
  chút ít theo bản build NumPy/SciPy). `edge_sobel` tái tạo đúng từng pixel của bản đồ cạnh đã lưu.
- **Bốn phép kiểm tra kém ổn định số học dùng ngưỡng nới rộng**, mỗi ngưỡng đều có giải thích trong `RELAXED` của
  `verify/selftest.py`: `Q_CB` trên các trường hợp bão hoà, dải hẹp và {0, 1} (sai số làm tròn của FFT, xem bên dưới), và
  `Q_VIFF` trên trường hợp bão hoà (ở đó các phương sai cục bộ chỉ là sai số làm tròn, nằm ngay ngưỡng 1e-10 của file `.m`;
  trên ảnh thật `Q_VIFF` khớp tới 1e-14).

Một phép đối chiếu trên 194 trường hợp PET/SPECT–MRI thật từ bộ dữ liệu công khai Harvard Whole Brain Atlas cho cùng kết
luận: mọi metric lệch không quá 7e-12 so với file `.m` trên cùng mảng pixel (`Q_H` lệch không quá 7e-9), trừ hai ngoại lệ
được mô tả dưới đây.

**Ba metric vốn không ổn định số học ngay trong file tham chiếu** (không liên quan đến bản port):

- **`Q_C` và `Q_Y`** dùng SSIM với C₁ = C₂ = 2e-16. Ở nơi ảnh không đổi và khác 0 trên một cửa sổ 7×7 (ví dụ vùng bão hoà),
  phương sai cục bộ bằng 0 theo số học chính xác nhưng lại là sai số làm tròn (±1e-11) trong `filter2`, và kết quả của file
  `.m` ở đó phụ thuộc vào thứ tự cộng: MATLAB, Octave và NumPy cho các giá trị khác nhau (một cửa sổ cho 0.67 trong Octave,
  1.5e5 trong NumPy, còn giá trị chính xác là 0.9986). Bản port tính các cửa sổ này bằng số học chính xác; tham chiếu là một
  bản sao của file `.m` chỉ dùng để kiểm chứng, áp dụng cùng quy tắc (`verify/octave_exactflat/`). Trên 42 trường hợp thật
  không có cửa sổ phẳng khác 0, file `.m` gốc và bản sao này khớp hoàn toàn; trên 152 trường hợp còn lại, file `.m` gốc lệch
  khỏi giá trị chính xác tới khoảng 1e-2.
- **`Q_CB`** chia hai phiên bản đã lọc Gaussian của một ảnh đã qua bộ lọc thông dải CSF; ở nơi mẫu số đi qua 0, tỉ số này
  khuếch đại sai số làm tròn của FFT (~1e-16) lên tới khoảng 1e13. Khi dùng chính đầu ra FFT của Octave, bản port tái tạo
  Octave tới 1e-15; nhưng khi mỗi thư viện dùng FFT của riêng mình, tổng trên ảnh thật lệch nhau với trung vị 2e-5 (lớn
  nhất 5e-3). MATLAB, Octave và NumPy không thống nhất với nhau thêm chữ số nào cho metric này.

**`Q_H` là một độ đo khác biệt (thấp hơn = tốt hơn).** File `metricHossny.m` của Liu, cài đặt duy nhất được biết của metric
Hossny et al., không chạy được, nên `Q_H.m` dựng lại metric từ bài báo. Trong file đó, `E = p .* SSIM(...)` lấy độ quan
trọng của đặc trưng làm trọng số cho một độ *tương đồng*, nên giá trị trả về `mean(1 − E)` tăng dần khi F càng khác ảnh
nguồn: ảnh giống hệt cho giá trị nhỏ (≈ mean(1 − p)), ảnh không liên quan cho giá trị gần 1. Bản port giữ nguyên đầu ra
tham chiếu và ghi rõ chiều tốt; `Q_H` không nằm trong preset `structural`, vì các metric khác trong preset đó đều cao là
tốt.

<details>
<summary><b>Tạo lại giá trị tham chiếu (cần GNU Octave)</b></summary>

```bash
conda create -p ./octave -c conda-forge octave octave-image octave-signal
cd verify
python make_reference_cases.py && octave-cli run_reference.m \
  && python selftest.py --export && python selftest.py
```

`verify/octave_shims/` cung cấp `dwt2` (Haar, chế độ `'sym'` mặc định của MATLAB, vì Octave không có Wavelet Toolbox),
`imgradientxy` với quy ước biên của MATLAB, `blkproc` (đã bị bỏ khỏi image package của Octave) và `freqspace` (Octave chưa
cài đặt). Các shim này chỉ được dùng khi chạy file `.m` trong Octave.

</details>

## Cấu trúc repository

```
fusion-metrics/
├── fusion_metrics/      # package Python (CLI trong cli.py, bảng so sánh trong table.py, PyTorch trong torch.py)
├── matlab/              # các file .m tham chiếu
├── matlab_added/        # tham chiếu MATLAB cho AG_VIFB, VIF_Sheikh và WLC
├── verify/              # self-test, các trường hợp/giá trị tham chiếu, script và shim cho Octave
├── tests/               # bộ test pytest, chạy trong CI
├── docs/                # tài liệu API (API.md, sinh bởi make_api.py) và COMPARING.md
├── examples/            # quick start trên Colab, score_images.py (một ảnh), compare_methods.py (một bảng)
└── assets/              # hình minh hoạ cho README
```

## Lộ trình

Mọi file `.m` tham chiếu trong `matlab/` và `matlab_added/` đều đã được port: 36 metric, kể cả `WLC` thử nghiệm (các
issue lộ trình #1–#15 đã đóng). Tiếp theo:

- Thư viện hoan nghênh metric mới, miễn là metric đó có một cài đặt tham chiếu; bản port được chấp nhận khi vượt qua
  self-test so với file `.m` của nó (xem [CONTRIBUTING.md](CONTRIBUTING.md)).

## Trích dẫn

Nếu `fusion-metrics` giúp ích cho công việc của bạn, hãy trích dẫn thư viện (nút **“Cite this repository”** của GitHub cho
cùng một mục) **và** bài báo gốc của từng metric bạn báo cáo:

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

## Tác giả

**Vũ Việt Anh**: tác giả toàn bộ thư viện Python, dòng lệnh và hệ thống kiểm chứng.<br/>
Email: [vietanhresearcher@gmail.com](mailto:vietanhresearcher@gmail.com) · ORCID: [0009-0006-6977-5922](https://orcid.org/0009-0006-6977-5922) · Website: [vuvietanh2309.github.io](https://vuvietanh2309.github.io/) · GitHub: [@VuVietAnh2309](https://github.com/VuVietAnh2309)

## Giấy phép

Mã nguồn theo giấy phép MIT. Riêng `Q_FSIM`, `Q_VIFF` và `VIF_Sheikh` là bản dịch từ mã của tác giả khác, chỉ được dùng
cho mục đích học tập và nghiên cứu; xem [NOTICE](NOTICE). Các file `.m` tham chiếu giữ nguyên phần ghi chú bản quyền gốc.

Các file `.m` trong `matlab/` là bản tham chiếu dùng để kiểm chứng; file nào lấy từ toolbox đã công bố thì giữ nguyên phần
ghi chú gốc.

Câu hỏi: [Discussions](https://github.com/VuVietAnh2309/fusion-metrics/discussions) · báo lỗi và đóng góp bản port metric
mới: [Issues](https://github.com/VuVietAnh2309/fusion-metrics/issues) · hướng dẫn đóng góp: [CONTRIBUTING.md](CONTRIBUTING.md).
