# fusion-metrics (Tiếng Việt)

[English](README.md) · [中文](README.zh.md)

**Bộ chỉ số đánh giá chất lượng dung hợp ảnh (image fusion), dịch từng dòng từ MATLAB và kiểm chứng khớp đến sai số làm tròn.**

Tác giả: **[Vũ Việt Anh](https://vuvietanh2309.github.io/)**, AI Engineer, học viên Thạc sĩ Khoa học Máy tính, Đại học Bách khoa Hà Nội (HUST)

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

## Cài đặt và dùng thử

```bash
pip install fusion-metrics
```

```python
import fusion_metrics as fm

A, B, F = fm.read_gray("MRI.png"), fm.read_gray("PET.png"), fm.read_gray("fused.png")
fm.Q_ABF(A, B, F)                     # một metric
fm.evaluate(A, B, F, "information")   # một nhóm metric
fm.evaluate(A, B, F)                  # cả 36 metric
```

Dòng lệnh:

```bash
fusion-metrics MRI.png PET.png fused.png --preset feature
fusion-metrics --dirs data/MRI data/PET results/MyMethod --csv mymethod.csv   # chấm cả thư mục (in mean ± std)
fusion-metrics table avg.csv gff.csv mymethod.csv -f latex   # bảng so sánh các phương pháp, giá trị tốt nhất in đậm
python verify/selftest.py                                                     # tự kiểm tra, in "ALL OK"
```

Lệnh `table` nhận mỗi phương pháp một file CSV (tên file là tên phương pháp), in mean ± std mẫu, đánh dấu ↑/↓ và in
đậm giá trị tốt nhất; `-f markdown|latex|csv`, `--no-std` chỉ in mean. Lệnh từ chối các CSV chấm trên bộ ảnh khác
nhau; CSV hỏng thì báo rõ file, dòng và cột của ô lỗi (ô thiếu điểm hãy ghi `nan`). Ví dụ chạy trọn từ thư mục ảnh
đến bảng: [`examples/compare_methods.py`](examples/compare_methods.py).

Các nhóm metric có sẵn: `image`, `information`, `feature`, `structural`, `perception`, `similarity`, `ivif`, `liu2012` (đủ 12 metric của Liu et al., TPAMI 2012), `all`. Danh sách đầy đủ, nguồn trích dẫn của
từng metric và các quy ước làm thay đổi kết quả (đổi ảnh xám, kiểu dữ liệu `uint8`, `edge()`…) có trong
[README tiếng Anh](README.md).

## Tính theo batch bằng PyTorch (GPU)

Tám metric của preset `ivif` (EN, SD, SF, MI, SCD, VIF, Qabf, SSIM) có thêm bản PyTorch tính cả batch một lúc, dùng
trong vòng validation khi train:

```bash
pip install "fusion-metrics[torch]"
```

```python
from fusion_metrics.torch import evaluate
scores = evaluate(A, B, F)   # tensor (N, H, W) hoặc (N, 1, H, W) -> {tên: tensor (N,)}
```

Ở float64 (mặc định trên CPU và CUDA) kết quả khớp bản NumPy tới sai số làm tròn; float32 (bắt buộc trên GPU Mac/MPS)
lệch khoảng 1e-5. 16 cặp ảnh 480×640, đủ 8 metric: NumPy 23.8 s, PyTorch CPU 2.4 s, GPU Mac 0.46 s.
Đây là metric đánh giá, không phải hàm loss (không lấy đạo hàm được). Mô tả đầy đủ từng hàm: [docs/API.md](docs/API.md#pytorch-fusion_metricstorch).

## Lưu ý quan trọng

- Đọc ảnh bằng `read_gray` (giống MATLAB `imread` + `rgb2gray`) để ra đúng số của MATLAB. `cv2.imread(path, 0)` cho kết
  quả khác.
- Chênh lệch lớn nhất thường do **lệch thang đo** (ảnh fused ở [0,1], ảnh nguồn ở [0,255]: Q<sup>AB/F</sup> từ 0.40 còn
  0.0004); khác biệt do chuyển ảnh xám thì rất nhỏ. Phân tích chi tiết (tiếng Anh):
  [Why your image-fusion metrics don't match the paper](https://vuvietanh2309.github.io/blog/fusion-metrics-mismatch/).
  `evaluate()` sẽ phát `ScaleMismatchWarning` khi có ảnh trông như đã chuẩn hoá về [0, 1] (max ≤ 1); tắt bằng
  `check=False`.
- Đa số metric cao là tốt, nhưng **`Q_CE`, `Q_NABF`, `Q_H`, `Q_CV` thấp mới tốt**, còn `Q_SF` tốt nhất khi gần 0. `fm.DIRECTION` ghi chiều tốt của từng metric; `fm.rank({phương_pháp: giá_trị}, tên)` xếp phương pháp từ tốt đến kém.
- Số khác với bộ chấm khác (ví dụ `Evaluator.py` mà nhiều repo fusion dùng: MI tính bằng nats, SF chỉ 2 hướng, PSNR công thức khác…): xem [docs/COMPARING.md](docs/COMPARING.md).
- `WLC` (tương phản Weber quanh mục tiêu nóng nhất trong ảnh hồng ngoại, mặc định ảnh `A`) là metric **thử nghiệm**: bài báo không công bố code nên file tham chiếu `matlab_added/WLC.m` do thư viện tự viết, ghi rõ các lựa chọn bài báo bỏ ngỏ. Khi báo cáo WLC, ghi kèm phiên bản fusion-metrics.
- `Q_AG` khác `AG_VIFB`, và `Q_VIFF` (Han et al.) khác `VIF_Sheikh` (Sheikh & Bovik). Khi báo cáo, ghi rõ dùng metric nào.
- `MS_SSIM` thực ra là SSIM một thang (lấy trung bình SSIM(A,F) và SSIM(B,F)), đúng như file `.m` gốc.
- `Q_UIQI` giữ đúng hành vi của `UIQI.m`: file này không đổi ảnh sang double, nên với ảnh `uint8` các phép bình phương bị bão hoà ở 255 như trong MATLAB. Muốn có UIQI theo định nghĩa gốc thì truyền ảnh `float64`.
- `Q_C`, `Q_Y` (SSIM với C = 2e-16) và `Q_CB` (tỉ số của hai ảnh đã lọc FFT) vốn không ổn định số học ngay trong file `.m`: ở các vùng phẳng khác 0 (Q_C, Q_Y) hoặc nơi mẫu số qua 0 (Q_CB), MATLAB, Octave và NumPy cho kết quả khác nhau. Bản Python tính các cửa sổ phẳng bằng số học chính xác cho Q_C/Q_Y; Q_CB chỉ tái lập được đến khoảng 1e-4 giữa các thư viện FFT. Chi tiết ở README tiếng Anh, mục *Verification*.
- Khi dùng, hãy trích dẫn cả thư viện và **bài báo gốc của từng metric**.

## Tác giả

**Vũ Việt Anh**: tác giả toàn bộ thư viện Python, dòng lệnh và hệ thống kiểm chứng.<br/>
Email: [vietanhresearcher@gmail.com](mailto:vietanhresearcher@gmail.com) · ORCID: [0009-0006-6977-5922](https://orcid.org/0009-0006-6977-5922) · Website: [vuvietanh2309.github.io](https://vuvietanh2309.github.io/) · GitHub: [@VuVietAnh2309](https://github.com/VuVietAnh2309)

## Giấy phép

Mã nguồn theo giấy phép MIT. Riêng `Q_FSIM`, `Q_VIFF` và `VIF_Sheikh` là bản dịch từ mã của tác giả khác, chỉ được dùng
cho mục đích học tập và nghiên cứu; xem [NOTICE](NOTICE).

Các file `.m` trong `matlab/` là bản tham chiếu dùng để kiểm chứng; file nào lấy từ toolbox đã công bố thì giữ nguyên phần
ghi chú gốc.

Góp ý, báo lỗi hoặc đóng góp bản port cho các metric còn lại: [GitHub Issues](https://github.com/VuVietAnh2309/fusion-metrics/issues).
