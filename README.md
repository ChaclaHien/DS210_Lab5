# BTTH 5: Kiến trúc Transformer

Cài đặt Transformer theo bài báo "Attention is all you need" và huấn luyện cho 3 bài toán.

| Bài | Mô hình | Bài toán | Dữ liệu | Độ đo |
|---|---|---|---|---|
| 1 | Encoder 3 lớp | Phân loại domain câu bình luận | UIT-ViOCD | F1, precision, recall (macro) |
| 2 | Encoder 3 lớp | Gán nhãn chuỗi (NER) | PhoNER_COVID19 | F1, precision, recall (seqeval) |
| 3 | Encoder 3 lớp + Decoder 3 lớp | Dịch máy Anh sang Việt | PhoMT (small) | BLEU, ROUGE-L, METEOR |

Cấu hình chung: d_model 512, 8 head, d_ff 2048, dropout 0.1, Adam với lịch học Noam (warm-up), early stopping theo điểm dev (F1 cho bài 1 và 2, BLEU cho bài 3). Mô hình tốt nhất trên dev được dùng để đánh giá trên test.

## Cấu trúc

```
assignment-1.py       bài 1
assignment-2.py       bài 2
assignment-3.py       bài 3
download_data.py      tải dữ liệu vào thư mục data/
modules/              transformer.py (attention, encoder, decoder), mô hình từng bài
data_utils/           đọc dữ liệu và tạo vocab từng bài
requirements.txt
```

## Cách chạy

```
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
python download_data.py
python assignment-1.py
python assignment-2.py
python assignment-3.py
```

Kết quả `Test scores` in ở cuối mỗi bài. Checkpoint lưu trong `checkpoints/`.

## Chạy trên Kaggle

Tạo notebook mới, vào Settings bật Accelerator GPU (T4 hoặc P100) và Internet On. Chạy lần lượt các cell:

```
!git clone https://github.com/ChaclaHien/DS210_Lab5.git
%cd DS210_Lab5
!pip install -q -r requirements.txt
import nltk
nltk.download('wordnet')
nltk.download('omw-1.4')
!python download_data.py
```

Chạy từng bài (mỗi bài một cell):

```
!python assignment-1.py
!python assignment-2.py
!python assignment-3.py
```

Dùng Save Version, chọn Save & Run All (Commit) để Kaggle chạy nền. Xem kết quả ở Logs, tìm dòng `Test scores`.
