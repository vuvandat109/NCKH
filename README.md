# NCKH · Nhận dạng bệnh lá lúa bằng CNN

Project nghiên cứu phân loại ảnh cây lúa trên phiên bản **Paddy Disease Classification của Kaggle**, gồm **10 lớp**. CNN được triển khai theo notebook của Paddy Doctor. Mã huấn luyện đọc ảnh theo batch, chia tập có nhãn và lưu kết quả đánh giá.

## Kết quả đã chạy trên máy của nhóm

| Thí nghiệm | Ảnh đầu vào | Batch | Số epoch tối đa | Accuracy trên test nội bộ |
| --- | --- | --- | --- | --- |
| Chạy thử | 64 × 64 | 8 | 1 | 19,59% |
| CNN đối chứng | 64 × 64 | 8 | 10 | **52,82%** |

Nhóm ghi nhận 825/1.562 ảnh kiểm tra được nhận đúng ở thí nghiệm 10 epoch. Trọng số được chọn ở epoch 9 nhờ validation accuracy cao nhất là 51,70%. Số liệu trên được ghi từ nhật ký chạy của nhóm. Dữ liệu và trọng số được tải riêng. Kết quả có thể thay đổi giữa phần cứng và phiên bản thư viện.

## Dữ liệu

Tải và giải nén bộ dữ liệu tại [Kaggle Paddy Disease Classification](https://www.kaggle.com/competitions/paddy-disease-classification/data).

Đường dẫn truyền cho `--data` phải chứa **train.csv** và **train_images** cạnh nhau. Trong train_images, mỗi lớp có một thư mục, ảnh mang tên theo image_id trong CSV.

| Thành phần | Vai trò |
| --- | --- |
| train.csv | 10.407 dòng có image_id, label, variety và age |
| train_images | 10.407 ảnh có nhãn, thuộc 10 lớp |
| test_images | 3.469 ảnh cuộc thi với nhãn giữ kín |
| sample_submission.csv | Mẫu nộp dự đoán cho cuộc thi |

Chương trình chỉ dùng ảnh và label. Các cột variety và age không đưa vào CNN.

Từ 10.407 ảnh có nhãn, hai lần chia phân tầng theo label với seed 123 tạo ra **7.284 ảnh train, 1.561 ảnh validation và 1.562 ảnh test nội bộ**. Ảnh test nội bộ được giữ riêng trong quá trình học. Thành viên mỗi tập được ghi vào split.csv. Chia theo ảnh chưa xử lý ảnh gần trùng hoặc ảnh chụp cùng cây.

## Chạy trên Windows PowerShell

Cấu hình đã dùng trên máy nhóm là Python 3.13 và TensorFlow 2.20.0. Mở PowerShell trong thư mục chứa train.py sau khi tải code bằng **Code → Download ZIP** và giải nén, hoặc dùng Git:

~~~powershell
git clone https://github.com/vuvandat109/NCKH.git
cd NCKH
~~~

Tạo môi trường và cài thư viện. Chạy từng dòng, đợi lệnh kết thúc rồi nhập dòng tiếp theo.

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Thay `D:\paddy` bằng đường dẫn thư mục dữ liệu thực tế. Lệnh kiểm tra cần trả về True.

~~~powershell
$data = "D:\paddy"
Test-Path "$data\train.csv"
Test-Path "$data\train_images"
~~~

Chạy thử một epoch:

~~~powershell
.\.venv\Scripts\python.exe train.py --data "$data" --epochs 1 --size 64 --batch 8 --out chay_thu
~~~

Chạy cấu hình đã đạt 52,82% trên máy nhóm:

~~~powershell
.\.venv\Scripts\python.exe train.py --data "$data" --epochs 10 --size 64 --batch 8 --out chay_10_vong
~~~

Mỗi lần chạy đặt một tên thư mục đầu ra mới. Ví dụ dùng `--out chay_10_vong_2` cho lần chạy tiếp theo. Mã sẽ báo lỗi nếu thư mục đã tồn tại để tránh ghi đè thí nghiệm.

Mặc định CLI dùng ảnh 256 × 256, batch 32 và 100 epoch. Đó là cấu hình dự kiến chạy dài hơn. Hai kết quả ở đầu README dùng các đối số 64 × 64, batch 8.

Windows native với TensorFlow 2.20.0 trong thiết lập này chạy CPU. Notebook Kaggle cung cấp cách chạy trong môi trường có GPU nếu được cấp.

## Chạy trên Kaggle

1. Tạo Notebook, thêm dữ liệu cuộc thi bằng Add Input và chọn GPU nếu tài khoản có tùy chọn.
2. Tải file **PaddyDoctor_Kaggle.ipynb** từ kho này và import vào Kaggle.
3. Chạy các ô theo thứ tự. Notebook tự tìm thư mục chứa train.csv và train_images.
4. Mặc định notebook chạy thử một epoch, ảnh 64 × 64, batch 8. Đổi EPOCHS thành 10 để chạy cấu hình đối chứng.
5. Các kết quả nằm trong thư mục paddy_* ở /kaggle/working. Tải kết quả xuống khi hoàn tất.

Notebook mang theo mã CNN trong một ô nên có thể chạy độc lập với train.py. Kaggle sử dụng thư viện của phiên notebook, vì vậy hãy ghi lại các phiên bản khi so sánh thí nghiệm.

## Kiến trúc và thông số

| Thành phần | Cấu hình |
| --- | --- |
| Đầu vào | RGB; chia giá trị điểm ảnh cho 255 |
| Khối 1 | Conv2D 32 → ReLU → BatchNorm → MaxPool 3 × 3 → Dropout 0,25 |
| Khối 2 | Hai Conv2D 64, mỗi lớp có ReLU và BatchNorm → MaxPool 2 × 2 → Dropout 0,25 |
| Khối 3 | Hai Conv2D 128, mỗi lớp có ReLU và BatchNorm → MaxPool 2 × 2 → Dropout 0,25 |
| Phân loại | Flatten → Dense 1.024 → ReLU → BatchNorm → Dropout 0,5 → Dense số lớp → Softmax |
| Conv2D | Kernel 3 × 3, stride 1, padding same |
| Nhãn | One-hot, tên lớp theo thứ tự bảng chữ cái |
| Loss | Binary cross-entropy, theo notebook CNN tham chiếu |
| Optimizer | Adam, learning rate ban đầu 0,001 |
| Learning rate | 0,001 / (1 + 0,00001 × t), với t là số lần cập nhật |
| Chọn checkpoint | val_accuracy cao nhất |
| Augmentation train | Xoay ±5°, shear 0,2, zoom 0,2, dịch ngang/dọc 5%, lật ngang |
| Validation và test | Resize và rescale, giữ thứ tự, không augmentation |

Kiến trúc này có **5 lớp tích chập**. Các bài Paddy Doctor và PaddyNet sử dụng dữ liệu 13 lớp trong thí nghiệm gốc. Kết quả 10 lớp của nhóm cần được trình bày với cấu hình và phép chia tương ứng.

## Tệp kết quả

| Tệp | Nội dung |
| --- | --- |
| config.json | Các lớp và cấu hình kích thước, batch, epoch, seed, TensorFlow |
| split.csv | Danh sách ảnh của train, validation, test |
| history.csv | Loss và accuracy theo từng epoch |
| best.weights.h5 | Trọng số ở epoch có val_accuracy cao nhất |
| metrics.json | Accuracy, precision, recall, F1 và support |
| confusion.csv | Ma trận nhầm lẫn, hàng là nhãn thật, cột là dự đoán |
| predictions.csv | Nhãn thật, dự đoán và điểm softmax từng ảnh test |

## Dự đoán một ảnh mới

~~~powershell
.\.venv\Scripts\python.exe predict.py chay_10_vong "D:\anh_la.jpg"
~~~

Đầu ra gồm tên lớp và điểm softmax. Accuracy là tỷ lệ dự đoán đúng trên tập có nhãn, còn điểm softmax mô tả dự đoán của một ảnh.

## Thử cấu hình CNN mới

Cấu hình thử nghiệm đề xuất dùng ảnh 128 × 128, batch 16, tối đa 30 epoch, learning rate ban đầu 0,0003, categorical cross-entropy, tự giảm learning rate và dừng sớm. Cấu hình này cần được đo thực nghiệm; chưa có accuracy mới.

Với dữ liệu và thứ tự train.csv giữ nguyên, chương trình tạo cùng phép chia seed 123 như đối chứng 52,82%. Đối chiếu split.csv giữa hai lần chạy trước khi so sánh.

~~~powershell
.\.venv\Scripts\python.exe train.py --data "$data" --size 128 --batch 16 --epochs 30 --lr 0.0003 --loss categorical_crossentropy --lr-policy plateau --patience 8 --out cnn_128_tuned
~~~

Các tùy chọn mới:

| Tham số | Ý nghĩa |
| --- | --- |
| --lr 0.0003 | Learning rate ban đầu |
| --loss categorical_crossentropy | Loss cho bài toán một nhãn đúng trên mỗi ảnh, với nhãn one-hot |
| --lr-policy plateau | Giảm learning rate một nửa sau 3 epoch val_loss không cải thiện; tối thiểu 0,000001 |
| --patience 8 | Dừng khi val_accuracy không tăng qua 8 epoch liên tiếp; đặt 0 để tắt |

Chương trình luôn nạp checkpoint có val_accuracy cao nhất trước khi đánh giá test nội bộ. config.json ghi lại các tham số mới. Để tăng cơ hội cải thiện, cấu hình mới thay đổi đồng thời kích thước ảnh và cách tối ưu; kết quả chênh lệch chưa xác định được tác động riêng của từng thay đổi. Với Flatten, ảnh lớn hơn cũng làm tăng số trọng số đầu vào lớp Dense. Hãy kiểm tra Macro-F1 và recall từng lớp ngoài accuracy.

Các giá trị mặc định của CLI vẫn tương ứng với cách tối ưu ban đầu. predict.py nạp được các trọng số mới vì các tùy chọn tối ưu không thay đổi thứ tự tầng. Nếu máy báo thiếu bộ nhớ, giảm --batch xuống 8 và ghi lại thay đổi. Đánh giá cấu hình dựa trên validation; tập test nội bộ đã được xem ở giai đoạn trước nên nên có thêm dữ liệu độc lập cho đánh giá cuối.

### Dùng môi trường và dữ liệu đã cài trên máy nhóm

Nếu đã thực hiện hướng dẫn cũ và clone về C:\\Users\\admin\\NCKH-data-upload, có thể dùng lại Python và bộ ảnh đã giải nén mà không tải lại dữ liệu:

~~~powershell
cd "$env:USERPROFILE\NCKH-data-upload"
git pull
$pythonCNN = "$env:USERPROFILE\Documents\NCKH_PaddyDoctor_20261130_232648\code\PaddyDoctor\.venv\Scripts\python.exe"
$data = "$env:USERPROFILE\Documents\NCKH_PaddyDoctor_20261130_232648\data"
& $pythonCNN train.py --data "$data" --size 128 --batch 16 --epochs 30 --lr 0.0003 --loss categorical_crossentropy --lr-policy plateau --patience 8 --out cnn_128_tuned
~~~

Sau mỗi epoch hãy theo dõi val_accuracy và val_loss. File kết quả mới nằm trong cnn_128_tuned. Mỗi lần chạy chọn tên đầu ra chưa tồn tại.

## Nguồn tham khảo và điều chỉnh

- [Notebook CNN của tác giả Paddy Doctor](https://github.com/paddydoc/paddy-doctor-dataset/blob/main/cnn.ipynb).
- Paddy Doctor: A Visual Image Dataset for Automated Paddy Disease Classification and Benchmarking. CODS-COMAD 2023. DOI [10.1145/3570991.3570994](https://doi.org/10.1145/3570991.3570994).
- PaddyNet: An Improved Deep Convolutional Neural Network for Automated Disease Identification on Visual Paddy Leaf Images. DOI [10.14569/IJACSA.2023.01406122](https://doi.org/10.14569/IJACSA.2023.01406122).

Mã được điều chỉnh từ notebook CNN để dùng Keras hiện tại, đọc CSV, chia phân tầng 70/15/15, tăng cường ảnh riêng trên train, lưu checkpoint và xuất kết quả. Bản sao giấy phép Apache-2.0 của nguồn tham khảo nằm trong LICENSE-PaddyDoctor.txt. Điều kiện sử dụng dữ liệu nằm trên trang cuộc thi Kaggle.

## Lưu bộ dữ liệu bằng Git LFS

Kho đã có cấu hình Git LFS cho ZIP tại `data/paddy-disease-classification.zip`. Xem [hướng dẫn tải ZIP dữ liệu lên từ Windows](data/README.md). File dữ liệu được tải từ máy giữ bản ZIP, sau khi kiểm tra quyền phân phối theo điều kiện cuộc thi.
