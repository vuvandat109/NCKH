# Dữ liệu Paddy Disease Classification

Thư mục này được cấu hình để lưu ZIP dữ liệu bằng Git LFS tại `data/paddy-disease-classification.zip`.

Dữ liệu cần được tải từ [Kaggle](https://www.kaggle.com/competitions/paddy-disease-classification/data). Điều kiện sử dụng và phân phối lại được quy định trong trang cuộc thi.

## Tải ZIP lên từ Windows

Cài Git và Git LFS trước khi chạy. Mở PowerShell trong một thư mục làm việc của bạn. Thực hiện các lệnh sau từng dòng:

~~~powershell
git lfs install
git clone https://github.com/vuvandat109/NCKH.git NCKH-data-upload
cd NCKH-data-upload
~~~

Thay đường dẫn bên trái bằng vị trí ZIP dữ liệu trên máy bạn:

~~~powershell
Copy-Item "D:\Downloads\paddy-disease-classification.zip" ".\data\paddy-disease-classification.zip"
git add data/paddy-disease-classification.zip
git lfs ls-files
~~~

Kiểm tra lệnh cuối có liệt kê ZIP dữ liệu. Sau đó commit và tải lên:

~~~powershell
git commit -m "data: add Paddy Disease Classification archive with Git LFS"
git push origin main
~~~

Nếu Git yêu cầu đăng nhập, hoàn tất đăng nhập GitHub trên máy. Git LFS sử dụng dung lượng và băng thông của tài khoản GitHub. Kiểm tra hạn mức còn lại trong Billing nếu GitHub báo lỗi quota.

## Sử dụng sau khi clone

~~~powershell
git lfs install
git lfs pull
Expand-Archive -LiteralPath .\data\paddy-disease-classification.zip -DestinationPath .\data\extracted
~~~

Nếu các tệp CSV và train_images nằm ngay trong data/extracted, truyền `--data data/extracted` cho train.py. Nếu ZIP có thư mục con ngoài cùng, truyền đường dẫn thư mục con chứa train.csv và train_images.
