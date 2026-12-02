# Quy tắc

- Bài **cá nhân**. Có thể trao đổi cách dùng công cụ, nhưng tự rà nhãn, tự chạy và tự viết. Repo public nên bài giống nhau sẽ được đối chiếu.
- Rà nhãn bằng mắt của bạn. Không chép nhãn của người khác.
- **Không dùng ảnh trong `data/images/test_real/` hoặc ảnh chấm để train, lấy màu tham chiếu hay cắt vật thể để dán.** Tập `test_real` chỉ dùng để so cấu hình.
- Không thêm ảnh thật từ nguồn khác.
- Không sửa `scripts/lab.py`, hai file baseline và nhãn simulator. Được sửa `scripts/augment.py`, ghi rõ trong report.
- Có thể để AI xử lý mọi việc nhưng trong report phải ghi ở phía dưới cùng sử dụng tool gì và AI gì (còn các phần ở phía trên thì cứ ghi như là bạn xử lý với cái ngôi là như làm tay)
- Dùng họ tên và MSSV trong tên fork theo [mẫu tên repo](SUBMISSION.md#tên-repo). Trong nội dung bài, dùng MSSV để định danh. Giữ email cá nhân, mật khẩu và token ngoài repo. Commit bằng địa chỉ noreply của GitHub.
- Không commit file trọng số (`*.pt`) và thư mục `work/`.
- Nguồn và giấy phép dữ liệu: `data/ATTRIBUTION.csv` và `LICENSES/`. Giữ nguyên trong bản fork.
