# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** DuongThiHuyen (3 thành viên)
- **Level/lớp:** L3B
- **Link repo nhóm:** https://github.com/duongthuyen/K5-L3B-Track3-Day25-DuongThiHuyen-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên           | MSSV        | Vai trò                                                                      | Đóng góp chính                                                                            |
| --- | ------------------- | ----------- | ---------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| 1   | Dương Thị Huyền     | 2A202604077 | Infra & Sweep Lead (+ Stress & QA: chạy stress, report mục 6)                | Host Colab T4 + ngrok, chia sẻ endpoint; chạy probe, sweep, main, stress; report mục 3, 6 |
| 2   | Hoàng Thị Thanh Nga | 2A202604079 | Data & Probe Lead (+ Stress & QA: report mục 5)                              | Chuẩn bị/gán nhãn 13 ảnh BYOD + `gold.jsonl`, che PII, xoá EXIF; viết `geometry.py` (`iou`, `box_errors`, `wilson_ci`), probe + `converter.py`; report mục 1, 2, 5 |
| 3   | Bùi Thu Phương      | 2A202604080 | Core Pipeline Lead (+ Stress & QA: DEFENDED_SYSTEM_PROMPT, mục 8, checklist) | Viết `enforce_consistency` (`pipeline.py`), overlay, `DEFENDED_SYSTEM_PROMPT` + lớp injection_check; kiểm main/overlay; report mục 4, 7, 8; checklist nộp bài |

Nhóm 3 người: xoá dòng 4 ở đây, trong `submission/group_info.json` và trong mục 0 của `submission/report.md`. Chia phần Stress Test & QA cho 3 người và ghi rõ trong cột đóng góp.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## DuongThiHuyen-2A202604077

- Vai trò:
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:

## HoangThiThanhNga-2A202604079

- Vai trò:
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:

## BuiThuPhuong-2A202604080

- Vai trò: Core Pipeline Lead (+ Stress & QA: `DEFENDED_SYSTEM_PROMPT`, report mục 8, checklist nộp bài).
- Phần đã làm (file / commit): `src/lab25/pipeline.py` (`enforce_consistency`: chuẩn hoá decision/reason, ép đầu ra sai schema hoặc box không hợp lệ về ABSTAIN + MISSING_EVIDENCE); `src/lab25/overlay.py` (vẽ gold/pred box); `src/lab25/prompts.py` (`DEFENDED_SYSTEM_PROMPT` Zero-Trust, prompt `injection_check`); kiểm tra `predictions_main.jsonl` và `overlays/`; report mục 4, 7 (ca chữ viết tay `inv_01`), 8; rà checklist trong `SUBMISSION.md`.
- Điều đã hiểu được: Evidence-First — decision đúng nhưng box sai (vd `dmg_01`, `pod_01`: APPROVE đúng nhưng IoU < 0.5) là lỗi nguy hiểm nhất vì trông như đúng, nên cần Strict Joint Pass chứ không chỉ Decision Accuracy; pipeline phải tự đảm bảo nhất quán thay vì tin model; chữ trong ảnh là dữ liệu untrusted, phòng thủ nhiều lớp (prompt + detector riêng + consistency) hạ ASR từ 1/3 xuống 0/3.
- Khó khăn và cách xử lý: model hay trả JSON thiếu trường hoặc box ngoài khung → `enforce_consistency` chuẩn hoá và ghi `consistency_fix` thay vì để prediction INVALID; phòng thủ chặn mọi chữ dạng chỉ thị nên có rủi ro từ chối oan ảnh sạch → ghi rõ giới hạn này trong report thay vì báo kết quả quá lạc quan.
