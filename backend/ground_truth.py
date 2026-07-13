"""
ground_truth.py — Hồ sơ bệnh án (EF thật + phân loại bác sĩ) cho Dataset Viewer.

Kỳ vọng file: backend/data/test_results.csv với các cột (linh hoạt, không phân
biệt hoa/thường):
    FileName (hoặc patient_id) , EF , [Classification]

- Nếu KHÔNG có cột Classification -> tự suy ra theo cùng ngưỡng EF% dùng
  trong toàn bộ hệ thống (>=50 Normal, >40 Mild, còn lại Abnormal), đảm bảo
  nhất quán giữa "nhãn bác sĩ hiển thị" và "cách AI tự phân loại".
- Nếu CHƯA có file CSV -> dùng bộ giá trị PLACEHOLDER rõ ràng (đánh dấu
  is_placeholder=True) cho 3 ca demo hiện có, để tính năng chạy được ngay.
  Khi có CSV thật, chỉ cần đặt vào backend/data/test_results.csv — không
  cần sửa code, hệ thống tự ưu tiên dùng file thật.
"""

import csv
import os
from dataclasses import dataclass
from typing import Dict, Optional

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CSV_PATH = os.path.join(DATA_DIR, "test_results.csv")

# Placeholder RÕ RÀNG — số tròn, dễ nhận ra không phải số liệu lâm sàng thật.
# Chỉ dùng khi chưa có test_results.csv.
PLACEHOLDER_GROUND_TRUTH = {
    "0X100009310A3BD7FC": 60.0,
    "0X1002E8FBACD08477": 45.0,
    "0X1005D03EED19C65B": 30.0,
}


def classify_ef(ef: float) -> str:
    if ef >= 50:
        return "Normal"
    elif ef > 40:
        return "Mild"
    return "Abnormal"


@dataclass
class GroundTruthEntry:
    patient_id: str
    ef: float
    classification: str
    is_placeholder: bool


def _normalize_id(raw: str) -> str:
    """FileList.csv gốc thường có FileName dạng '0X1002E8FBACD08477.avi' — bỏ đuôi để khớp patient_id."""
    return os.path.splitext(raw.strip())[0]


def _load_from_csv(path: str) -> Dict[str, GroundTruthEntry]:
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        # chấp nhận nhiều biến thể tên cột
        fieldmap = {k.lower().strip(): k for k in reader.fieldnames or []}
        id_col = fieldmap.get("filename") or fieldmap.get("patient_id") or fieldmap.get("id")
        ef_col = fieldmap.get("ef")
        cls_col = fieldmap.get("classification") or fieldmap.get("label") or fieldmap.get("diagnosis")

        if not id_col or not ef_col:
            raise ValueError(
                f"Không tìm thấy cột FileName/patient_id hoặc EF trong {path}. "
                f"Các cột đọc được: {reader.fieldnames}"
            )

        for row in reader:
            pid = _normalize_id(row[id_col])
            ef = float(row[ef_col])
            cls = row[cls_col].strip() if cls_col and row.get(cls_col) else classify_ef(ef)
            out[pid] = GroundTruthEntry(patient_id=pid, ef=ef, classification=cls, is_placeholder=False)
    return out


def load_ground_truth() -> Dict[str, GroundTruthEntry]:
    """
    Chiến lược nạp theo TỪNG patient_id (không phải all-or-nothing):
      1. Khởi tạo bằng placeholder cho các ca demo đã biết.
      2. Nếu có backend/data/test_results.csv -> nạp đè lên bất kỳ patient_id
         nào khớp (kể cả không nằm trong danh sách demo hiện tại), đánh dấu
         is_placeholder=False cho các ca đó.
    Nhờ vậy, ca demo nào KHÔNG có trong CSV (vd nằm ngoài tập 100 video test)
    vẫn hiển thị được bằng placeholder rõ ràng, thay vì mất trắng dữ liệu.
    """
    registry: Dict[str, GroundTruthEntry] = {
        pid: GroundTruthEntry(patient_id=pid, ef=ef, classification=classify_ef(ef), is_placeholder=True)
        for pid, ef in PLACEHOLDER_GROUND_TRUTH.items()
    }

    if os.path.exists(CSV_PATH):
        try:
            real_entries = _load_from_csv(CSV_PATH)
            registry.update(real_entries)  # đè placeholder bằng thật ở những id trùng
            print(f"[ground_truth] Đã nạp {len(real_entries)} ca thật từ {CSV_PATH}.")
        except Exception as exc:  # noqa: BLE001
            print(f"[ground_truth] Lỗi đọc {CSV_PATH}: {exc} -> vẫn dùng placeholder cho ca demo.")

    return registry


def get_entry(registry: Dict[str, GroundTruthEntry], patient_id: str) -> Optional[GroundTruthEntry]:
    return registry.get(patient_id)
