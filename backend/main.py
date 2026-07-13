"""
main.py — FastAPI backend cho LV-Trace web app (3-model ensemble + SSE).

Chạy thử:
    pip install -r backend/requirements.txt
    uvicorn backend.main:app --reload --port 8000
Mở trình duyệt: http://localhost:8000
"""

import glob
import json
import os
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.ground_truth import load_ground_truth
from backend.model_pipeline import analyze_video_ensemble_stream, load_model_registry

app = FastAPI(title="LV-Trace API", version="0.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Nạp cả 3 model (Base/Phase3/Advanced) 1 lần khi khởi động server.
# Model nào thiếu file -> tự rơi về mock, không làm sập server (xem model_pipeline.py).
REGISTRY = load_model_registry()

# Nạp hồ sơ bệnh án (EF thật + phân loại bác sĩ). Nếu chưa có
# backend/data/test_results.csv -> tự dùng placeholder rõ ràng (xem ground_truth.py).
GROUND_TRUTH = load_ground_truth()

SAMPLES_DIR = os.path.join(os.path.dirname(__file__), "samples")
VIDEO_EXTS = (".avi", ".mp4", ".mov", ".m4v")

# 3 ID demo ban đầu (giữ lại để vẫn hiện trong dropdown ngay cả khi chưa có
# video, ví dụ lúc mới clone project) — NGOÀI RA, bất kỳ video nào có sẵn
# trong backend/samples/ cũng sẽ tự động được liệt kê, không cần khai báo ở đây.
FALLBACK_PATIENT_IDS = [
    "0X100009310A3BD7FC",
    "0X1002E8FBACD08477",
    "0X1005D03EED19C65B",
]


def find_sample_file(patient_id: str) -> Optional[str]:
    matches = glob.glob(os.path.join(SAMPLES_DIR, f"{patient_id}.*"))
    return matches[0] if matches else None


def discover_patient_ids() -> list:
    """Quét backend/samples/ để tìm mọi patient_id có sẵn video (bất kỳ trong
    100 video CSV hay ngoài), gộp với FALLBACK_PATIENT_IDS để dropdown không
    bao giờ trống trơn. Kết quả được sắp xếp: ca có ground truth THẬT lên
    trước (ưu tiên hiển thị cho demo bảo vệ), rồi mới tới các ca placeholder."""
    found = set()
    if os.path.isdir(SAMPLES_DIR):
        for fname in os.listdir(SAMPLES_DIR):
            name, ext = os.path.splitext(fname)
            if ext.lower() in VIDEO_EXTS:
                found.add(name)
    found.update(FALLBACK_PATIENT_IDS)

    def sort_key(pid):
        gt = GROUND_TRUTH.get(pid)
        has_real_gt = gt is not None and not gt.is_placeholder
        has_video = find_sample_file(pid) is not None
        return (not has_real_gt, not has_video, pid)  # thật-có-video lên đầu

    return sorted(found, key=sort_key)


@app.get("/api/health")
def health():
    demo_gt = [GROUND_TRUTH.get(pid) for pid in discover_patient_ids()]
    any_real = any(e and not e.is_placeholder for e in demo_gt)
    return {
        "status": "ok",
        "models": [
            {"key": s.key, "label": s.label, "weight_pct": s.weight_pct,
             "is_mock": s.is_mock, "load_error": s.load_error}
            for s in REGISTRY
        ],
        "ground_truth_source": "test_results.csv" if any_real else "placeholder",
        "ground_truth_total_real_entries": sum(1 for e in GROUND_TRUTH.values() if not e.is_placeholder),
    }


@app.get("/api/patients")
def list_patients():
    items = []
    for pid in discover_patient_ids():
        path = find_sample_file(pid)
        gt = GROUND_TRUTH.get(pid)
        items.append({
            "patient_id": pid,
            "available": path is not None,
            "video_url": f"/samples/{os.path.basename(path)}" if path else None,
            "doctor_ef": gt.ef if gt else None,
            "doctor_classification": gt.classification if gt else None,
            "ground_truth_is_placeholder": gt.is_placeholder if gt else True,
        })
    return items


def _sse_pack(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@app.get("/api/analyze-patient-stream")
def analyze_patient_stream(patient_id: str):
    """
    Server-Sent Events: bắn tiến độ từng bước B1->B5 (và từng model trong
    B2/B4) trong lúc pipeline đang chạy, để frontend cập nhật thanh tiến độ
    theo thời gian thực thay vì đợi 1 cục kết quả cuối.
    """
    sample_path = find_sample_file(patient_id)
    if not sample_path:
        raise HTTPException(
            404,
            f"Không tìm thấy video cho Patient ID '{patient_id}' trong backend/samples/.",
        )

    def event_gen():
        try:
            for event in analyze_video_ensemble_stream(sample_path, REGISTRY):
                yield _sse_pack(event)
        except Exception as exc:  # noqa: BLE001
            yield _sse_pack({"step": "ERROR", "status": "error", "message": str(exc)})

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/analyze-patient")
def analyze_patient(patient_id: str):
    """Fallback không streaming — chạy trọn pipeline, chỉ trả kết quả cuối (B5)."""
    sample_path = find_sample_file(patient_id)
    if not sample_path:
        raise HTTPException(404, f"Không tìm thấy video cho Patient ID '{patient_id}'.")

    final_result = None
    for event in analyze_video_ensemble_stream(sample_path, REGISTRY):
        if event.get("step") == "B5" and event.get("status") == "done":
            final_result = event["result"]
        elif event.get("status") == "error":
            raise HTTPException(500, event.get("message", "Lỗi không xác định"))

    if final_result is None:
        raise HTTPException(500, "Pipeline không trả về kết quả.")
    return {"patient_id": patient_id, **final_result}


# --- Serve video mẫu cho Dataset Viewer ---
os.makedirs(SAMPLES_DIR, exist_ok=True)
app.mount("/samples", StaticFiles(directory=SAMPLES_DIR), name="samples")

# --- Serve frontend tĩnh ---
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")


@app.get("/")
def index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


app.mount("/", StaticFiles(directory=FRONTEND_DIR), name="frontend")
