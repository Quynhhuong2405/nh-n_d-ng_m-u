"""
model_pipeline.py — LV·TRACE 3-Model Ensemble Pipeline (streaming version)
---------------------------------------------------------------------------
Luồng xử lý:

  B1. Video được đưa vào -> quét rẻ bằng 1 model tham chiếu để tìm ED/ES
  B2. Cả 3 model chấm keypoints trên ảnh GỐC (kp_raw[m])
  B3. Ảnh được xử lý qua pipeline DIP 7 bước (dùng chung cho cả 3 model)
  B4. Cả 3 model chấm lại trên ảnh đã DIP (kp_dip[m])
      kp_final[m] = 0.7*kp_raw[m] + 0.3*kp_dip[m]   (Adaptive Late Fusion / model)
  B5. kp_ensemble = Σ weight_pct[m] * kp_final[m]  ->  EF Consensus + phân loại
      Đồng thời giữ EF[m] riêng từng model để hiển thị bảng so sánh khách quan.

`analyze_video_ensemble_stream()` là generator — yield 1 dict sự kiện tiến độ
sau MỖI bước / mỗi model, dùng để bắn qua Server-Sent Events (SSE) cho
frontend cập nhật thanh tiến độ theo thời gian thực.


"""

import math
import os
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import generic_filter

NUM_KEYPOINTS = 84
IMAGE_SIZE = 112
MAX_SAMPLED_FRAMES = 48
RAW_DIP_BLEND = (0.7, 0.3)  # (trọng số ảnh gốc, trọng số ảnh đã qua DIP) — theo từng model

WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "weights")

MODEL_SPECS = [
    {"key": "base",      "label": "Base (MobileNetV2 frozen)",           "weight_pct": 20},
    {"key": "phase3",    "label": "Fine-tuned Phase3 (MobileNetV2)",      "weight_pct": 30},
    {"key": "advanced",  "label": "Advanced (EfficientNetB3+FPN)",       "weight_pct": 50},
]


# --------------------------------------------------------------------------- #
# 1. KIẾN TRÚC MODEL (ported từ notebook Phần 6 / Phần 12)
# --------------------------------------------------------------------------- #
def _get_tf_keras():
    import tensorflow as tf
    import keras
    return tf, keras


def _build_custom_layers(keras):
    tf = __import__("tensorflow")

    class LearnableDenoise(keras.layers.Layer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.conv1 = keras.layers.Conv2D(8, 3, padding="same", activation="relu")
            self.conv2 = keras.layers.Conv2D(3, 3, padding="same", activation="sigmoid")
            self.bn = keras.layers.BatchNormalization()

        def call(self, x, training=False):
            residual = x
            h = self.conv1(x)
            h = self.bn(h, training=training)
            h = self.conv2(h)
            return residual * h

    class LearnableCLAHE(keras.layers.Layer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.gap = keras.layers.GlobalAveragePooling2D()
            self.fc1 = keras.layers.Dense(16, activation="relu")
            self.fc2 = keras.layers.Dense(3, activation="sigmoid")
            self.reshape = keras.layers.Reshape((1, 1, 3))

        def call(self, x, training=False):
            w = self.gap(x)
            w = self.fc1(w)
            w = self.fc2(w)
            w = self.reshape(w)
            return x * w

    class LearnableSharpen(keras.layers.Layer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.conv = keras.layers.Conv2D(3, 3, padding="same", activation="relu")

        def build(self, input_shape):
            self.alpha = self.add_weight(
                name="alpha", shape=(), initializer=tf.constant_initializer(0.5), trainable=True
            )
            super().build(input_shape)

        def call(self, x, training=False):
            detail = x - self.conv(x)
            return x + self.alpha * detail

    class AddCoords2D(keras.layers.Layer):
        def call(self, x):
            shape = tf.shape(x)
            batch = shape[0]
            height = shape[1]
            width = shape[2]

            xx = tf.linspace(-1.0, 1.0, width)
            yy = tf.linspace(-1.0, 1.0, height)

            xx = tf.reshape(xx, (1, 1, width, 1))
            xx = tf.tile(xx, [batch, height, 1, 1])
            yy = tf.reshape(yy, (1, height, 1, 1))
            yy = tf.tile(yy, [batch, 1, width, 1])

            return tf.concat([x, xx, yy], axis=-1)

    return LearnableDenoise, LearnableCLAHE, LearnableSharpen, AddCoords2D


def _build_fpn(keras, c3, c4, c5, out_channels=128):
    p5 = keras.layers.Conv2D(out_channels, 1, padding="same")(c5)
    p5_up = keras.layers.Resizing(7, 7)(p5)
    p4 = keras.layers.Add()([p5_up, keras.layers.Conv2D(out_channels, 1, padding="same")(c4)])
    p4_up = keras.layers.Resizing(14, 14)(p4)
    p3 = keras.layers.Add()([p4_up, keras.layers.Conv2D(out_channels, 1, padding="same")(c3)])
    p3 = keras.layers.Conv2D(out_channels, 3, padding="same", activation="relu")(p3)
    p4 = keras.layers.Conv2D(out_channels, 3, padding="same", activation="relu")(p4)
    p5 = keras.layers.Conv2D(out_channels, 3, padding="same", activation="relu")(p5)
    return p3, p4, p5


def _spatial_attention(keras, x):
    tf = __import__("tensorflow")
    avg_pool = keras.layers.Lambda(lambda t: tf.reduce_mean(t, axis=-1, keepdims=True))(x)
    max_pool = keras.layers.Lambda(lambda t: tf.reduce_max(t, axis=-1, keepdims=True))(x)
    concat = keras.layers.Concatenate()([avg_pool, max_pool])
    attn = keras.layers.Conv2D(1, 7, padding="same", activation="sigmoid")(concat)
    return keras.layers.Multiply()([x, attn])


def build_base_model():
    tf, keras = _get_tf_keras()
    from keras.layers import Dropout, Input, SeparableConv2D
    from keras.models import Model
    from tensorflow.keras.applications import MobileNetV2, mobilenet_v2

    backbone = MobileNetV2(input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3), weights=None, include_top=False)
    inputs = Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), name="InputLayer")
    x = mobilenet_v2.preprocess_input(inputs)
    x = backbone(x)
    x = Dropout(0.3, name="DropOut")(x)
    x = SeparableConv2D(NUM_KEYPOINTS, kernel_size=3, activation="relu",
                         data_format="channels_last", name="ConvPass")(x)
    outputs = SeparableConv2D(NUM_KEYPOINTS, kernel_size=2, activation="sigmoid",
                               data_format="channels_last", name="OutputLayer")(x)
    return Model(inputs, outputs, name="LV_Cavity_Volume_Trace")


def build_advanced_model():
    tf, keras = _get_tf_keras()
    LearnableDenoise, LearnableCLAHE, LearnableSharpen, AddCoords2D = _build_custom_layers(keras)

    inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), name="input_image")
    x = LearnableDenoise(name="learnable_denoise")(inputs)
    x = LearnableCLAHE(name="learnable_clahe")(x)
    x = LearnableSharpen(name="learnable_sharpen")(x)

    backbone = keras.applications.EfficientNetB3(include_top=False, weights=None,
                                                  input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    c3_out = backbone.get_layer("block3b_add").output
    c4_out = backbone.get_layer("block5e_add").output
    c5_out = backbone.get_layer("block7a_project_bn").output
    feature_extractor = keras.Model(inputs=backbone.input, outputs=[c3_out, c4_out, c5_out])
    c3, c4, c5 = feature_extractor(x)

    p3, p4, p5 = _build_fpn(keras, c3, c4, c5, out_channels=128)
    p3 = _spatial_attention(keras, p3)
    p4 = _spatial_attention(keras, p4)
    p5 = _spatial_attention(keras, p5)

    g3 = keras.layers.GlobalAveragePooling2D()(p3)
    g4 = keras.layers.GlobalAveragePooling2D()(p4)
    g5 = keras.layers.GlobalAveragePooling2D()(p5)
    merged = keras.layers.Concatenate()([g3, g4, g5])

    h = keras.layers.Dense(512, activation="relu")(merged)
    h = keras.layers.Dropout(0.4)(h)
    h = keras.layers.Dense(256, activation="relu")(h)
    h = keras.layers.Dropout(0.3)(h)
    outputs = keras.layers.Dense(NUM_KEYPOINTS, activation="sigmoid", name="keypoints")(h)
    return keras.Model(inputs=inputs, outputs=outputs, name="advanced_model")


def _as_native_weights_path(path: str) -> str:
    """Vá lỗi: file '.h5' thường chứa native-format Keras3 nhưng bị route nhầm
    sang legacy loader theo đuôi file -> đọc ra toàn số 0 (đã kiểm chứng thực tế).
    Copy tạm sang đuôi '.weights.h5' để Keras chọn đúng loader."""
    if path.endswith(".weights.h5") or path.endswith(".keras"):
        return path
    tmp_dir = tempfile.mkdtemp(prefix="lvtrace_w_")
    tmp_path = os.path.join(tmp_dir, "model.weights.h5")
    shutil.copyfile(path, tmp_path)
    return tmp_path


def _extract_weights_from_keras_zip(keras_path: str) -> str:
    tmp_dir = tempfile.mkdtemp(prefix="lvtrace_kz_")
    with zipfile.ZipFile(keras_path) as z:
        z.extract("model.weights.h5", tmp_dir)
    return os.path.join(tmp_dir, "model.weights.h5")


def _load_base_or_phase3(path: str):
    model = build_base_model()
    weights_path = _extract_weights_from_keras_zip(path) if path.endswith(".keras") else _as_native_weights_path(path)
    model.load_weights(weights_path)
    return model


def _load_advanced(path: str):
    model = build_advanced_model()
    weights_path = _extract_weights_from_keras_zip(path) if path.endswith(".keras") else _as_native_weights_path(path)
    model.load_weights(weights_path)
    return model


LOADERS = {
    "base": _load_base_or_phase3,
    "phase3": _load_base_or_phase3,
    "advanced": _load_advanced,
}

CANDIDATE_FILENAMES = {
    "base": ["base.h5", "base.weights.h5", "base.keras", "LV_Cavity_Volume_Trace_best.weights.h5", "LV_Cavity_Volume_Trace_best_weights.h5"],
    "phase3": ["phase3.keras", "phase3_best.keras"],
    "advanced": ["advanced.keras", "best.keras"],
}


@dataclass
class ModelSlot:
    key: str
    label: str
    weight_pct: int
    model: Optional[object] = None
    is_mock: bool = True
    load_error: Optional[str] = None


def _find_weight_file(key: str) -> Optional[str]:
    for fname in CANDIDATE_FILENAMES[key]:
        p = os.path.join(WEIGHTS_DIR, fname)
        if os.path.exists(p):
            return p
    return None


def load_model_registry() -> List[ModelSlot]:
    registry = []
    for spec in MODEL_SPECS:
        slot = ModelSlot(key=spec["key"], label=spec["label"], weight_pct=spec["weight_pct"])
        path = _find_weight_file(spec["key"])
        if path is None:
            slot.load_error = "Chưa có file trọng số trong backend/weights/"
            registry.append(slot)
            continue
        try:
            slot.model = LOADERS[spec["key"]](path)
            slot.is_mock = False
        except Exception as exc:  # noqa: BLE001
            slot.load_error = f"Lỗi nạp model: {exc}"
        registry.append(slot)
    return registry


# --------------------------------------------------------------------------- #
# 2. TOÁN HỌC EF
# --------------------------------------------------------------------------- #
def calculate_disk_area(x1, y1, x2, y2):
    dist = np.linalg.norm(np.array((x1, y1)) - np.array((x2, y2)))
    r = dist / 2
    return np.pi * r * r


def calculate_volume(keypoints_flat: np.ndarray) -> float:
    kp = keypoints_flat.reshape(1, NUM_KEYPOINTS)
    x1, y1, x2, y2 = kp[0, 0], kp[0, 1], kp[0, 2], kp[0, 3]
    long_axis = np.linalg.norm(np.array((x1, y1)) - np.array((x2, y2)))
    height_of_disk = long_axis / 20
    areas = [calculate_disk_area(kp[0, i], kp[0, i + 1], kp[0, i + 2], kp[0, i + 3])
             for i in range(4, NUM_KEYPOINTS, 4)]
    return float(sum(areas) * height_of_disk)


def calculate_EF(ed_kp: np.ndarray, es_kp: np.ndarray):
    """
    Trả về (ef, ed_vol, es_vol, is_consistent).
    is_consistent=False khi ES > ED (về sinh lý không thể xảy ra — dấu hiệu
    keypoints bị đoán sai/nhiễu) — EF khi đó được kẹp về [0, 100] để không
    hiện số âm vô nghĩa lên giao diện, nhưng vẫn báo cờ để nơi gọi biết mà
    hiển thị cảnh báo thay vì im lặng che giấu sai số.
    """
    ed_vol = calculate_volume(ed_kp)
    es_vol = calculate_volume(es_kp)
    if ed_vol <= 0:
        return 0.0, ed_vol, es_vol, False
    ef = ((ed_vol - es_vol) / ed_vol) * 100
    is_consistent = 0 <= ef <= 100
    ef_clamped = float(np.clip(ef, 0, 100))
    return ef_clamped, ed_vol, es_vol, is_consistent


def classify_ef(ef: float) -> str:
    if ef >= 50:
        return "Normal"
    elif ef > 40:
        return "Mild"
    return "Abnormal"


# --------------------------------------------------------------------------- #
# 3. DIP PIPELINE — 7 bước
# --------------------------------------------------------------------------- #
def alpha_trimmed_filter(img_gray, size=3, d=2):
    def trimmed_mean(values):
        v = np.sort(values)
        n = len(v)
        trimmed = v[d:n - d]
        return trimmed.mean() if len(trimmed) > 0 else v.mean()
    return generic_filter(img_gray.astype(np.float32), trimmed_mean, size=size).astype(np.uint8)


def butterworth_lowpass(img_gray, cutoff=0.30, order=2):
    rows, cols = img_gray.shape
    crow, ccol = rows // 2, cols // 2
    u = np.arange(rows) - crow
    v = np.arange(cols) - ccol
    V, U = np.meshgrid(v, u)
    D = np.sqrt(U ** 2 + V ** 2)
    D0 = cutoff * min(crow, ccol)
    H = 1.0 / (1.0 + (D / (D0 + 1e-8)) ** (2 * order))
    f_shift = np.fft.fftshift(np.fft.fft2(img_gray.astype(np.float32)))
    filtered = np.fft.ifft2(np.fft.ifftshift(f_shift * H))
    return np.clip(np.abs(filtered), 0, 255).astype(np.uint8)


def histogram_stretching(img_gray, p_low=2, p_high=98):
    lo = np.percentile(img_gray, p_low)
    hi = np.percentile(img_gray, p_high)
    if hi == lo:
        return img_gray.copy()
    stretched = np.clip((img_gray.astype(np.float32) - lo) / (hi - lo) * 255, 0, 255)
    return stretched.astype(np.uint8)


def apply_clahe(img_gray, clip_limit=2.0, tile=(8, 8)):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile)
    return clahe.apply(img_gray)


def morphological_enhancement(img_gray):
    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(img_gray, cv2.MORPH_OPEN, kernel_small)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_small)
    gradient = cv2.morphologyEx(closed, cv2.MORPH_GRADIENT, kernel_medium)
    return cv2.addWeighted(closed, 0.85, gradient, 0.15, 0)


def unsharp_masking(img_gray):
    blur = cv2.GaussianBlur(img_gray, (5, 5), 1.0)
    return cv2.addWeighted(img_gray, 1.5, blur, -0.5, 0)


def adaptive_gamma_correction(img_gray, low_thresh=60.0, high_thresh=180.0):
    mb = float(img_gray.mean())
    if mb > high_thresh:
        gamma = 1.5
    elif mb < low_thresh:
        gamma = 0.5
    else:
        return img_gray
    table = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(img_gray, table)


def apply_full_pipeline(img_gray: np.ndarray) -> np.ndarray:
    img = img_gray.copy()
    img = alpha_trimmed_filter(img, size=3, d=2)
    img = butterworth_lowpass(img, cutoff=0.30, order=2)
    img = histogram_stretching(img, p_low=2, p_high=98)
    img = apply_clahe(img, clip_limit=2.0, tile=(8, 8))
    img = morphological_enhancement(img)
    img = unsharp_masking(img)
    img = adaptive_gamma_correction(img)
    return img


def dip_frame_rgb(frame_rgb_112: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame_rgb_112, cv2.COLOR_RGB2GRAY)
    enhanced = apply_full_pipeline(gray)
    return np.stack([enhanced] * 3, axis=-1)


# --------------------------------------------------------------------------- #
# 4. DỰ ĐOÁN + MOCK FALLBACK
# --------------------------------------------------------------------------- #
def preprocess_frame(frame_bgr: np.ndarray) -> np.ndarray:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(frame_rgb, (IMAGE_SIZE, IMAGE_SIZE))


def predict_keypoints(model, frame_rgb_112: np.ndarray) -> np.ndarray:
    batch = frame_rgb_112.reshape(1, IMAGE_SIZE, IMAGE_SIZE, 3).astype("float32")
    pred = model.predict(batch, verbose=0)
    return np.asarray(pred).reshape(NUM_KEYPOINTS) * IMAGE_SIZE


def mock_keypoints(seed: int, contraction: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cx, cy = IMAGE_SIZE / 2, IMAGE_SIZE / 2
    long_axis_len = 78 * contraction
    kp = np.zeros(NUM_KEYPOINTS)
    kp[0:4] = [cx, cy - long_axis_len / 2, cx, cy + long_axis_len / 2]
    for seg in range(1, 21):
        t = seg / 21
        half_width = (34 * contraction) * math.sin(math.pi * t) + rng.normal(0, 1.0)
        y = (cy - long_axis_len / 2) + t * long_axis_len
        idx = seg * 4
        kp[idx:idx + 4] = [cx - half_width, y, cx + half_width, y]
    return kp


def _predict_any(slot: ModelSlot, frame_rgb_112: np.ndarray, seed: int, contraction: float) -> np.ndarray:
    if slot.model is not None:
        return predict_keypoints(slot.model, frame_rgb_112)
    return mock_keypoints(seed=seed, contraction=contraction)


def _fuse_raw_dip(kp_raw: np.ndarray, kp_dip: np.ndarray) -> np.ndarray:
    w_raw, w_dip = RAW_DIP_BLEND
    return w_raw * kp_raw + w_dip * kp_dip


@dataclass
class PerModelResult:
    key: str
    label: str
    weight_pct: int
    is_mock: bool
    ef_raw: float
    classification_raw: str
    ef_dip: float
    ef_final: float
    classification_final: str
    delta_ef_after_dip: float
    is_consistent: bool


# --------------------------------------------------------------------------- #
# 5. OVERLAY + BASE64
# --------------------------------------------------------------------------- #
def draw_overlay(frame_rgb_112: np.ndarray, keypoints_flat: np.ndarray, color=(11, 110, 79)) -> Image.Image:
    img = Image.fromarray(frame_rgb_112).resize((336, 336), Image.LANCZOS).convert("RGB")
    scale = 336 / IMAGE_SIZE
    draw = ImageDraw.Draw(img)
    for i in range(0, NUM_KEYPOINTS, 4):
        x1, y1, x2, y2 = keypoints_flat[i:i + 4] * scale
        draw.line([(x1, y1), (x2, y2)], fill=color, width=2)
    return img


def image_to_base64(img: Image.Image) -> str:
    import base64
    import io
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# --------------------------------------------------------------------------- #
# 6. PIPELINE STREAMING (SSE) — B1 → B2 → B3 → B4 → B5, tick từng model
# --------------------------------------------------------------------------- #
def _pick_reference_model(registry: List[ModelSlot]) -> ModelSlot:
    for key in ("phase3", "base", "advanced"):
        for slot in registry:
            if slot.key == key and slot.model is not None:
                return slot
    return registry[0]


def analyze_video_ensemble_stream(video_path: str, registry: List[ModelSlot]):
    """
    Generator — yield dict sự kiện tiến độ. Sự kiện cuối cùng có
    event["step"] == "B5" và event["status"] == "done", chứa toàn bộ
    kết quả cuối trong event["result"].
    """
    # ---------------- B1: nhận video + quét rẻ tìm ED/ES ----------------
    ref_slot = _pick_reference_model(registry)
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    yield {"step": "B1", "status": "running", "message": "Đang đọc video..."}

    sample_count = min(MAX_SAMPLED_FRAMES, total_frames)
    sample_indices = np.linspace(0, total_frames - 1, sample_count).astype(int)
    idx_set = set(sample_indices.tolist())

    frames_112: Dict[int, np.ndarray] = {}
    volumes: Dict[int, float] = {}
    frame_no = 0
    ok, frame = cap.read()
    while ok:
        if frame_no in idx_set:
            f112 = preprocess_frame(frame)
            frames_112[frame_no] = f112
            phase = (frame_no / max(total_frames - 1, 1)) * 2 * math.pi
            contraction = 0.72 + 0.28 * math.sin(phase)
            kp = _predict_any(ref_slot, f112, seed=frame_no, contraction=contraction)
            volumes[frame_no] = calculate_volume(kp)
        frame_no += 1
        ok, frame = cap.read()
    cap.release()

    if not volumes:
        yield {"step": "B1", "status": "error", "message": "Không đọc được khung hình nào từ video."}
        return

    ed_idx = max(volumes, key=volumes.get)
    es_idx = min(volumes, key=volumes.get)

    yield {
        "step": "B1", "status": "done",
        "message": f"Đã nhận video ({total_frames} khung) · ED=#{ed_idx} · ES=#{es_idx}",
        "total_frames": total_frames, "ed_frame_index": int(ed_idx), "es_frame_index": int(es_idx),
        "per_frame_volume_reference": [volumes[i] for i in sorted(volumes)],
    }

    phase_ed = (ed_idx / max(total_frames - 1, 1)) * 2 * math.pi
    phase_es = (es_idx / max(total_frames - 1, 1)) * 2 * math.pi
    contraction_ed = 0.72 + 0.28 * math.sin(phase_ed)
    contraction_es = 0.72 + 0.28 * math.sin(phase_es)
    frame_ed, frame_es = frames_112[ed_idx], frames_112[es_idx]

    # ---------------- B2: chấm keypoints trên ảnh GỐC (mỗi model) ----------------
    kp_raw: Dict[str, dict] = {}
    for slot in registry:
        yield {"step": "B2", "status": "running", "model": slot.key, "label": slot.label}
        ed_r = _predict_any(slot, frame_ed, seed=ed_idx, contraction=contraction_ed)
        es_r = _predict_any(slot, frame_es, seed=es_idx, contraction=contraction_es)
        kp_raw[slot.key] = {"ed": ed_r, "es": es_r}
        ef_raw, _, _, _ = calculate_EF(ed_r, es_r)
        yield {"step": "B2", "status": "done", "model": slot.key, "label": slot.label,
               "is_mock": slot.is_mock, "ef_raw": round(ef_raw, 1)}

    # ---------------- B3: DIP 7 bước (dùng chung cho cả 4 model) ----------------
    yield {"step": "B3", "status": "running", "message": "Đang xử lý 7 bước DIP..."}
    frame_ed_dip = dip_frame_rgb(frame_ed)
    frame_es_dip = dip_frame_rgb(frame_es)
    yield {"step": "B3", "status": "done", "message": "Đã áp dụng xong pipeline DIP (7 bước) lên khung ED & ES."}

    # ---------------- B4: chấm lại trên ảnh đã DIP + Adaptive Late Fusion ----------------
    kp_final: Dict[str, dict] = {}
    per_model_results: List[PerModelResult] = []
    for slot in registry:
        yield {"step": "B4", "status": "running", "model": slot.key, "label": slot.label}
        ed_d = _predict_any(slot, frame_ed_dip, seed=ed_idx + 1000, contraction=contraction_ed)
        es_d = _predict_any(slot, frame_es_dip, seed=es_idx + 1000, contraction=contraction_es)

        ed_f = _fuse_raw_dip(kp_raw[slot.key]["ed"], ed_d)
        es_f = _fuse_raw_dip(kp_raw[slot.key]["es"], es_d)
        kp_final[slot.key] = {"ed": ed_f, "es": es_f}

        ef_raw, _, _, _ = calculate_EF(kp_raw[slot.key]["ed"], kp_raw[slot.key]["es"])
        ef_dip, _, _, _ = calculate_EF(ed_d, es_d)
        ef_final, _, _, is_consistent = calculate_EF(ed_f, es_f)
        
        pmr = PerModelResult(
            key=slot.key, label=slot.label, weight_pct=slot.weight_pct, is_mock=slot.is_mock,
            ef_raw=round(ef_raw, 1), classification_raw=classify_ef(ef_raw),
            ef_dip=round(ef_dip, 1), ef_final=round(ef_final, 1),
            classification_final=classify_ef(ef_final), delta_ef_after_dip=round(ef_dip - ef_raw, 1),
            is_consistent=is_consistent,

        )
        per_model_results.append(pmr)
        yield {"step": "B4", "status": "done", "model": slot.key, "label": slot.label,
               "is_mock": slot.is_mock, "ef_final": pmr.ef_final,
               "classification_final": pmr.classification_final,
               "delta_ef_after_dip": pmr.delta_ef_after_dip,
               "is_consistent": pmr.is_consistent}

    # ---------------- B5: Consensus (hoà trộn theo trọng số hiệu năng) ----------------
    yield {"step": "B5", "status": "running", "message": "Đang tổng hợp Consensus..."}
    total_weight = sum(s.weight_pct for s in registry)
    ens_ed_kp = np.zeros(NUM_KEYPOINTS)
    ens_es_kp = np.zeros(NUM_KEYPOINTS)
    for slot in registry:
        w = slot.weight_pct / total_weight
        ens_ed_kp += w * kp_final[slot.key]["ed"]
        ens_es_kp += w * kp_final[slot.key]["es"]

    ef_consensus, ed_vol, es_vol, consensus_is_consistent = calculate_EF(ens_ed_kp, ens_es_kp)
    ed_overlay = draw_overlay(frame_ed, ens_ed_kp, color=(11, 110, 79))
    es_overlay = draw_overlay(frame_es, ens_es_kp, color=(217, 119, 6))

    result = {
        "total_frames": total_frames,
        "ed_frame_index": int(ed_idx),
        "es_frame_index": int(es_idx),
        "ef_consensus": round(ef_consensus, 1),
        "classification_consensus": classify_ef(ef_consensus),
        "consensus_is_consistent": consensus_is_consistent,
        "ed_volume": round(ed_vol, 2),
        "es_volume": round(es_vol, 2),
        "per_model": [pmr.__dict__ for pmr in per_model_results],
        "ed_overlay_base64": image_to_base64(ed_overlay),
        "es_overlay_base64": image_to_base64(es_overlay),
        "per_frame_volume_reference": [volumes[i] for i in sorted(volumes)],
    }
    yield {"step": "B5", "status": "done", "message": "Hoàn tất.", "result": result}
