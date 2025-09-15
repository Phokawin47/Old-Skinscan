# api_yolo_onnx.py
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
import os, base64
import numpy as np
import cv2
import rule

APP_NAME = "Skin Analyzer API (ONNX)"
BASE_DIR = Path(__file__).resolve().parent

# ======== CORS ========
USE_STRICT_CORS = False
app = FastAPI(title=APP_NAME)
if USE_STRICT_CORS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[],
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|(\d{1,3}\.){3}\d{1,3}|[a-zA-Z0-9\.\-]+)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
else:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
    )

# ======== Model paths & labels ========
MODEL_PATH = os.environ.get("MODEL_PATH", str(BASE_DIR / "best.onnx"))
LABELS_PATH = os.environ.get("LABELS_PATH", "")  # ถ้ามีไฟล์ labels.txt (บรรทัดละ 1 label)

DEFAULT_CLASS_NAMES = ["Acne", "Blackhead", "Papular", "Purulent", "Whitehead", "Pustula"]

def _load_labels():
    if LABELS_PATH and os.path.exists(LABELS_PATH):
        with open(LABELS_PATH, "r", encoding="utf-8") as f:
            names = [l.strip() for l in f if l.strip()]
        if names:
            return names
    return DEFAULT_CLASS_NAMES

CLASS_NAMES = _load_labels()

# ======== ONNX Runtime ========
import onnxruntime as ort

def _get_ort_session(model_path: str):
    providers = []
    # ถ้าอยากลอง GPU และเครื่องรองรับ ให้ลองใส่ CUDA Execution Provider ก่อน
    # providers.append(("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT"}))
    # fallback CPU
    providers.append("CPUExecutionProvider")
    return ort.InferenceSession(model_path, providers=providers)

try:
    ort_sess = _get_ort_session(MODEL_PATH)
    input_meta = ort_sess.get_inputs()[0]
    input_name = input_meta.name
    in_shape = input_meta.shape  # [N,3,H,W] หรือ [1,3,640,640]
    # กำหนดขนาดอินพุต (H,W) — รองรับ dynamic -1
    in_h = int(in_shape[2]) if isinstance(in_shape[2], (int, np.integer)) else 640
    in_w = int(in_shape[3]) if isinstance(in_shape[3], (int, np.integer)) else 640
except Exception as e:
    raise RuntimeError(f"Cannot load ONNX model at {MODEL_PATH}: {e}")

# ======== I/O schema ========
class PredictRequest(BaseModel):
    image: str
    age: str = ""
    gender: str = ""
    allergy: str = ""
    skinType: str = ""

@app.get("/health")
def health():
    return {"status": "ok", "backend": "onnxruntime", "model": Path(MODEL_PATH).name, "classes": CLASS_NAMES}

# ======== Utils ========
def _decode_image_field(image_field: str) -> np.ndarray:
    if not image_field:
        raise ValueError("image field is empty")
    if image_field.startswith("data:"):
        try:
            image_field = image_field.split(",", 1)[1]
        except Exception:
            pass
    try:
        img_bytes = base64.b64decode(image_field, validate=False)
    except Exception as e:
        raise ValueError(f"invalid base64: {e}")
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("cannot decode image bytes")
    return img

def _letterbox_resize(img: np.ndarray, new_h: int, new_w: int):
    """ย่อ/ขยายคงสัดส่วน แล้ว pad เป็นขนาด (new_h, new_w) — คืน (img_resized, scale, pad)"""
    h, w = img.shape[:2]
    r = min(new_w / w, new_h / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = (new_h - nh) // 2
    left = (new_w - nw) // 2
    canvas = np.zeros((new_h, new_w, 3), dtype=np.uint8)
    canvas[top:top+nh, left:left+nw] = resized
    return canvas, r, (left, top)

def _post_scale_boxes_xyxy(bxyxy, scale, pad, orig_hw):
    """แปลงกล่องจากสเปซ letterbox -> พิกัดภาพต้นฉบับ"""
    oh, ow = orig_hw
    left, top = pad
    out = []
    for (x1, y1, x2, y2) in bxyxy:
        x1 = max(0, (x1 - left) / scale)
        y1 = max(0, (y1 - top) / scale)
        x2 = min(ow - 1, (x2 - left) / scale)
        y2 = min(oh - 1, (y2 - top) / scale)
        out.append([int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))])
    return out

def _xywh2xyxy(xywh):
    # xywh: [x,y,w,h] center format -> [x1,y1,x2,y2]
    x, y, w, h = xywh.T
    x1 = x - w/2
    y1 = y - h/2
    x2 = x + w/2
    y2 = y + h/2
    return np.vstack((x1, y1, x2, y2)).T

def _nms(boxes, scores, iou_thres=0.5, max_det=300):
    """NMS แบบง่าย (class-agnostic) — boxes: [N,4] (x1y1x2y2), scores: [N]"""
    if len(boxes) == 0:
        return np.array([], dtype=np.int64)
    idxs = scores.argsort()[::-1]
    keep = []
    while idxs.size > 0 and len(keep) < max_det:
        i = idxs[0]
        keep.append(i)
        if idxs.size == 1:
            break
        ious = _iou(boxes[i], boxes[idxs[1:]])
        idxs = idxs[1:][ious < iou_thres]
    return np.array(keep, dtype=np.int64)

def _iou(box, boxes):
    """IoU ของกล่องใบเดียวกับหลายกล่อง"""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area1 = (box[2] - box[0]) * (box[3] - box[1])
    area2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area1 + area2 - inter + 1e-7
    return inter / union

# ======== Inference (รองรับ ONNX ของ Ultralytics ที่ "ไม่มี NMS ในกราฟ") ========
def _predict_core_onnx(img: np.ndarray, conf_thres=0.25, iou_thres=0.50, max_det=300):
    """
    รองรับ output รูปแบบมาตรฐานของ Ultralytics ONNX:
      - single output: [1, N, 5+C]  โดยที่ [:, :, :4] เป็น xywh, [:, :, 4] เป็น obj, [:, :, 5:] เป็น class prob
    ถ้าโมเดลของคุณเป็นแบบอื่น ให้ส่งตัวอย่าง shape/ชื่อ output มา เดี๋ยวผมปรับให้ได้
    """
    # 1) preprocess
    letter, scale, pad = _letterbox_resize(img, in_h, in_w)
    rgb = cv2.cvtColor(letter, cv2.COLOR_BGR2RGB) / 255.0
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32)[None, ...]  # [1,3,H,W]

    # 2) run
    outputs = ort_sess.run(None, {input_name: chw})
    pred = outputs[0]  # [1, N, 5+C] typical
    if pred.ndim == 3:
        pred = pred[0]  # [N, 5+C]
    elif pred.ndim == 2:
        # บางกรณีเป็น [N, 5+C] อยู่แล้ว
        pass
    else:
        raise RuntimeError(f"Unexpected ONNX output shape: {outputs[0].shape}")

    # 3) decode
    xywh = pred[:, 0:4]
    obj = pred[:, 4:5]
    cls = pred[:, 5:] if pred.shape[1] > 5 else np.zeros((pred.shape[0], len(CLASS_NAMES)), dtype=np.float32)

    # conf ต่อคลาส = obj * class_prob
    scores_per_class = obj * cls
    class_ids = scores_per_class.argmax(axis=1)
    scores = scores_per_class.max(axis=1)

    # filter by conf
    keep = scores >= conf_thres
    if keep.sum() == 0:
        return [], _encode_image(img), {"Name": "result_img_name", **{k: {"Count": 0} for k in ["Acne","Blackhead","Papular","Purulent","Whitehead","Pustula"]}}

    xyxy = _xywh2xyxy(xywh[keep])
    scores = scores[keep]
    class_ids = class_ids[keep]

    # 4) NMS (class-agnostic; ถ้าอยาก per-class ก็ทำ loop แยกตามคลาส)
    keep_idx = _nms(xyxy, scores, iou_thres=iou_thres, max_det=max_det)
    xyxy = xyxy[keep_idx]
    scores = scores[keep_idx]
    class_ids = class_ids[keep_idx]

    # 5) scale back to original image
    bxyxy = _post_scale_boxes_xyxy(xyxy, scale, pad, img.shape[:2])

    # 6) pack results
    boxes_info = []
    for (x1, y1, x2, y2), c, s in zip(bxyxy, class_ids, scores):
        cname = CLASS_NAMES[int(c)] if 0 <= int(c) < len(CLASS_NAMES) else str(int(c))
        boxes_info.append({
            "class_id": int(c),
            "class_name": cname,
            "confidence": float(s),
            "bbox": [x1, y1, x2, y2]
        })

    # 7) draw & encode
    vis = img.copy()
    for b in boxes_info:
        x1, y1, x2, y2 = b["bbox"]
        label = f"{b['class_name']}"
        color = (0, 255, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(vis, label, (x1, max(10, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    ok, enc = cv2.imencode(".jpg", vis)
    if not ok:
        raise RuntimeError("failed to encode result image")
    img_base64 = base64.b64encode(enc.tobytes()).decode("utf-8")

    # 8) counting
    target_labels = ["Acne", "Blackhead", "Papular", "Purulent", "Whitehead", "Pustula"]
    counts = {"Name": "result_img_name"}
    for label in target_labels:
        counts[label] = {"Count": 0}
    for b in boxes_info:
        if b["class_name"] in counts:
            counts[b["class_name"]]["Count"] += 1

    return boxes_info, img_base64, counts

def _encode_image(img: np.ndarray) -> str:
    ok, enc = cv2.imencode(".jpg", img)
    if not ok:
        raise RuntimeError("failed to encode image")
    return base64.b64encode(enc.tobytes()).decode("utf-8")

# ======== API ========
@app.post("/predict")
async def predict_image(data: PredictRequest):
    try:
        img = _decode_image_field(data.image)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    boxes_info, img_base64, counts = _predict_core_onnx(img, conf_thres=0.25, iou_thres=0.50, max_det=300)

    # วิเคราะห์ด้วย rule.py
    try:
        rule_resp = rule.analyze(counts, data.skinType, data.allergy)
    except Exception as e:
        rule_resp = {"error": f"rule.analyze failed: {e}"}

    return JSONResponse(content={
        "detections": boxes_info,
        "image": img_base64,
        "json_output": counts,
        "rule_response": rule_resp
    })

@app.post("/api/predict")
async def predict_image_alias(data: PredictRequest):
    return await predict_image(data)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api_yolo_onnx:app", host="127.0.0.1", port=8000, reload=True, reload_includes=["rules.json"])
