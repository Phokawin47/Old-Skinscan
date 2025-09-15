from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
import os, re, base64, io
import numpy as np
import cv2
from ultralytics import YOLO
import rule

APP_NAME = "Skin Analyzer API"
BASE_DIR = Path(__file__).resolve().parent

# ======== CORS ========
# NOTE:
# - ถ้าเรียก API ผ่าน IIS ที่เส้นทาง /api/* (same-origin) คุณ "ไม่จำเป็น" ต้องเปิด CORS
# - ถ้าจะเรียกตรงจากเบราว์เซอร์ (cross-origin) ค่อยเปิดให้เฉพาะที่จำเป็น
USE_STRICT_CORS = False  # เปลี่ยนเป็น True ถ้าต้องการจำกัด origin ให้แน่นอน

app = FastAPI(title=APP_NAME)

if USE_STRICT_CORS:
    # อนุญาตเฉพาะ localhost/127.0.0.1 และ IP/โดเมนของคุณ (http/https + optional port)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[],
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|(\d{1,3}\.){3}\d{1,3}|[a-zA-Z0-9\.\-]+)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
else:
    # โหมดทดสอบ (หลวม) — ห้ามใช้ในโปรดักชัน
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

# ======== Model ========
# แนะนำวาง best.pt ไว้โฟลเดอร์เดียวกับไฟล์นี้ หรือกำหนดผ่าน ENV: MODEL_PATH
MODEL_PATH = os.environ.get("MODEL_PATH", str(BASE_DIR / "best.pt"))

try:
    model = YOLO(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"Cannot load model at {MODEL_PATH}: {e}")

class PredictRequest(BaseModel):
    image: str
    age: str = ""
    gender: str = ""
    allergy: str = ""
    skinType: str = ""

@app.get("/health")
def health():
    return {"status": "ok", "model": Path(MODEL_PATH).name}

def _decode_image_field(image_field: str) -> np.ndarray:
    """
    รองรับทั้งรูปแบบ data URL (data:image/...;base64,XXXX) และ base64 ล้วน
    """
    if not image_field:
        raise ValueError("image field is empty")

    # ตัด prefix data URL ออกถ้ามี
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

def _predict_core(img: np.ndarray):
    results = model.predict(source=img, conf=0.25, verbose=False, show=False)
    names = model.names
    boxes_info = []
    for result in results:
        for box, cls, conf in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf):
            x1, y1, x2, y2 = map(int, box.tolist())
            boxes_info.append({
                "class_id": int(cls),
                "class_name": names[int(cls)],
                "confidence": float(conf),
                "bbox": [x1, y1, x2, y2]
            })

    # วาดกรอบเพื่อส่งภาพกลับ (optional)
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

    # นับผลตาม target labels
    target_labels = ["Acne", "Blackhead", "Papular", "Purulent", "Whitehead", "Pustula"]
    counts = {"Name": "result_img_name"}
    for label in target_labels:
        counts[label] = {"Count": 0}

    first = results[0]
    names = model.names
    for cls_id in first.boxes.cls:
        cname = names[int(cls_id)]
        if cname in target_labels:
            counts[cname]["Count"] += 1

    # วิเคราะห์ด้วย rule.py
    # rule_resp = rule.analyze(counts, skinType="", allergy="")  # จะใส่จริงใน handler
    rule_resp = None
    return boxes_info, img_base64, counts, rule_resp

@app.post("/predict")
async def predict_image(data: PredictRequest):
    try:
        img = _decode_image_field(data.image)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    boxes_info, img_base64, counts, rule_resp = _predict_core(img)

    # ใส่พารามิเตอร์ผู้ใช้ลงไปใน rule analyze อีกครั้ง (แทนค่า placeholder ด้านบน)
    try:
        rule_resp = rule.analyze(counts, data.skinType, data.allergy)
    except Exception as _:
        # เผื่อ rule ล้มเหลว — ไม่ให้ทั้ง API พัง
        rule_resp = {"error": f"rule.analyze failed: {e}"}

    return JSONResponse(content={
        "detections": boxes_info,
        "image": img_base64,
        "json_output": counts,
        "rule_response": rule_resp
    })

# เผื่อ Rewrite ตั้งผิด (ส่ง /api/predict มาหลังบ้าน)
@app.post("/api/predict")
async def predict_image_alias(data: PredictRequest):
    return await predict_image(data)

if __name__ == "__main__":
    # DEV only:
    # uvicorn api_fixed:app --host 127.0.0.1 --port 8000 --reload --reload-include rules.json
    import uvicorn
    uvicorn.run("apiversion_yolo:app", host="127.0.0.1", port=8000, reload=True, reload_includes=["rules.json"])