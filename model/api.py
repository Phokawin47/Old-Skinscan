from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import StreamingResponse
from ultralytics import YOLO
import cv2
import numpy as np
import io
import re, base64
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import rule
from pydantic import BaseModel


app = FastAPI()

allow_origins = [
    # "http://10.225.0.13:5500",  # Your frontend address
    "http://127.0.0.1:8000"
]

# Allow all origins (good for testing, but not for production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["147.50.252.15"],  # You can replace this with your frontend origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



# โหลดโมเดลเพียงครั้งเดียวตอนเริ่ม
model = YOLO("C:/Users/Administrator/Desktop/model/best.pt")  # หรือใช้ dynamic โหลดถ้าต้องการส่ง model path มาด้วย


class PredictRequest(BaseModel):
    image: str
    age: str = ""
    gender: str = ""
    allergy: str = ""
    skinType: str = ""


@app.post("/predict")
async def predict_image(data: PredictRequest):
    # แปลงไฟล์ภาพจาก binary -> OpenCV
    
    image_data = re.sub('^data:image/.+;base64,', '', data.image)
    img_bytes = base64.b64decode(image_data)



    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # ใช้โมเดลทำ prediction
    results = model.predict(source=img, conf=0.25, show=False)
    boxes_info = []
    names = model.names

    for result in results:
        for box, cls, conf in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf):
            x1, y1, x2, y2 = map(int, box.tolist())
            label = f"{names[int(cls)]} {conf:.2f}"
            color = (0, 255, 0)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            boxes_info.append({
                "class_id": int(cls),
                "class_name": names[int(cls)],
                "confidence": float(conf),
                "bbox": [x1, y1, x2, y2]
            })

    # แปลงกลับเป็น binary image เพื่อส่งกลับ
    _, img_encoded = cv2.imencode('.jpg', img)
    img_base64 = base64.b64encode(img_encoded).decode('utf-8')

    resultjason = results[0]

    target_labels = [
    "Acne",
    "Blackhead",
    "Papular",
    "Purulent",
    "Whitehead",
    "Pustula"
    ]
    
    json_output = {"Name": "reslut_img_name"}
    for label in target_labels:
        json_output[label] = {"Count": 0}


    for cls_id in resultjason.boxes.cls:
        class_name = names[int(cls_id)]
        if class_name in target_labels:
            json_output[class_name]["Count"] += 1

    rule_respont =  rule.analyze(json_output, data.skinType, data.allergy)

    from fastapi.encoders import jsonable_encoder
    safe_rule_response = jsonable_encoder(rule_respont)

    return JSONResponse(content={
        "detections": boxes_info,
        "image": img_base64,
        "json_output": json_output,
        "rule_response": safe_rule_response
    })
 
  