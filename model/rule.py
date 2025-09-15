import os
import json
import cv2
from itertools import combinations
from ultralytics import YOLO
import pprint

# ==== โหลด rules ====
def load_rules(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

rules = load_rules(r"rules.json")

# ==== LABELS ที่สนใจ ====
target_labels = [
    "Acne", "Blackhead", "Papular", "Purulent", "Whitehead", "Pustula"
]

# ==== ประเมินระดับความรุนแรงของสิว ====
def assess_severity(result):
    severity = {}
    for key in result:
        if isinstance(result[key], dict):
            count = result[key].get('Count', 0)
            if count == 0:
                severity[key] = "ไม่มีสิว"
            elif count <= 10:
                severity[key] = "สิวเล็กน้อย"
            elif 11 <= count <= 30:
                severity[key] = "สิวปานกลาง"
            else:
                severity[key] = "สิวรุนแรง"
    return severity

# ==== คู่สารที่เข้ากันได้ ====
def get_compatible_pairs_with_reason(ingredients):
    compatible_dict = {}
    for item in rules["Compatible_Combinations"]:
        x, y = item["คู่สาร"]
        key = frozenset([x.lower(), y.lower()])
        compatible_dict[key] = item.get("หมายเหตุ", "ไม่มีหมายเหตุ")

    result = []
    for i1, i2 in combinations(ingredients, 2):
        key = frozenset([i1.lower(), i2.lower()])
        if key in compatible_dict:
            reason = compatible_dict[key]
            result.append((i1, i2, reason))
    return result

# ==== คู่สารที่ควรหลีกเลี่ยง (รองรับรูปแบบใหม่) ====
def get_avoid_pairs(ingredients):
    avoid_set = set()
    avoid_notes = {}

    for item in rules["Avoid_Combining"]:
        for k, v_list in item.items():
            for v in v_list:
                avoid_set.add((k.lower(), v.lower()))
                avoid_set.add((v.lower(), k.lower()))
                avoid_notes[(k.lower(), v.lower())] = f"ไม่ควรใช้ {k} ร่วมกับ {v}"
                avoid_notes[(v.lower(), k.lower())] = f"ไม่ควรใช้ {v} ร่วมกับ {k}"

    pairs = list(combinations(ingredients, 2))
    return [(i1, i2, avoid_notes[(i1.lower(), i2.lower())]) for i1, i2 in pairs
            if (i1.lower(), i2.lower()) in avoid_set]

# ==== แนะนำตามประเภทผิว ====
def get_skin_recommendation(skin_type):
    if skin_type == "ผิวแห้ง":
        return {"มอยส์เจอไรเซอร์": "เลือกที่มี Ceramides, Hyaluronic Acid, Glycerin"}
    elif skin_type == "ผิวมัน":
        return {"มอยส์เจอไรเซอร์": "เลือกสูตร Oil-free, Non-comedogenic"}
    elif skin_type == "ผิวบอบบาง":
        return {"มอยส์เจอไรเซอร์": "เลือกสูตรอ่อนโยนที่ไม่มีน้ำหอม"}
    return {"ไม่รู้จักประเภทผิว": "Error"}

# ==== ดึงสินค้าตามสาร (ใช้จาก rules['Product']) ====
def get_products_by_substance(substance, avoid_pars=None):
    stances = substance
    product_list = []
    product_keys = rules.get("Product", [])
    avoid_par = avoid_pars[0].split(",") if avoid_pars else []

    if isinstance(stances, list):
        stances = stances[0].split(",") if isinstance(stances[0], str) else stances
        for p in range(len(stances)):
            for i in product_keys:
                for key, value in i.items():
                    if isinstance(value, dict):
                        substance_list = value.get("สาร", [])
                        if stances[p] in substance_list and key not in product_list:
                            if not any(ap in substance_list for ap in avoid_par):
                                product_list.append(key)
    else:
        for i in product_keys:
            for key, value in i.items():
                if isinstance(value, dict):
                    substance_list = value.get("สาร", [])
                    if stances in substance_list and key not in product_list:
                        if not any(ap in substance_list for ap in avoid_par):
                            product_list.append(key)

    if not product_list:
        product_list.append("ไม่มีข้อมูล")
    return product_list

# ==== ฟังก์ชันใหม่: กรองสินค้าโดยระบุสาร ====
def filter_products_by_ingredients(ingredients):
    """
    รับรายการสาร แล้วคืนชื่อสินค้าที่มีสารทั้งหมดนั้น (รวมกันอยู่ในสินค้าเดียวกัน)
    """
    matching_products = []
    product_list = rules.get("Product", [])
    

    for product in product_list:
        for name, details in product.items():
            if isinstance(details, dict):
                product_ingredients = details.get("สาร", [])
                if any(ing in ingredients for ing in product_ingredients):
                    continue
                else:
                    matching_products.append(name)

    if not matching_products:
        matching_products.append("ไม่มีสินค้าที่ตรงกับสารที่เลือก")
    return matching_products

# ==== ฟังก์ชันแสดงสารทั้งหมด ====
def list_all_ingredients():
    return rules.get("All_Ingredients", [])

# ==== วิเคราะห์จากผล model ====
def analyze(result_model, skin_type, filter_ingredients=None):
    # severity = assess_severity(result)
    result = result_model
    acne_list = []
    # print(skin_type, filter_ingredients)
    meet = {k: v['Count'] for k, v in result.items()
            if k in target_labels and v['Count'] > 0}
    if len(meet) == 0:
        return {
        "no_detections": True,
    }

    
    for acne_type in meet:
        info = rules["Acne_Types"].get(acne_type, None)
        if not info:
            continue
        recommended_substances = info['สารแนะนำ']
        print(recommended_substances)
        if filter_ingredients and recommended_substances:
            recommended_substances = [
                s for s in recommended_substances if s not in filter_ingredients
            ]



        # ✅ คู่ที่เข้ากันได้
        compatible_pairs = {}
        compatible = get_compatible_pairs_with_reason(recommended_substances)
        if compatible:
            for i1, i2, reason in compatible:
                compatible_pairs[f"{i1},{i2}"] = reason
        else:
            compatible_pairs["No Data"] = "ไม่มีสารที่แนะนำ"

        # ✅ คู่ที่ห้ามใช้ร่วมกัน
        avoid_pairs = {}
        avoid = get_avoid_pairs(recommended_substances)
        if avoid:
            for i1, i2, reason in avoid:
                avoid_pairs[f"{i1},{i2}"] = reason
        else:
            avoid_pairs["No Data"] = "ไม่มีสารที่ห้ามใช้ร่วมกัน"

        # ✅ ดึงสินค้าแนะนำ
        if filter_ingredients:
            recommended_products = filter_products_by_ingredients(filter_ingredients)
        else:
            recommended_products = get_products_by_substance(recommended_substances)

        # ✅ เพิ่มเข้า list
        acne_list.append({
            "ประเภทสิว": acne_type,
            "จำนวน": meet[acne_type],
            "สาเหตุ": info['สาเหตุ'],
            "สกินแคร์ที่แนะนำ": get_skin_recommendation(skin_type),
            "สารแนะนำ": recommended_substances,
            "คำแนะนำ": info['เหตุผล'],
            "สารที่สามารถใช้ร่วมกันได้": compatible_pairs,
            "สารที่ไม่สามารถใช้ร่วมกันได้": avoid_pairs,
            "สินค้าแนะนำ": recommended_products
        })
    print(acne_list)
    return acne_list