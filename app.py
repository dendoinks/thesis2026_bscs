import os
import re
import json
import base64
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageDraw
from flask import Flask, request, jsonify, send_from_directory
from ultralytics import YOLO
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from tensorflow.keras.applications.efficientnet import preprocess_input

# =========================
# CONFIG
# =========================
IMG_SIZE = 224
TEST_FOLD = 0

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

YOLO_MODEL_PATH = os.path.join(BASE_DIR, "models", "best.pt")
CNN_MODEL_PATH = os.path.join(BASE_DIR, "models", "stage3_variant_multitask_final.keras")
if not os.path.exists(CNN_MODEL_PATH):
    CNN_MODEL_PATH = os.path.join(BASE_DIR, "models", "stage3_nutrition_multitask_best.keras")

ENCODER_DIR = os.path.join(BASE_DIR, "outputs", "encoders")
METRICS_PATH = os.path.join(BASE_DIR, "outputs", "metrics", "stage3_variant_multitask_metrics.json")
if not os.path.exists(METRICS_PATH):
    METRICS_PATH = os.path.join(BASE_DIR, "outputs", "metrics", "stage3_nutrition_multitask_metrics.json")

# Prefer local project metadata if available; fallback to the absolute path from the standalone script.
LOCAL_CSV_PATH = os.path.join(BASE_DIR, "metadata", "master_dataset_updated_nutrition.csv")
ABS_CSV_PATH = r"C:\Users\Jeayan\Downloads\Thesis\metadata\master_dataset_updated_nutrition.csv"
CSV_PATH = LOCAL_CSV_PATH if os.path.exists(LOCAL_CSV_PATH) else ABS_CSV_PATH

REFERENCE_EMBEDDINGS_PATH = os.path.join(BASE_DIR, "outputs", "reference_embeddings.npz")
REFERENCE_METADATA_PATH = os.path.join(BASE_DIR, "outputs", "reference_metadata.json")

YOLO_CONF = 0.4
YOLO_IOU = 0.45
AREA_SCALE = 3
MIN_MASK_AREA_RATIO = 0.002

# =========================
# LABEL MAPS
# =========================
YOLO_TO_DATASET_LABEL = {
    "bicol_express": "bicol",
    "ginataang_sitaw_kalabasa": "kalabasa",
    "laing": "laing",
    "lechon-kawali": "lechon",
    "lechon_kawali": "lechon",
    "lumpiang_shanghai": "lumpia",
    "paksiw": "paksiw",
    "pancit": "pancit",
    "sinangag": "sinangag",
    "sisig": "sisig",
    "tinola": "tinola",
}

DISPLAY_NAME_ALIASES = {
    "bicol": "Bicol Express",
    "kalabasa": "Ginataang Sitaw at Kalabasa",
    "laing": "Laing",
    "lechon": "Lechon Kawali",
    "lumpia": "Lumpiang Shanghai",
    "paksiw": "Paksiw",
    "pancit": "Pancit",
    "sinangag": "Rice",
    "sisig": "Pork Sisig",
    "tinola": "Tinola",
}

# Optional calorie profiles for Lumpiang Shanghai filling variants.
# The default pork value is later replaced by the CSV-derived lumpia kcal/g when available.
LUMPIA_FILLING_KCAL_PER_G: Dict[str, float] = {
    "pork": 3.20,
    "chicken": 2.80,
    "beef": 3.50,
    "fish": 2.40,
    "shrimp": 2.60,
    "vegetable": 1.80,
}
DEFAULT_LUMPIA_FILLING = "pork"

# =========================
# BASIC HELPERS
# =========================
def normalize_label(label: Any) -> str:
    label = str(label).lower().strip().replace(" ", "_")
    replacements = {
        "bicol_express": "bicol",
        "ginataang_sitaw_kalabasa": "kalabasa",
        "lechon-kawali": "lechon",
        "lechon_kawali": "lechon",
        "lumpiang_shanghai": "lumpia",
    }
    return replacements.get(label, label)


def display_name(label: Any) -> str:
    key = normalize_label(label)
    return DISPLAY_NAME_ALIASES.get(key, str(label).replace("_", " ").title())


def pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    rgb = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_pil(image_bgr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb).convert("RGB")


def pil_to_b64(pil_img: Image.Image, size: Optional[Tuple[int, int]] = None) -> str:
    img = pil_img.copy().convert("RGB")
    if size is not None:
        img = img.resize(size)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def load_pil_image(file_storage) -> Image.Image:
    return Image.open(file_storage).convert("RGB")


def extract_grams(text: Any) -> Optional[int]:
    text = str(text).lower()
    match = re.search(r"(\d+)\s*g", text)
    if match:
        return int(match.group(1))
    match = re.search(r"-(\d+)", text)
    if match:
        return int(match.group(1))
    return None

# =========================
# LOAD MODELS
# =========================
print("Loading YOLO...")
yolo_model = YOLO(YOLO_MODEL_PATH)

print("Loading CNN model...")
model = tf.keras.models.load_model(CNN_MODEL_PATH, safe_mode=False, compile=False)

MODEL_TFIDF_SIZE = int(model.inputs[1].shape[-1])
MODEL_METHOD_SIZE = int(model.inputs[2].shape[-1])
print("Model TF-IDF size:", MODEL_TFIDF_SIZE)
print("Model method size:", MODEL_METHOD_SIZE)

embedding_layer = model.get_layer("global_average_pooling2d")
print("Using embedding layer:", embedding_layer.name, embedding_layer.output.shape)
embedding_model = tf.keras.Model(inputs=model.inputs, outputs=embedding_layer.output)
print("Models loaded.")

# =========================
# LOAD ENCODERS
# =========================
with open(os.path.join(ENCODER_DIR, f"stage3_label_classes_fold_{TEST_FOLD}.json"), "r", encoding="utf-8") as f:
    label_classes = json.load(f)

with open(os.path.join(ENCODER_DIR, f"stage3_tfidf_vocab_fold_{TEST_FOLD}.json"), "r", encoding="utf-8") as f:
    tfidf_vocab_list = json.load(f)

with open(os.path.join(ENCODER_DIR, f"stage3_method_classes_fold_{TEST_FOLD}.json"), "r", encoding="utf-8") as f:
    method_classes = json.load(f)

# The standalone script treats this JSON as a list.
if isinstance(tfidf_vocab_list, dict):
    tfidf_vocab = tfidf_vocab_list
else:
    tfidf_vocab = {term: idx for idx, term in enumerate(tfidf_vocab_list)}

tfidf = TfidfVectorizer(max_features=len(tfidf_vocab), vocabulary=tfidf_vocab)
mlb = MultiLabelBinarizer(classes=method_classes)
mlb.fit([method_classes])

# =========================
# LOAD CSV / PRIORS
# =========================
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(
        f"Nutrition CSV not found. Expected local file at {LOCAL_CSV_PATH} or original path at {ABS_CSV_PATH}."
    )

df = pd.read_csv(CSV_PATH)
df["dish_id"] = df["dish_id"].fillna("").astype(str)
df["ingredient_text"] = df["ingredient_text"].fillna("").astype(str)
df["method_text"] = df["method_text"].fillna("").astype(str)

if "fold" in df.columns:
    train_df = df[df["fold"] != TEST_FOLD].reset_index(drop=True).copy()
else:
    train_df = df.copy()

tfidf.fit(train_df["ingredient_text"])

df["calories_per_serving"] = pd.to_numeric(df["calories_per_serving"], errors="coerce")

dish_prior_median = df.groupby("dish_id")["calories_per_serving"].median().to_dict()

with open(METRICS_PATH, "r", encoding="utf-8") as f:
    metrics = json.load(f)
cal_mean = metrics["calorie_mean_train"]
cal_std = metrics["calorie_std_train"]

# Build calories-per-gram from nutrition CSV.
df["serving_size_g"] = pd.to_numeric(df["serving_size_g"], errors="coerce")
df["calories_per_serving"] = pd.to_numeric(df["calories_per_serving"], errors="coerce")
df["kcal_per_gram"] = df["calories_per_serving"] / df["serving_size_g"]

CAL_PER_GRAM: Dict[str, float] = {}
for dish, group in df.groupby("dish_id"):
    dish_key = normalize_label(dish)
    kcal_per_g = group["kcal_per_gram"].median()
    if not pd.isna(kcal_per_g):
        CAL_PER_GRAM[dish_key] = float(kcal_per_g)

# Use the dataset-derived lumpia kcal/g as the default pork Lumpiang Shanghai profile when available.
if "lumpia" in CAL_PER_GRAM:
    LUMPIA_FILLING_KCAL_PER_G[DEFAULT_LUMPIA_FILLING] = float(CAL_PER_GRAM["lumpia"])


def is_lumpia_label(label: Any) -> bool:
    return normalize_label(label) == "lumpia"


def get_lumpia_filling_options(grams: Optional[float] = None) -> Dict[str, Dict[str, Optional[float]]]:
    options: Dict[str, Dict[str, Optional[float]]] = {}
    for filling, kcal_per_g in LUMPIA_FILLING_KCAL_PER_G.items():
        calories = None if grams is None else float(grams) * float(kcal_per_g)
        options[filling] = {
            "label": filling.replace("_", " ").title(),
            "kcal_per_gram": float(kcal_per_g),
            "calories": None if calories is None else round(calories, 2),
        }
    return options

# =========================
# LOAD REFERENCES
# =========================
ref_npz = np.load(REFERENCE_EMBEDDINGS_PATH, allow_pickle=True)
reference_embeddings = ref_npz["embeddings"] if "embeddings" in ref_npz else ref_npz[list(ref_npz.keys())[0]]

with open(REFERENCE_METADATA_PATH, "r", encoding="utf-8") as f:
    reference_metadata = json.load(f)

if len(reference_embeddings) != len(reference_metadata):
    raise ValueError(f"Reference mismatch: {len(reference_embeddings)} embeddings vs {len(reference_metadata)} metadata entries")

print("Reference metadata sample:", reference_metadata[:2])

# =========================
# PIPELINE HELPERS
# =========================
def crop_with_mask(image_bgr: np.ndarray, mask_tensor: Any) -> Tuple[Optional[np.ndarray], Optional[List[int]], Optional[np.ndarray]]:
    h, w = image_bgr.shape[:2]

    if hasattr(mask_tensor, "cpu"):
        mask = mask_tensor.cpu().numpy()
    else:
        mask = np.asarray(mask_tensor)

    mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    mask = (mask > 0.5).astype(np.uint8)

    ys, xs = np.where(mask == 1)
    if len(xs) == 0 or len(ys) == 0:
        return None, None, None

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()

    masked = image_bgr.copy()
    masked[mask == 0] = 0
    crop = masked[y1:y2 + 1, x1:x2 + 1]

    return crop, [int(x1), int(y1), int(x2), int(y2)], mask


def preprocess_crop(crop_bgr: np.ndarray) -> np.ndarray:
    img_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    img_rgb = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    img = preprocess_input(img_rgb.astype(np.float32))
    return np.expand_dims(img, axis=0)


def get_representative_recipe(dish_label: str) -> Tuple[str, str]:
    dish_label = normalize_label(dish_label)
    rows = df[df["dish_id"].astype(str).map(normalize_label) == dish_label].copy()
    if rows.empty:
        return "", ""

    if "calories_per_serving" in rows.columns:
        rows["calories_per_serving"] = pd.to_numeric(rows["calories_per_serving"], errors="coerce")
        median_cal = rows["calories_per_serving"].median()
        rows["dist"] = np.abs(rows["calories_per_serving"] - median_cal)
        best_row = rows.sort_values("dist").iloc[0]
    else:
        best_row = rows.iloc[0]

    return str(best_row.get("ingredient_text", "")), str(best_row.get("method_text", ""))


def encode_ingredients(ingredient_text: str) -> np.ndarray:
    if not str(ingredient_text).strip():
        tfidf_vec = np.zeros((1, len(tfidf_vocab)), dtype=np.float32)
    else:
        tfidf_vec = tfidf.transform([ingredient_text]).toarray().astype(np.float32)

    if tfidf_vec.shape[1] < MODEL_TFIDF_SIZE:
        tfidf_vec = np.pad(tfidf_vec, ((0, 0), (0, MODEL_TFIDF_SIZE - tfidf_vec.shape[1])), mode="constant")
    elif tfidf_vec.shape[1] > MODEL_TFIDF_SIZE:
        tfidf_vec = tfidf_vec[:, :MODEL_TFIDF_SIZE]
    return tfidf_vec.astype(np.float32)


def encode_method(method_text: str) -> np.ndarray:
    if not str(method_text).strip():
        method_vec = np.zeros((1, len(method_classes)), dtype=np.float32)
    else:
        tokens = str(method_text).split()
        method_vec = mlb.transform([tokens]).astype(np.float32)

    if method_vec.shape[1] < MODEL_METHOD_SIZE:
        method_vec = np.pad(method_vec, ((0, 0), (0, MODEL_METHOD_SIZE - method_vec.shape[1])), mode="constant")
    elif method_vec.shape[1] > MODEL_METHOD_SIZE:
        method_vec = method_vec[:, :MODEL_METHOD_SIZE]
    return method_vec.astype(np.float32)


def get_embedding(crop_bgr: np.ndarray, dish_label: str) -> np.ndarray:
    img = preprocess_crop(crop_bgr)
    ingredient_text, method_text = get_representative_recipe(dish_label)
    tfidf_vec = encode_ingredients(ingredient_text)
    method_vec = encode_method(method_text)

    emb = embedding_model.predict(
        {"image_input": img, "tfidf_input": tfidf_vec, "method_input": method_vec},
        verbose=0,
    )
    if isinstance(emb, list):
        emb = emb[0]
    return np.asarray(emb[0], dtype=np.float32).reshape(1, -1)


def get_ref_label(meta: Dict[str, Any]) -> Optional[str]:
    possible_keys = [
        "class_name", "class", "label", "dish", "food", "category",
        "dish_id", "food_class", "food_name", "folder", "folder_name",
        "reference_class", "dish_name",
    ]
    for key in possible_keys:
        if key in meta and meta[key]:
            return normalize_label(meta[key])

    possible_path_keys = ["filename", "file_name", "path", "image_path", "filepath", "file_path", "reference_image"]
    for key in possible_path_keys:
        if key in meta and meta[key]:
            p = Path(str(meta[key]))
            if p.parent.name:
                folder_label = normalize_label(p.parent.name)
                if folder_label not in ["", ".", "reference", "images"]:
                    return folder_label
            stem = normalize_label(p.stem)
            for known in ["bicol", "kalabasa", "laing", "lechon", "lumpia", "paksiw", "pancit", "sinangag", "sisig", "tinola"]:
                if known in stem:
                    return known
    return None


def get_ref_filename(meta: Dict[str, Any]) -> str:
    for key in ["filename", "file_name", "path", "image_path"]:
        if key in meta:
            return str(meta[key])
    return ""


def get_ref_grams(meta: Dict[str, Any]) -> Optional[float]:
    for key in ["grams", "gram", "weight", "weight_g", "serving_grams"]:
        if key in meta and meta[key] is not None:
            try:
                return float(meta[key])
            except (TypeError, ValueError):
                pass
    parsed = extract_grams(get_ref_filename(meta))
    return float(parsed) if parsed is not None else None


def find_closest_reference(query_embedding: np.ndarray, dish_label: str, query_area_ratio: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """Same methodology as the standalone script: use area_diff if both query/ref area ratios exist; otherwise use embedding similarity."""
    dish_label = normalize_label(dish_label)
    candidates: List[Dict[str, Any]] = []

    for emb, meta in zip(reference_embeddings, reference_metadata):
        ref_label = get_ref_label(meta)
        if ref_label != dish_label:
            continue

        ref_emb = np.asarray(emb, dtype=np.float32).reshape(1, -1)
        emb_sim = cosine_similarity(query_embedding, ref_emb)[0][0]
        ref_area_ratio = meta.get("food_area_ratio", None)

        area_diff = None
        if query_area_ratio is not None and ref_area_ratio is not None:
            area_diff = abs(query_area_ratio - float(ref_area_ratio))
            final_score = -area_diff
        else:
            final_score = emb_sim

        candidates.append({
            "final_score": float(final_score),
            "embedding_similarity": float(emb_sim),
            "similarity": float(emb_sim),
            "area_diff": None if area_diff is None else float(area_diff),
            "query_area_ratio": query_area_ratio,
            "reference_area_ratio": ref_area_ratio,
            "reference_label": ref_label,
            "reference_file": get_ref_filename(meta),
            "reference_filename": get_ref_filename(meta),
            "estimated_grams": get_ref_grams(meta),
            "grams": get_ref_grams(meta),
            "metadata": meta,
        })

    if not candidates:
        return None
    candidates.sort(key=lambda x: x["final_score"], reverse=True)
    best = candidates[0]
    best["candidate_count"] = len(candidates)
    return best


def compute_food_area_ratio(mask: np.ndarray, image_bgr: np.ndarray) -> float:
    h, w = image_bgr.shape[:2]
    if hasattr(mask, "cpu"):
        mask = mask.cpu().numpy()
    mask = cv2.resize(np.asarray(mask).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    mask = (mask > 0.5).astype(np.uint8)
    food_pixels = np.sum(mask == 1)
    total_pixels = h * w
    return float(food_pixels / total_pixels)


def estimate_calories_from_grams(dish_label: str, estimated_grams: float) -> Tuple[Optional[float], Optional[float]]:
    dish_label = normalize_label(dish_label)
    kcal_per_g = CAL_PER_GRAM.get(dish_label)
    if kcal_per_g is None:
        return None, None
    return float(estimated_grams) * kcal_per_g, float(kcal_per_g)


def predict_base_calories(crop_bgr: np.ndarray, dish_label: str) -> float:
    img = preprocess_crop(crop_bgr)
    ingredient_text, method_text = get_representative_recipe(dish_label)
    tfidf_vec = encode_ingredients(ingredient_text)
    method_vec = encode_method(method_text)
    pred_class, pred_cal_norm = model.predict(
        {"image_input": img, "tfidf_input": tfidf_vec, "method_input": method_vec},
        verbose=0,
    )
    model_calories = float(pred_cal_norm[0][0] * cal_std + cal_mean)
    prior_median = dish_prior_median.get(dish_label, model_calories)
    return float((0.85 * model_calories) + (0.15 * prior_median))


def analyze_bgr_image(image_bgr: np.ndarray) -> List[Dict[str, Any]]:
    results = yolo_model.predict(source=image_bgr, conf=YOLO_CONF, iou=YOLO_IOU, save=False, verbose=False)
    if not results:
        return []
    result = results[0]
    if result.masks is None or result.boxes is None or len(result.boxes) == 0:
        return []

    h, w = image_bgr.shape[:2]
    image_area = h * w
    outputs: List[Dict[str, Any]] = []

    for i, mask_tensor in enumerate(result.masks.data):
        yolo_class_id = int(result.boxes.cls[i].item())
        yolo_conf = float(result.boxes.conf[i].item())
        yolo_class_name = yolo_model.names[yolo_class_id]
        dish_label = YOLO_TO_DATASET_LABEL.get(yolo_class_name, normalize_label(yolo_class_name))

        crop, bbox, mask = crop_with_mask(image_bgr, mask_tensor)
        if crop is None or bbox is None or mask is None:
            continue

        mask_area = int(np.sum(mask == 1))
        if mask_area / max(image_area, 1) < MIN_MASK_AREA_RATIO:
            continue

        query_embedding = get_embedding(crop, dish_label)
        query_area_ratio = compute_food_area_ratio(mask, image_bgr)
        query_area_ratio *= AREA_SCALE

        closest = find_closest_reference(query_embedding, dish_label, query_area_ratio)

        estimated_grams = None
        estimated_calories = None
        kcal_per_gram = None
        if closest and closest.get("estimated_grams") is not None:
            estimated_grams = float(closest["estimated_grams"])
            estimated_calories, kcal_per_gram = estimate_calories_from_grams(dish_label, estimated_grams)

        outputs.append({
            "detection_number": len(outputs) + 1,
            "dish": display_name(dish_label),
            "yolo_class": yolo_class_name,
            "dish_label_used": dish_label,
            "reference_label": dish_label,
            "yolo_confidence": yolo_conf,
            "confidence": yolo_conf,
            "bbox": bbox,
            "box": bbox,
            "mask_area_px": mask_area,
            "query_area_ratio": query_area_ratio,
            "mask_area_ratio": query_area_ratio,
            "closest_reference": closest,
            "estimated_grams": estimated_grams,
            "grams": estimated_grams,
            "kcal_per_gram": kcal_per_gram,
            "calories_per_gram": kcal_per_gram,
            "estimated_calories": estimated_calories,
            "calories": estimated_calories,
            "final_score": closest.get("final_score") if closest else None,
            "embedding_similarity": closest.get("embedding_similarity") if closest else None,
            "similarity": closest.get("embedding_similarity") if closest else None,
            "area_diff": closest.get("area_diff") if closest else None,
            "reference_area_ratio": closest.get("reference_area_ratio") if closest else None,
            "reference_file": closest.get("reference_file") if closest else None,
            "reference_filename": closest.get("reference_filename") if closest else None,
            "is_lumpia": is_lumpia_label(dish_label),
            "lumpia_default_filling": DEFAULT_LUMPIA_FILLING if is_lumpia_label(dish_label) else None,
            "lumpia_filling_options": get_lumpia_filling_options(estimated_grams) if is_lumpia_label(dish_label) else None,
            "crop": pil_to_b64(bgr_to_pil(crop), size=(160, 160)),
        })

    return outputs


def draw_detections(pil_img: Image.Image, detections: List[Dict[str, Any]]) -> str:
    colors = ["#FF4B4B", "#4BFF91", "#4B9FFF", "#FFD84B", "#FF4BEE", "#FF8C4B", "#4BFFF0", "#C44BFF"]
    img = pil_img.copy().convert("RGB")
    draw = ImageDraw.Draw(img)
    for i, det in enumerate(detections):
        color = colors[i % len(colors)]
        x1, y1, x2, y2 = det["box"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        grams = f"{det['grams']:.0f}g" if det.get("grams") is not None else "no ref"
        cal = f" · {det['calories']:.0f} kcal" if det.get("calories") is not None else ""
        label = f"{det['dish']} {det['confidence']:.0%} · {grams}{cal}"
        ty = max(0, y1 - 18)
        tb = draw.textbbox((x1, ty), label)
        draw.rectangle(tb, fill=color)
        draw.text((x1, ty), label, fill="black")
    return pil_to_b64(img)

# =========================
# FLASK APP
# =========================
app = Flask(__name__, static_folder="static")

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/predict/multi", methods=["POST"])
def predict_multi():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    pil_img = load_pil_image(request.files["image"])
    image_bgr = pil_to_bgr(pil_img)
    detections = analyze_bgr_image(image_bgr)

    total_grams = round(sum(float(d.get("grams") or 0) for d in detections), 2)
    total_calories = round(sum(float(d.get("calories") or 0) for d in detections), 2)

    response = {
        "mode": "multi",
        "dishes": [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in det.items() if k != "closest_reference"}
            for det in detections
        ],
        "raw_outputs": detections,
        "total_grams": total_grams,
        "total_calories": total_calories,
        "annotated": draw_detections(pil_img, detections) if detections else pil_to_b64(pil_img),
        "thumbnail": pil_to_b64(pil_img, size=(IMG_SIZE, IMG_SIZE)),
    }
    if not detections:
        response["warning"] = f"No food detected above confidence threshold ({YOLO_CONF:.0%})."
    return jsonify(response)

@app.route("/predict/single", methods=["POST"])
def predict_single():
    # Single mode uses the same YOLO pipeline and returns the highest-confidence detection.
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    pil_img = load_pil_image(request.files["image"])
    detections = analyze_bgr_image(pil_to_bgr(pil_img))
    if not detections:
        return jsonify({
            "mode": "single",
            "error": "No food detected.",
            "thumbnail": pil_to_b64(pil_img, size=(IMG_SIZE, IMG_SIZE)),
        }), 200

    det = sorted(detections, key=lambda d: d.get("confidence", 0), reverse=True)[0]
    return jsonify({
        "mode": "single",
        "dish": det["dish"],
        "raw_label": det["yolo_class"],
        "reference_label": det["reference_label"],
        "confidence": round(float(det["confidence"]), 4),
        "grams": det["grams"],
        "calories_per_gram": det["calories_per_gram"],
        "calories": det["calories"],
        "query_area_ratio": det["query_area_ratio"],
        "reference_filename": det.get("reference_filename"),
        "similarity": det.get("similarity"),
        "embedding_similarity": det.get("embedding_similarity"),
        "area_diff": det.get("area_diff"),
        "reference_area_ratio": det.get("reference_area_ratio"),
        "is_lumpia": det.get("is_lumpia", False),
        "lumpia_default_filling": det.get("lumpia_default_filling"),
        "lumpia_filling_options": det.get("lumpia_filling_options"),
        "thumbnail": pil_to_b64(pil_img, size=(IMG_SIZE, IMG_SIZE)),
    })

@app.route("/health", methods=["GET"])
def health():
    reference_labels = sorted({get_ref_label(meta) for meta in reference_metadata if get_ref_label(meta)})
    return jsonify({
        "status": "ok",
        "yolo_model": YOLO_MODEL_PATH,
        "cnn_model": CNN_MODEL_PATH,
        "csv_path": CSV_PATH,
        "yolo_conf": YOLO_CONF,
        "area_scale": AREA_SCALE,
        "methodology": "YOLOv8-seg mask crop + EfficientNet embedding + area-diff reference matching when food_area_ratio exists + kcal/g from nutrition CSV",
        "reference_count": len(reference_metadata),
        "reference_labels": reference_labels,
        "lumpia_filling_kcal_per_g": LUMPIA_FILLING_KCAL_PER_G,
        "default_lumpia_filling": DEFAULT_LUMPIA_FILLING,
        "cal_per_gram_labels": sorted(CAL_PER_GRAM.keys()),
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)
