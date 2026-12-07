import sys
import time
from pathlib import Path
import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ai_engine.anatomical_segmenter import AnatomicalSkinSegmenter
from ai_engine.hybrid_extractor import HybridSkinFeatureExtractor

SKIN_LABELS_VI = {
    "combination": "Da hỗn hợp thiên dầu",
    "dry": "Da khô thiếu ẩm",
    "normal": "Da thường (Cân bằng tốt)",
    "oily": "Da dầu bóng nhờn",
}


class SkinAnalysisEngine:
    def __init__(self, model_path: str = "ai_engine/weights/hybrid_skin_model.joblib"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.segmenter = AnatomicalSkinSegmenter()
        self.extractor = HybridSkinFeatureExtractor(device=self.device)
        self.artifact = joblib.load(model_path) if Path(model_path).exists() else None
        self.cnn_model = None

        self.eval_tf = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        if self.artifact and Path(self.artifact.get("cnn_path", "")).exists():
            backbone = models.mobilenet_v3_large(weights=None)
            backbone.classifier[3] = nn.Linear(backbone.classifier[3].in_features, 4)
            backbone.load_state_dict(torch.load(self.artifact["cnn_path"], map_location=self.device))
            self.cnn_model = backbone.to(self.device).eval()

    def _crop_face_if_needed(self, img_bgr: np.ndarray) -> np.ndarray:
        h, w, _ = img_bgr.shape
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.segmenter.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            if (fw * fh) < 0.65 * (w * h):
                pad_x, pad_y = int(fw * 0.15), int(fh * 0.18)
                return img_bgr[max(0, fy - pad_y):min(h, fy + fh + pad_y), max(0, fx - pad_x):min(w, fx + fw + pad_x)]
        return img_bgr

    def analyze_facial_skin(self, image_bytes: bytes) -> dict:
        t0 = time.perf_counter()
        arr = np.frombuffer(image_bytes, np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Khong the giai ma tep anh dau vao.")

        img_cropped = self._crop_face_if_needed(img_bgr)
        img_320 = cv2.resize(img_cropped, (320, 320))
        seg = self.segmenter.segment(img_320)
        hybrid_vec, stats = self.extractor.extract(img_320, seg["mask_t"], seg["mask_u"], seg["mask_full"])

        if self.artifact is not None and self.cnn_model is not None:
            img_rgb = cv2.cvtColor(img_cropped, cv2.COLOR_BGR2RGB)
            tensor = self.eval_tf(img_rgb).unsqueeze(0).to(self.device)
            with torch.no_grad():
                cnn_probs = torch.softmax(self.cnn_model(tensor), dim=1).squeeze(0).cpu().numpy()

            phys_s = self.artifact["phys_scaler"].transform(hybrid_vec[:24].reshape(1, -1))
            meta_X = np.concatenate([cnn_probs.reshape(1, -1), phys_s], axis=1)
            meta_probs = self.artifact["meta_clf"].predict_proba(meta_X)[0]

            probs = 0.75 * cnn_probs + 0.25 * meta_probs
            classes = self.artifact["classes"]
            best_idx = int(np.argmax(probs))
            pred_type = classes[best_idx]
            confidence = float(probs[best_idx])
            prob_dict = {c: round(float(p), 4) for c, p in zip(classes, probs)}
        else:
            t_oil = stats["t_zone"]["oiliness_score"]
            u_rough = stats["u_zone"]["roughness_score"]
            if t_oil >= 60 and u_rough >= 55:
                pred_type = "combination"
            elif t_oil >= 60:
                pred_type = "oily"
            elif u_rough >= 55:
                pred_type = "dry"
            else:
                pred_type = "normal"
            confidence = 0.85
            prob_dict = {k: (0.85 if k == pred_type else 0.05) for k in SKIN_LABELS_VI}

        insights = [
            f"Vùng chữ T có chỉ số bóng dầu {stats['t_zone']['oiliness_score']}/100 (gấp {stats['oil_ratio']} lần vùng má).",
            f"Vùng chữ U có chỉ số nhám vi cấu trúc (LBP Entropy = {stats['u_zone']['lbp_entropy']}).",
        ]

        _, orig_buf = cv2.imencode(".jpg", img_320)
        _, roi_buf = cv2.imencode(".png", seg["roi_vis_bgr"])
        _, heat_buf = cv2.imencode(".png", seg["heatmap_vis_bgr"])

        return {
            "overall_prediction": {
                "skin_type": pred_type,
                "skin_type_vi": SKIN_LABELS_VI[pred_type],
                "confidence": round(confidence, 4),
                "probabilities": prob_dict,
            },
            "regional_analysis": {
                "t_zone": {
                    "region_name": "Vùng chữ T (Trán, Mũi, Cằm)",
                    "condition": "oily" if stats["t_zone"]["oiliness_score"] >= 55 else "normal",
                    **{k: v for k, v in stats["t_zone"].items() if k != "vector"},
                },
                "u_zone": {
                    "region_name": "Vùng chữ U (Hai bên má)",
                    "condition": "dry" if stats["u_zone"]["roughness_score"] >= 55 else "normal",
                    **{k: v for k, v in stats["u_zone"].items() if k != "vector"},
                },
            },
            "explainable_insights": insights,
            "binary_images": {
                "orig": orig_buf.tobytes(),
                "roi": roi_buf.tobytes(),
                "heatmap": heat_buf.tobytes(),
            },
            "processing_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }