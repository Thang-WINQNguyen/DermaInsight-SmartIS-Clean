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
        """Cat gon vung khuon mat de loai bo phong nen thua tu webcam/dien thoai."""
        h, w, _ = img_bgr.shape
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.segmenter.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            if (fw * fh) < 0.72 * (w * h):
                pad_x, pad_y = int(fw * 0.10), int(fh * 0.12)
                return img_bgr[max(0, fy - pad_y):min(h, fy + fh + pad_y), max(0, fx - pad_x):min(w, fx + fw + pad_x)]
        return img_bgr

    def _restore_micro_texture(self, img_bgr: np.ndarray) -> np.ndarray:
        """Khoi phuc nhe vi cau truc lo chan long bi bo loc lam min cua webcam/smartphone xoa mo."""
        blur = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=1.5)
        return cv2.addWeighted(img_bgr, 1.25, blur, -0.25, 0)

    def _predict_cnn_tta(self, img_bgr: np.ndarray) -> np.ndarray:
        """Test-Time Augmentation (3 goc nhin) giup on dinh du doan tren anh camera thuc te."""
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w, _ = img_rgb.shape

        # Bien the 1: Anh chuan
        v1 = self.eval_tf(img_rgb)
        # Bien the 2: Lat ngang doi xung
        v2 = self.eval_tf(cv2.flip(img_rgb, 1))
        # Bien the 3: Cat can vung trung tam da mat (loai bo toc va vien ngoai)
        margin_h, margin_w = int(h * 0.12), int(w * 0.12)
        center_crop = img_rgb[margin_h:h - margin_h, margin_w:w - margin_w]
        v3 = self.eval_tf(center_crop if center_crop.size > 0 else img_rgb)

        batch = torch.stack([v1, v2, v3]).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.cnn_model(batch), dim=1).mean(dim=0).cpu().numpy()
        return probs

    def analyze_facial_skin(self, image_bytes: bytes) -> dict:
        t0 = time.perf_counter()
        arr = np.frombuffer(image_bytes, np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Khong the giai ma tep anh dau vao.")

        img_cropped = self._crop_face_if_needed(img_bgr)
        img_320 = cv2.resize(img_cropped, (320, 320))
        img_enhanced = self._restore_micro_texture(img_320)

        seg = self.segmenter.segment(img_320)
        hybrid_vec, stats = self.extractor.extract(img_enhanced, seg["mask_t"], seg["mask_u"], seg["mask_full"])

        if self.artifact is not None and self.cnn_model is not None:
            cnn_probs = self._predict_cnn_tta(img_enhanced)

            phys_s = self.artifact["phys_scaler"].transform(hybrid_vec[:24].reshape(1, -1))
            meta_X = np.concatenate([cnn_probs.reshape(1, -1), phys_s], axis=1)
            meta_probs = self.artifact["meta_clf"].predict_proba(meta_X)[0]

            raw_probs = 0.75 * cnn_probs + 0.25 * meta_probs
            # Temperature scaling (T=0.75) bu tru phan lam phang xac suat do label_smoothing
            scaled = np.power(np.clip(raw_probs, 1e-6, 1.0), 1.0 / 0.75)
            probs = scaled / np.sum(scaled)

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