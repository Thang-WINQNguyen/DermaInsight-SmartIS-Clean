import cv2
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as T
from skimage.feature import local_binary_pattern


class HybridSkinFeatureExtractor:
    """Ket hop 24 dac trung vat ly (vung T/U) voi 576 dac trung sau tu MobileNetV3-Small."""

    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        backbone = models.mobilenet_v3_small(weights=weights)
        self.cnn = torch.nn.Sequential(
            backbone.features,
            backbone.avgpool,
            torch.nn.Flatten(),
        ).to(self.device).eval()

        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _extract_region_physics(self, img_bgr: np.ndarray, mask: np.ndarray) -> dict:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_eq = clahe.apply(gray)
        lbp = local_binary_pattern(gray_eq, P=8, R=1, method="uniform")

        idx = mask > 0
        if np.count_nonzero(idx) < 30:
            idx = np.ones(mask.shape, dtype=bool)

        v_vals = hsv[:, :, 2][idx].astype(np.float32)
        s_vals = hsv[:, :, 1][idx].astype(np.float32)
        l_vals = lab[:, :, 0][idx].astype(np.float32)
        a_vals = lab[:, :, 1][idx].astype(np.float32)
        b_vals = lab[:, :, 2][idx].astype(np.float32)
        lbp_vals = lbp[idx]

        # --- CHUAN HOA TUYEN TINH THUC NGHIEM VE THANG DO TRUC QUAN [5, 98] ---
        # Luu y: Cac hang so ben duoi chi dung de quy doi mien gia tri vat ly sang thang 0-100
        # cho bieu do Radar UI. Khi dua vao mo hinh AI, StandardScaler (Z-score) se triet tieu
        # hoan toan phep bien doi tuyen tinh nay nen khong anh huong den trong so hoc may.
        # 1. specular_ratio thuong nam trong [0.00, 0.20] -> nhan 350.0 quy doi 20% thanh 70 diem.
        # 2. 130.0 la nguong sang trung tinh kenh V (HSV); phan vuot nguong nhan 0.45 (toi da ~30 diem).
        specular_ratio = float(np.mean((v_vals >= 215) & (s_vals <= 55)))
        oiliness_score = float(np.clip(specular_ratio * 350.0 + (np.percentile(v_vals, 90) - 130.0) * 0.45, 5.0, 98.0))

        hist, _ = np.histogram(lbp_vals, bins=10, range=(0, 10), density=True)
        hist = hist + 1e-8
        lbp_energy = float(np.sum(hist ** 2))
        lbp_entropy = float(-np.sum(hist * np.log2(hist)))

        # 3. LBP Entropy (10 bins, max ly thuyet log2(10)=3.32) tren da nguoi dao dong trong [1.8, 3.2] bits.
        # Tru day 1.8 va nhan 38.0 de trai deu khoang bien thien tu nhien sang thang do nham [0, 98].
        roughness_score = float(np.clip((lbp_entropy - 1.8) * 38.0, 5.0, 98.0))
        vec = np.array([
            specular_ratio,
            oiliness_score / 100.0,
            lbp_energy,
            lbp_entropy,
            roughness_score / 100.0,
            float(np.mean(l_vals)) / 255.0,
            float(np.std(l_vals)) / 255.0,
            float(np.mean(a_vals)) / 255.0,
            float(np.mean(b_vals)) / 255.0,
            float(np.mean(s_vals)) / 255.0,
        ], dtype=np.float32)

        return {
            "vector": vec,
            "oiliness_score": round(oiliness_score, 1),
            "roughness_score": round(roughness_score, 1),
            "specular_highlight_ratio": round(specular_ratio, 4),
            "lbp_entropy": round(lbp_entropy, 2),
        }

    def extract(self, img_bgr: np.ndarray, mask_t: np.ndarray, mask_u: np.ndarray, mask_full: np.ndarray):
        stats_t = self._extract_region_physics(img_bgr, mask_t)
        stats_u = self._extract_region_physics(img_bgr, mask_u)

        oil_ratio = stats_t["oiliness_score"] / (stats_u["oiliness_score"] + 1.0)
        oil_diff = (stats_t["oiliness_score"] - stats_u["oiliness_score"]) / 100.0
        rough_diff = (stats_u["roughness_score"] - stats_t["roughness_score"]) / 100.0
        entropy_diff = stats_u["lbp_entropy"] - stats_t["lbp_entropy"]
        cross_vec = np.array([oil_ratio, oil_diff, rough_diff, entropy_diff], dtype=np.float32)

        masked_bgr = cv2.bitwise_and(img_bgr, img_bgr, mask=mask_full)
        masked_rgb = cv2.cvtColor(masked_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.transform(masked_rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            deep_vec = self.cnn(tensor).squeeze(0).cpu().numpy().astype(np.float32)

        hybrid_vector = np.concatenate([stats_t["vector"], stats_u["vector"], cross_vec, deep_vec])
        return hybrid_vector, {"t_zone": stats_t, "u_zone": stats_u, "oil_ratio": round(oil_ratio, 2)}
