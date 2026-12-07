import cv2
import numpy as np


class AnatomicalSkinSegmenter:
    """Boc tach doc lap vung chu T (Tran, Mui, Cam) va vung chu U (Hai ben ma)."""

    def __init__(self):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

    def _skin_validity_mask(self, img_bgr: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
        lower = np.array([60, 130, 80], dtype=np.uint8)
        upper = np.array([255, 185, 140], dtype=np.uint8)
        mask = cv2.inRange(ycrcb, lower, upper)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    def segment(self, img_bgr: np.ndarray) -> dict:
        h, w, _ = img_bgr.shape
        mask_t = np.zeros((h, w), dtype=np.uint8)
        mask_u = np.zeros((h, w), dtype=np.uint8)

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))
        if len(faces) > 0:
            face_detected = True
            fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        else:
            face_detected = False
            fx, fy, fw, fh = int(w * 0.15), int(h * 0.1), int(w * 0.7), int(h * 0.8)

        # Vung chu T: Dai tran + Truc song mui & cam
        cv2.rectangle(mask_t, (fx + int(fw * 0.2), fy + int(fh * 0.08)), (fx + int(fw * 0.8), fy + int(fh * 0.32)), 255, -1)
        cv2.rectangle(mask_t, (fx + int(fw * 0.36), fy + int(fh * 0.32)), (fx + int(fw * 0.64), fy + int(fh * 0.92)), 255, -1)

        # Vung chu U: Hai ben go ma trai & phai
        cv2.rectangle(mask_u, (fx + int(fw * 0.12), fy + int(fh * 0.42)), (fx + int(fw * 0.35), fy + int(fh * 0.78)), 255, -1)
        cv2.rectangle(mask_u, (fx + int(fw * 0.65), fy + int(fh * 0.42)), (fx + int(fw * 0.88), fy + int(fh * 0.78)), 255, -1)

        valid_skin = self._skin_validity_mask(img_bgr)
        if np.count_nonzero(cv2.bitwise_and(mask_t, valid_skin)) > 80:
            mask_t = cv2.bitwise_and(mask_t, valid_skin)
        if np.count_nonzero(cv2.bitwise_and(mask_u, valid_skin)) > 80:
            mask_u = cv2.bitwise_and(mask_u, valid_skin)

        mask_full = cv2.bitwise_or(mask_t, mask_u)
        roi_vis, heatmap_vis = self._render_visuals(img_bgr, mask_t, mask_u, mask_full)

        return {
            "face_detected": face_detected,
            "mask_t": mask_t,
            "mask_u": mask_u,
            "mask_full": mask_full,
            "roi_vis_bgr": roi_vis,
            "heatmap_vis_bgr": heatmap_vis,
        }

    def _render_visuals(self, img_bgr: np.ndarray, mask_t: np.ndarray, mask_u: np.ndarray, mask_full: np.ndarray):
        overlay = img_bgr.copy()
        overlay[mask_t > 0] = (0, 165, 255)
        overlay[mask_u > 0] = (230, 216, 173)
        roi_vis = cv2.addWeighted(img_bgr, 0.62, overlay, 0.38, 0)

        for mask, color in [(mask_t, (0, 140, 255)), (mask_u, (255, 200, 0))]:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(roi_vis, contours, -1, color, 2)

        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:, :, 2].astype(np.float32)
        s_channel = hsv[:, :, 1].astype(np.float32)
        oil_intensity = np.clip((v_channel - 140.0) * (1.0 - s_channel / 255.0) * 2.2, 0, 255).astype(np.uint8)
        oil_intensity = cv2.GaussianBlur(oil_intensity, (15, 15), 0)
        heatmap_color = cv2.applyColorMap(oil_intensity, cv2.COLORMAP_JET)

        heatmap_vis = img_bgr.copy()
        skin_idx = mask_full > 0
        heatmap_vis[skin_idx] = cv2.addWeighted(img_bgr[skin_idx], 0.55, heatmap_color[skin_idx], 0.45, 0)
        return roi_vis, heatmap_vis
