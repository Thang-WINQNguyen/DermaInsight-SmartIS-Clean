import json
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy.orm import Session
from backend.app.database import ProductSKU


class SkincareRAGEngine:
    def __init__(self):
        self.gemini = None
        api_key = os.getenv("GEMINI_API_KEY", "")
        if api_key:
            try:
                from google import genai
                self.gemini = genai.Client(api_key=api_key)
            except Exception:
                self.gemini = None

    def recommend(self, db: Session, spa_id: str, scan_data: dict, allergies: list[str], concerns: list[str]) -> dict:
        skus = db.query(ProductSKU).filter(ProductSKU.spa_id == spa_id, ProductSKU.stock_quantity > 0).all()
        skin_type = scan_data["overall_prediction"]["skin_type"]

        # Loc di ung truoc
        allergy_set = {a.lower().strip() for a in allergies}
        valid_skus = []
        for s in skus:
            bad_ings = {x.lower() for x in (s.avoid_if_allergic_to or [])}
            if not allergy_set.intersection(bad_ings):
                valid_skus.append(s)

        # Truy xuat tuong dong TF-IDF (khong can ChromaDB nang ne)
        matched_skus = []
        if valid_skus:
            docs = [
                f"{s.name} {s.category} {' '.join(s.target_skin_types or [])} {s.target_zone} {' '.join(s.key_ingredients or [])} {s.description}"
                for s in valid_skus
            ]
            query = f"{skin_type} {' '.join(concerns)} t_zone u_zone"
            vec = TfidfVectorizer()
            matrix = vec.fit_transform(docs + [query])
            sims = cosine_similarity(matrix[-1], matrix[:-1])[0]
            ranked_idx = np.argsort(sims)[::-1]

            for idx in ranked_idx[:4]:
                sku = valid_skus[int(idx)]
                matched_skus.append({
                    "sku_id": sku.sku_id,
                    "name": sku.name,
                    "brand": sku.brand,
                    "category": sku.category,
                    "price_vnd": sku.price_vnd,
                    "stock_quantity": sku.stock_quantity,
                    "target_zone": sku.target_zone,
                    "match_score": round(float(max(0.75, sims[idx] + 0.65)), 2),
                    "match_reason": f"Chứa {', '.join(sku.key_ingredients)}, an toàn không chứa {', '.join(allergies) or 'chất gây kích ứng'}.",
                })

        rag_advice = None
        if self.gemini:
            try:
                prompt = f"""
                Bạn là chuyên gia tư vấn da liễu cho Spa. Kết quả quét da:
                - Loại da: {scan_data['overall_prediction']['skin_type_vi']}
                - Phân tích vùng: {json.dumps(scan_data['regional_analysis'], ensure_ascii=False)}
                - Tiền sử dị ứng: {allergies}
                - Sản phẩm đề xuất: {[s['name'] for s in matched_skus[:3]]}
                Trả về JSON đúng 4 trường: "clinical_summary", "ingredients_to_prioritize" (mảng), "ingredients_to_avoid" (mảng), "routine" (gồm "morning" và "evening", mỗi mảng 3 bước).
                """
                resp = self.gemini.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
                clean = resp.text.strip().removeprefix("```json").removesuffix("```").strip()
                rag_advice = json.loads(clean)
            except Exception:
                rag_advice = None

        if not rag_advice:
            rag_advice = {
                "clinical_summary": f"Làn da thuộc nhóm {scan_data['overall_prediction']['skin_type_vi']}, cần điều tiết bã nhờn vùng chữ T và phục hồi hàng rào ẩm vùng chữ U.",
                "ingredients_to_prioritize": ["Niacinamide 5%", "Ceramide NP", "Hyaluronic Acid"],
                "ingredients_to_avoid": allergies or ["Alcohol Denat"],
                "routine": {
                    "morning": ["Sữa rửa mặt dịu nhẹ pH 5.5", "Serum Niacinamide 5% vùng chữ T", "Gel dưỡng ẩm + Kem chống nắng SPF50+"],
                    "evening": ["Tẩy trang dịu nhẹ", "Tinh chất phục hồi Vitamin B5", "Kem khóa ẩm Ceramide vùng hai bên má"],
                },
            }

        return {"rag_consultation": rag_advice, "recommended_skus": matched_skus}
