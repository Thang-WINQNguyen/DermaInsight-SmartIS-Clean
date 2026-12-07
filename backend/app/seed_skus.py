import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.database import ProductSKU, SessionLocal, init_db

SAMPLE_SKUS = [
    {"sku_id": "SKU-001", "spa_id": "spa_hcm_01", "name": "Sữa Rửa Mặt Dịu Nhẹ pH 5.5", "brand": "DermaPure", "category": "Cleanser", "price_vnd": 290000, "stock_quantity": 25, "target_skin_types": ["combination", "oily", "dry", "normal"], "target_zone": "full", "key_ingredients": ["Panthenol", "Allantoin"], "avoid_if_allergic_to": [], "description": "Làm sạch dịu nhẹ không gây khô căng."},
    {"sku_id": "SKU-002", "spa_id": "spa_hcm_01", "name": "Serum Kiềm Dầu Niacinamide 5% + Zinc", "brand": "DermaLab", "category": "Serum", "price_vnd": 420000, "stock_quantity": 18, "target_skin_types": ["oily", "combination"], "target_zone": "t_zone", "key_ingredients": ["Niacinamide 5%", "Zinc PCA"], "avoid_if_allergic_to": [], "description": "Kiểm soát bã nhờn vùng chữ T và se lỗ chân lông."},
    {"sku_id": "SKU-003", "spa_id": "spa_hcm_01", "name": "Toner Làm Sạch Sâu BHA 1%", "brand": "SkinClinic", "category": "Toner", "price_vnd": 360000, "stock_quantity": 15, "target_skin_types": ["oily", "combination"], "target_zone": "t_zone", "key_ingredients": ["Salicylic Acid 1%", "Green Tea"], "avoid_if_allergic_to": ["salicylic acid"], "description": "Thông thoáng cổ nang lông vùng mũi và trán."},
    {"sku_id": "SKU-004", "spa_id": "spa_hcm_01", "name": "Kem Phục Hồi Cấp Ẩm Ceramide B5", "brand": "SkinCare Pro", "category": "Moisturizer", "price_vnd": 380000, "stock_quantity": 20, "target_skin_types": ["dry", "combination", "normal"], "target_zone": "u_zone", "key_ingredients": ["Ceramide NP", "Vitamin B5"], "avoid_if_allergic_to": [], "description": "Phục hồi vùng má khô ráp và củng cố hàng rào ẩm."},
    {"sku_id": "SKU-005", "spa_id": "spa_hcm_01", "name": "Gel Cấp Nước Hyaluronic Acid", "brand": "AquaDerma", "category": "Moisturizer", "price_vnd": 340000, "stock_quantity": 22, "target_skin_types": ["oily", "combination", "normal"], "target_zone": "full", "key_ingredients": ["Hyaluronic Acid", "Centella"], "avoid_if_allergic_to": [], "description": "Cấp nước tức thì không gây bít tắc."},
    {"sku_id": "SKU-006", "spa_id": "spa_hcm_01", "name": "Kem Chống Nắng Kiềm Dầu SPF50+", "brand": "SunShield", "category": "Sunscreen", "price_vnd": 450000, "stock_quantity": 30, "target_skin_types": ["oily", "combination", "normal"], "target_zone": "full", "key_ingredients": ["Zinc Oxide", "Niacinamide"], "avoid_if_allergic_to": [], "description": "Chống nắng phổ rộng khô thoáng suốt 6 giờ."},
]


def seed():
    init_db()
    db = SessionLocal()
    try:
        for item in SAMPLE_SKUS:
            if not db.query(ProductSKU).filter(ProductSKU.sku_id == item["sku_id"]).first():
                db.add(ProductSKU(**item))
        db.commit()
        print("[OK] Da nap thanh cong 6 san pham my pham mau vao SQLite (derma_local.db).")
    finally:
        db.close()


if __name__ == "__main__":
    seed()
