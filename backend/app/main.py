from datetime import datetime
from pathlib import Path
import sys
import uuid

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from ai_engine.inference import SkinAnalysisEngine
from backend.app.database import Customer, ProductSKU, SessionLocal, SkinScan, init_db
from backend.app.rag_engine import SkincareRAGEngine
from backend.app.storage import LocalStorageService

app = FastAPI(title="DermaInsight Smart IS API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

Path("local_storage/skin-scans").mkdir(parents=True, exist_ok=True)
app.mount("/files", StaticFiles(directory="local_storage/skin-scans"), name="files")

init_db()
ai_engine = SkinAnalysisEngine()
storage = LocalStorageService()
rag_engine = SkincareRAGEngine()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@app.get("/")
def health_check():
    return {"status": "running", "message": "DermaInsight API dang hoat dong!", "swagger_docs": "http://127.0.0.1:8000/docs"}


@app.post("/api/v1/scans/analyze")
async def analyze_scan(
    image: UploadFile = File(...),
    spa_id: str = Form("spa_hcm_01"),
    customer_id: str | None = Form(None),
    db: Session = Depends(get_db),
):
    img_bytes = await image.read()
    result = ai_engine.analyze_facial_skin(img_bytes)

    scan_id = f"scn_{uuid.uuid4().hex[:8]}"
    bin_imgs = result.pop("binary_images")
    orig_url = storage.upload_bytes(f"{scan_id}_orig.jpg", bin_imgs["orig"])
    roi_url = storage.upload_bytes(f"{scan_id}_roi.png", bin_imgs["roi"])
    heat_url = storage.upload_bytes(f"{scan_id}_heatmap.png", bin_imgs["heatmap"])

    result["scan_id"] = scan_id
    result["created_at"] = datetime.utcnow().isoformat()
    result["visual_artifacts"] = {
        "original_image_url": orig_url,
        "roi_zones_url": roi_url,
        "oil_heatmap_url": heat_url,
    }

    db.add(SkinScan(
        id=scan_id,
        spa_id=spa_id,
        customer_id=customer_id,
        skin_type=result["overall_prediction"]["skin_type"],
        skin_type_vi=result["overall_prediction"]["skin_type_vi"],
        confidence=result["overall_prediction"]["confidence"],
        t_zone_oiliness=result["regional_analysis"]["t_zone"]["oiliness_score"],
        u_zone_roughness=result["regional_analysis"]["u_zone"]["roughness_score"],
        raw_analysis_json=result,
        orig_url=orig_url,
        roi_url=roi_url,
        heatmap_url=heat_url,
    ))
    db.commit()
    return {"status": "success", "data": result}


class CustomerProfileIn(BaseModel):
    full_name: str
    phone: str
    allergies: list[str] = []
    skin_concerns: list[str] = []


class RecommendRequest(BaseModel):
    scan_id: str
    spa_id: str = "spa_hcm_01"
    customer_profile: CustomerProfileIn


@app.post("/api/v1/consultations/recommend")
def recommend_consultation(req: RecommendRequest, db: Session = Depends(get_db)):
    scan = db.query(SkinScan).filter(SkinScan.id == req.scan_id, SkinScan.spa_id == req.spa_id).first()
    if not scan:
        raise HTTPException(status_code=404, detail="Khong tim thay ma lan quet da thuoc co so Spa nay.")

    clean_phone = req.customer_profile.phone.strip()
    # Bat buoc ket hop ca phone va spa_id de cach ly du lieu giua cac Spa (Multi-tenant Isolation)
    customer = (
        db.query(Customer)
        .filter(Customer.phone == clean_phone, Customer.spa_id == req.spa_id)
        .first()
    )
    if not customer:
        customer = Customer(
            spa_id=req.spa_id,
            full_name=req.customer_profile.full_name.strip(),
            phone=clean_phone,
            allergies=req.customer_profile.allergies,
        )
        db.add(customer)
        db.commit()
        db.refresh(customer)
    else:
        customer.full_name = req.customer_profile.full_name.strip()
        customer.allergies = req.customer_profile.allergies
        db.commit()

    scan.customer_id = customer.id
    db.commit()

    rec_output = rag_engine.recommend(
        db=db,
        spa_id=req.spa_id,
        scan_data=scan.raw_analysis_json,
        allergies=req.customer_profile.allergies,
        concerns=req.customer_profile.skin_concerns,
    )
    return {
        "status": "success",
        "data": {
            "consultation_id": f"con_{uuid.uuid4().hex[:8]}",
            "customer_id": customer.id,
            "b2c_qr_link": f"http://localhost:3000/my-skin/{customer.id}",
            **rec_output,
        },
    }


@app.get("/api/v1/customers/lookup")
def lookup_customer_by_phone(phone: str, spa_id: str = "spa_hcm_01", db: Session = Depends(get_db)):
    clean_phone = phone.strip()
    customer = (
        db.query(Customer)
        .filter(Customer.phone == clean_phone, Customer.spa_id == spa_id)
        .first()
    )
    if not customer:
        return {"status": "success", "found": False, "data": None}

    total_scans = db.query(SkinScan).filter(SkinScan.customer_id == customer.id).count()
    return {
        "status": "success",
        "found": True,
        "data": {
            "customer_id": customer.id,
            "full_name": customer.full_name,
            "phone": customer.phone,
            "allergies": customer.allergies or [],
            "total_scans": total_scans,
        },
    }


@app.get("/api/v1/customers/{customer_id}/history")
def customer_history(customer_id: str, db: Session = Depends(get_db)):
    customer = db.query(Customer).filter(Customer.id == customer_id).first()
    if not customer:
        raise HTTPException(status_code=404, detail="Khong tim thay ho so khach hang.")

    scans = db.query(SkinScan).filter(SkinScan.customer_id == customer_id).order_by(SkinScan.created_at.asc()).all()
    timeline = [
        {
            "scan_id": s.id,
            "date": s.created_at.strftime("%Y-%m-%d"),
            "skin_type_vi": s.skin_type_vi,
            "t_zone_oiliness": s.t_zone_oiliness,
            "u_zone_roughness": s.u_zone_roughness,
            "thumbnail_url": s.roi_url,
        }
        for s in scans
    ]
    return {
        "status": "success",
        "data": {
            "customer": {"customer_id": customer.id, "full_name": customer.full_name, "total_scans": len(scans)},
            "timeline": timeline,
        },
    }


@app.get("/api/v1/analytics/spa/{spa_id}/dashboard")
def spa_bi_dashboard(spa_id: str, db: Session = Depends(get_db)):
    total_scans = db.query(SkinScan).filter(SkinScan.spa_id == spa_id).count()
    rows = db.query(SkinScan.skin_type_vi, func.count(SkinScan.id)).filter(SkinScan.spa_id == spa_id).group_by(SkinScan.skin_type_vi).all()
    palette = ["#f59e0b", "#10b981", "#38bdf8", "#a78bfa"]
    distribution = [{"label": label, "count": count, "color": palette[i % len(palette)]} for i, (label, count) in enumerate(rows)]
    low_stocks = db.query(ProductSKU).filter(ProductSKU.spa_id == spa_id, ProductSKU.stock_quantity <= 15).all()
    return {
        "status": "success",
        "data": {
            "total_scans": total_scans,
            "distribution": distribution,
            "low_stock_alerts": [{"sku_id": s.sku_id, "name": s.name, "stock_quantity": s.stock_quantity} for s in low_stocks],
        },
    }
