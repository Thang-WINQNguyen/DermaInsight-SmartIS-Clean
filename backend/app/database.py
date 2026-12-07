from datetime import datetime
import uuid
from sqlalchemy import JSON, Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = "sqlite:///./derma_local.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class Customer(Base):
    __tablename__ = "customers"
    id = Column(String, primary_key=True, default=lambda: f"cus_{uuid.uuid4().hex[:8]}")
    spa_id = Column(String, index=True, nullable=False)
    full_name = Column(String, nullable=False)
    phone = Column(String, index=True, nullable=False)
    allergies = Column(JSON, default=list)
    created_at = Column(DateTime, default=datetime.utcnow)


class SkinScan(Base):
    __tablename__ = "skin_scans"
    id = Column(String, primary_key=True, default=lambda: f"scn_{uuid.uuid4().hex[:8]}")
    spa_id = Column(String, index=True, nullable=False)
    customer_id = Column(String, ForeignKey("customers.id"), nullable=True)
    skin_type = Column(String, nullable=False)
    skin_type_vi = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    t_zone_oiliness = Column(Float, nullable=False)
    u_zone_roughness = Column(Float, nullable=False)
    raw_analysis_json = Column(JSON, nullable=False)
    orig_url = Column(String)
    roi_url = Column(String)
    heatmap_url = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)


class ProductSKU(Base):
    __tablename__ = "product_skus"
    sku_id = Column(String, primary_key=True)
    spa_id = Column(String, index=True, nullable=False)
    name = Column(String, nullable=False)
    brand = Column(String, nullable=False)
    category = Column(String, nullable=False)
    price_vnd = Column(Integer, nullable=False)
    stock_quantity = Column(Integer, default=10)
    target_skin_types = Column(JSON, default=list)
    target_zone = Column(String, default="full")
    key_ingredients = Column(JSON, default=list)
    avoid_if_allergic_to = Column(JSON, default=list)
    description = Column(Text)


def init_db():
    Base.metadata.create_all(bind=engine)
