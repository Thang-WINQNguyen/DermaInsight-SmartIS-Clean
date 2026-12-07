"use client";
import React, { useEffect, useState } from "react";
import Link from "next/link";
import { QRCodeSVG } from "qrcode.react";
import { Activity, AlertCircle, BarChart3, CheckCircle2, Sparkles, Upload } from "lucide-react";
import SmartSkinCamera from "@/components/SmartSkinCamera";
import RadarZoneChart, { ZoneMetrics } from "@/components/RadarZoneChart";

const API_BASE = "http://127.0.0.1:8000/api/v1";
const SPA_ID = "spa_hcm_01";

interface ScanResponseData {
  scan_id: string;
  overall_prediction: {
    skin_type: string;
    skin_type_vi: string;
    confidence: number;
  };
  regional_analysis: {
    t_zone: ZoneMetrics;
    u_zone: ZoneMetrics;
  };
  explainable_insights: string[];
  visual_artifacts: {
    original_image_url: string;
    roi_zones_url: string;
    oil_heatmap_url: string;
  };
  processing_time_ms: number;
}

interface RecommendedSKU {
  sku_id: string;
  name: string;
  brand: string;
  category: string;
  price_vnd: number;
  stock_quantity: number;
  target_zone: string;
  match_reason: string;
}

interface ConsultationData {
  consultation_id: string;
  customer_id: string;
  b2c_qr_link: string;
  rag_consultation: {
    clinical_summary: string;
    ingredients_to_prioritize: string[];
    ingredients_to_avoid: string[];
    routine: {
      morning: string[];
      evening: string[];
    };
  };
  recommended_skus: RecommendedSKU[];
}

export default function CounterConsultationPage() {
  const [loadingScan, setLoadingScan] = useState(false);
  const [loadingRec, setLoadingRec] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [scanResult, setScanResult] = useState<ScanResponseData | null>(null);
  const [consultation, setConsultation] = useState<ConsultationData | null>(null);

  const [fullName, setFullName] = useState("Nguyễn Minh Anh");
  const [phone, setPhone] = useState("0909123456");
  const [allergies, setAllergies] = useState<string[]>(["alcohol"]);

  const [customerStatus, setCustomerStatus] = useState<{ found: boolean; total_scans: number } | null>(null);

  useEffect(() => {
    const cleanPhone = phone.trim();
    if (cleanPhone.length < 9) {
      setCustomerStatus(null);
      return;
    }

  const timer = setTimeout(async () => {
    try {
      const res = await fetch(
        `${API_BASE}/customers/lookup?phone=${encodeURIComponent(cleanPhone)}&spa_id=${SPA_ID}`
      );
      if (!res.ok) return;
      const json = await res.json();
      if (json.found && json.data) {
        setFullName(json.data.full_name);
        setAllergies(json.data.allergies || []);
        setCustomerStatus({ found: true, total_scans: json.data.total_scans || 0 });
      } else {
        setCustomerStatus({ found: false, total_scans: 0 });
      }
    } catch {
      // Bỏ qua lỗi kết nối tạm thời lúc đang nhập
    }
  }, 400);

  return () => clearTimeout(timer);
}, [phone]);

  const toggleAllergy = (item: string) => {
    setAllergies((prev) => (prev.includes(item) ? prev.filter((x) => x !== item) : [...prev, item]));
  };

  const handleAnalyzeImage = async (file: File) => {
    setLoadingScan(true);
    setErrorMsg(null);
    setConsultation(null);

    try {
      const formData = new FormData();
      formData.append("image", file);
      formData.append("spa_id", SPA_ID);

      const res = await fetch(`${API_BASE}/scans/analyze`, {
        method: "POST",
        body: formData,
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.detail || "Lỗi phân tích hình ảnh");
      setScanResult(json.data);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : "Không thể kết nối máy chủ AI (cổng 8000).");
    } finally {
      setLoadingScan(false);
    }
  };

  const handleGenerateRecommendation = async () => {
    if (!scanResult) return;
    setLoadingRec(true);
    setErrorMsg(null);

    try {
      const res = await fetch(`${API_BASE}/consultations/recommend`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scan_id: scanResult.scan_id,
          spa_id: SPA_ID,
          customer_profile: {
            full_name: fullName,
            phone: phone,
            allergies: allergies,
            skin_concerns: ["large_pores", "hydration_balance"],
          },
        }),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.detail || "Lỗi tạo phác đồ tư vấn");
      setConsultation(json.data);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : "Không thể tạo phác đồ RAG.");
    } finally {
      setLoadingRec(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 p-6">
      <header className="max-w-7xl mx-auto flex flex-wrap items-center justify-between gap-4 pb-6 border-b border-slate-800">
        <div>
          <span className="text-xs font-semibold uppercase tracking-widest text-emerald-400">
            DermaInsight Smart IS • B2B Point-of-Sale
          </span>
          <h1 className="text-2xl font-bold mt-1">Hệ Thống Phân Tích Da Đa Vùng & Tư Vấn Thông Minh</h1>
        </div>
        <Link
          href="/analytics"
          className="flex items-center gap-2 px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-sm font-medium border border-slate-700"
        >
          <BarChart3 className="w-4 h-4 text-sky-400" />
          Báo cáo BI Quản trị Spa
        </Link>
      </header>

      {errorMsg && (
        <div className="max-w-7xl mx-auto mt-4 p-4 rounded-xl bg-rose-950/60 border border-rose-700 text-rose-200 flex items-center gap-2 text-sm">
          <AlertCircle className="w-5 h-5 shrink-0" />
          <span>{errorMsg}</span>
        </div>
      )}

      <main className="max-w-7xl mx-auto mt-6 grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="lg:col-span-5 flex flex-col gap-5">
          <SmartSkinCamera onCaptureValidImage={(file) => handleAnalyzeImage(file)} />

          <label className="flex items-center justify-center gap-2 p-3.5 rounded-xl border border-dashed border-emerald-600/60 hover:border-emerald-400 bg-slate-900 cursor-pointer text-sm text-emerald-300 font-medium transition">
            <Upload className="w-4 h-4 text-emerald-400" />
            <span>Tải ảnh khuôn mặt từ máy tính để kiểm thử</span>
            <input
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleAnalyzeImage(f);
              }}
            />
          </label>

          <div className="p-5 rounded-2xl bg-slate-900 border border-slate-800 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h2 className="font-semibold text-base text-slate-200">Hồ sơ khách hàng tại quầy</h2>
              {customerStatus?.found && (
                <span className="px-2.5 py-0.5 rounded-full text-[11px] font-medium bg-emerald-500/20 border border-emerald-500/40 text-emerald-300">
                  Khách quen • Đã soi da {customerStatus.total_scans} lần
                </span>
              )}
              {customerStatus && !customerStatus.found && (
                <span className="px-2.5 py-0.5 rounded-full text-[11px] font-medium bg-sky-500/20 border border-sky-500/40 text-sky-300">
                  Khách hàng mới
                </span>
              )}
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-slate-400 mb-1">Họ và tên</label>
                <input
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-sm"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Số điện thoại (ID định danh)</label>
                <input
                  value={phone}
                  onChange={(e) => setPhone(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-sm"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs text-slate-400 mb-2">Thành phần cần tránh (Tiền sử kích ứng)</label>
              <div className="flex flex-wrap gap-2">
                {[
                  { id: "alcohol", label: "Cồn khô (Alcohol)" },
                  { id: "fragrance", label: "Hương liệu (Parfum)" },
                  { id: "salicylic acid", label: "BHA nồng độ cao" },
                ].map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => toggleAllergy(item.id)}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition ${
                      allergies.includes(item.id)
                        ? "bg-amber-500/20 border-amber-500 text-amber-300"
                        : "bg-slate-950 border-slate-700 text-slate-400"
                    }`}
                  >
                    {item.label}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </section>

        <section className="lg:col-span-7 flex flex-col gap-5">
          {loadingScan && (
            <div className="p-10 rounded-2xl bg-slate-900 border border-slate-800 text-center text-emerald-400 animate-pulse">
              Đang bóc tách vùng chữ T / chữ U và trích xuất đặc trưng quang học...
            </div>
          )}

          {!loadingScan && !scanResult && (
            <div className="p-12 rounded-2xl bg-slate-900/50 border border-slate-800 text-center text-slate-400">
              <Activity className="w-10 h-10 mx-auto mb-3 text-slate-600" />
              <p>Chụp ảnh khuôn mặt hoặc bấm tải ảnh mẫu ở cột bên trái để bắt đầu phân tích.</p>
            </div>
          )}

          {scanResult && (
            <div className="p-5 rounded-2xl bg-slate-900 border border-slate-800 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-800">
                <div>
                  <span className="text-xs text-slate-400">Kết luận phân loại Hybrid AI</span>
                  <h2 className="text-2xl font-bold text-emerald-400">
                    {scanResult.overall_prediction.skin_type_vi}
                  </h2>
                  {scanResult.overall_prediction.confidence < 0.75 && (
                    <span className="inline-block mt-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-amber-500/20 border border-amber-500/50 text-amber-300">
                      Cảnh báo: Độ tin cậy dưới 75% — Chuyên viên nên kiểm tra trực tiếp bằng máy soi da trước khi kê đơn
                    </span>
                  )}
                </div>
                <div className="flex gap-4 text-right">
                  <div>
                    <span className="block text-xs text-slate-400">Độ tin cậy</span>
                    <span className="text-lg font-bold text-sky-400">
                      {(scanResult.overall_prediction.confidence * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div>
                    <span className="block text-xs text-slate-400">Thời gian xử lý</span>
                    <span className="text-lg font-bold text-slate-200">{scanResult.processing_time_ms} ms</span>
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 items-center">
                <div className="grid grid-cols-2 gap-2">
                  <div className="bg-slate-950 p-2 rounded-xl border border-slate-800">
                    <img
                      src={scanResult.visual_artifacts.roi_zones_url}
                      alt="Phân vùng chữ T và U"
                      className="w-full h-40 object-cover rounded-lg"
                    />
                    <p className="text-[11px] text-center text-slate-400 mt-1.5">Phân vùng giải phẫu T / U</p>
                  </div>
                  <div className="bg-slate-950 p-2 rounded-xl border border-slate-800">
                    <img
                      src={scanResult.visual_artifacts.oil_heatmap_url}
                      alt="Bản đồ nhiệt bóng dầu"
                      className="w-full h-40 object-cover rounded-lg"
                    />
                    <p className="text-[11px] text-center text-slate-400 mt-1.5">Bản đồ nhiệt bóng nhờn</p>
                  </div>
                </div>

                <RadarZoneChart
                  tZone={scanResult.regional_analysis.t_zone}
                  uZone={scanResult.regional_analysis.u_zone}
                />
              </div>

              <div className="p-3.5 rounded-xl bg-slate-950 border border-slate-800 space-y-1.5">
                <span className="text-xs font-semibold uppercase text-amber-400">
                  Cơ sở giải thích định lượng (Explainable AI)
                </span>
                {scanResult.explainable_insights.map((line, i) => (
                  <p key={i} className="text-sm text-slate-300 flex items-start gap-2">
                    <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
                    <span>{line}</span>
                  </p>
                ))}
              </div>

              <button
                onClick={handleGenerateRecommendation}
                disabled={loadingRec}
                className="w-full py-3 rounded-xl font-semibold bg-sky-600 hover:bg-sky-500 disabled:bg-slate-700 text-white flex items-center justify-center gap-2 transition"
              >
                <Sparkles className="w-4 h-4" />
                {loadingRec
                  ? "Đang truy xuất kho SKU & Sinh phác đồ..."
                  : "Tạo Phác Đồ Chăm Sóc & Đối Khớp Kho Mỹ Phẩm"}
              </button>
            </div>
          )}

          {consultation && (
            <div className="p-5 rounded-2xl bg-slate-900 border border-sky-800/60 space-y-5">
              <div className="flex flex-col sm:flex-row justify-between gap-4 items-start sm:items-center pb-4 border-b border-slate-800">
                <div className="space-y-1 max-w-md">
                  <span className="text-xs font-semibold uppercase text-sky-400">Phác đồ cá nhân hóa (AI + RAG)</span>
                  <p className="text-sm text-slate-200">{consultation.rag_consultation.clinical_summary}</p>
                </div>

                <div className="flex items-center gap-3 bg-white p-3 rounded-xl text-slate-900 shrink-0">
                  <QRCodeSVG value={consultation.b2c_qr_link} size={76} />
                  <div className="text-xs max-w-[130px]">
                    <p className="font-bold">Quét mã QR B2C</p>
                    <p className="text-slate-600 mt-0.5">Xem báo cáo & theo dõi tiến triển</p>
                    <Link
                      href={`/my-skin/${consultation.customer_id}`}
                      target="_blank"
                      className="text-sky-600 underline font-medium mt-1 inline-block"
                    >
                      Mở thử trang khách
                    </Link>
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
                <div className="p-3.5 rounded-xl bg-slate-950 border border-slate-800">
                  <p className="font-semibold text-amber-400 mb-2">Chu trình Buổi Sáng</p>
                  <ul className="list-disc list-inside space-y-1 text-slate-300">
                    {consultation.rag_consultation.routine.morning.map((step, idx) => (
                      <li key={idx}>{step}</li>
                    ))}
                  </ul>
                </div>
                <div className="p-3.5 rounded-xl bg-slate-950 border border-slate-800">
                  <p className="font-semibold text-indigo-400 mb-2">Chu trình Buổi Tối</p>
                  <ul className="list-disc list-inside space-y-1 text-slate-300">
                    {consultation.rag_consultation.routine.evening.map((step, idx) => (
                      <li key={idx}>{step}</li>
                    ))}
                  </ul>
                </div>
              </div>

              <div>
                <h3 className="text-sm font-semibold text-slate-200 mb-3">
                  Sản phẩm đề xuất sẵn có trong kho ({consultation.recommended_skus.length} SKU phù hợp)
                </h3>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  {consultation.recommended_skus.map((sku) => (
                    <div
                      key={sku.sku_id}
                      className="p-3.5 rounded-xl bg-slate-950 border border-slate-800 flex flex-col justify-between"
                    >
                      <div>
                        <div className="flex justify-between items-start gap-2">
                          <span className="text-xs font-mono text-emerald-400">{sku.sku_id}</span>
                          <span className="text-[11px] px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                            Tồn kho: {sku.stock_quantity}
                          </span>
                        </div>
                        <p className="font-semibold text-sm mt-1">{sku.name}</p>
                        <p className="text-xs text-slate-400 mt-1">{sku.match_reason}</p>
                      </div>
                      <div className="mt-3 pt-2 border-t border-slate-800 flex justify-between items-center">
                        <span className="font-bold text-amber-400 text-sm">
                          {sku.price_vnd.toLocaleString("vi-VN")} đ
                        </span>
                        <span className="text-[11px] uppercase text-sky-400">Vùng: {sku.target_zone}</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
