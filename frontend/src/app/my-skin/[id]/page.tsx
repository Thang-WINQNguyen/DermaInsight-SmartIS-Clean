"use client";
import React, { useCallback, useEffect, useState } from "react";
import { Camera, RefreshCw, TrendingDown } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const API_BASE = "http://127.0.0.1:8000/api/v1";
const SPA_ID = "spa_hcm_01";

interface TimelinePoint {
  scan_id: string;
  date: string;
  skin_type_vi: string;
  t_zone_oiliness: number;
  u_zone_roughness: number;
  thumbnail_url: string;
}

interface HistoryResponse {
  customer: {
    customer_id: string;
    full_name: string;
    total_scans: number;
  };
  timeline: TimelinePoint[];
}

export default function CustomerQrTrackingPage() {
  const [customerId, setCustomerId] = useState<string>("");
  const [data, setData] = useState<HistoryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);

  useEffect(() => {
    const segments = window.location.pathname.split("/").filter(Boolean);
    const idFromUrl = decodeURIComponent(segments[segments.length - 1] || "");
    setCustomerId(idFromUrl);
  }, []);

  const fetchHistory = useCallback(async (id: string) => {
    if (!id || id === "[id]") {
      setLoading(false);
      return;
    }
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/customers/${id}/history`);
      const json = await res.json();
      if (res.ok) setData(json.data);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (customerId) {
      fetchHistory(customerId);
    }
  }, [customerId, fetchHistory]);

  const handleFollowUpScan = async (file: File) => {
    if (!customerId) return;
    setUploading(true);
    try {
      const formData = new FormData();
      formData.append("image", file);
      formData.append("spa_id", SPA_ID);
      formData.append("customer_id", customerId);

      const res = await fetch(`${API_BASE}/scans/analyze`, {
        method: "POST",
        body: formData,
      });
      if (res.ok) await fetchHistory(customerId);
    } finally {
      setUploading(false);
    }
  };

  if (loading) {
    return (
      <div className="min-h-screen bg-slate-950 text-slate-300 flex items-center justify-center">
        Đang tải hồ sơ làn da của bạn...
      </div>
    );
  }

  if (!data) {
    return (
      <div className="min-h-screen bg-slate-950 text-rose-400 flex items-center justify-center p-6 text-center">
        Không tìm thấy dữ liệu hồ sơ cho mã khách hàng này. Hãy mở trang này từ nút &ldquo;Mở thử trang khách&rdquo; tại quầy tư vấn (/counter).
      </div>
    );
  }

  const latest = data.timeline[data.timeline.length - 1];
  const first = data.timeline[0];
  const oilDiff = latest && first ? Number((latest.t_zone_oiliness - first.t_zone_oiliness).toFixed(1)) : 0;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 p-4 pb-12">
      <div className="max-w-lg mx-auto space-y-5">
        <header className="p-5 rounded-2xl bg-gradient-to-br from-emerald-900/50 to-slate-900 border border-emerald-700/40">
          <span className="text-xs uppercase tracking-wider text-emerald-400 font-semibold">
            Hồ Sơ Theo Dõi Làn Da Cá Nhân
          </span>
          <h1 className="text-xl font-bold mt-1">{data.customer.full_name}</h1>
          <p className="text-xs text-slate-300 mt-1">
            Tổng số lần kiểm tra: <strong>{data.customer.total_scans}</strong> • Tình trạng gần nhất:{" "}
            <strong className="text-emerald-300">{latest?.skin_type_vi || "Chưa có"}</strong>
          </p>
        </header>

        {data.timeline.length >= 2 && (
          <div className="p-4 rounded-2xl bg-slate-900 border border-slate-800 flex items-center gap-3">
            <TrendingDown className="w-8 h-8 text-emerald-400 shrink-0" />
            <div className="text-xs text-slate-300">
              <p className="font-semibold text-sm text-white">Tổng hợp tiến triển liệu trình</p>
              <p className="mt-0.5">
                Mức độ tiết dầu vùng chữ T thay đổi{" "}
                <strong className={oilDiff <= 0 ? "text-emerald-400" : "text-amber-400"}>
                  {oilDiff > 0 ? `+${oilDiff}` : oilDiff} điểm
                </strong>{" "}
                so với lần soi da đầu tiên.
              </p>
            </div>
          </div>
        )}

        <div className="p-4 rounded-2xl bg-slate-900 border border-slate-800">
          <h2 className="text-sm font-semibold mb-3">Biểu đồ theo dõi chỉ số vùng chữ T & chữ U</h2>
          <div className="w-full h-60">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.timeline}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="date" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <YAxis domain={[0, 100]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }} />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Line type="monotone" dataKey="t_zone_oiliness" name="Độ dầu vùng chữ T" stroke="#f59e0b" strokeWidth={2.5} />
                <Line type="monotone" dataKey="u_zone_roughness" name="Độ thô ráp vùng má" stroke="#38bdf8" strokeWidth={2.5} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <label className="w-full py-3.5 px-4 rounded-2xl bg-emerald-600 hover:bg-emerald-500 text-white font-semibold text-sm flex items-center justify-center gap-2 cursor-pointer shadow-lg">
          {uploading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Camera className="w-4 h-4" />}
          <span>{uploading ? "Đang phân tích ảnh cập nhật..." : "Chụp / Tải Ảnh Cập Nhật Tiến Triển Tại Nhà"}</span>
          <input
            type="file"
            accept="image/*"
            capture="user"
            className="hidden"
            disabled={uploading}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleFollowUpScan(f);
            }}
          />
        </label>

        <div className="space-y-3">
          <h2 className="text-sm font-semibold text-slate-300">Nhật ký kiểm tra</h2>
          {data.timeline
            .slice()
            .reverse()
            .map((item) => (
              <div key={item.scan_id} className="p-3 rounded-xl bg-slate-900 border border-slate-800 flex items-center gap-3">
                <img src={item.thumbnail_url} alt={item.date} className="w-16 h-16 rounded-lg object-cover border border-slate-700" />
                <div className="text-xs space-y-1">
                  <p className="text-slate-400">{item.date}</p>
                  <p className="font-semibold text-sm text-emerald-400">{item.skin_type_vi}</p>
                  <p className="text-slate-300">
                    Dầu chữ T: <strong>{item.t_zone_oiliness}</strong> • Khô vùng má: <strong>{item.u_zone_roughness}</strong>
                  </p>
                </div>
              </div>
            ))}
        </div>
      </div>
    </div>
  );
}