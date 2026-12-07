"use client";
import React, { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowLeft } from "lucide-react";
import SpaBiDashboard, { DashboardStats } from "@/components/SpaBiDashboard";

const FALLBACK_STATS: DashboardStats = {
  total_scans: 0,
  distribution: [
    { label: "Da hỗn hợp", count: 0, color: "#f59e0b" },
    { label: "Da dầu", count: 0, color: "#10b981" },
    { label: "Da khô", count: 0, color: "#38bdf8" },
  ],
  low_stock_alerts: [],
};

export default function AnalyticsPage() {
  const [stats, setStats] = useState<DashboardStats>(FALLBACK_STATS);

  useEffect(() => {
    fetch("http://127.0.0.1:8000/api/v1/analytics/spa/spa_hcm_01/dashboard")
      .then((res) => (res.ok ? res.json() : null))
      .then((json) => {
        if (json?.data) setStats(json.data);
      })
      .catch(() => {});
  }, []);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 p-6">
      <div className="max-w-6xl mx-auto space-y-6">
        <header className="flex items-center justify-between pb-4 border-b border-slate-800">
          <div>
            <span className="text-xs uppercase font-semibold text-sky-400">Business Intelligence</span>
            <h1 className="text-2xl font-bold mt-1">Phân Tích Dữ Liệu Khách Hàng & Tồn Kho Spa</h1>
          </div>
          <Link
            href="/counter"
            className="flex items-center gap-2 px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-sm"
          >
            <ArrowLeft className="w-4 h-4" />
            Quay lại quầy tư vấn
          </Link>
        </header>

        <SpaBiDashboard stats={stats} />
      </div>
    </div>
  );
}
