"use client";
import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export interface DashboardStats {
  total_scans: number;
  distribution: { label: string; count: number; color: string }[];
  low_stock_alerts: { sku_id: string; name: string; stock_quantity: number }[];
}

export default function SpaBiDashboard({ stats }: { stats: DashboardStats }) {
  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="p-5 rounded-2xl bg-slate-900 border border-slate-800">
          <p className="text-xs text-slate-400">Tổng lượt soi da tại quầy</p>
          <p className="text-3xl font-bold text-emerald-400 mt-1">{stats.total_scans}</p>
        </div>
        <div className="p-5 rounded-2xl bg-slate-900 border border-slate-800">
          <p className="text-xs text-slate-400">Nhóm da phổ biến nhất</p>
          <p className="text-xl font-bold text-amber-400 mt-1">
            {stats.distribution[0]?.label || "Da hỗn hợp"}
          </p>
        </div>
        <div className="p-5 rounded-2xl bg-slate-900 border border-slate-800">
          <p className="text-xs text-slate-400">Cảnh báo nhập hàng SKU</p>
          <p className="text-3xl font-bold text-sky-400 mt-1">{stats.low_stock_alerts.length} sản phẩm</p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="p-5 rounded-2xl bg-slate-900 border border-slate-800 h-80">
          <h3 className="text-sm font-semibold mb-3">Tỷ trọng phân bố loại da khách hàng</h3>
          <ResponsiveContainer width="100%" height="88%">
            <PieChart>
              <Pie data={stats.distribution} dataKey="count" nameKey="label" outerRadius={88} label>
                {stats.distribution.map((entry, idx) => (
                  <Cell key={idx} fill={entry.color} />
                ))}
              </Pie>
              <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }} />
            </PieChart>
          </ResponsiveContainer>
        </div>

        <div className="p-5 rounded-2xl bg-slate-900 border border-slate-800 h-80">
          <h3 className="text-sm font-semibold mb-3">Số lượng lượt quét theo nhóm da</h3>
          <ResponsiveContainer width="100%" height="88%">
            <BarChart data={stats.distribution}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="label" tick={{ fill: "#94a3b8", fontSize: 11 }} />
              <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
              <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }} />
              <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                {stats.distribution.map((entry, idx) => (
                  <Cell key={idx} fill={entry.color} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
