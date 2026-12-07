"use client";
import React from "react";
import {
  Legend,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
} from "recharts";

export interface ZoneMetrics {
  region_name: string;
  condition: string;
  oiliness_score: number;
  roughness_score: number;
  specular_highlight_ratio: number;
  lbp_entropy: number;
}

interface Props {
  tZone: ZoneMetrics;
  uZone: ZoneMetrics;
}

export default function RadarZoneChart({ tZone, uZone }: Props) {
  const data = [
    {
      metric: "Độ bóng dầu",
      TZone: Number(tZone.oiliness_score.toFixed(1)),
      UZone: Number(uZone.oiliness_score.toFixed(1)),
    },
    {
      metric: "Độ thô ráp",
      TZone: Number(tZone.roughness_score.toFixed(1)),
      UZone: Number(uZone.roughness_score.toFixed(1)),
    },
    {
      metric: "Phản xạ sáng",
      TZone: Math.min(100, Number((tZone.specular_highlight_ratio * 450).toFixed(1))),
      UZone: Math.min(100, Number((uZone.specular_highlight_ratio * 450).toFixed(1))),
    },
    {
      metric: "Kết cấu LBP",
      TZone: Math.min(100, Number((tZone.lbp_entropy * 20).toFixed(1))),
      UZone: Math.min(100, Number((uZone.lbp_entropy * 20).toFixed(1))),
    },
  ];

  return (
    <div className="w-full h-72 bg-slate-950/90 rounded-xl p-3 border border-slate-800">
      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-1 text-center">
        Đối chiếu chỉ số Vùng chữ T vs Vùng chữ U
      </h4>
      <ResponsiveContainer width="100%" height="90%">
        <RadarChart cx="50%" cy="50%" outerRadius="70%" data={data}>
          <PolarGrid stroke="#334155" />
          <PolarAngleAxis dataKey="metric" tick={{ fill: "#cbd5e1", fontSize: 11 }} />
          <PolarRadiusAxis angle={30} domain={[0, 100]} tick={{ fill: "#64748b", fontSize: 10 }} />
          <Radar name="Vùng chữ T" dataKey="TZone" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.35} />
          <Radar name="Vùng chữ U" dataKey="UZone" stroke="#38bdf8" fill="#38bdf8" fillOpacity={0.35} />
          <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", color: "#f8fafc" }} />
          <Legend wrapperStyle={{ fontSize: "12px", color: "#e2e8f0" }} />
        </RadarChart>
      </ResponsiveContainer>
    </div>
  );
}
