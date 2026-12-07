"use client";
import React, { useEffect, useRef, useState } from "react";

interface Props {
  onCaptureValidImage: (file: File, brightness: number) => void;
}

export default function SmartSkinCamera({ onCaptureValidImage }: Props) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [brightness, setBrightness] = useState<number>(0);
  const [statusMsg, setStatusMsg] = useState<string>("Đang khởi động camera...");
  const [isReady, setIsReady] = useState<boolean>(false);
  const [hasCamera, setHasCamera] = useState<boolean>(true);

  useEffect(() => {
    let stream: MediaStream | null = null;

    if (!navigator.mediaDevices?.getUserMedia) {
      setHasCamera(false);
      setStatusMsg("Trình duyệt không hỗ trợ webcam — Hãy dùng nút tải ảnh bên dưới.");
      return;
    }

    navigator.mediaDevices
      .getUserMedia({ video: { facingMode: "user", width: 640, height: 480 } })
      .then((s) => {
        stream = s;
        if (videoRef.current) videoRef.current.srcObject = s;
      })
      .catch(() => {
        setHasCamera(false);
        setStatusMsg("Không tìm thấy webcam — Hãy dùng nút tải ảnh bên dưới để kiểm thử.");
      });

    const interval = setInterval(() => {
      if (!videoRef.current || !canvasRef.current || videoRef.current.readyState < 2) return;
      const ctx = canvasRef.current.getContext("2d");
      if (!ctx) return;

      ctx.drawImage(videoRef.current, 0, 0, 160, 120);
      const frame = ctx.getImageData(40, 20, 80, 80).data;

      let sumLum = 0;
      for (let i = 0; i < frame.length; i += 4) {
        sumLum += 0.299 * frame[i] + 0.587 * frame[i + 1] + 0.114 * frame[i + 2];
      }
      const avgLum = Math.round(sumLum / (frame.length / 4));
      setBrightness(avgLum);

      if (avgLum < 75) {
        setIsReady(false);
        setStatusMsg(`Ánh sáng quá tối (${avgLum}/255) — Vui lòng hướng mặt về phía nguồn sáng`);
      } else if (avgLum > 225) {
        setIsReady(false);
        setStatusMsg(`Ánh sáng bị chói lóa (${avgLum}/255) — Vui lòng tránh đèn chiếu thẳng`);
      } else {
        setIsReady(true);
        setStatusMsg(`Độ sáng đạt chuẩn (${avgLum}/255) — Đặt khuôn mặt vào khung oval để chụp`);
      }
    }, 300);

    return () => {
      clearInterval(interval);
      stream?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  const handleCapture = () => {
    if (!videoRef.current || !isReady) return;
    const captureCanvas = document.createElement("canvas");
    captureCanvas.width = videoRef.current.videoWidth;
    captureCanvas.height = videoRef.current.videoHeight;
    captureCanvas.getContext("2d")?.drawImage(videoRef.current, 0, 0);

    captureCanvas.toBlob((blob) => {
      if (blob) {
        const file = new File([blob], "facial_scan.jpg", { type: "image/jpeg" });
        onCaptureValidImage(file, brightness);
      }
    }, "image/jpeg", 0.95);
  };

  return (
    <div className="flex flex-col items-center gap-4 p-4 bg-slate-900 rounded-2xl border border-slate-800">
      {hasCamera ? (
        <div className="relative w-full max-w-md overflow-hidden rounded-xl bg-slate-950">
          <video ref={videoRef} autoPlay playsInline muted className="w-full scale-x-[-1]" />
          <div
            className={`absolute inset-0 m-auto w-48 h-64 rounded-full border-4 pointer-events-none transition-colors ${
              isReady ? "border-emerald-400 shadow-[0_0_25px_rgba(52,211,153,0.5)]" : "border-amber-400"
            }`}
          />
        </div>
      ) : (
        <div className="w-full py-8 px-4 rounded-xl bg-slate-950 border border-slate-800 text-center text-xs text-slate-400">
          Chế độ Demo không dùng Webcam đang bật
        </div>
      )}
      <canvas ref={canvasRef} width={160} height={120} className="hidden" />
      <p className={`text-xs font-medium text-center ${isReady ? "text-emerald-400" : "text-amber-400"}`}>
        {statusMsg}
      </p>
      {hasCamera && (
        <button
          onClick={handleCapture}
          disabled={!isReady}
          className="px-6 py-2.5 rounded-xl font-semibold text-sm text-white bg-emerald-600 hover:bg-emerald-500 disabled:bg-slate-700 disabled:cursor-not-allowed transition"
        >
          Chụp & Phân Tích Da Đa Vùng
        </button>
      )}
    </div>
  );
}
