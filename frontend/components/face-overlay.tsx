import type { FaceResult } from "@/lib/api";

/** Bounding boxes + labels drawn as SVG over an image or video of size width x height (same aspect ratio). */
export function FaceOverlay({ width, height, faces }: { width: number; height: number; faces: FaceResult[] }) {
  const stroke = Math.max(2, Math.round(width / 240));
  const font = Math.max(12, Math.round(width / 36));
  return (
    <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="xMidYMid meet" className="pointer-events-none absolute inset-0 h-full w-full" aria-hidden data-testid="face-overlay">
      {faces.map((f, i) => {
        const masked = f.predicted_class === "with_mask";
        const color = masked ? "#0f6b5c" : "#b4541a";
        const text = `${f.label} ${Math.round(f.confidence_percent)}%`;
        const tw = text.length * font * 0.55 + 10;
        const th = font + 8;
        const ly = f.box.y - th >= 0 ? f.box.y - th : f.box.y;
        return (
          <g key={i} data-testid="face-box">
            <rect x={f.box.x} y={f.box.y} width={f.box.width} height={f.box.height} fill="none" stroke={color} strokeWidth={stroke} />
            <rect x={f.box.x} y={ly} width={tw} height={th} fill={color} />
            <text x={f.box.x + 5} y={ly + font} fontSize={font} fill="#ffffff" fontWeight={600} fontFamily="Segoe UI, system-ui, sans-serif">{text}</text>
          </g>
        );
      })}
    </svg>
  );
}
