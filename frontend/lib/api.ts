export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export type PredictionResponse = {
  filename: string | null;
  predicted_class: "with_mask" | "without_mask";
  label: string;
  confidence: number;
  confidence_percent: number;
  raw_score: number;
  inference_time_ms: number;
  note: string;
};

export type HealthResponse = {
  status: "ok" | "degraded";
  model_loaded: boolean;
  face_detector_loaded: boolean;
  model_file: string | null;
  model_parameters: number | null;
  input_size: number[];
  error: string | null;
};

export const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp", "image/bmp"];
export const MAX_FILE_MB = 5;

export class ApiError extends Error {}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const res = await fetch(`${API_URL}/health`, { signal, cache: "no-store" });
  if (!res.ok) throw new ApiError(`Health check failed (HTTP ${res.status}).`);
  return res.json();
}

export async function predictImage(file: File): Promise<PredictionResponse> {
  const form = new FormData();
  form.append("file", file);
  let res: Response;
  try {
    res = await fetch(`${API_URL}/predict-image`, { method: "POST", body: form });
  } catch {
    throw new ApiError(`Cannot reach the backend at ${API_URL}. Start it with: uvicorn app.main:app --port 8000`);
  }
  if (!res.ok) {
    let detail = `Request failed (HTTP ${res.status}).`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      /* keep default message */
    }
    throw new ApiError(detail);
  }
  return res.json();
}

export type FaceResult = {
  box: { x: number; y: number; width: number; height: number };
  detection_score: number;
  predicted_class: "with_mask" | "without_mask";
  label: string;
  confidence: number;
  confidence_percent: number;
  raw_score: number;
};

export type DetectResponse = {
  image: { width: number; height: number };
  faces: FaceResult[];
  summary: { total: number; with_mask: number; without_mask: number };
  timing_ms: { detection: number; classification: number; total: number };
  filename?: string | null;
};

/** Find and classify every face in an image or webcam frame (POST /detect-faces). */
export async function detectFaces(file: Blob, threshold: number, signal?: AbortSignal, filename = "frame.jpg"): Promise<DetectResponse> {
  const form = new FormData();
  form.append("file", file, filename);
  let res: Response;
  try {
    res = await fetch(`${API_URL}/detect-faces?threshold=${threshold.toFixed(2)}`, { method: "POST", body: form, signal });
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new ApiError(`Cannot reach the backend at ${API_URL}. Start it with: python -m uvicorn app.main:app --port 8000`);
  }
  if (!res.ok) {
    let detail = `Request failed (HTTP ${res.status}).`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      /* keep default message */
    }
    throw new ApiError(detail);
  }
  return res.json();
}
