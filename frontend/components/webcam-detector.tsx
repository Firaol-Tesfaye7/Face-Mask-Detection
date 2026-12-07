"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { Camera, CameraOff, CircleAlert, LoaderCircle, ShieldAlert, ShieldCheck, Users } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { FaceOverlay } from "@/components/face-overlay";
import { detectFaces, type DetectResponse } from "@/lib/api";

const RATES = [2, 4, 8];
const MAX_CONSECUTIVE_FAILURES = 5;

function cameraErrorMessage(e: unknown): string {
  const name = e instanceof DOMException ? e.name : "";
  if (name === "NotAllowedError" || name === "SecurityError") return "Camera permission was denied. Allow camera access in the browser address bar, then press Start camera again.";
  if (name === "NotFoundError" || name === "OverconstrainedError") return "No camera was found on this computer.";
  if (name === "NotReadableError") return "The camera is being used by another application. Close it and try again.";
  return e instanceof Error ? e.message : "The camera could not be started.";
}

export function WebcamDetector() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const runningRef = useRef(false);
  const abortRef = useRef<AbortController | null>(null);
  const timerRef = useRef<number | null>(null);
  const thresholdRef = useRef(0.5);
  const rateRef = useRef(4);
  const stampsRef = useRef<number[]>([]);
  const failsRef = useRef(0);

  const [running, setRunning] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<DetectResponse | null>(null);
  const [threshold, setThreshold] = useState(0.5);
  const [rate, setRate] = useState(4);
  const [latency, setLatency] = useState<number | null>(null);
  const [fps, setFps] = useState<number | null>(null);

  useEffect(() => { thresholdRef.current = threshold; }, [threshold]);
  useEffect(() => { rateRef.current = rate; }, [rate]);

  const stop = useCallback(() => {
    runningRef.current = false;
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    abortRef.current?.abort();
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setRunning(false); setResult(null); setFps(null); setLatency(null);
  }, []);

  useEffect(() => () => stop(), [stop]);

  const tick = useCallback(async () => {
    if (!runningRef.current) return;
    const t0 = performance.now();
    const video = videoRef.current;
    try {
      if (video && video.videoWidth > 0 && !document.hidden) {
        const scale = Math.min(1, 640 / video.videoWidth);
        const w = Math.round(video.videoWidth * scale), h = Math.round(video.videoHeight * scale);
        const canvas = canvasRef.current ?? (canvasRef.current = document.createElement("canvas"));
        canvas.width = w; canvas.height = h;
        canvas.getContext("2d")?.drawImage(video, 0, 0, w, h);
        const blob: Blob | null = await new Promise((r) => canvas.toBlob(r, "image/jpeg", 0.7));
        if (blob) {
          abortRef.current = new AbortController();
          const res = await detectFaces(blob, thresholdRef.current, abortRef.current.signal);
          if (!runningRef.current) return;
          setResult(res); setLatency(Math.round(performance.now() - t0)); setError(null); failsRef.current = 0;
          const stamps = (stampsRef.current = [...stampsRef.current, performance.now()].slice(-10));
          if (stamps.length >= 2) setFps(Math.round(((stamps.length - 1) / ((stamps[stamps.length - 1] - stamps[0]) / 1000)) * 10) / 10);
        }
      }
    } catch (e) {
      if (!runningRef.current || (e instanceof DOMException && e.name === "AbortError")) return;
      failsRef.current += 1;
      const msg = e instanceof Error ? e.message : "Request failed.";
      if (failsRef.current >= MAX_CONSECUTIVE_FAILURES) { stop(); setError(`Stopped after repeated failures. ${msg}`); return; }
      setError(msg);
    }
    if (!runningRef.current) return;
    timerRef.current = window.setTimeout(tick, Math.max(0, 1000 / rateRef.current - (performance.now() - t0)));
  }, [stop]);

  const start = async () => {
    setError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("Camera access is not available here. Open this page at http://localhost:3000 or over HTTPS.");
      return;
    }
    setStarting(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false });
      streamRef.current = stream;
      const video = videoRef.current;
      if (!video) { stream.getTracks().forEach((t) => t.stop()); return; }
      video.srcObject = stream;
      await video.play();
      runningRef.current = true; stampsRef.current = []; failsRef.current = 0;
      setRunning(true);
      void tick();
    } catch (e) {
      streamRef.current?.getTracks().forEach((t) => t.stop()); streamRef.current = null;
      setError(cameraErrorMessage(e));
    } finally {
      setStarting(false);
    }
  };

  const s = result?.summary;
  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
      <Card>
        <CardHeader>
          <CardTitle>Live camera</CardTitle>
          <CardDescription>Frames are sent to your own backend, analysed in memory and not stored.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="relative aspect-[4/3] w-full overflow-hidden rounded-lg bg-primary/95" data-testid="camera-box">
            <video ref={videoRef} playsInline muted autoPlay className="h-full w-full object-contain" aria-label="Camera preview" />
            {running && result && <FaceOverlay width={result.image.width} height={result.image.height} faces={result.faces} />}
            {!running && (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 text-primary-foreground/80">
                <CameraOff className="h-10 w-10" aria-hidden /><p>Camera is off</p>
              </div>
            )}
          </div>
          {error && (
            <Alert variant="destructive"><CircleAlert className="h-4 w-4" /><AlertTitle>{running ? "Connection problem" : "Camera"}</AlertTitle><AlertDescription>{error}</AlertDescription></Alert>
          )}
          <div className="flex flex-wrap items-center gap-3">
            {running ? (
              <Button onClick={stop} variant="outline" size="lg"><CameraOff className="h-4 w-4" /> Stop camera</Button>
            ) : (
              <Button onClick={start} disabled={starting} size="lg">
                {starting ? <><LoaderCircle className="h-4 w-4 animate-spin" /> Starting…</> : <><Camera className="h-4 w-4" /> Start camera</>}
              </Button>
            )}
            <label className="flex items-center gap-2 text-sm">
              <span className="font-medium">Speed</span>
              <select value={rate} onChange={(e) => setRate(Number(e.target.value))} className="h-10 rounded-md border bg-card px-2 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring" aria-label="Maximum frames per second">
                {RATES.map((r) => <option key={r} value={r}>up to {r} per second</option>)}
              </select>
            </label>
          </div>
          <div className="space-y-1">
            <label htmlFor="cam-threshold" className="flex justify-between text-sm font-medium">
              <span>Face detection threshold</span><span className="tabular-nums text-muted-foreground">{Math.round(threshold * 100)}%</span>
            </label>
            <input id="cam-threshold" type="range" min={20} max={95} step={5} value={Math.round(threshold * 100)} onChange={(e) => setThreshold(Number(e.target.value) / 100)} className="w-full accent-[hsl(var(--masked))]" />
          </div>
        </CardContent>
      </Card>

      <Card aria-live="polite">
        <CardHeader>
          <CardTitle>Live counts</CardTitle>
          <CardDescription>{running ? "Updating continuously." : "Start the camera to begin."}</CardDescription>
        </CardHeader>
        <CardContent className="space-y-5">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 lg:grid-cols-1 xl:grid-cols-3">
            <div className="rounded-lg bg-secondary p-4"><Users className="mb-1 h-5 w-5 text-muted-foreground" aria-hidden /><p className="text-3xl font-semibold tabular-nums" data-testid="cam-total">{s ? s.total : "–"}</p><p className="text-sm text-muted-foreground">faces</p></div>
            <div className="rounded-lg bg-masked-soft p-4 text-masked"><ShieldCheck className="mb-1 h-5 w-5" aria-hidden /><p className="text-3xl font-semibold tabular-nums" data-testid="cam-mask">{s ? s.with_mask : "–"}</p><p className="text-sm">with mask</p></div>
            <div className="rounded-lg bg-unmasked-soft p-4 text-unmasked"><ShieldAlert className="mb-1 h-5 w-5" aria-hidden /><p className="text-3xl font-semibold tabular-nums" data-testid="cam-nomask">{s ? s.without_mask : "–"}</p><p className="text-sm">without mask</p></div>
          </div>
          <dl className="grid grid-cols-2 gap-3 text-sm">
            <div><dt className="text-muted-foreground">Round trip</dt><dd className="tabular-nums" data-testid="cam-latency">{latency !== null ? `${latency} ms` : "–"}</dd></div>
            <div><dt className="text-muted-foreground">Updates per second</dt><dd className="tabular-nums" data-testid="cam-fps">{fps !== null ? fps : "–"}</dd></div>
          </dl>
          <Alert>
            <CircleAlert className="h-4 w-4" />
            <AlertTitle>Good to know</AlertTitle>
            <AlertDescription>Faces covered by a mask are found less reliably than uncovered ones, and results are best in good, even light with faces facing the camera.</AlertDescription>
          </Alert>
        </CardContent>
      </Card>
    </div>
  );
}
