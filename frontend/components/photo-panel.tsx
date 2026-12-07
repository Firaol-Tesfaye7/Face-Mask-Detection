"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { CircleAlert, ImageUp, LoaderCircle, ScanSearch, ShieldAlert, ShieldCheck, X } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { FaceOverlay } from "@/components/face-overlay";
import { ACCEPTED_TYPES, MAX_FILE_MB, detectFaces, predictImage, type DetectResponse, type PredictionResponse } from "@/lib/api";
import { cn } from "@/lib/utils";

type Mode = "detect" | "whole";
type Status = "idle" | "loading" | "done" | "error";

export function PhotoPanel() {
  const [mode, setMode] = useState<Mode>("detect");
  const [threshold, setThreshold] = useState(0.5);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [status, setStatus] = useState<Status>("idle");
  const [detect, setDetect] = useState<DetectResponse | null>(null);
  const [whole, setWhole] = useState<PredictionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => () => { if (previewUrl) URL.revokeObjectURL(previewUrl); }, [previewUrl]);

  const resetResults = () => { setDetect(null); setWhole(null); };

  const choose = useCallback((f: File | undefined | null) => {
    if (!f) return;
    setDetect(null); setWhole(null);
    if (!ACCEPTED_TYPES.includes(f.type)) {
      setFile(null); setPreviewUrl(null); setStatus("error");
      setError(`"${f.name}" is not a supported image. Choose a JPEG, PNG, WebP or BMP file.`);
      return;
    }
    if (f.size > MAX_FILE_MB * 1024 * 1024) {
      setFile(null); setPreviewUrl(null); setStatus("error");
      setError(`"${f.name}" is larger than ${MAX_FILE_MB} MB. Choose a smaller image.`);
      return;
    }
    setFile(f); setPreviewUrl(URL.createObjectURL(f)); setStatus("idle"); setError(null);
  }, []);

  const clear = () => {
    setFile(null); setPreviewUrl(null); resetResults(); setError(null); setStatus("idle");
    if (inputRef.current) inputRef.current.value = "";
  };

  const run = async () => {
    if (!file) return;
    setStatus("loading"); setError(null); resetResults();
    try {
      if (mode === "detect") setDetect(await detectFaces(file, threshold, undefined, file.name));
      else setWhole(await predictImage(file));
      setStatus("done");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Something went wrong.");
      setStatus("error");
    }
  };

  const switchMode = (m: Mode) => { setMode(m); resetResults(); if (status === "done") setStatus("idle"); };
  const masked = whole?.predicted_class === "with_mask";

  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <Card>
        <CardHeader>
          <CardTitle>1. Choose a photo</CardTitle>
          <CardDescription>JPEG, PNG, WebP or BMP, up to {MAX_FILE_MB} MB. Photos with several people work.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div role="group" aria-label="Analysis mode" className="grid grid-cols-2 gap-1 rounded-lg bg-secondary p-1 text-sm font-medium">
            {([["detect", "Find faces"], ["whole", "Whole image only"]] as const).map(([m, label]) => (
              <button key={m} type="button" aria-pressed={mode === m} onClick={() => switchMode(m)}
                className={cn("rounded-md px-3 py-2 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring", mode === m ? "bg-card shadow-sm" : "text-muted-foreground hover:text-foreground")}>
                {label}
              </button>
            ))}
          </div>

          {previewUrl ? (
            <div className="relative rounded-lg border bg-secondary p-2">
              <div className="relative mx-auto w-fit">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={previewUrl} alt="Selected image preview" className="block max-h-96 w-auto max-w-full" />
                {detect && <FaceOverlay width={detect.image.width} height={detect.image.height} faces={detect.faces} />}
              </div>
              <button type="button" onClick={clear} aria-label="Remove image"
                className="absolute right-2 top-2 rounded-full bg-card/90 p-1.5 shadow hover:bg-card focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
                <X className="h-4 w-4" />
              </button>
            </div>
          ) : (
            <label htmlFor="image-input"
              onDragOver={(e) => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)}
              onDrop={(e) => { e.preventDefault(); setDragging(false); choose(e.dataTransfer.files?.[0]); }}
              className={cn("flex h-56 cursor-pointer flex-col items-center justify-center gap-2 rounded-lg border-2 border-dashed px-4 text-center transition-colors focus-within:ring-2 focus-within:ring-ring", dragging ? "border-ring bg-secondary" : "hover:bg-secondary/60")}>
              <ImageUp className="h-8 w-8 text-muted-foreground" aria-hidden />
              <span className="font-medium">Select an image or drop it here</span>
              <span className="text-sm text-muted-foreground">{mode === "detect" ? "Every face will be found and classified" : "Use a cropped face"}</span>
            </label>
          )}
          <input ref={inputRef} id="image-input" type="file" accept={ACCEPTED_TYPES.join(",")} className="sr-only" onChange={(e) => choose(e.target.files?.[0])} />
          {file && <p className="truncate text-sm text-muted-foreground">{file.name} · {(file.size / 1024).toFixed(0)} KB</p>}

          {mode === "detect" && (
            <div className="space-y-1">
              <label htmlFor="photo-threshold" className="flex justify-between text-sm font-medium">
                <span>Face detection threshold</span><span className="tabular-nums text-muted-foreground">{Math.round(threshold * 100)}%</span>
              </label>
              <input id="photo-threshold" type="range" min={20} max={95} step={5} value={Math.round(threshold * 100)}
                onChange={(e) => setThreshold(Number(e.target.value) / 100)} className="w-full accent-[hsl(var(--masked))]" />
              <p className="text-xs text-muted-foreground">Lower finds more faces but may add false ones.</p>
            </div>
          )}

          <Button onClick={run} disabled={!file || status === "loading"} size="lg" className="w-full">
            {status === "loading" ? <><LoaderCircle className="h-4 w-4 animate-spin" /> Analysing…</> : <><ScanSearch className="h-4 w-4" /> {mode === "detect" ? "Find faces and check masks" : "Classify whole image"}</>}
          </Button>
        </CardContent>
      </Card>

      <Card aria-live="polite">
        <CardHeader>
          <CardTitle>2. Result</CardTitle>
          <CardDescription>{mode === "detect" ? "Face detector + trained CNN on the backend." : "Trained CNN applied to the whole image (milestone 1 mode)."}</CardDescription>
        </CardHeader>
        <CardContent className="space-y-5">
          {status === "error" && error && (
            <Alert variant="destructive"><CircleAlert className="h-4 w-4" /><AlertTitle>Could not analyse</AlertTitle><AlertDescription>{error}</AlertDescription></Alert>
          )}
          {status === "loading" && <div className="flex h-40 items-center justify-center gap-3 text-muted-foreground"><LoaderCircle className="h-5 w-5 animate-spin" /> Running the models…</div>}
          {status !== "loading" && !detect && !whole && status !== "error" && (
            <p className="flex h-40 items-center justify-center text-center text-muted-foreground">Choose a photo, then press the button.</p>
          )}

          {detect && status === "done" && (
            <div className="space-y-4" data-testid="detect-result">
              <div className="grid grid-cols-3 gap-3 text-center">
                <div className="rounded-lg bg-secondary p-3"><p className="text-2xl font-semibold tabular-nums" data-testid="count-total">{detect.summary.total}</p><p className="text-xs text-muted-foreground">faces found</p></div>
                <div className="rounded-lg bg-masked-soft p-3 text-masked"><p className="text-2xl font-semibold tabular-nums" data-testid="count-mask">{detect.summary.with_mask}</p><p className="text-xs">with mask</p></div>
                <div className="rounded-lg bg-unmasked-soft p-3 text-unmasked"><p className="text-2xl font-semibold tabular-nums" data-testid="count-nomask">{detect.summary.without_mask}</p><p className="text-xs">without mask</p></div>
              </div>
              {detect.summary.total === 0 ? (
                <Alert><CircleAlert className="h-4 w-4" /><AlertTitle>No face found</AlertTitle><AlertDescription>Try a clearer photo, a larger face, or lower the detection threshold.</AlertDescription></Alert>
              ) : (
                <ul className="divide-y rounded-lg border text-sm">
                  {detect.faces.map((f, i) => (
                    <li key={i} className="flex items-center justify-between gap-3 px-3 py-2">
                      <span className={cn("flex items-center gap-2 font-medium", f.predicted_class === "with_mask" ? "text-masked" : "text-unmasked")}>
                        {f.predicted_class === "with_mask" ? <ShieldCheck className="h-4 w-4" aria-hidden /> : <ShieldAlert className="h-4 w-4" aria-hidden />}Face {i + 1}: {f.label}
                      </span>
                      <span className="tabular-nums text-muted-foreground">{f.confidence_percent.toFixed(1)}% <span className="text-xs">(face {Math.round(f.detection_score * 100)}%)</span></span>
                    </li>
                  ))}
                </ul>
              )}
              <p className="text-xs text-muted-foreground">Total {detect.timing_ms.total.toFixed(0)} ms (detection {detect.timing_ms.detection.toFixed(0)} ms, classification {detect.timing_ms.classification.toFixed(0)} ms)</p>
            </div>
          )}

          {whole && status === "done" && (
            <div className={cn("space-y-5 rounded-lg p-5", masked ? "bg-masked-soft" : "bg-unmasked-soft")} data-testid="whole-result">
              <div className={cn("flex items-center gap-3", masked ? "text-masked" : "text-unmasked")}>
                {masked ? <ShieldCheck className="h-9 w-9" aria-hidden /> : <ShieldAlert className="h-9 w-9" aria-hidden />}
                <div><p className="text-sm font-medium">Prediction</p><p className="text-3xl font-semibold tracking-tight">{whole.label}</p></div>
              </div>
              <div className="space-y-2">
                <div className="flex items-baseline justify-between"><span className="text-sm font-medium">Confidence</span><span className="text-2xl font-semibold tabular-nums">{whole.confidence_percent.toFixed(1)}%</span></div>
                <Progress value={whole.confidence_percent} aria-label="Confidence" indicatorClassName={masked ? "bg-masked" : "bg-unmasked"} className="bg-card/70" />
              </div>
              <p className="text-xs text-muted-foreground">Raw score {whole.raw_score.toFixed(4)} · {whole.inference_time_ms.toFixed(0)} ms</p>
            </div>
          )}

          <Alert>
            <CircleAlert className="h-4 w-4" />
            <AlertTitle>{mode === "detect" ? "How to read this" : "Whole-image mode"}</AlertTitle>
            <AlertDescription>
              {mode === "detect"
                ? "Boxes show where faces were found. Masked faces are found less reliably than unmasked ones, so a missing box does not mean there is no person."
                : "The model classifies the whole image and does not find faces. Use a cropped photo of one face."}
            </AlertDescription>
          </Alert>
        </CardContent>
      </Card>
    </div>
  );
}
