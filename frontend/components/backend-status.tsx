"use client";
import { useEffect, useState } from "react";
import { CircleAlert, CircleCheck, LoaderCircle, WifiOff } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { API_URL, fetchHealth, type HealthResponse } from "@/lib/api";

type State = { kind: "checking" } | { kind: "online"; health: HealthResponse } | { kind: "no-model"; health: HealthResponse } | { kind: "offline" };

export function BackendStatus() {
  const [state, setState] = useState<State>({ kind: "checking" });

  useEffect(() => {
    let alive = true;
    const check = async () => {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 5000);
      try {
        const health = await fetchHealth(ctrl.signal);
        if (alive) setState(health.model_loaded && health.face_detector_loaded ? { kind: "online", health } : { kind: "no-model", health });
      } catch {
        if (alive) setState({ kind: "offline" });
      } finally {
        clearTimeout(timer);
      }
    };
    check();
    const id = setInterval(check, 10000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, []);

  if (state.kind === "checking")
    return (
      <Badge variant="outline" aria-live="polite">
        <LoaderCircle className="h-3.5 w-3.5 animate-spin" /> Connecting to backend
      </Badge>
    );
  if (state.kind === "online")
    return (
      <Badge className="border-masked/30 bg-masked-soft text-masked" aria-live="polite" title={`${API_URL} · ${state.health.model_file}`}>
        <CircleCheck className="h-3.5 w-3.5" /> Backend online · model and face detector loaded
      </Badge>
    );
  if (state.kind === "no-model")
    return (
      <Badge className="border-unmasked/30 bg-unmasked-soft text-unmasked" aria-live="polite" title={state.health.error ?? undefined}>
        <CircleAlert className="h-3.5 w-3.5" /> Backend online · model or face detector missing
      </Badge>
    );
  return (
    <Badge className="border-destructive/30 bg-destructive/5 text-destructive" aria-live="polite" title={`Could not reach ${API_URL}`}>
      <WifiOff className="h-3.5 w-3.5" /> Backend offline
    </Badge>
  );
}
