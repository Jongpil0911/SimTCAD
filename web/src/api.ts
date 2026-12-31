import type {
  DeckContent,
  DeckItem,
  EngineKind,
  HealthInfo,
  ProgressEvent,
  RunDetail,
  RunSummary,
  TriagePayload,
} from "./types";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`HTTP ${res.status}: ${txt}`);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => jsonFetch<HealthInfo>("/api/health"),
  listDecks: () => jsonFetch<{ decks: DeckItem[] }>("/api/decks"),
  getDeck: (name: string) => jsonFetch<DeckContent>(`/api/decks/${encodeURIComponent(name)}`),
  saveDeck: (name: string, content: string) =>
    jsonFetch<{ saved: string; size: number }>(`/api/decks/${encodeURIComponent(name)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content }),
    }),
  startRun: (payload: {
    deck_name?: string;
    deck_content?: string;
    deck_ext?: string;
    engine: EngineKind;
    project_name?: string;
  }) =>
    jsonFetch<{ run_id: string; status: string }>("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  listRuns: () => jsonFetch<{ runs: RunSummary[] }>("/api/runs"),
  getRun: (id: string) => jsonFetch<RunDetail>(`/api/runs/${encodeURIComponent(id)}`),
  getTriage: () => jsonFetch<TriagePayload>("/api/triage"),
  uploadTriage: (payload: { summary?: unknown; runs?: unknown[] }) =>
    jsonFetch<TriagePayload>("/api/triage/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
};

export function subscribeRunProgress(
  runId: string,
  onEvent: (ev: ProgressEvent) => void,
  onClose?: () => void
): () => void {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${window.location.host}/ws/runs/${encodeURIComponent(runId)}`);
  ws.onmessage = (msg) => {
    try {
      onEvent(JSON.parse(msg.data) as ProgressEvent);
    } catch {
      // ignore malformed frame
    }
  };
  ws.onclose = () => onClose?.();
  return () => ws.close();
}
