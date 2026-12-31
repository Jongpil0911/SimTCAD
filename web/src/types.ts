export type EngineKind = "rust" | "python";

export type TriageCategory =
  | "RUN_SIMTCAD"
  | "RUN_SIMTCAD_WITH_CAVEAT"
  | "UNSUPPORTED"
  | "HAVE_RESULT"
  | "STRUCTURE_ONLY";

export interface HealthInfo {
  status: string;
  version: string;
  rust_available: boolean;
  rust_threads: number;
  decks_dir: string;
  results_dir: string;
}

export interface DeckItem {
  name: string;
  ext: string;
  size: number;
}

export interface DeckContent {
  name: string;
  ext: string;
  content: string;
}

export interface RunSummary {
  id: string;
  project: string;
  device_type: string;
  engine: string;
  converged: boolean;
  elapsed_s: number;
  metrics: Record<string, number>;
  mtime: number;
}

export interface BandDiagramData {
  x_um: number[];
  Ec_eV: number[];
  Ev_eV: number[];
  Ei_eV: number[];
  slice_iy: number;
}

export interface Fields2DData {
  x_um: number[];
  y_um: number[];
  psi: number[][];
  log10_n: number[][];
  log10_p: number[][];
  net_doping: number[][] | null;
}

export interface RunDetail {
  id: string;
  manifest: Record<string, unknown>;
  node: {
    node_id?: string;
    device_type?: string;
    bias_terminal?: string;
    bias_values?: number[];
    currents?: Record<string, number[]>;
    metrics?: Record<string, number>;
    converged?: boolean;
    elapsed_s?: number;
    mesh_stats?: { nx: number; ny: number; n_nodes: number };
    settings?: Record<string, unknown>;
  };
  band_diagram: BandDiagramData | null;
  fields: Fields2DData | null;
}

export interface ProgressEvent {
  type: "log" | "progress" | "done" | "error";
  step?: number;
  total?: number;
  bias?: number;
  current?: number;
  elapsed_s?: number;
  message?: string;
  project?: string;
}

export interface TriageRun {
  run_id: string;
  tool?: string;
  category: TriageCategory;
  reason?: string;
  required_licenses?: string[];
  deck?: string;
}

export interface TriagePayload {
  source: string;
  summary: {
    total_runs?: number;
    counts?: Record<string, number>;
    categories?: TriageCategory[];
  };
  runs: TriageRun[];
}
