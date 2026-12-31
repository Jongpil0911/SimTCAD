import { useEffect, useMemo, useState } from "react";
import { api, subscribeRunProgress } from "./api";
import { DeckEditor } from "./components/DeckEditor";
import { PlotlyChart } from "./components/PlotlyChart";
import { TriageDashboard } from "./components/TriageDashboard";
import type {
  DeckItem,
  EngineKind,
  HealthInfo,
  ProgressEvent,
  RunDetail,
  RunSummary,
  TriagePayload,
} from "./types";

type Tab = "workbench" | "results" | "triage";
type FieldKey = "psi" | "log10_n" | "log10_p" | "net_doping";

export function App() {
  const [tab, setTab] = useState<Tab>("workbench");
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [decks, setDecks] = useState<DeckItem[]>([]);
  const [selectedDeck, setSelectedDeck] = useState("");
  const [deckExt, setDeckExt] = useState(".toml");
  const [deckContent, setDeckContent] = useState("");
  const [engine, setEngine] = useState<EngineKind>("rust");

  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<{ step: number; total: number }>({ step: 0, total: 0 });
  const [logs, setLogs] = useState<string[]>([]);

  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [selectedRun, setSelectedRun] = useState<RunDetail | null>(null);
  const [ivLogScale, setIvLogScale] = useState(true);
  const [fieldKey, setFieldKey] = useState<FieldKey>("psi");

  const [triage, setTriage] = useState<TriagePayload | null>(null);
  const [notice, setNotice] = useState("");

  useEffect(() => {
    api.health().then((h) => {
      setHealth(h);
      if (!h.rust_available) setEngine("python");
    }).catch(() => {});
    api.listDecks().then(({ decks: list }) => {
      setDecks(list);
      const pref = list.find((d) => d.name.endsWith(".toml")) ?? list[0];
      if (pref) loadDeck(pref.name);
    }).catch(() => {});
    refreshRuns();
    api.getTriage().then(setTriage).catch(() => {});
  }, []);

  const loadDeck = async (name: string) => {
    setSelectedDeck(name);
    try {
      const d = await api.getDeck(name);
      setDeckContent(d.content);
      setDeckExt(d.ext);
    } catch (e) {
      setNotice(String(e));
    }
  };

  const refreshRuns = async (openId?: string) => {
    try {
      const { runs: list } = await api.listRuns();
      setRuns(list);
      const target = openId ?? list[0]?.id;
      if (target) {
        const det = await api.getRun(target);
        setSelectedRun(det);
      }
    } catch {
      // ignore if empty
    }
  };

  const handleSaveDeck = async () => {
    if (!selectedDeck) return;
    await api.saveDeck(selectedDeck, deckContent);
    setNotice(`저장 완료: ${selectedDeck}`);
    setTimeout(() => setNotice(""), 2500);
  };

  const handleRun = async () => {
    setRunning(true);
    setLogs([]);
    setProgress({ step: 0, total: 1 });
    try {
      const { run_id } = await api.startRun({
        deck_name: selectedDeck,
        deck_content: deckContent,
        deck_ext: deckExt,
        engine,
      });
      subscribeRunProgress(
        run_id,
        (ev: ProgressEvent) => {
          if (ev.step !== undefined && ev.total) {
            setProgress({ step: ev.step, total: ev.total });
          }
          if (ev.message) {
            setLogs((prev) => [...prev.slice(-80), `[${(ev.elapsed_s ?? 0).toFixed(2)}s] ${ev.message}`]);
          }
          if (ev.type === "done") {
            setRunning(false);
            refreshRuns(ev.project);
            setTab("results");
          } else if (ev.type === "error") {
            setRunning(false);
            setNotice(`오류: ${ev.message ?? "실행 실패"}`);
          }
        },
        () => setRunning(false)
      );
    } catch (e) {
      setRunning(false);
      setNotice(String(e));
    }
  };

  const ivTraces = useMemo(() => {
    const n = selectedRun?.node;
    if (!n?.bias_values || !n?.currents) return [];
    return Object.entries(n.currents)
      .filter(([, vals]) => vals.some((v) => Math.abs(v) > 0))
      .map(([cname, vals]) => ({
        x: n.bias_values,
        y: ivLogScale ? vals.map((v) => Math.max(Math.abs(v), 1e-18)) : vals,
        mode: "lines+markers",
        name: cname,
      }));
  }, [selectedRun, ivLogScale]);

  const bandTraces = useMemo(() => {
    const b = selectedRun?.band_diagram;
    if (!b) return [];
    return [
      { x: b.x_um, y: b.Ec_eV, mode: "lines", name: "Ec (전도대)" },
      { x: b.x_um, y: b.Ei_eV, mode: "lines", name: "Ei (진성준위)", line: { dash: "dot" } },
      { x: b.x_um, y: b.Ev_eV, mode: "lines", name: "Ev (가전자대)" },
    ];
  }, [selectedRun]);

  const fieldTraces = useMemo(() => {
    const f = selectedRun?.fields;
    if (!f) return [];
    const z = f[fieldKey] ?? f.psi;
    return [
      {
        x: f.x_um,
        y: f.y_um,
        z,
        type: "heatmap",
        colorscale: "Viridis",
      },
    ];
  }, [selectedRun, fieldKey]);

  const pct = progress.total > 0 ? Math.round((progress.step / progress.total) * 100) : 0;

  return (
    <div className="app">
      <header className="header">
        <div className="brand">
          <h1>SimTCAD</h1>
          <span className="pill">
            {health?.rust_available
              ? `Rust 커널 활성 (${health.rust_threads} 스레드)`
              : "Python 모드"}
          </span>
        </div>
        <nav className="nav">
          <button type="button" className={tab === "workbench" ? "active" : ""} onClick={() => setTab("workbench")}>
            덱 편집 · 실행
          </button>
          <button type="button" className={tab === "results" ? "active" : ""} onClick={() => setTab("results")}>
            결과 · 그래프 ({runs.length})
          </button>
          <button type="button" className={tab === "triage" ? "active" : ""} onClick={() => setTab("triage")}>
            라이선스 분류
          </button>
        </nav>
      </header>

      {notice && <div className="notice">{notice}</div>}

      <main className="main">
        {tab === "workbench" && (
          <div className="stack">
            <DeckEditor
              decks={decks}
              selectedDeck={selectedDeck}
              deckExt={deckExt}
              content={deckContent}
              engine={engine}
              rustAvailable={Boolean(health?.rust_available)}
              running={running}
              onSelectDeck={loadDeck}
              onChangeContent={setDeckContent}
              onChangeEngine={setEngine}
              onSave={handleSaveDeck}
              onRun={handleRun}
            />
            <div className="panel">
              <div className="toolbar">
                <strong>실시간 진행 상태 (WebSocket)</strong>
                <span className="muted">{running ? `${pct}% (${progress.step}/${progress.total})` : "대기 중"}</span>
              </div>
              <div className="progress-bar">
                <div className="progress-fill" style={{ width: `${pct}%` }} />
              </div>
              <pre className="log-box">
                {logs.length > 0 ? logs.join("\n") : "시뮬레이션을 실행하면 바이어스 스텝별 수렴 로그가 여기에 표시됩니다."}
              </pre>
            </div>
          </div>
        )}

        {tab === "results" && (
          <div className="results-layout">
            <aside className="panel sidebar">
              <div className="toolbar">
                <strong>실행 기록</strong>
                <button type="button" className="btn" onClick={() => refreshRuns()}>새로고침</button>
              </div>
              <ul className="run-list">
                {runs.map((r) => (
                  <li
                    key={r.id}
                    className={selectedRun?.id === r.id ? "active" : ""}
                    onClick={() => api.getRun(r.id).then(setSelectedRun)}
                  >
                    <div className="run-title">{r.project}</div>
                    <div className="run-meta">
                      {r.device_type} · {r.engine} · {r.elapsed_s.toFixed(2)}s
                    </div>
                  </li>
                ))}
                {runs.length === 0 && <li className="muted">저장된 실행 결과가 없습니다.</li>}
              </ul>
            </aside>

            <section className="stack">
              {selectedRun ? (
                <>
                  <div className="panel">
                    <div className="toolbar">
                      <strong>{selectedRun.id} — I–V 특성</strong>
                      <label className="field-inline">
                        <input
                          type="checkbox"
                          checked={ivLogScale}
                          onChange={(e) => setIvLogScale(e.target.checked)}
                        />
                        <span>로그 스케일 (|I|)</span>
                      </label>
                    </div>
                    {selectedRun.node.metrics && (
                      <div className="metrics-row">
                        {Object.entries(selectedRun.node.metrics).map(([k, v]) => (
                          <div key={k} className="metric-chip">
                            <span>{k}</span>
                            <strong>{typeof v === "number" ? v.toPrecision(5) : String(v)}</strong>
                          </div>
                        ))}
                      </div>
                    )}
                    <PlotlyChart
                      data={ivTraces}
                      layout={{
                        xaxis: { title: `${selectedRun.node.bias_terminal ?? "Bias"} [V]` },
                        yaxis: {
                          title: ivLogScale ? "|I| [A/cm]" : "I [A/cm]",
                          type: ivLogScale ? "log" : "linear",
                        },
                      }}
                    />
                  </div>

                  <div className="two-col">
                    <div className="panel">
                      <div className="toolbar">
                        <strong>에너지 밴드 다이어그램 (1D 단면)</strong>
                      </div>
                      <PlotlyChart
                        data={bandTraces}
                        layout={{
                          xaxis: { title: "x [μm]" },
                          yaxis: { title: "에너지 [eV]" },
                        }}
                        height={300}
                      />
                    </div>

                    <div className="panel">
                      <div className="toolbar">
                        <strong>2D 필드 분포</strong>
                        <select value={fieldKey} onChange={(e) => setFieldKey(e.target.value as FieldKey)}>
                          <option value="psi">전위 ψ [V]</option>
                          <option value="log10_n">전자 농도 log10(n)</option>
                          <option value="log10_p">정공 농도 log10(p)</option>
                          <option value="net_doping">순 도핑 N_net</option>
                        </select>
                      </div>
                      <PlotlyChart
                        data={fieldTraces}
                        layout={{
                          xaxis: { title: "x [μm]" },
                          yaxis: { title: "y [μm]" },
                        }}
                        height={300}
                      />
                    </div>
                  </div>
                </>
              ) : (
                <div className="panel muted">왼쪽 목록에서 결과를 선택하거나 새 시뮬레이션을 실행하세요.</div>
              )}
            </section>
          </div>
        )}

        {tab === "triage" && (
          <TriageDashboard
            triage={triage}
            onUploadJson={(runsList, summary) => {
              api.uploadTriage({ runs: runsList, summary }).then(setTriage);
            }}
          />
        )}
      </main>
    </div>
  );
}
