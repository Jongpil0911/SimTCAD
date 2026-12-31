import { useMemo, useState } from "react";
import type { TriageCategory, TriagePayload } from "../types";

const CATEGORY_LABELS: Record<TriageCategory, { label: string; color: string }> = {
  RUN_SIMTCAD: { label: "SimTCAD 실행 가능", color: "#15803d" },
  RUN_SIMTCAD_WITH_CAVEAT: { label: "근사 주의", color: "#b45309" },
  UNSUPPORTED: { label: "상용 라이선스 필요", color: "#b91c1c" },
  HAVE_RESULT: { label: "기존 결과 있음", color: "#1d4ed8" },
  STRUCTURE_ONLY: { label: "구조 생성(structure editor)", color: "#4b5563" },
};

const ALL_CATS: TriageCategory[] = [
  "RUN_SIMTCAD",
  "RUN_SIMTCAD_WITH_CAVEAT",
  "UNSUPPORTED",
  "HAVE_RESULT",
  "STRUCTURE_ONLY",
];

interface Props {
  triage: TriagePayload | null;
  onUploadJson: (runs: unknown[], summary?: unknown) => void;
}

export function TriageDashboard({ triage, onUploadJson }: Props) {
  const [filterCat, setFilterCat] = useState<TriageCategory | "ALL">("ALL");
  const [query, setQuery] = useState("");

  const counts = useMemo(() => {
    const out: Record<string, number> = {};
    for (const c of ALL_CATS) out[c] = 0;
    if (triage?.summary?.counts) {
      for (const [k, v] of Object.entries(triage.summary.counts)) out[k] = v;
    } else if (triage?.runs) {
      for (const r of triage.runs) out[r.category] = (out[r.category] ?? 0) + 1;
    }
    return out;
  }, [triage]);

  const filtered = useMemo(() => {
    const list = triage?.runs ?? [];
    return list.filter((r) => {
      if (filterCat !== "ALL" && r.category !== filterCat) return false;
      if (query.trim()) {
        const q = query.toLowerCase();
        const blob = `${r.run_id} ${r.reason ?? ""} ${r.deck ?? ""} ${(r.required_licenses ?? []).join(" ")}`.toLowerCase();
        if (!blob.includes(q)) return false;
      }
      return true;
    });
  }, [triage, filterCat, query]);

  const handleFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text());
      if (Array.isArray(parsed)) {
        onUploadJson(parsed);
      } else if (parsed && Array.isArray(parsed.runs)) {
        onUploadJson(parsed.runs, parsed.summary);
      }
    } catch {
      alert("유효한 triage JSON 파일이 아닙니다.");
    }
  };

  return (
    <div className="panel">
      <div className="toolbar">
        <strong>라이선스 분류 대시보드</strong>
        <span className="muted">출처: {triage?.source ?? "없음"}</span>
        <div className="spacer" />
        <label className="btn">
          triage_runs.json 불러오기
          <input type="file" accept=".json" style={{ display: "none" }} onChange={handleFile} />
        </label>
      </div>

      <div className="card-grid">
        {ALL_CATS.map((cat) => (
          <button
            key={cat}
            type="button"
            className={`stat-card ${filterCat === cat ? "active" : ""}`}
            style={{ borderTopColor: CATEGORY_LABELS[cat].color }}
            onClick={() => setFilterCat(filterCat === cat ? "ALL" : cat)}
          >
            <div className="stat-num">{counts[cat] ?? 0}</div>
            <div className="stat-label">{CATEGORY_LABELS[cat].label}</div>
            <div className="stat-code">{cat}</div>
          </button>
        ))}
      </div>

      <div className="toolbar" style={{ marginTop: 12 }}>
        <input
          className="search-input"
          placeholder="Run ID, 사유, 라이선스 검색..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        {filterCat !== "ALL" && (
          <button type="button" className="btn" onClick={() => setFilterCat("ALL")}>
            전체 보기
          </button>
        )}
      </div>

      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Run ID</th>
              <th>분류</th>
              <th>도구 / 덱</th>
              <th>사유</th>
              <th>필요 라이선스</th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((r) => {
              const meta = CATEGORY_LABELS[r.category] ?? { label: r.category, color: "#374151" };
              return (
                <tr key={r.run_id}>
                  <td><code>{r.run_id}</code></td>
                  <td>
                    <span className="badge" style={{ backgroundColor: meta.color }}>
                      {meta.label}
                    </span>
                  </td>
                  <td>{r.tool ?? "-"} / {r.deck ?? "-"}</td>
                  <td>{r.reason ?? "-"}</td>
                  <td>
                    {(r.required_licenses ?? []).length > 0
                      ? r.required_licenses!.map((lic) => (
                          <code key={lic} className="lic-tag">{lic}</code>
                        ))
                      : "-"}
                  </td>
                </tr>
              );
            })}
            {filtered.length === 0 && (
              <tr>
                <td colSpan={5} className="muted" style={{ textAlign: "center", padding: 16 }}>
                  표시할 항목이 없습니다.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
