import { useMemo } from "react";
import type { DeckItem, EngineKind } from "../types";

interface Props {
  decks: DeckItem[];
  selectedDeck: string;
  deckExt: string;
  content: string;
  engine: EngineKind;
  rustAvailable: boolean;
  running: boolean;
  onSelectDeck: (name: string) => void;
  onChangeContent: (val: string) => void;
  onChangeEngine: (eng: EngineKind) => void;
  onSave: () => void;
  onRun: () => void;
}

function escapeHtml(s: string): string {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function highlightDeck(text: string, ext: string): string {
  const lines = text.split("\n");
  return lines
    .map((line) => {
      const esc = escapeHtml(line);
      if (/^\s*#/.test(line)) {
        return `<span class="tok-comment">${esc}</span>`;
      }
      if (ext === ".toml") {
        if (/^\s*\[.*\]\s*$/.test(line)) {
          return `<span class="tok-section">${esc}</span>`;
        }
        return esc
          .replace(/^(\s*[A-Za-z0-9_.-]+)(\s*=)/, '<span class="tok-key">$1</span>$2')
          .replace(/(".*?")/g, '<span class="tok-str">$1</span>')
          .replace(/\b(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\b/g, '<span class="tok-num">$1</span>');
      }
      // .otd / .ots commercial-TCAD-like command deck highlighting
      return esc
        .replace(
          /\b(Electrode|File|Physics|Plot|Math|Solve|Quasistationary|Coupled|Region|Doping|Mesh|Contact|Mobility|Recombination|Goal|InitialStep|MaxStep|MinStep)\b/g,
          '<span class="tok-section">$1</span>'
        )
        .replace(/(@[A-Za-z0-9_]+@)/g, '<span class="tok-key">$1</span>')
        .replace(/(".*?")/g, '<span class="tok-str">$1</span>')
        .replace(/\b(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\b/g, '<span class="tok-num">$1</span>');
    })
    .join("\n");
}

export function DeckEditor({
  decks,
  selectedDeck,
  deckExt,
  content,
  engine,
  rustAvailable,
  running,
  onSelectDeck,
  onChangeContent,
  onChangeEngine,
  onSave,
  onRun,
}: Props) {
  const highlighted = useMemo(() => highlightDeck(content, deckExt), [content, deckExt]);

  return (
    <div className="panel">
      <div className="toolbar">
        <label className="field-inline">
          <span>덱 파일</span>
          <select value={selectedDeck} onChange={(e) => onSelectDeck(e.target.value)}>
            {decks.map((d) => (
              <option key={d.name} value={d.name}>
                {d.name}
              </option>
            ))}
          </select>
        </label>

        <label className="field-inline">
          <span>해석 엔진</span>
          <select
            value={engine}
            onChange={(e) => onChangeEngine(e.target.value as EngineKind)}
          >
            <option value="rust" disabled={!rustAvailable}>
              Rust 커널 (simtcad._core){rustAvailable ? "" : " - 미설치"}
            </option>
            <option value="python">Python 참조 솔버</option>
          </select>
        </label>

        <div className="spacer" />
        <button type="button" className="btn" onClick={onSave} disabled={!selectedDeck}>
          저장
        </button>
        <button type="button" className="btn btn-primary" onClick={onRun} disabled={running || !content.trim()}>
          {running ? "실행 중..." : "시뮬레이션 실행"}
        </button>
      </div>

      <div className="editor-wrap">
        <pre
          className="editor-highlight"
          aria-hidden="true"
          dangerouslySetInnerHTML={{ __html: highlighted + "\n" }}
        />
        <textarea
          className="editor-input"
          spellCheck={false}
          value={content}
          onChange={(e) => onChangeContent(e.target.value)}
        />
      </div>
    </div>
  );
}
