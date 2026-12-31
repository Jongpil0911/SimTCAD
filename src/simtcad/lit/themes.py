"""User-defined literature themes stored in ~/.simtcad/lit/themes.toml.

No theme is active by default. The bundled example list is only a template that the user
can import with `simtcad lit theme init --example`.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from simtcad.lit.paths import themes_path

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


@dataclass
class Theme:
    name: str
    keywords: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    arxiv_categories: list[str] = field(default_factory=list)
    device_type: str = ""
    title: str = ""

    def search_queries(self) -> list[str]:
        return list(self.queries or self.keywords or [self.title or self.name])

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "keywords": list(self.keywords),
            "queries": list(self.queries),
            "arxiv_categories": list(self.arxiv_categories),
            "device_type": self.device_type,
        }


def _q(s: str) -> str:
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _theme_from_dict(d: dict[str, Any]) -> Theme:
    def lst(key: str) -> list[str]:
        v = d.get(key, [])
        if isinstance(v, str):
            v = [x.strip() for x in v.split(",")]
        return [str(x) for x in v if str(x).strip()]

    return Theme(
        name=str(d.get("name", "")).strip(),
        keywords=lst("keywords"),
        queries=lst("queries"),
        arxiv_categories=lst("arxiv_categories"),
        device_type=str(d.get("device_type", "") or ""),
        title=str(d.get("title", "") or ""),
    )


def load_themes(path: str | Path | None = None) -> list[Theme]:
    p = Path(path) if path else themes_path()
    if not p.is_file():
        return []
    with p.open("rb") as f:
        data = tomllib.load(f)
    out = []
    for d in data.get("theme", []):
        t = _theme_from_dict(d)
        if t.name:
            out.append(t)
    return out


def save_themes(themes: list[Theme], path: str | Path | None = None) -> Path:
    p = Path(path) if path else themes_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# SimTCAD literature-watch themes (user-defined). Edit with: simtcad lit theme ...", ""]
    for t in themes:
        lines.append("[[theme]]")
        lines.append(f"name = {_q(t.name)}")
        if t.title:
            lines.append(f"title = {_q(t.title)}")
        lines.append("keywords = [" + ", ".join(_q(k) for k in t.keywords) + "]")
        lines.append("queries = [" + ", ".join(_q(k) for k in t.queries) + "]")
        lines.append("arxiv_categories = [" + ", ".join(_q(k) for k in t.arxiv_categories) + "]")
        if t.device_type:
            lines.append(f"device_type = {_q(t.device_type)}")
        lines.append("")
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def example_themes() -> list[Theme]:
    text = resources.files("simtcad.lit").joinpath("example_themes.toml").read_text(encoding="utf-8")
    data = tomllib.loads(text)
    return [_theme_from_dict(d) for d in data.get("theme", [])]


def _check_name(name: str) -> str:
    name = name.strip()
    if not _NAME_RE.match(name):
        raise ValueError(f"invalid theme name {name!r}: use letters, digits, '_' or '-'")
    return name


def add_theme(theme: Theme, path: str | Path | None = None, replace: bool = False) -> Theme:
    theme.name = _check_name(theme.name)
    themes = load_themes(path)
    idx = next((i for i, t in enumerate(themes) if t.name == theme.name), None)
    if idx is not None and not replace:
        raise ValueError(f"theme {theme.name!r} already exists (use 'theme edit' or --replace)")
    if idx is None:
        themes.append(theme)
    else:
        themes[idx] = theme
    save_themes(themes, path)
    return theme


def remove_theme(name: str, path: str | Path | None = None) -> bool:
    themes = load_themes(path)
    kept = [t for t in themes if t.name != name]
    if len(kept) == len(themes):
        return False
    save_themes(kept, path)
    return True


def edit_theme(name: str, path: str | Path | None = None, **changes: Any) -> Theme:
    themes = load_themes(path)
    for t in themes:
        if t.name == name:
            for k, v in changes.items():
                if v is None:
                    continue
                if k in ("keywords", "queries", "arxiv_categories"):
                    if isinstance(v, str):
                        v = [x.strip() for x in v.split(",") if x.strip()]
                    setattr(t, k, list(v))
                elif k in ("title", "device_type"):
                    setattr(t, k, str(v))
                elif k == "new_name":
                    t.name = _check_name(str(v))
            save_themes(themes, path)
            return t
    raise KeyError(f"theme {name!r} not found")


def import_examples(path: str | Path | None = None, force: bool = False) -> list[Theme]:
    """Import the example template. Existing themes are kept unless force=True (then replaced by name)."""
    current = load_themes(path)
    by_name = {t.name: t for t in current}
    for ex in example_themes():
        if ex.name in by_name and not force:
            continue
        by_name[ex.name] = ex
    order = [t.name for t in current] + [e.name for e in example_themes() if e.name not in {t.name for t in current}]
    merged = [by_name[n] for n in order]
    save_themes(merged, path)
    return merged
