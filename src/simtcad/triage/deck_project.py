"""Read-only scanner for existing commercial TCAD project trees.

Understands the on-disk layout such project trees use:

* ``gtree.dat``  - experiment design (tool chain, parameters, node tree)
* ``gexec.cmd``  - execution graph (one ``job`` line per node)
* ``<label>_des.cmd`` / ``<label>_dvs.cmd`` / ``<label>_fps.cmd`` - tool input templates
* ``pp<N>_*.cmd`` - preprocessed (parameter-substituted) inputs
* ``n<N>_des.{log,plt,tdr}``, ``n<N>_*.sta`` - per-node results and status

Everything here only reads files.  The scanner is independent of the user's
``tcadctl`` tool, but :class:`RunIndex` is the seam where a tcadctl index can be
plugged in later: implement ``runs()`` returning :class:`Run` objects and pass
the list to the pipeline.
"""

from __future__ import annotations

from simtcad.triage._deckfmt import DEVICE_TOOL, PROCESS_TOOL, STRUCT_TOOL, VISUAL_TOOL

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import re
from typing import Iterable, Protocol

# --------------------------------------------------------------------------- #
# gtree.dat
# --------------------------------------------------------------------------- #

_SECTION_RE = re.compile(r"^#\s*---\s*(.+?)\s*$")
_TOKEN_RE = re.compile(r'"([^"]*)"|\{([^{}]*)\}|(\S+)')


def _gtree_tokens(line: str) -> list[str]:
    out: list[str] = []
    for quoted, braced, bare in _TOKEN_RE.findall(line):
        out.append(quoted if quoted else (braced if braced else bare))
    return out


@dataclass
class FlowEntry:
    level: int
    label: str
    tool: str
    name: str | None  # None => tool entry
    default: str = ""
    values: list[str] = field(default_factory=list)

    @property
    def is_tool(self) -> bool:
        return self.name is None


@dataclass
class TreeNode:
    level: int
    node: int
    parent: int
    value: str


@dataclass
class GTree:
    flow: list[FlowEntry]
    nodes: list[TreeNode]

    @classmethod
    def parse(cls, text: str) -> "GTree":
        flow: list[FlowEntry] = []
        nodes: list[TreeNode] = []
        section: str | None = None
        for raw in text.splitlines():
            m = _SECTION_RE.match(raw)
            if m:
                section = m.group(1).lower()
                continue
            line = raw.strip()
            if not line or line.startswith("#") or section is None:
                continue
            tok = _gtree_tokens(line)
            if section.startswith("simulation flow") and len(tok) >= 4:
                label, second, default, values = tok[0], tok[1], tok[2], tok[3]
                flag = tok[4] if len(tok) > 4 else ""
                if not flag and not default and not values.strip():
                    flow.append(FlowEntry(len(flow), label, second, None))
                else:
                    owner = label
                    for e in reversed(flow):
                        if e.is_tool:
                            owner = e.label
                            break
                    flow.append(FlowEntry(len(flow), owner, owner, second, default, values.split()))
            elif section.startswith("simulation tree") and len(tok) >= 4:
                try:
                    nodes.append(TreeNode(int(tok[0]), int(tok[1]), int(tok[2]), tok[3].strip()))
                except ValueError:
                    continue
        return cls(flow, nodes)

    def _entry(self, level: int) -> FlowEntry | None:
        return self.flow[level] if 0 <= level < len(self.flow) else None

    def tool_of_level(self, level: int) -> FlowEntry | None:
        for lv in range(min(level, len(self.flow) - 1), -1, -1):
            if self.flow[lv].is_tool:
                return self.flow[lv]
        return None

    def last_level_of_tool(self, label: str) -> int:
        levels = [e.level for e in self.flow if e.label == label]
        return max(levels) if levels else -1

    def node_params(self, node: int) -> dict[str, str]:
        by_node = {n.node: n for n in self.nodes}
        chain: list[TreeNode] = []
        cur = by_node.get(node)
        seen: set[int] = set()
        while cur is not None and cur.node not in seen:
            seen.add(cur.node)
            chain.append(cur)
            cur = by_node.get(cur.parent)
        out: dict[str, str] = {}
        for n in reversed(chain):
            e = self._entry(n.level)
            if e is not None and not e.is_tool and e.name:
                out[e.name] = n.value if n.value else e.default
        # parameters that never branch may be absent from the tree: use defaults
        for e in self.flow:
            if not e.is_tool and e.name and e.name not in out and e.default:
                out[e.name] = e.default
        return out

    def tool_nodes(self) -> list[tuple[TreeNode, FlowEntry]]:
        res = []
        for n in self.nodes:
            tool = self.tool_of_level(n.level)
            if tool is None:
                continue
            if n.level == self.last_level_of_tool(tool.label):
                res.append((n, tool))
        return res

    def ancestors(self, node: int) -> list[int]:
        by_node = {n.node: n for n in self.nodes}
        out: list[int] = []
        cur = by_node.get(node)
        seen: set[int] = set()
        while cur is not None and cur.node not in seen:
            seen.add(cur.node)
            cur = by_node.get(cur.parent)
            if cur is not None:
                out.append(cur.node)
        return out


# --------------------------------------------------------------------------- #
# Parameter substitution
# --------------------------------------------------------------------------- #

PARAM_RE = re.compile(r"@([A-Za-z_][\w.:-]*)@")
_EXPR_RE = re.compile(r"@<([^@]*)>@")
_SAFE_EXPR = re.compile(r"^[0-9eE.+\-*/() \t]*$")


def substitute(text: str, params: dict[str, str], node: int | None = None) -> tuple[str, list[str]]:
    """Replace ``@name@`` and simple arithmetic ``@<expr>@`` placeholders."""
    unresolved: list[str] = []
    lower = {k.lower(): v for k, v in params.items()}

    def lookup(name: str) -> str | None:
        if name.lower() == "node" and node is not None:
            return str(node)
        if name in params:
            return params[name]
        return lower.get(name.lower())

    def expr_repl(m: re.Match[str]) -> str:
        expr = m.group(1)

        def rep(mm: re.Match[str]) -> str:
            v = lookup(mm.group(1))
            if v is None:
                unresolved.append(mm.group(1))
                return "nan"
            return f"({v})"

        expr2 = PARAM_RE.sub(rep, expr)

        def rep_bare(mm: re.Match[str]) -> str:
            v = lookup(mm.group(0))
            return f"({v})" if v is not None else mm.group(0)

        expr2 = re.sub(r"[A-Za-z_]\w*", rep_bare, expr2)
        if not _SAFE_EXPR.match(expr2):
            unresolved.append(m.group(0))
            return m.group(0)
        try:
            val = eval(expr2, {"__builtins__": {}}, {})  # noqa: S307 - arithmetic only
        except Exception:
            unresolved.append(m.group(0))
            return m.group(0)
        return repr(float(val))

    text = _EXPR_RE.sub(expr_repl, text)

    def repl(m: re.Match[str]) -> str:
        v = lookup(m.group(1))
        if v is None:
            unresolved.append(m.group(1))
            return m.group(0)
        return v.strip()

    return PARAM_RE.sub(repl, text), sorted(set(unresolved))


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #


@dataclass
class Run:
    project: str
    project_dir: str
    node: int | None
    tool: str  # device | structure | process | mesh | visual | other
    label: str
    params: dict[str, str] = field(default_factory=dict)
    deck_path: str = ""
    deck_text: str = ""
    preprocessed: bool = False
    unresolved: list[str] = field(default_factory=list)
    log_path: str = ""
    plt_paths: list[str] = field(default_factory=list)
    tdr_paths: list[str] = field(default_factory=list)
    status: str = ""  # ok | failed | unknown | ''
    wall_s: float | None = None
    structure_files: list[str] = field(default_factory=list)
    upstream_nodes: list[int] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def run_id(self) -> str:
        if self.node is not None:
            return f"{self.project}:n{self.node}"
        return f"{self.project}:{Path(self.deck_path).name}"

    def deck_hash(self) -> str:
        norm = re.sub(r"\s+", " ", self.deck_text)
        return hashlib.sha1(norm.encode("utf-8", "replace")).hexdigest()[:12]


class RunIndex(Protocol):
    """Plug-in seam for external indexes such as tcadctl's scan index."""

    def runs(self) -> Iterable[Run]: ...


_NODE_FILE_RE = re.compile(r"^(pp|n)(\d+)_(.+)\.(cmd|log|plt|tdr|sta|grd|dat)$", re.I)
_WALL_RE = re.compile(r"wallclock time:\s*([0-9.]+)\s*s", re.I)
_STA_WALL_RE = re.compile(r"\|\s*([0-9]+(?:\.[0-9]+)?)\s*$")


def _read(path: Path, limit: int = 4_000_000) -> str:
    try:
        with path.open("rb") as f:
            return f.read(limit).decode("utf-8", "replace")
    except OSError:
        return ""


def find_projects(root: Path) -> list[Path]:
    root = Path(root)
    if (root / "gtree.dat").exists() or (root / "gexec.cmd").exists():
        return [root]
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        if "gtree.dat" in filenames or "gexec.cmd" in filenames:
            found.append(Path(dirpath))
            dirnames[:] = []
    return sorted(found)


def classify_template(name: str) -> str | None:
    low = name.lower()
    if not (low.endswith(".cmd") or low.endswith(".scm")):
        return None
    if low.endswith("_des.cmd") or low.startswith(DEVICE_TOOL):
        return "device"
    if low.endswith("_fps.cmd") or low.startswith(PROCESS_TOOL):
        return "process"
    if low.endswith("_dvs.cmd") or low.endswith("_dvs.scm") or low.endswith(".scm") or low.startswith(STRUCT_TOOL):
        return "structure"
    if low.endswith("_msh.cmd"):
        return "mesh"
    return None


def tool_kind(executable: str) -> str:
    ex = executable.strip().lower()
    if ex.startswith(DEVICE_TOOL):
        return "device"
    if ex.startswith(PROCESS_TOOL):
        return "process"
    if ex == STRUCT_TOOL or ex.startswith(STRUCT_TOOL):
        return "structure"
    if "mesh" in ex:
        return "mesh"
    if ex in (VISUAL_TOOL, "inspect", "sv"):
        return "visual"
    return "other"


def _log_status(text: str) -> tuple[str, float | None]:
    wall = None
    m = _WALL_RE.findall(text)
    if m:
        try:
            wall = float(m[-1])
        except ValueError:
            wall = None
    low = text.lower()
    if "good bye" in low or "simulation finished" in low:
        return "ok", wall
    if any(k in low for k in ("did not converge", "giving up", "segmentation fault", "license checkout failed", "error:")):
        return "failed", wall
    return "unknown", wall


def _sta_info(path: Path) -> tuple[str, float | None]:
    text = _read(path, 10000).strip()
    status = ""
    low = text.lower()
    for key in ("done", "failed", "aborted", "running", "queued"):
        if key in low:
            status = "ok" if key == "done" else key
            break
    wall = None
    lines = text.splitlines()
    m = _STA_WALL_RE.search(lines[-1] if lines else "")
    if m:
        wall = float(m.group(1))
    return status, wall


def _index_node_files(pdir: Path) -> dict[int, dict[str, list[Path]]]:
    idx: dict[int, dict[str, list[Path]]] = {}
    for p in sorted(pdir.iterdir()):
        if not p.is_file():
            continue
        m = _NODE_FILE_RE.match(p.name)
        if not m:
            continue
        idx.setdefault(int(m.group(2)), {}).setdefault(m.group(4).lower(), []).append(p)
    return idx


def _find_template(pdir: Path, label: str, kind: str) -> Path | None:
    suffixes = {
        "device": ["_des.cmd"],
        "structure": ["_dvs.cmd", "_dvs.scm"],
        "process": ["_fps.cmd"],
        "mesh": ["_msh.cmd"],
    }.get(kind, [])
    names = {p.name.lower(): p for p in pdir.iterdir() if p.is_file()}
    for suf in suffixes:
        p = names.get(f"{label}{suf}".lower())
        if p is not None:
            return p
    return None


def _attach_results(run: Run, files: dict[str, list[Path]]) -> None:
    for p in files.get("log", []):
        if run.tool == "device" and "_des" not in p.name.lower():
            continue
        run.log_path = str(p)
        run.status, run.wall_s = _log_status(_read(p))
        break
    for p in files.get("sta", []):
        st, wall = _sta_info(p)
        if st and run.status in ("", "unknown"):
            run.status = st
        if run.wall_s is None and wall is not None:
            run.wall_s = wall
    run.plt_paths = sorted(str(p) for p in files.get("plt", []))
    run.tdr_paths = sorted(str(p) for p in files.get("tdr", []))
    if run.plt_paths and run.status in ("", "unknown"):
        run.status = "ok"


def scan_project(pdir: Path, root: Path | None = None) -> list[Run]:
    pdir = Path(pdir)
    project = str(pdir.relative_to(root)) if root and pdir.resolve() != root.resolve() else pdir.name
    runs: list[Run] = []
    node_files = _index_node_files(pdir)
    templates: dict[str, list[Path]] = {}
    for p in sorted(pdir.iterdir()):
        if p.is_file():
            k = classify_template(p.name)
            if k and not _NODE_FILE_RE.match(p.name):
                templates.setdefault(k, []).append(p)
    structure_files = [str(p) for k in ("structure", "process") for p in templates.get(k, [])]

    gtree_path = pdir / "gtree.dat"
    tree = GTree.parse(_read(gtree_path)) if gtree_path.exists() else None

    if tree is not None and tree.flow:
        tool_nodes = tree.tool_nodes()
        node_tool: dict[int, str] = {}
        for n, tool in tool_nodes:
            node_tool[n.node] = tool_kind(tool.tool)
        for n, tool in tool_nodes:
            kind = node_tool[n.node]
            if kind not in ("device", "structure", "process"):
                continue
            params = tree.node_params(n.node)
            files = node_files.get(n.node, {})
            run = Run(project=project, project_dir=str(pdir), node=n.node, tool=kind, label=tool.label,
                      params=params, structure_files=structure_files)
            tmpl = _find_template(pdir, tool.label, kind)
            pp = [p for p in files.get("cmd", []) if p.name.lower().startswith("pp")]
            if pp:
                run.deck_path = str(pp[0])
                run.deck_text = _read(pp[0])
                run.preprocessed = True
            elif tmpl is not None:
                run.deck_path = str(tmpl)
                run.deck_text, run.unresolved = substitute(_read(tmpl), params, n.node)
            else:
                run.notes.append("입력 템플릿을 찾지 못함")
            _attach_results(run, files)
            run.upstream_nodes = [a for a in tree.ancestors(n.node) if node_tool.get(a) in ("structure", "process")]
            runs.append(run)
        return runs

    # No gtree: fall back to node result files and templates present on disk.
    for node, files in sorted(node_files.items()):
        cmds = files.get("cmd", [])
        logs = [p for p in files.get("log", []) if "_des" in p.name.lower()]
        plts = [p for p in files.get("plt", []) if "_des" in p.name.lower()]
        des_cmds = [p for p in cmds if p.name.lower().endswith("_des.cmd")]
        if not (des_cmds or logs or plts):
            continue
        run = Run(project=project, project_dir=str(pdir), node=node, tool="device",
                  structure_files=structure_files)
        if des_cmds:
            run.deck_path = str(des_cmds[0])
            run.deck_text = _read(des_cmds[0])
            run.preprocessed = True
        elif templates.get("device"):
            t = templates["device"][0]
            run.deck_path = str(t)
            run.deck_text = _read(t)
            run.unresolved = sorted(set(PARAM_RE.findall(run.deck_text)))
            run.unresolved = [u for u in run.unresolved if u.lower() != "node"]
            if run.unresolved:
                run.notes.append("gtree.dat가 없어 @param@ 치환 불가")
        _attach_results(run, files)
        runs.append(run)
    if not runs:
        for kind in ("device", "structure", "process"):
            for t in templates.get(kind, []):
                text = _read(t)
                runs.append(Run(project=project, project_dir=str(pdir), node=None, tool=kind, label=t.stem,
                                deck_path=str(t), deck_text=text, structure_files=structure_files,
                                unresolved=sorted({u for u in PARAM_RE.findall(text) if u.lower() != "node"})))
    return runs


def scan_tree(root: str | Path) -> list[Run]:
    """Scan one TCAD project, a tree of projects, or a folder of loose decks."""
    root = Path(root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(root)
    if root.is_file():
        kind = classify_template(root.name) or "device"
        text = _read(root)
        sib = [str(p) for p in root.parent.iterdir() if p.is_file() and classify_template(p.name) in ("structure", "process")]
        return [Run(project=root.parent.name, project_dir=str(root.parent), node=None, tool=kind,
                    label=root.stem, deck_path=str(root), deck_text=text, structure_files=sib,
                    unresolved=sorted({u for u in PARAM_RE.findall(text) if u.lower() != "node"}))]
    projects = find_projects(root)
    runs: list[Run] = []
    for p in projects:
        runs.extend(scan_project(p, root))
    proj_set = [p.resolve() for p in projects]
    for dirpath, dirnames, filenames in os.walk(root):
        d = Path(dirpath).resolve()
        if any(d == p or p in d.parents for p in proj_set):
            dirnames[:] = []
            continue
        dirnames[:] = [x for x in dirnames if not x.startswith(".")]
        kinds = {f: classify_template(f) for f in filenames}
        here = Path(dirpath)
        rel = str(here.relative_to(root)) if here != root else root.name
        sib = [str(here / g) for g, k in kinds.items() if k in ("structure", "process")]
        for f, k in sorted(kinds.items()):
            if k is None or _NODE_FILE_RE.match(f):
                continue
            if k == "structure" and any(kk == "device" for kk in kinds.values()):
                continue  # structure input of the device decks here
            if k == "mesh":
                continue
            p = here / f
            text = _read(p)
            runs.append(Run(project=rel, project_dir=dirpath, node=None, tool=k, label=p.stem,
                            deck_path=str(p), deck_text=text, structure_files=sib,
                            unresolved=sorted({u for u in PARAM_RE.findall(text) if u.lower() != "node"})))
        # node results in a non-project folder
        node_files = _index_node_files(here)
        des_runs = [r for r in runs if r.project_dir == dirpath and r.tool == "device" and r.node is None]
        if node_files and des_runs:
            # attach results to the deck(s) in this folder; one deck -> all node results belong to it
            for node, files in sorted(node_files.items()):
                target = des_runs[0] if len(des_runs) == 1 else None
                if target is None:
                    continue
                if target.plt_paths or target.log_path:
                    extra = Run(project=rel, project_dir=dirpath, node=node, tool="device", label=target.label,
                                deck_path=target.deck_path, deck_text=target.deck_text,
                                structure_files=target.structure_files, unresolved=list(target.unresolved))
                    _attach_results(extra, files)
                    runs.append(extra)
                else:
                    target.node = node
                    _attach_results(target, files)
        elif node_files and not des_runs:
            runs.extend(r for r in scan_project(here, root) if r.node is not None)
    return runs
