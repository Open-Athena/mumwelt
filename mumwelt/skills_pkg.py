"""Manage the bundled Agent Skills: list, print, status, install, and uninstall.

Skills live as ``mumwelt/skills/<name>/SKILL.md`` following the open Agent Skills
specification (https://agentskills.io/specification). They can be installed into
Claude Code, OpenAI Codex, Google Antigravity, and any other Agent Skills harness:

- Most harnesses (Codex, Gemini CLI, Cursor, OpenCode, GitHub Copilot, Pi, Amp, Goose,
  plus Antigravity App/CLI) natively scan the cross-harness ``~/.agents/skills``
  directory globally and ``.agents/skills`` per project.
- Claude Code reads ``~/.claude/skills`` (``$CLAUDE_CONFIG_DIR/skills``) and
  ``.claude/skills``.
- Antigravity reads ``~/.gemini/config/skills`` across all surfaces (App, CLI, and
  standalone IDE) and ``.agents/skills`` per project.

Bare ``mum skills install`` auto-detects installed harnesses on this machine and
deduplicates shared paths, falling back to ``~/.agents/skills`` when none are found.
It never prompts interactively so agent callers cannot hang on a TTY question.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

SKILLS_DIR = Path(__file__).resolve().parent / "skills"
CODEX_ADMIN_DIR = Path("/etc/codex")

_SKILL_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_IGNORED_FILES = {".DS_Store"}
_IGNORED_DIRS = {"__pycache__"}


@dataclass(frozen=True)
class Target:
    """An agent harness skill destination."""

    id: str
    display: str
    global_dir: Callable[[Path, Path], Path]
    project_dir: str
    detect: Callable[[Path, Path], bool]
    aliases: tuple[str, ...] = ()
    invoke: str = ""


def _config_home(home: Path) -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    return Path(xdg).expanduser() if xdg else home / ".config"


def _env_dir(var: str, fallback: Path) -> Path:
    val = os.environ.get(var, "").strip()
    return Path(val).expanduser() if val else fallback


def _agents_global(home: Path, _cfg: Path) -> Path:
    return home / ".agents" / "skills"


def _which(cmd: str) -> bool:
    return shutil.which(cmd) is not None


# Harnesses that natively read ~/.agents/skills route there globally (matching
# vercel-labs/skills's readsCanonicalGlobally model) so multi-harness setups
# avoid duplicate copies and shadow warnings. Harnesses that require a dedicated
# global path (Claude Code, Antigravity IDE/App/CLI, Windsurf, Roo) keep theirs.
TARGETS: tuple[Target, ...] = (
    Target(
        id="agents",
        display="Agent Skills (cross-harness)",
        global_dir=_agents_global,
        project_dir=".agents/skills",
        detect=lambda _h, _c: False,
        aliases=("universal", "standard"),
        invoke="varies by harness",
    ),
    Target(
        id="claude",
        display="Claude Code",
        global_dir=lambda h, _c: _env_dir("CLAUDE_CONFIG_DIR", h / ".claude") / "skills",
        project_dir=".claude/skills",
        detect=lambda h, _c: (
            _env_dir("CLAUDE_CONFIG_DIR", h / ".claude").exists() or _which("claude")
        ),
        aliases=("claude-code",),
        invoke="/mumwelt",
    ),
    Target(
        id="codex",
        display="Codex",
        global_dir=_agents_global,
        project_dir=".agents/skills",
        detect=lambda h, _c: (
            _env_dir("CODEX_HOME", h / ".codex").exists()
            or CODEX_ADMIN_DIR.exists()
            or _which("codex")
        ),
        invoke="$mumwelt / /skills",
    ),
    Target(
        id="antigravity",
        display="Antigravity",
        global_dir=lambda h, _c: h / ".gemini" / "config" / "skills",
        project_dir=".agents/skills",
        detect=lambda h, _c: (
            any(
                (h / ".gemini" / sub).exists()
                for sub in ("config", "antigravity-cli", "antigravity", "antigravity-ide")
            )
            or _which("agy")
        ),
        aliases=("agy", "antigravity-cli"),
        invoke="/mumwelt",
    ),
    Target(
        id="gemini",
        display="Gemini CLI",
        global_dir=_agents_global,
        project_dir=".agents/skills",
        # Check settings.json rather than bare ~/.gemini, which Antigravity also uses.
        detect=lambda h, _c: (h / ".gemini" / "settings.json").is_file() or _which("gemini"),
        aliases=("gemini-cli",),
        invoke="auto / /skills",
    ),
    Target(
        id="cursor",
        display="Cursor",
        global_dir=_agents_global,
        project_dir=".agents/skills",
        detect=lambda h, _c: (h / ".cursor").exists(),
        invoke="/mumwelt",
    ),
    Target(
        id="opencode",
        display="OpenCode",
        global_dir=_agents_global,
        project_dir=".agents/skills",
        detect=lambda _h, c: (c / "opencode").exists() or _which("opencode"),
        invoke="auto (skill tool)",
    ),
    Target(
        id="copilot",
        display="GitHub Copilot",
        global_dir=_agents_global,
        project_dir=".agents/skills",
        detect=lambda h, _c: (h / ".copilot").exists(),
        aliases=("github-copilot",),
        invoke="/mumwelt",
    ),
    Target(
        id="pi",
        display="Pi",
        global_dir=_agents_global,
        project_dir=".agents/skills",
        detect=lambda h, _c: (h / ".pi" / "agent").exists() or _which("pi"),
        invoke="/skill:mumwelt",
    ),
    Target(
        id="amp",
        display="Amp",
        global_dir=_agents_global,
        project_dir=".agents/skills",
        detect=lambda _h, c: (c / "amp").exists() or _which("amp"),
        invoke="auto",
    ),
    Target(
        id="goose",
        display="Goose",
        global_dir=_agents_global,
        project_dir=".agents/skills",
        detect=lambda _h, c: (c / "goose").exists() or _which("goose"),
        invoke="auto / /skills",
    ),
    Target(
        id="windsurf",
        display="Windsurf",
        global_dir=lambda h, _c: h / ".codeium" / "windsurf" / "skills",
        project_dir=".windsurf/skills",
        detect=lambda h, _c: (h / ".codeium" / "windsurf").exists(),
        invoke="auto",
    ),
    Target(
        id="roo",
        display="Roo Code",
        global_dir=lambda h, _c: h / ".roo" / "skills",
        project_dir=".roo/skills",
        detect=lambda h, _c: (h / ".roo").exists(),
        aliases=("roo-code",),
        invoke="auto",
    ),
)

_TARGET_BY_KEY: dict[str, Target] = {}
for _t in TARGETS:
    _TARGET_BY_KEY[_t.id] = _t
    for _alias in _t.aliases:
        _TARGET_BY_KEY[_alias] = _t


def lookup_target(name: str) -> Target | None:
    """Look up a target by canonical id or alias (case-insensitive)."""
    return _TARGET_BY_KEY.get(name.strip().lower())


def detect_targets(home: Path | None = None, config_home: Path | None = None) -> list[Target]:
    """Return all harnesses detected as installed on this machine."""
    h = home or Path.home()
    c = config_home or _config_home(h)
    return [t for t in TARGETS if t.detect(h, c)]


def target_dir(
    target: Target,
    *,
    project: bool = False,
    project_root: Path | None = None,
    home: Path | None = None,
    config_home: Path | None = None,
) -> Path:
    """Resolve the skill directory for ``target`` in global or project scope."""
    if project:
        root = (project_root or Path.cwd()).expanduser()
        return root / target.project_dir
    h = home or Path.home()
    c = config_home or _config_home(h)
    return target.global_dir(h, c)


# ---- bundled skills & frontmatter -------------------------------------------

def _skill_dirs() -> list[Path]:
    return (
        sorted(p for p in SKILLS_DIR.iterdir() if p.is_dir() and (p / "SKILL.md").exists())
        if SKILLS_DIR.exists()
        else []
    )


def _unquote_yaml_scalar(value: str) -> str:
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        inner = value[1:-1]
        return inner.replace('\\"', '"').replace("\\\\", "\\")
    if len(value) >= 2 and value[0] == "'" and value[-1] == "'":
        return value[1:-1].replace("''", "'")
    return value


def parse_frontmatter(md: Path) -> dict[str, str]:
    """Parse top-level YAML frontmatter scalars from a ``SKILL.md`` file (stdlib-only).

    Handles plain scalars, single/double-quoted scalars, and folded/literal block
    scalars (``>``, ``>-``, ``|``, ``|-``).
    """
    lines = md.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    end = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end = i
            break
    if end is None:
        return {}

    fm: dict[str, str] = {}
    i = 1
    while i < end:
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or line[0].isspace() or ":" not in line:
            i += 1
            continue
        key, raw_val = line.split(":", 1)
        key = key.strip()
        val = raw_val.strip()
        if val in (">", ">-", ">+", "|", "|-", "|+"):
            fold = val.startswith(">")
            block: list[str] = []
            i += 1
            while i < end and (not lines[i].strip() or lines[i][0].isspace()):
                block.append(lines[i])
                i += 1
            non_empty = [b for b in block if b.strip()]
            indent = min((len(b) - len(b.lstrip(" ")) for b in non_empty), default=0)
            dedented = [b[indent:] if len(b) >= indent else "" for b in block]
            if fold:
                parts: list[str] = []
                para: list[str] = []
                for b in dedented:
                    if b.strip():
                        para.append(b.strip())
                    else:
                        if para:
                            parts.append(" ".join(para))
                            para = []
                if para:
                    parts.append(" ".join(para))
                fm[key] = "\n\n".join(parts).strip()
            else:
                fm[key] = "\n".join(dedented).strip()
            continue
        fm[key] = _unquote_yaml_scalar(val)
        i += 1
    return fm


def validate_skill(skill_dir: Path) -> list[str]:
    """Check ``skill_dir`` against the Agent Skills specification; return error list."""
    errors: list[str] = []
    md = skill_dir / "SKILL.md"
    if not md.is_file():
        return [f"{skill_dir}: missing SKILL.md"]
    text = md.read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return [f"{md}: missing opening YAML frontmatter delimiter '---'"]
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        return [f"{md}: missing closing YAML frontmatter delimiter '---'"]

    # Guard against unquoted plain scalars containing ': ', which strict YAML parsers
    # (e.g. Pi's loader; see PR #2) reject as nested mappings.
    for lineno, line in enumerate(lines[1:end], 2):
        if not line.strip() or line.lstrip().startswith("#") or line[0].isspace() or ":" not in line:
            continue
        _, raw_val = line.split(":", 1)
        val = raw_val.strip()
        if val and val[0] not in ('"', "'", ">", "|") and ": " in val:
            errors.append(f"{md}:{lineno}: unquoted scalar contains ': ' (quote or fold it)")

    fm = parse_frontmatter(md)
    name = fm.get("name", "")
    if not name:
        errors.append(f"{md}: missing required frontmatter field 'name'")
    else:
        if len(name) > 64:
            errors.append(f"{md}: name exceeds 64 chars ({len(name)})")
        if not _SKILL_NAME_RE.match(name):
            errors.append(f"{md}: invalid skill name {name!r} (lowercase alphanumeric and single hyphens only)")
        if name != skill_dir.name:
            errors.append(f"{md}: frontmatter name {name!r} does not match directory {skill_dir.name!r}")

    desc = fm.get("description", "")
    if not desc:
        errors.append(f"{md}: missing required frontmatter field 'description'")
    elif len(desc) > 1024:
        errors.append(f"{md}: description exceeds 1024 chars ({len(desc)})")

    compat = fm.get("compatibility", "")
    if compat and len(compat) > 500:
        errors.append(f"{md}: compatibility exceeds 500 chars ({len(compat)})")

    return errors


def _frontmatter_desc(md: Path) -> str:
    return parse_frontmatter(md).get("description", "")


# ---- path formatting & content comparison -----------------------------------

def _fmt_path(path: Path, home: Path | None = None) -> str:
    h = (home or Path.home()).resolve()
    try:
        rel = path.resolve(strict=False).relative_to(h)
        return f"~/{rel}" if str(rel) != "." else "~"
    except ValueError:
        return str(path)


def _dir_snapshot(root: Path) -> dict[str, bytes]:
    snap: dict[str, bytes] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIRS)
        for fname in sorted(filenames):
            if fname in _IGNORED_FILES:
                continue
            p = Path(dirpath) / fname
            if p.is_file():
                rel = p.relative_to(root).as_posix()
                snap[rel] = p.read_bytes()
    return snap


def _skill_state(src: Path, dst: Path) -> str:
    if dst.is_symlink():
        if not dst.exists():
            return "broken-link"
        try:
            if dst.resolve() == src.resolve():
                return "linked"
        except OSError:
            return "broken-link"
        return "linked" if _dir_snapshot(src) == _dir_snapshot(dst) else "outdated"
    if not dst.exists():
        return "missing"
    if not dst.is_dir():
        return "outdated"
    return "installed" if _dir_snapshot(src) == _dir_snapshot(dst) else "outdated"


# ---- argument / target resolution -------------------------------------------

def _split_multi(values: list[str] | None) -> list[str]:
    out: list[str] = []
    for item in values or []:
        for part in item.split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out


def _select_skills(requested: list[str] | None) -> list[Path]:
    bundled = _skill_dirs()
    names = _split_multi(requested)
    if not names:
        return bundled
    by_name = {d.name: d for d in bundled}
    selected: list[Path] = []
    seen: set[str] = set()
    for name in names:
        if name not in by_name:
            avail = ", ".join(by_name) or "(none)"
            sys.exit(f"unknown skill: {name!r} (available: {avail})")
        if name not in seen:
            selected.append(by_name[name])
            seen.add(name)
    return selected


def _is_bare_target(val: str) -> bool:
    """True when a positional arg is unambiguously a known target name, not a path."""
    if not val or any(ch in val for ch in ("/", "\\")) or val.startswith((".", "~")):
        return False
    if Path(val).is_dir():
        return False
    return lookup_target(val) is not None


def _dedupe_destinations(
    targets: list[Target],
    *,
    project: bool,
    project_root: Path | None,
    home: Path,
    config_home: Path,
) -> list[tuple[Path, list[str]]]:
    """Resolve targets to unique destination directories, grouping labels per path."""
    grouped: dict[Path, tuple[Path, list[str]]] = {}
    for t in targets:
        dest = target_dir(
            t, project=project, project_root=project_root, home=home, config_home=config_home
        )
        key = dest.resolve(strict=False)
        if key not in grouped:
            grouped[key] = (dest, [t.id])
        elif t.id not in grouped[key][1]:
            grouped[key][1].append(t.id)
    return list(grouped.values())


def _resolve_destinations(
    *,
    dest_arg: str | None,
    target_args: list[str] | None,
    project: bool,
    project_dir: str | None,
    for_uninstall: bool = False,
    home: Path | None = None,
    config_home: Path | None = None,
) -> tuple[list[tuple[Path, list[str]]], str | None]:
    """Return ``([(dest_path, labels), ...], optional_note)``."""
    h = home or Path.home()
    c = config_home or _config_home(h)

    if project_dir and not project:
        sys.exit("--dir requires --project (for a custom path, pass it directly: `mum skills install <dir>`)")
    project_root = Path(project_dir).expanduser() if project_dir else Path.cwd()

    target_names = _split_multi(target_args)
    if dest_arg and target_names:
        sys.exit("pass either a destination path or --target, not both.")

    if dest_arg:
        if _is_bare_target(dest_arg):
            t = lookup_target(dest_arg)
            assert t is not None
            return _dedupe_destinations(
                [t], project=project, project_root=project_root, home=h, config_home=c
            ), None
        if project:
            sys.exit("cannot combine --project with an explicit destination path; use --dir with --project or omit --project.")
        return [(Path(dest_arg).expanduser(), [])], None

    if target_names:
        resolved: list[Target] = []
        valid = ", ".join(t.id for t in TARGETS)
        for name in target_names:
            t = lookup_target(name)
            if t is None:
                sys.exit(f"unknown target: {name!r} (valid: {valid})")
            resolved.append(t)
        return _dedupe_destinations(
            resolved, project=project, project_root=project_root, home=h, config_home=c
        ), None

    # No explicit dest or --target:
    if for_uninstall:
        all_dests = _dedupe_destinations(
            list(TARGETS), project=project, project_root=project_root, home=h, config_home=c
        )
        # Keep one primary label per shared path (e.g. 'agents' rather than 9 harnesses).
        return [(dest, labels[:1]) for dest, labels in all_dests], None

    if project:
        agents = lookup_target("agents")
        assert agents is not None
        return _dedupe_destinations(
            [agents], project=True, project_root=project_root, home=h, config_home=c
        ), None

    detected = detect_targets(home=h, config_home=c)
    if detected:
        return _dedupe_destinations(
            detected, project=False, project_root=None, home=h, config_home=c
        ), None

    agents = lookup_target("agents")
    assert agents is not None
    note = (
        "no harness detected; using cross-harness default (~/.agents/skills) — "
        "pass --target <name> (e.g. claude, codex, antigravity) or a custom path"
    )
    return _dedupe_destinations(
        [agents], project=False, project_root=None, home=h, config_home=c
    ), note


# ---- install / uninstall / status operations --------------------------------

def _remove_entry(dst: Path) -> None:
    if dst.is_symlink() or dst.is_file():
        dst.unlink()
    elif dst.is_dir():
        shutil.rmtree(dst)


def _install_one(src: Path, dst: Path, *, link: bool, dry_run: bool) -> str:
    """Install one skill directory ``src`` into ``dst``. Returns 'linked' or 'copied'."""
    if not dst.is_symlink() and dst.exists() and dst.resolve() == src.resolve():
        sys.exit(f"refusing to overwrite bundled source skill directory: {dst}")
    if dry_run:
        return "linked" if link else "copied"

    dst.parent.mkdir(parents=True, exist_ok=True)
    _remove_entry(dst)

    if link:
        try:
            dst.symlink_to(src, target_is_directory=True)
            return "linked"
        except OSError as exc:
            print(f"warning: symlink failed for {dst} ({exc}); falling back to copy", file=sys.stderr)
    shutil.copytree(src, dst)
    return "copied"


def _format_labels(labels: list[str]) -> str:
    return f" ({', '.join(labels)})" if labels else ""


def _summarize_states(states: dict[str, str], total: int) -> str:
    if not total:
        return "no bundled skills"
    counts: dict[str, int] = {}
    for st in states.values():
        counts[st] = counts.get(st, 0) + 1
    if counts.get("missing") == total:
        return "not installed"
    for single in ("installed", "linked", "outdated", "broken-link"):
        if counts.get(single) == total:
            return f"{total}/{total} {single}"
    parts = [f"{counts[k]} {k}" for k in ("installed", "linked", "outdated", "broken-link", "missing") if k in counts]
    return ", ".join(parts)


def cmd_list(_a) -> None:
    skills = _skill_dirs()
    for d in skills:
        print(f"  {d.name}\n      {_frontmatter_desc(d / 'SKILL.md')[:100]}")
    if not skills:
        print("  (no skills bundled)")


def cmd_print(a) -> None:
    name = getattr(a, "name", None) or getattr(a, "dest", None)
    skills = _select_skills([name] if name else None)
    for d in skills:
        print(f"\n===== {d.name} =====\n")
        print((d / "SKILL.md").read_text(encoding="utf-8"))


def cmd_install(a) -> None:
    skills = _select_skills(getattr(a, "skills", None))
    if not skills:
        sys.exit("no skills bundled to install.")

    home = Path.home()
    dests, note = _resolve_destinations(
        dest_arg=getattr(a, "dest", None),
        target_args=getattr(a, "targets", None),
        project=bool(getattr(a, "project", False)),
        project_dir=getattr(a, "project_dir", None),
        for_uninstall=False,
        home=home,
    )
    if note:
        print(note, file=sys.stderr)

    link = bool(getattr(a, "link", False))
    dry_run = bool(getattr(a, "dry_run", False))

    for dest, labels in dests:
        modes: set[str] = set()
        for src in skills:
            modes.add(_install_one(src, dest / src.name, link=link, dry_run=dry_run))
        verb = "linked" if modes == {"linked"} else "installed"
        prefix = "would " + ("link" if verb == "linked" else "install") if dry_run else verb
        print(f"{prefix} {len(skills)} skill(s) → {_fmt_path(dest, home)}{_format_labels(labels)}", file=sys.stderr)


def cmd_uninstall(a) -> None:
    skills = _select_skills(getattr(a, "skills", None))
    if not skills:
        print("nothing to uninstall", file=sys.stderr)
        return

    home = Path.home()
    explicit = bool(getattr(a, "dest", None) or _split_multi(getattr(a, "targets", None)))
    dests, _ = _resolve_destinations(
        dest_arg=getattr(a, "dest", None),
        target_args=getattr(a, "targets", None),
        project=bool(getattr(a, "project", False)),
        project_dir=getattr(a, "project_dir", None),
        for_uninstall=True,
        home=home,
    )
    dry_run = bool(getattr(a, "dry_run", False))

    total_removed = 0
    for dest, labels in dests:
        present = [
            dest / src.name
            for src in skills
            if (dest / src.name).is_symlink() or (dest / src.name).exists()
        ]
        if not present:
            if explicit:
                print(
                    f"no mumwelt skills found in {_fmt_path(dest, home)}{_format_labels(labels)}",
                    file=sys.stderr,
                )
            continue
        for dst in present:
            # Never unlink/delete the bundled source directory itself.
            if not dst.is_symlink() and dst.resolve() in {s.resolve() for s in skills}:
                sys.exit(f"refusing to remove bundled source skill directory: {dst}")
            if not dry_run:
                _remove_entry(dst)
        total_removed += len(present)
        prefix = "would remove" if dry_run else "removed"
        print(
            f"{prefix} {len(present)} skill(s) from {_fmt_path(dest, home)}{_format_labels(labels)}",
            file=sys.stderr,
        )

    if total_removed == 0 and not explicit:
        print("nothing to uninstall", file=sys.stderr)


def cmd_status(a) -> None:
    skills = _skill_dirs()
    project = bool(getattr(a, "project", False))
    project_dir = getattr(a, "project_dir", None)
    if project_dir and not project:
        sys.exit("--dir requires --project.")
    project_root = Path(project_dir).expanduser() if project_dir else Path.cwd()
    home = Path.home()
    cfg = _config_home(home)

    rows = []
    for t in TARGETS:
        dest = target_dir(t, project=project, project_root=project_root, home=home, config_home=cfg)
        states = {s.name: _skill_state(s, dest / s.name) for s in skills}
        detected = (dest.exists() or dest.parent.exists()) if project else t.detect(home, cfg)
        rows.append({
            "id": t.id,
            "display": t.display,
            "aliases": list(t.aliases),
            "detected": detected,
            "path": str(dest),
            "invoke": t.invoke,
            "skills": states,
        })

    if getattr(a, "json", False):
        print(json.dumps({
            "scope": "project" if project else "global",
            "bundled": [s.name for s in skills],
            "targets": rows,
        }, indent=2))
        return

    id_w = max(len("target"), *(len(r["id"]) for r in rows))
    det_hdr = "exists" if project else "detected"
    det_w = len(det_hdr)
    summaries = [_summarize_states(r["skills"], len(skills)) for r in rows]
    st_w = max(len("skills"), *(len(s) for s in summaries))

    shown_paths = [_fmt_path(Path(r["path"]), home) for r in rows]
    path_w = max(len("path"), *(len(p) for p in shown_paths))

    print(f"{'target':<{id_w}}  {det_hdr:<{det_w}}  {'skills':<{st_w}}  path")
    print(f"{'-' * id_w}  {'-' * det_w}  {'-' * st_w}  {'-' * path_w}")
    for r, summary, shown_path in zip(rows, summaries, shown_paths):
        if r["id"] == "agents" and not project:
            det_s = "-"
        else:
            det_s = "yes" if r["detected"] else "no"
        print(f"{r['id']:<{id_w}}  {det_s:<{det_w}}  {summary:<{st_w}}  {shown_path}")


def dispatch(a) -> None:
    sub = getattr(a, "skills_sub", None) or getattr(a, "sub", None) or "list"
    if sub == "list":
        cmd_list(a)
    elif sub == "print":
        cmd_print(a)
    elif sub == "install":
        cmd_install(a)
    elif sub == "uninstall":
        cmd_uninstall(a)
    elif sub == "status":
        cmd_status(a)
    else:
        sys.exit(f"unknown skills subcommand: {sub!r}")
