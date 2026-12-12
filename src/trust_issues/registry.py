"""Model-card and tool-digest manifest loading into AgentProfile records.

A manifest is a YAML or JSON document describing one agent profile: the model
family, training-data (and prompt) lineage, the model weight SHA-256, and the
tool SHA-256 declared by a tool-digest section. Loading a manifest with
:func:`register_manifest` feeds the resulting :class:`~trust_issues.models.AgentSpec`
into the engine, which treats any weight-hash or tool-hash change as a version
boundary and resets trust to the cold-start Beta prior.

The package is stdlib-only, so YAML is parsed with PyYAML when it happens to be
installed and otherwise with a small built-in subset parser covering the shapes
model cards and digest manifests use: nested mappings, block and flow
sequences, flow mappings, quoted/plain scalars, and comments.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

from .engine import TrustLedgerEngine
from .models import AgentProfile

__all__ = [
    "ManifestError",
    "normalize_sha256",
    "agent_profile_from_manifest",
    "profile_from_dict",
    "profiles_from_data",
    "parse_manifest_text",
    "load_manifest",
    "load_agent_profile",
    "load_manifests",
    "load_registry",
    "register_manifest",
    "register_manifests",
    "load_into_engine",
]

MANIFEST_SUFFIXES = {".yaml", ".yml", ".json"}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_KEY_RE = re.compile(r"^([^:\s][^:]*?):(?:\s+(.*))?$")
_INT_RE = re.compile(r"^-?(0|[1-9]\d*)$")


class ManifestError(ValueError):
    """Raised when a model-card / tool-digest manifest cannot be loaded."""


def normalize_sha256(value: Any, *, field: str = "sha256 hash") -> str:
    """Normalize a declared SHA-256 digest to bare lowercase hex.

    Accepts an optional ``sha256:`` prefix. Returns ``""`` for empty input
    (hash not declared) and raises :class:`ManifestError` for anything that is
    not a 64-character hex digest.
    """
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ManifestError(f"{field} must be a string digest, got {type(value).__name__}.")
    digest = value.strip().lower()
    if digest.startswith("sha256:"):
        digest = digest[len("sha256:") :].strip()
    if not digest:
        return ""
    if not _SHA256_RE.match(digest):
        raise ManifestError(
            f"{field} must be a 64-character hex SHA-256 digest "
            f"(optional 'sha256:' prefix), got {value!r}."
        )
    return digest


def _lower_keys(data: dict[str, Any]) -> dict[str, Any]:
    return {str(k).strip().lower(): v for k, v in data.items()}


def _as_str_list(value: Any, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(",") if part.strip())
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            if isinstance(item, dict):
                low = _lower_keys(item)
                chosen = low.get("id") or low.get("name") or low.get("dataset") or ""
                item = chosen
            text = str(item).strip()
            if text:
                out.append(text)
        return tuple(out)
    raise ManifestError(f"{field} must be a string or a list of strings, got {type(value).__name__}.")


def _version_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    return str(value).strip()


def _tool_entries(section: Any) -> list[tuple[str, str, str]]:
    """Normalize a tool/tools section to (name, version, raw_hash) rows."""
    if isinstance(section, str):
        return [("", "", section)]
    if isinstance(section, list):
        entries: list[tuple[str, str, str]] = []
        for i, item in enumerate(section):
            if isinstance(item, str):
                entries.append(("", "", item))
            elif isinstance(item, dict):
                low = _lower_keys(item)
                name = str(low.get("name") or low.get("tool") or f"tool-{i + 1}")
                raw = low.get("sha256") or low.get("hash") or low.get("digest") or low.get("tool_hash") or ""
                entries.append((name, _version_str(low.get("version") or low.get("tool_version")), str(raw)))
            else:
                raise ManifestError("entries under tools/tool must be strings or mappings.")
        return entries
    if isinstance(section, dict):
        low = _lower_keys(section)
        descriptor_keys = {"sha256", "hash", "digest", "tool_hash", "version", "tool_version", "name"}
        scalars_only = all(not isinstance(v, (dict, list)) for v in section.values())
        if scalars_only and set(low) & descriptor_keys:
            raw = low.get("sha256") or low.get("hash") or low.get("digest") or low.get("tool_hash") or ""
            version = _version_str(low.get("version") or low.get("tool_version"))
            return [(str(low.get("name") or ""), version, str(raw))]
        entries = []
        for name, item in section.items():
            if isinstance(item, str):
                entries.append((str(name), "", item))
            elif isinstance(item, dict):
                ilow = _lower_keys(item)
                raw = ilow.get("sha256") or ilow.get("hash") or ilow.get("digest") or ilow.get("tool_hash") or ""
                version = _version_str(ilow.get("version") or ilow.get("tool_version"))
                entries.append((str(name), version, str(raw)))
            else:
                raise ManifestError(f"tool entry '{name}' must be a digest string or a mapping.")
        return entries
    raise ManifestError("tool/tools section must be a string, mapping, or list.")


def _combined_tool_hash(entries: list[tuple[str, str, str]]) -> str:
    """One entry contributes its digest directly; several are folded into one
    deterministic digest over sorted ``name=digest`` lines so that changing any
    tool digest changes the profile's tool hash."""
    parts: list[str] = []
    for name, _version, raw in entries:
        digest = normalize_sha256(raw, field=f"tool hash for '{name or 'tool'}'")
        if digest:
            parts.append(f"{name or 'tool'}={digest}")
    if not parts:
        return ""
    if len(entries) == 1:
        return parts[0].split("=", 1)[1]
    canonical = "\n".join(sorted(parts))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def agent_profile_from_manifest(data: Any) -> AgentProfile:
    """Build one AgentProfile from a parsed manifest mapping.

    Recognizes the flat profile keys used by ``trust register`` plus common
    model-card aliases (``base_model``, ``model_family``, ``datasets``,
    ``training_data``) and nested ``model:`` / ``tool:`` / ``tools:`` sections.
    Hashes are validated and normalized; a malformed digest raises
    :class:`ManifestError` instead of registering untrusted identity.
    """
    if not isinstance(data, dict):
        raise ManifestError(f"manifest must be a mapping, got {type(data).__name__} (use load_manifests for lists).")
    lower = _lower_keys(data)
    model_section = lower.get("model")
    if isinstance(model_section, dict):
        lower = {**_lower_keys(model_section), **lower}

    def get(*names: str) -> Any:
        for name in names:
            if name in lower and lower[name] is not None:
                return lower[name]
        return None

    agent_id = str(get("agent_id", "agent", "id", "model_name", "name") or "").strip()
    if not agent_id:
        raise ManifestError("manifest is missing agent identity (agent_id / agent / model_name / name).")

    agent_version = _version_str(get("agent_version", "model_version", "version")) or "0"
    tool_version = _version_str(get("tool_version"))

    tool_hash_raw = get("tool_hash", "tool_sha256", "tool_digest", "tool_sha256_hash")
    tool_section = lower.get("tools", lower.get("tool"))
    if tool_section is not None:
        entries = _tool_entries(tool_section)
        if len(entries) == 1 and not tool_version:
            tool_version = entries[0][1]
        combined = _combined_tool_hash(entries)
        if combined and not tool_hash_raw:
            tool_hash_raw = combined
    if not tool_version:
        tool_version = "0"

    weight_hash_raw = get("weight_hash", "weight_sha256", "weights_sha256", "model_hash", "model_sha256")
    if not weight_hash_raw and not tool_hash_raw:
        generic = get("sha256", "hash", "digest")
        if generic:
            toolish = any(k in lower for k in ("tool_name", "tool", "tools"))
            modelish = any(
                k in lower for k in ("base_family", "base_model", "model_family", "datasets", "model_name")
            )
            if toolish and not modelish:
                tool_hash_raw = generic
            else:
                weight_hash_raw = generic

    base_family = str(
        get("base_family", "model_family", "family", "base_model_family", "base_model") or ""
    ).strip() or "unknown-unregistered"

    return AgentProfile(
        agent_id=agent_id,
        agent_version=agent_version,
        tool_version=tool_version,
        base_family=base_family,
        data_lineage=_as_str_list(
            get("data_lineage", "training_data_lineage", "training_data", "dataset_lineage", "datasets", "dataset", "data"),
            "data_lineage",
        ),
        prompt_lineage=_as_str_list(
            get("prompt_lineage", "prompt_templates", "prompt_template", "prompts", "prompt"),
            "prompt_lineage",
        ),
        weight_hash=normalize_sha256(weight_hash_raw, field="weight_hash"),
        notes=str(get("notes", "description") or ""),
        tool_hash=normalize_sha256(tool_hash_raw, field="tool_hash"),
    )


# Shorter alias matching the dict-in/profile-out shape of the loader.
profile_from_dict = agent_profile_from_manifest


def profiles_from_data(data: Any) -> list[AgentProfile]:
    """Build profiles from a parsed manifest: a single mapping, a top-level
    list of mappings, or a mapping wrapping entries under ``agents``/``profiles``."""
    if isinstance(data, list):
        return [agent_profile_from_manifest(item) for item in data]
    if isinstance(data, dict):
        lower = _lower_keys(data)
        for wrapper in ("agents", "profiles"):
            entries = lower.get(wrapper)
            if isinstance(entries, list):
                return [agent_profile_from_manifest(item) for item in entries]
    return [agent_profile_from_manifest(data)]


# --------------------------------------------------------------------------
# YAML subset parser (stdlib-only fallback when PyYAML is unavailable)
# --------------------------------------------------------------------------


def _strip_yaml_comment(line: str) -> str:
    in_single = in_double = False
    for i, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double and (i == 0 or line[i - 1] in " \t"):
            return line[:i].rstrip()
    return line.rstrip()


def _split_flow(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    in_single = in_double = False
    start = 0
    for i, ch in enumerate(text):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
            elif ch == "," and depth == 0:
                parts.append(text[start:i])
                start = i + 1
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


def _yaml_scalar(raw: str) -> Any:
    s = raw.strip()
    if s == "":
        return None
    if s in ("|", ">", "|-", ">-", "|+", ">+"):
        raise ManifestError("block scalars (|, >) require PyYAML; the stdlib subset parser cannot read them.")
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        return [] if not inner else [_yaml_scalar(p) for p in _split_flow(inner)]
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        out: dict[str, Any] = {}
        if inner:
            for part in _split_flow(inner):
                key, sep, value = part.partition(":")
                if not sep:
                    raise ManifestError(f"malformed flow mapping entry {part!r} in YAML manifest.")
                out[str(_yaml_scalar(key.strip()))] = _yaml_scalar(value)
        return out
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return s[1:-1]
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    low = s.lower()
    if low in ("null", "~", "none"):
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    if _INT_RE.match(s):
        return int(s)
    return s


def _yaml_rows(text: str) -> list[tuple[int, str]]:
    rows: list[tuple[int, str]] = []
    for raw in text.splitlines():
        line = _strip_yaml_comment(raw).rstrip()
        if not line.strip() or line.strip() in ("---", "..."):
            continue
        indent = len(line) - len(line.lstrip(" "))
        rows.append((indent, line.strip()))
    return rows


def _is_dash(content: str) -> bool:
    return content == "-" or content.startswith("- ")


def _parse_yaml_block(rows: list[tuple[int, str]], pos: int, indent: int) -> tuple[Any, int]:
    if pos >= len(rows):
        return None, pos
    _ind, content = rows[pos]
    if _is_dash(content):
        items: list[Any] = []
        while pos < len(rows) and rows[pos][0] == indent and _is_dash(rows[pos][1]):
            inline = rows[pos][1][1:].strip()
            pos += 1
            if not inline:
                if pos < len(rows) and rows[pos][0] > indent:
                    node, pos = _parse_yaml_block(rows, pos, rows[pos][0])
                else:
                    node = None
                items.append(node)
                continue
            m = _KEY_RE.match(inline)
            if m:
                child_indent = rows[pos][0] if pos < len(rows) and rows[pos][0] > indent else indent + 2
                node, pos = _parse_yaml_mapping(rows, pos, child_indent, initial=(m.group(1).strip(), m.group(2)))
                items.append(node)
            else:
                items.append(_yaml_scalar(inline))
        return items, pos
    if _KEY_RE.match(content):
        return _parse_yaml_mapping(rows, pos, indent)
    return _yaml_scalar(content), pos + 1


def _parse_yaml_mapping(
    rows: list[tuple[int, str]],
    pos: int,
    indent: int,
    initial: tuple[str, Any] | None = None,
) -> tuple[dict[str, Any], int]:
    out: dict[str, Any] = {}
    pending = initial
    while True:
        if pending is not None:
            key, raw_value = pending
            pending = None
        else:
            if pos >= len(rows) or rows[pos][0] != indent or _is_dash(rows[pos][1]):
                break
            m = _KEY_RE.match(rows[pos][1])
            if not m:
                break
            key, raw_value = m.group(1).strip(), m.group(2)
            pos += 1
        if raw_value is not None and str(raw_value).strip() != "":
            out[key] = _yaml_scalar(str(raw_value))
        elif pos < len(rows) and rows[pos][0] > indent:
            node, pos = _parse_yaml_block(rows, pos, rows[pos][0])
            out[key] = node
        elif pos < len(rows) and rows[pos][0] == indent and _is_dash(rows[pos][1]):
            node, pos = _parse_yaml_block(rows, pos, indent)
            out[key] = node
        else:
            out[key] = None
    return out, pos


def _parse_yaml_subset(text: str) -> Any:
    rows = _yaml_rows(text)
    if not rows:
        raise ManifestError("empty YAML manifest.")
    node, pos = _parse_yaml_block(rows, 0, rows[0][0])
    if pos != len(rows):
        raise ManifestError(
            f"could not parse YAML manifest near {rows[pos][1]!r} with the stdlib subset parser; "
            "install PyYAML for full YAML support."
        )
    return node


def parse_manifest_text(text: str, *, suffix: str = "") -> Any:
    """Parse manifest text as JSON or YAML according to suffix/content sniffing."""
    stripped = text.strip()
    if not stripped:
        raise ManifestError("empty manifest.")
    if suffix.lower() == ".json" or (not suffix and stripped[0] in "{["):
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            if suffix.lower() == ".json":
                raise ManifestError(f"invalid JSON manifest: {exc}") from exc
    if suffix.lower() == ".json":
        raise ManifestError("invalid JSON manifest.")
    try:
        import yaml  # type: ignore[import-not-found]
    except ImportError:
        return _parse_yaml_subset(text)
    try:
        return yaml.safe_load(text)
    except Exception as exc:  # yaml.YAMLError without importing its hierarchy eagerly
        raise ManifestError(f"invalid YAML manifest: {exc}") from exc


def _read_manifest(path: Path) -> Any:
    if not path.exists():
        raise ManifestError(f"manifest path does not exist: {path}")
    if path.is_dir():
        raise ManifestError(f"{path} is a directory; use load_manifests to load a registry directory.")
    suffix = path.suffix.lower()
    if suffix and suffix not in MANIFEST_SUFFIXES:
        raise ManifestError(f"unsupported manifest suffix '{path.suffix}' (expected .yaml, .yml, or .json).")
    return parse_manifest_text(path.read_text(encoding="utf-8"), suffix=suffix)


def load_manifest(path: str | Path) -> AgentProfile:
    """Load a single-profile manifest file into an AgentProfile. Raises
    ManifestError if the file holds zero or several profiles."""
    profiles = profiles_from_data(_read_manifest(Path(path)))
    if len(profiles) != 1:
        raise ManifestError(
            f"{path} contains {len(profiles)} profiles; use load_manifests for multi-profile manifests."
        )
    return profiles[0]


load_agent_profile = load_manifest


def load_manifests(paths: str | Path | Iterable[str | Path]) -> list[AgentProfile]:
    """Load every profile from manifest files and/or registry directories.

    Directory entries are read in sorted filename order; only ``.yaml``,
    ``.yml``, and ``.json`` files are picked up.
    """
    if isinstance(paths, (str, Path)):
        path_list: list[Path] = [Path(paths)]
    else:
        path_list = [Path(p) for p in paths]
    profiles: list[AgentProfile] = []
    for path in path_list:
        if not path.exists():
            raise ManifestError(f"manifest path does not exist: {path}")
        if path.is_dir():
            files = sorted(
                p for p in path.iterdir() if p.is_file() and p.suffix.lower() in MANIFEST_SUFFIXES
            )
            if not files:
                raise ManifestError(f"no .yaml/.yml/.json manifests found in directory {path}.")
            for f in files:
                profiles.extend(profiles_from_data(_read_manifest(f)))
        else:
            profiles.extend(profiles_from_data(_read_manifest(path)))
    return profiles


load_registry = load_manifests


def register_manifest(engine: TrustLedgerEngine, path: str | Path) -> tuple[AgentProfile, bool]:
    """Load one manifest and register it. Returns (profile, version_reset_triggered)."""
    return engine.register(load_manifest(path))


def register_manifests(
    engine: TrustLedgerEngine, paths: str | Path | Iterable[str | Path]
) -> list[tuple[AgentProfile, bool]]:
    """Load manifests (files or directories) and register each profile in order."""
    return [engine.register(profile) for profile in load_manifests(paths)]


load_into_engine = register_manifests
