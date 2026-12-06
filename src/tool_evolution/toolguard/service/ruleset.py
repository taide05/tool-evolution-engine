"""Serialisable ToolGuard ruleset: schemas + success memory + learned extractors.

The repair engine works on three in-memory objects built from the recorded trajectories
(``FunctionSchema`` index, ``SuccessMemory``, ``ExtractorMap``).  Building them from the
39 MB recorded-call file takes seconds, is read-only at request time, and nothing about
them changes per request -- so the online service loads a pre-built, versioned JSON
artifact instead, and can swap it atomically at runtime.

Format (``toolguard-ruleset/1``)::

    {
      "format": "toolguard-ruleset/1",
      "version": "<sha256(canonical payload without version)[:12]>",
      "built_at": "<ISO8601>",
      "source": {"calls": "...", "queries": "...", "calls_count": N, "train_models": "all"},
      "schemas": {"<function>": {"name": ..., "properties": {...}, "required": [...]}},
      "memory": {
        "by_task_function": {"<group>\\u001f<query_id>\\u001f<tool>": [{"param": value}]},
        "by_function_param": {"<tool>\\u001f<param>": [[value, count], ...]},
        "successful_calls": N
      },
      "extractors": {"by_param": {"<param>": "<extractor>"}, "support": {...},
                     "include_experimental": false}
    }

Composite dict keys are joined with the ASCII unit separator ``\\u001f``.  Parameter-value
modes are stored as ``[value, count]`` pairs (not a JSON object) so the concrete JSON type
of the value survives the round trip: a mode of the integer ``10`` must not reload as the
string ``"10"``, otherwise the online service would propose a value the recorded calls
never used.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from ..extractors import ExtractorMap
from ..memory import SuccessMemory
from ..records import FunctionSchema, load_calls
from ..schemas import build_schema_index, refine_schema_index

FORMAT = "toolguard-ruleset/1"
KEY_SEP = "\u001f"


class RuleSetError(Exception):
    """Base class for unusable ruleset artifacts."""


class RuleSetCorrupt(RuleSetError):
    """The artifact is not valid ``toolguard-ruleset/1`` JSON (bad/missing fields)."""


class RuleSetFormatError(RuleSetError):
    """The artifact declares an unsupported format marker."""


class RuleSetVersionMismatch(RuleSetError):
    """The stored version does not match the version recomputed from the payload."""


def compute_version(payload: dict[str, Any]) -> str:
    """Content version: canonical-JSON sha256 prefix (the ``version`` field is excluded)."""
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise RuleSetCorrupt(message)


def _encode_key(parts: tuple[str, ...]) -> str:
    return KEY_SEP.join(parts)


def _decode_key(encoded: str, expected_fields: int) -> tuple[str, ...]:
    parts = tuple(encoded.split(KEY_SEP))
    _expect(
        len(parts) == expected_fields,
        f"ruleset key {encoded!r} must encode {expected_fields} fields",
    )
    return parts


# ---------------------------------------------------------------------------
# schemas <-> JSON
# ---------------------------------------------------------------------------
def _schemas_to_json(schemas: dict[str, FunctionSchema]) -> dict[str, Any]:
    return {
        name: {
            "name": schema.name,
            "properties": dict(schema.properties),
            "required": list(schema.required),
        }
        for name, schema in schemas.items()
    }


def _schemas_from_json(raw: Any) -> dict[str, FunctionSchema]:
    _expect(isinstance(raw, dict), "ruleset 'schemas' must be an object")
    schemas: dict[str, FunctionSchema] = {}
    for name, entry in raw.items():
        _expect(isinstance(entry, dict), f"schema entry {name!r} must be an object")
        declared = entry.get("name", name)
        _expect(declared == name, f"schema entry {name!r} declares a different name")
        properties = entry.get("properties", {})
        _expect(isinstance(properties, dict), f"schema {name!r} 'properties' must be an object")
        for param, prop in properties.items():
            _expect(
                isinstance(prop, dict),
                f"schema {name!r} property {param!r} must be an object",
            )
        required = entry.get("required", [])
        _expect(
            isinstance(required, list) and all(isinstance(item, str) for item in required),
            f"schema {name!r} 'required' must be a list of strings",
        )
        schemas[name] = FunctionSchema(
            name=name,
            properties={param: dict(prop) for param, prop in properties.items()},
            required=tuple(required),
        )
    return schemas


# ---------------------------------------------------------------------------
# memory <-> JSON
# ---------------------------------------------------------------------------
def _pair_sort_key(item: tuple[Any, int]) -> tuple:
    value, count = item
    return (-count, json.dumps(value, ensure_ascii=False, sort_keys=True))


def _memory_to_json(memory: SuccessMemory) -> dict[str, Any]:
    by_task: dict[str, Any] = {}
    for key, argument_sets in memory.by_task_function.items():
        _expect(len(key) == 3, f"internal memory key {key!r} is not (group, query_id, tool)")
        by_task[_encode_key(key)] = [dict(arguments) for arguments in argument_sets]
    by_param: dict[str, Any] = {}
    for key, counter in memory.by_function_param.items():
        _expect(len(key) == 2, f"internal memory key {key!r} is not (function, param)")
        by_param[_encode_key(key)] = [
            [value, count] for value, count in sorted(counter.items(), key=_pair_sort_key)
        ]
    return {
        "by_task_function": by_task,
        "by_function_param": by_param,
        "successful_calls": memory.successful_calls,
    }


def _memory_from_json(raw: Any) -> SuccessMemory:
    _expect(isinstance(raw, dict), "ruleset 'memory' must be an object")
    raw_by_task = raw.get("by_task_function", {})
    _expect(isinstance(raw_by_task, dict), "memory 'by_task_function' must be an object")
    by_task: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for encoded_key, rows in raw_by_task.items():
        parts = _decode_key(encoded_key, 3)
        _expect(
            isinstance(rows, list) and all(isinstance(row, dict) for row in rows),
            f"memory entry {encoded_key!r} must be a list of argument objects",
        )
        by_task[parts] = [dict(row) for row in rows]

    raw_by_param = raw.get("by_function_param", {})
    _expect(isinstance(raw_by_param, dict), "memory 'by_function_param' must be an object")
    by_param: dict[tuple[str, str], Counter] = {}
    for encoded_key, pairs in raw_by_param.items():
        parts = _decode_key(encoded_key, 2)
        _expect(isinstance(pairs, list), f"memory entry {encoded_key!r} must be a list")
        counter: Counter = Counter()
        for pair in pairs:
            _expect(
                isinstance(pair, list) and len(pair) == 2,
                f"memory entry {encoded_key!r} must contain [value, count] pairs",
            )
            value, count = pair
            _expect(
                isinstance(value, (str, int, float, bool)) and not isinstance(value, complex),
                f"memory value {value!r} is not a JSON scalar",
            )
            _expect(
                isinstance(count, int) and not isinstance(count, bool) and count >= 0,
                f"memory count {count!r} is not a non-negative integer",
            )
            counter[value] += count
        by_param[parts] = counter

    successful_calls = raw.get("successful_calls", 0)
    _expect(
        isinstance(successful_calls, int) and not isinstance(successful_calls, bool),
        "memory 'successful_calls' must be an integer",
    )
    return SuccessMemory(
        by_task_function=by_task,
        by_function_param=by_param,
        successful_calls=successful_calls,
    )


# ---------------------------------------------------------------------------
# extractors <-> JSON
# ---------------------------------------------------------------------------
def _extractors_to_json(extractors: ExtractorMap) -> dict[str, Any]:
    return {
        "by_param": dict(extractors.by_param),
        "support": {param: dict(support) for param, support in extractors.support.items()},
        "include_experimental": False,
    }


def _extractors_from_json(raw: Any) -> ExtractorMap:
    _expect(isinstance(raw, dict), "ruleset 'extractors' must be an object")
    by_param = raw.get("by_param", {})
    _expect(isinstance(by_param, dict), "extractors 'by_param' must be an object")
    for param, extractor in by_param.items():
        _expect(
            isinstance(param, str) and isinstance(extractor, str),
            "extractors 'by_param' must map strings to strings",
        )
    support = raw.get("support", {})
    _expect(isinstance(support, dict), "extractors 'support' must be an object")
    for param, scores in support.items():
        _expect(
            isinstance(scores, dict)
            and all(isinstance(name, str) and isinstance(value, (int, float))
                    for name, value in scores.items()),
            f"extractors 'support' entry {param!r} must map extractor names to numbers",
        )
    # ``include_experimental`` is part of the format but the main-branch ExtractorMap has
    # no experimental extractors; the value is informational and reload is unaffected.
    return ExtractorMap(
        by_param=dict(by_param),
        support={param: dict(scores) for param, scores in support.items()},
    )


# ---------------------------------------------------------------------------
# RuleSet
# ---------------------------------------------------------------------------
@dataclass
class RuleSet:
    """The three read-only rule objects the repair engine needs, plus provenance."""

    schemas: dict[str, FunctionSchema]
    memory: SuccessMemory = field(default_factory=SuccessMemory)
    extractors: ExtractorMap = field(default_factory=ExtractorMap)
    version: str = ""
    built_at: str = ""
    source: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.version:
            raise ValueError(
                "RuleSet.version is required; build rulesets through "
                "create()/build_from_sources()/load()/loads()"
            )

    # -- construction -------------------------------------------------------
    @classmethod
    def create(
        cls,
        schemas: dict[str, FunctionSchema],
        memory: SuccessMemory | None = None,
        extractors: ExtractorMap | None = None,
        *,
        built_at: str | None = None,
        source: dict[str, Any] | None = None,
    ) -> "RuleSet":
        """Assemble a ruleset from in-memory objects and stamp its content version."""
        memory = memory if memory is not None else SuccessMemory()
        extractors = extractors if extractors is not None else ExtractorMap()
        built_at = built_at or _utc_now_iso()
        source = dict(source or {})
        payload = {
            "format": FORMAT,
            "built_at": built_at,
            "source": source,
            "schemas": _schemas_to_json(schemas),
            "memory": _memory_to_json(memory),
            "extractors": _extractors_to_json(extractors),
        }
        return cls(
            schemas=schemas,
            memory=memory,
            extractors=extractors,
            version=compute_version(payload),
            built_at=built_at,
            source=source,
        )

    @classmethod
    def build_from_sources(
        cls,
        calls_path: Path | str,
        queries_dir: Path | str,
        *,
        models: Iterable[str] | None = None,
        built_at: str | None = None,
        source: dict[str, Any] | None = None,
    ) -> "RuleSet":
        """Build a ruleset from the recorded calls + released solvable-query schemas.

        Mirrors the evaluation build path: schema index from ``api_list`` and refined
        against recorded successes, then success memory + learned extractors over the
        training calls.  ``models=None`` trains on every recorded call (production
        policy); a model set restricts training (e.g. the fixed-three evaluation policy).
        """
        calls_path = Path(calls_path)
        queries_dir = Path(queries_dir)
        calls = load_calls(calls_path)
        schemas, schema_stats = build_schema_index(queries_dir)
        schemas, fidelity = refine_schema_index(schemas, calls)
        selected_models = None if models is None else set(models)
        train_calls = (
            list(calls)
            if selected_models is None
            else [call for call in calls if call.model in selected_models]
        )
        memory = SuccessMemory.build(train_calls, schemas)
        extractors = ExtractorMap.learn(train_calls, schemas)
        train_models_label = (
            "all" if selected_models is None else ",".join(sorted(selected_models))
        )
        provenance: dict[str, Any] = {
            "calls": str(calls_path),
            "queries": str(queries_dir),
            "calls_count": len(calls),
            "train_calls": len(train_calls),
            "train_models": train_models_label,
            "schema_index": {
                "functions": len(schemas),
                "api_entries": schema_stats.get("api_entries"),
                "conflicts": schema_stats.get("conflicts"),
            },
            "schema_fidelity": {
                "type_corrections": fidelity.get("type_corrections"),
                "params_added": fidelity.get("params_added"),
            },
            "memory": memory.size(),
            "extractors": extractors.size(),
        }
        provenance.update(source or {})
        return cls.create(
            schemas,
            memory,
            extractors,
            built_at=built_at or _utc_now_iso(),
            source=provenance,
        )

    # -- serialisation ------------------------------------------------------
    def payload(self) -> dict[str, Any]:
        """Full JSON payload including ``format`` and ``version``."""
        return {
            "format": FORMAT,
            "version": self.version,
            "built_at": self.built_at,
            "source": self.source,
            "schemas": _schemas_to_json(self.schemas),
            "memory": _memory_to_json(self.memory),
            "extractors": _extractors_to_json(self.extractors),
        }

    def dumps(self) -> str:
        """Canonical UTF-8 JSON text (sorted keys, compact separators) + newline."""
        return json.dumps(self.payload(), ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"

    def dump(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(self.dumps(), encoding="utf-8")

    @classmethod
    def loads(cls, text: str) -> "RuleSet":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuleSetCorrupt(f"invalid ruleset JSON: {exc}") from exc
        _expect(isinstance(payload, dict), "ruleset payload must be a JSON object")

        if payload.get("format") != FORMAT:
            raise RuleSetFormatError(
                f"unsupported ruleset format {payload.get('format')!r}; expected {FORMAT!r}"
            )

        stored_version = payload.get("version")
        _expect(
            isinstance(stored_version, str) and bool(stored_version),
            "ruleset is missing its 'version'",
        )
        payload_without_version = {
            key: value for key, value in payload.items() if key != "version"
        }
        expected_version = compute_version(payload_without_version)
        if stored_version != expected_version:
            raise RuleSetVersionMismatch(
                f"ruleset version mismatch: stored {stored_version!r}, "
                f"recomputed {expected_version!r}"
            )

        built_at = payload.get("built_at", "")
        _expect(isinstance(built_at, str), "ruleset 'built_at' must be a string")
        source = payload.get("source", {})
        _expect(isinstance(source, dict), "ruleset 'source' must be an object")
        _expect("schemas" in payload, "ruleset is missing 'schemas'")
        _expect("memory" in payload, "ruleset is missing 'memory'")
        _expect("extractors" in payload, "ruleset is missing 'extractors'")
        return cls(
            schemas=_schemas_from_json(payload["schemas"]),
            memory=_memory_from_json(payload["memory"]),
            extractors=_extractors_from_json(payload["extractors"]),
            version=stored_version,
            built_at=built_at,
            source=dict(source),
        )

    @classmethod
    def load(cls, path: Path | str) -> "RuleSet":
        return cls.loads(Path(path).read_text(encoding="utf-8"))

    # -- convenience --------------------------------------------------------
    def size(self) -> dict[str, int]:
        return {
            "schemas": len(self.schemas),
            "memory_task_function_sets": len(self.memory.by_task_function),
            "memory_function_param_modes": len(self.memory.by_function_param),
            "successful_calls": self.memory.successful_calls,
            "learned_extractor_params": len(self.extractors.by_param),
        }
