"""Read-only MCP-style tool server over stdio JSON-RPC. No dependencies.

The point of this repo is the safety shape, not the tools themselves:

- Every tool is read-only. There is no delete, send or update tool, and
  adding one should be a deliberate decision, not a default.
- Each tool declares a JSON Schema. Arguments are validated against that
  schema before the tool runs, and the result is validated against the
  advertised outputSchema before it goes back, so the contract a client
  sees in tools/list is the same contract the server enforces, both
  ways. A tool that breaks its own output schema is a server bug and
  returns an internal error, not a malformed result the client has to
  guess at.
- Protocol problems (bad JSON, unknown method, schema violations) come
  back as JSON-RPC errors. Tool problems (a note that does not exist)
  come back as a normal result with isError set, because the model can
  recover from those by trying something else.
- Calls are rate limited and audit logged with argument keys only,
  never values, so the log is safe to keep.

Hand-rolled instead of using the official MCP SDK on purpose: the
protocol stays visible. For real use, take the SDK and keep these
rules. Synthetic data only.

Protocol version is MCP 2025-06-18 throughout, including the
structuredContent results and the outputSchema advertised per tool in
tools/list; those arrived in that revision and are not claimed under
any earlier one. The lifecycle is enforced: initialize first, then
tools. Malformed requests return JSON-RPC errors, never crash the
process.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any, TextIO

PROTOCOL_VERSION = "2025-06-18"
SERVER_INFO: dict[str, str] = {"name": "agent-toolkit", "version": "0.4.0"}

MAX_LINE_BYTES = 256 * 1024
MAX_AUDIT_ENTRIES = 1000

# JSON-RPC error codes used here. -32700 parse error, -32600 invalid
# request, -32601 method not found, -32602 invalid params, -32603
# internal error (the guard that keeps one bad request from killing
# the stdio process).
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

JsonObject = dict[str, Any]


# ---------------------------------------------------------------- notes

NOTES: list[JsonObject] = [
    {"id": "n1", "title": "Eval gates", "tags": ["evals"],
     "body": "Ground truth sets gate model changes. A prompt change that "
             "drops accuracy on the labelled set does not ship, however "
             "good the demo looks."},
    {"id": "n2", "title": "Shadow mode", "tags": ["automation", "evals"],
     "body": "Measure audited accuracy in shadow mode before auto-routing "
             "anything. Shadow mode means the model predicts, a human "
             "still decides, and you compare the two."},
    {"id": "n3", "title": "Confidence gating", "tags": ["automation"],
     "body": "Route by confidence, not by category alone. High confidence "
             "goes through, low confidence goes to a review queue with "
             "the evidence attached."},
    {"id": "n4", "title": "Citation checks", "tags": ["documents", "rag"],
     "body": "A generated claim is only as good as its source span. Check "
             "numbers, units and negation flips separately, they fail in "
             "different ways."},
    {"id": "n5", "title": "Retrieval before generation", "tags": ["rag"],
     "body": "Most bad RAG answers are retrieval failures wearing a "
             "generation costume. Measure recall on labelled queries "
             "before touching the prompt."},
    {"id": "n6", "title": "Tool safety", "tags": ["agents"],
     "body": "Read-only tools by default, write tools behind explicit "
             "approval, and every tool narrow enough that a wrong call "
             "is boring."},
    {"id": "n7", "title": "Failure taxonomy", "tags": ["evals", "agents"],
     "body": "Count failures by type, not just in total. A flat accuracy "
             "line can hide one failure type doubling while another "
             "halves."},
    {"id": "n8", "title": "Human review queues", "tags": ["automation", "agents"],
     "body": "A review queue is a product, not a bin. Show the reviewer "
             "the evidence, the model's pick and its confidence, and log "
             "every override as future training data."},
]

ALL_TAGS = sorted({tag for note in NOTES for tag in note["tags"]})


def _snippet(body: str, query: str, width: int = 90) -> str:
    idx = body.lower().find(query.lower())
    if idx < 0:
        return body[:width].strip()
    start = max(0, idx - width // 3)
    end = min(len(body), idx + width)
    text = body[start:end].strip()
    if start > 0:
        text = "..." + text
    if end < len(body):
        text = text + "..."
    return text


def search_notes(query: str, limit: int = 5, tag: str | None = None) -> JsonObject:
    """Ranked keyword search. Title hits beat tag hits beat body hits."""
    q = query.lower()
    scored = []
    for note in NOTES:
        if tag is not None and tag not in note["tags"]:
            continue
        score = 0
        if q in note["title"].lower():
            score += 3
        if any(q in t for t in note["tags"]):
            score += 2
        score += min(note["body"].lower().count(q), 3)
        if score:
            scored.append((score, note))
    scored.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
    results = [
        {"id": note["id"], "title": note["title"], "tags": list(note["tags"]),
         "score": score, "snippet": _snippet(note["body"], query)}
        for score, note in scored[:limit]
    ]
    return {"query": query, "total": len(scored), "results": results}


class ToolError(Exception):
    """A failure the caller can recover from. Returned with isError."""


def get_note(note_id: str) -> JsonObject:
    for note in NOTES:
        if note["id"] == note_id:
            # Copy the mutable tags too: a shallow copy would let a caller
            # mutate the shared note set through the returned list.
            return {**note, "tags": list(note["tags"])}
    raise ToolError(f"no note with id {note_id!r}")


# ------------------------------------------------------------ transcript

_TURN = re.compile(
    r"^(?:\[?(\d{1,2}:\d{2}(?::\d{2})?)\]?\s+)?"
    r"([A-Za-z][A-Za-z .'-]{0,40}?):\s+(.*)$")
_ACTION_PATTERNS = [
    # "I will send the draft" / "I'll book it" -> owner is the speaker
    (re.compile(r"\bI(?:'ll| will| am going to)\s+(.+)", re.I), "speaker"),
    # "Sam to send the draft" -> owner is the named person
    (re.compile(r"^([A-Z][a-z]+) to\s+(.+)$"), "named"),
    # "Action: chase the invoice" / "TODO: ..." -> owner unknown
    (re.compile(r"\b(?:action|todo)\s*:\s*(.+)", re.I), "unknown"),
]
_DUE = re.compile(
    r"\b(by (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"tomorrow|eod|end of day|next week|\d{1,2} [a-z]+)|tomorrow|today)\b",
    re.I)
_DECISION = re.compile(
    r"\b(decided|agreed|we(?:'ll| will) go with|going with|settled on)\b", re.I)


def _parse_turns(text: str) -> list[JsonObject]:
    turns = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        match = _TURN.match(line)
        # "TODO: ..." and "Action: ..." are labels, not speakers.
        if match and match.group(2).strip().lower() in ("todo", "action"):
            match = None
        if match:
            turns.append({"timestamp": match.group(1),
                          "speaker": match.group(2).strip(),
                          "text": match.group(3).strip()})
        elif turns:
            turns[-1]["text"] += " " + line
        else:
            turns.append({"timestamp": None, "speaker": "unknown",
                          "text": line})
    return turns


def summarise_transcript(text: str) -> JsonObject:
    """Extraction only: turns, talk share, action candidates, decisions,
    questions. A model summarises on top of this; regex over-collects on
    purpose, because missing an action is worse than reviewing an extra
    line. Every candidate keeps its source line so a human can check it.
    """
    turns = _parse_turns(text)
    words = collections.Counter()
    turn_counts = collections.Counter()
    for turn in turns:
        words[turn["speaker"]] += len(turn["text"].split())
        turn_counts[turn["speaker"]] += 1
    total_words = sum(words.values()) or 1
    speakers = {
        name: {"turns": turn_counts[name], "words": count,
               "share": round(count / total_words, 3)}
        for name, count in words.most_common()
    }

    actions, decisions, questions = [], [], []
    for turn in turns:
        for pattern, owner_kind in _ACTION_PATTERNS:
            match = pattern.search(turn["text"])
            if not match:
                continue
            if owner_kind == "speaker":
                owner, task = turn["speaker"], match.group(1)
            elif owner_kind == "named":
                owner, task = match.group(1), match.group(2)
            else:
                owner, task = None, match.group(1)
            due = _DUE.search(task)
            actions.append({
                "owner": owner,
                "task": task.strip().rstrip("."),
                "due": due.group(1) if due else None,
                "source": f"{turn['speaker']}: {turn['text']}",
            })
            break
        if _DECISION.search(turn["text"]):
            decisions.append({"speaker": turn["speaker"],
                              "text": turn["text"]})
        if turn["text"].endswith("?"):
            questions.append({"speaker": turn["speaker"],
                              "text": turn["text"]})

    return {
        "turns": len(turns),
        "speakers": speakers,
        "action_candidates": actions[:50],
        "decisions": decisions[:50],
        "questions": questions[:50],
    }


# ------------------------------------------------------------- tool specs

TOOLS: dict[str, JsonObject] = {
    "search_notes": {
        "description": "Keyword search over a small synthetic note set. "
                       "Ranked: title hits first, then tags, then body.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "maxLength": 200},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                "tag": {"type": "string", "enum": ALL_TAGS},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "total": {"type": "integer"},
                "results": {"type": "array", "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "title": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "score": {"type": "integer"},
                        "snippet": {"type": "string"},
                    },
                    "required": ["id", "title", "tags", "score", "snippet"],
                    "additionalProperties": False,
                }},
            },
            "required": ["query", "total", "results"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False,
                        "idempotentHint": True, "openWorldHint": False},
        "fn": search_notes,
    },
    "get_note": {
        "description": "Fetch one note by id, as returned by search_notes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "note_id": {"type": "string", "pattern": r"^n[0-9]+$",
                            "maxLength": 16},
            },
            "required": ["note_id"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "title": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "body": {"type": "string"},
            },
            "required": ["id", "title", "tags", "body"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False,
                        "idempotentHint": True, "openWorldHint": False},
        "fn": get_note,
    },
    "summarise_transcript": {
        "description": "Extract speakers, talk share, action candidates, "
                       "decisions and questions from a meeting transcript. "
                       "Extraction only, no generated summary.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "minLength": 1,
                         "maxLength": 50000},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "turns": {"type": "integer", "minimum": 0},
                "speakers": {"type": "object", "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "turns": {"type": "integer", "minimum": 0},
                        "words": {"type": "integer", "minimum": 0},
                        "share": {"type": "number", "minimum": 0,
                                  "maximum": 1},
                    },
                    "required": ["turns", "words", "share"],
                    "additionalProperties": False,
                }},
                "action_candidates": {"type": "array", "maxItems": 50,
                                      "items": {
                    "type": "object",
                    "properties": {
                        "owner": {"type": ["string", "null"]},
                        "task": {"type": "string"},
                        "due": {"type": ["string", "null"]},
                        "source": {"type": "string"},
                    },
                    "required": ["owner", "task", "due", "source"],
                    "additionalProperties": False,
                }},
                "decisions": {"type": "array", "maxItems": 50, "items": {
                    "type": "object",
                    "properties": {
                        "speaker": {"type": "string"},
                        "text": {"type": "string"},
                    },
                    "required": ["speaker", "text"],
                    "additionalProperties": False,
                }},
                "questions": {"type": "array", "maxItems": 50, "items": {
                    "type": "object",
                    "properties": {
                        "speaker": {"type": "string"},
                        "text": {"type": "string"},
                    },
                    "required": ["speaker", "text"],
                    "additionalProperties": False,
                }},
            },
            "required": ["turns", "speakers", "action_candidates",
                         "decisions", "questions"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False,
                        "idempotentHint": True, "openWorldHint": False},
        "fn": summarise_transcript,
    },
}


# ------------------------------------------------------- schema checking

def validate(schema: JsonObject, value: Any, path: str = "arguments") -> list[str]:
    """Validate the JSON Schema subset the tool specs use.

    Supported: object, string, integer, number, boolean, array and null
    types, including a list of types ("string or null"); required,
    additionalProperties (false or a subschema), properties,
    minProperties/maxProperties, items, minItems/maxItems,
    minLength/maxLength, minimum/maximum, exclusiveMinimum/
    exclusiveMaximum (numeric form), enum, const and pattern. Pattern
    follows JSON Schema semantics: an unanchored search, not a full
    match, so schemas anchor themselves with ^...$ when they mean it.
    Numbers must be finite: Python's json parser accepts NaN and
    Infinity, and NaN slips past every bound comparison, so it is
    rejected explicitly. Not supported: $ref, allOf/anyOf/oneOf, format
    and the rest of the spec; the advertised schemas stay inside the
    subset so the enforced contract cannot drift from the advertised
    one. Returns a list of problems, empty when valid.
    """
    problems: list[str] = []
    if "const" in schema and value != schema["const"]:
        problems.append(f"{path} must be {schema['const']!r}")
    kind = schema.get("type")
    if isinstance(kind, list):
        # "string or null" and friends: valid if any listed type fits.
        # The first type's problems are reported when none do, since a
        # union of every branch's complaints helps nobody.
        branch = {k: v for k, v in schema.items()
                  if k not in ("const", "enum")}
        attempts = [validate({**branch, "type": option}, value, path)
                    for option in kind]
        if any(not attempt for attempt in attempts):
            return problems
        return problems + (attempts[0] if attempts else
                           [f"{path} has no permitted type"])
    if kind == "object":
        if not isinstance(value, dict):
            return [f"{path} must be an object"]
        if len(value) < schema.get("minProperties", 0):
            problems.append(f"{path} has too few properties")
        if len(value) > schema.get("maxProperties", 1 << 30):
            problems.append(f"{path} has too many properties")
        props = schema.get("properties", {})
        for required in schema.get("required", []):
            if required not in value:
                problems.append(f"{path}.{required} is required")
        additional = schema.get("additionalProperties", True)
        for key, item in value.items():
            if key in props:
                problems += validate(props[key], item, f"{path}.{key}")
            elif additional is False:
                problems.append(f"{path}.{key} is not a known argument")
            elif isinstance(additional, dict):
                problems += validate(additional, item, f"{path}.{key}")
    elif kind == "array":
        if not isinstance(value, list):
            problems.append(f"{path} must be an array")
        elif len(value) < schema.get("minItems", 0):
            problems.append(f"{path} has too few items")
        elif len(value) > schema.get("maxItems", 1 << 30):
            problems.append(f"{path} has too many items")
        elif isinstance(schema.get("items"), dict):
            for index, item in enumerate(value):
                problems += validate(schema["items"], item, f"{path}[{index}]")
    elif kind == "string":
        if not isinstance(value, str):
            problems.append(f"{path} must be a string")
        else:
            if len(value) < schema.get("minLength", 0):
                problems.append(f"{path} is too short")
            if len(value) > schema.get("maxLength", 1 << 30):
                problems.append(f"{path} is too long")
            if "pattern" in schema and not re.search(schema["pattern"], value):
                problems.append(f"{path} does not match {schema['pattern']}")
    elif kind == "integer":
        # bool is a subclass of int in Python, and True is not a limit.
        if not isinstance(value, int) or isinstance(value, bool):
            problems.append(f"{path} must be an integer")
        else:
            problems += _bounds(schema, value, path)
    elif kind == "number":
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            problems.append(f"{path} must be a number")
        elif not math.isfinite(value):
            problems.append(f"{path} must be a finite number")
        else:
            problems += _bounds(schema, value, path)
    elif kind == "boolean":
        if not isinstance(value, bool):
            problems.append(f"{path} must be a boolean")
    elif kind == "null":
        if value is not None:
            problems.append(f"{path} must be null")
    if "enum" in schema and value not in schema["enum"]:
        # repr, not join: enum members are not always strings, and the
        # error path must not crash on the values it is reporting.
        allowed = ", ".join(repr(member) for member in schema["enum"])
        problems.append(f"{path} must be one of {allowed}")
    return problems


def _bounds(schema: JsonObject, value: float, path: str) -> list[str]:
    problems = []
    if value < schema.get("minimum", -(1 << 30)):
        problems.append(f"{path} is below the minimum")
    if value > schema.get("maximum", 1 << 30):
        problems.append(f"{path} is above the maximum")
    if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
        problems.append(f"{path} must be above {schema['exclusiveMinimum']}")
    if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
        problems.append(f"{path} must be below {schema['exclusiveMaximum']}")
    return problems


# ---------------------------------------------------------------- server

class RateLimiter:
    """Simple token bucket. One client, one bucket: this server is a
    local stdio process, so per-client buckets would be theatre."""

    def __init__(self, per_minute: int = 120,
                 clock: Callable[[], float] = time.monotonic) -> None:
        # A zero or negative bucket would refuse every call forever,
        # and a negative refill would drain it further. That is a
        # configuration error, so it fails at startup, loudly, instead
        # of looking like a rate limit that never lifts.
        if not isinstance(per_minute, int) or isinstance(per_minute, bool) \
                or per_minute < 1:
            raise ValueError("per_minute must be a positive integer")
        self.capacity = per_minute
        self.tokens = float(per_minute)
        self.refill_per_second = per_minute / 60.0
        self.clock = clock
        self.last = clock()

    def allow(self) -> bool:
        now = self.clock()
        self.tokens = min(self.capacity,
                          self.tokens + (now - self.last)
                          * self.refill_per_second)
        self.last = now
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False


class Server:
    """Lifecycle: new -> initialize -> notifications/initialized -> tools.

    tools/list and tools/call before initialize are refused, a second
    initialize is refused, and notifications never get a response,
    however malformed their params. Every entry point is guarded: a
    malformed request returns a JSON-RPC error, it does not kill the
    process serving the next one.
    """

    def __init__(self, rate_per_minute: int = 120,
                 audit_sink: TextIO | None = None,
                 clock: Callable[[], float] | None = None) -> None:
        self.limiter = RateLimiter(rate_per_minute, clock or time.monotonic)
        self.audit: collections.deque[JsonObject] = collections.deque(
            maxlen=MAX_AUDIT_ENTRIES)
        self.audit_sink = audit_sink
        self.audit_dropped = 0
        self._initialize_done = False
        self._ready = False

    @property
    def initialised(self) -> bool:
        return self._initialize_done

    # -- plumbing ------------------------------------------------------
    def _result(self, req_id: Any, result: JsonObject) -> JsonObject:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _error(self, req_id: Any, code: int, message: str,
               data: Any = None) -> JsonObject:
        error: JsonObject = {"code": code, "message": message}
        if data is not None:
            error["data"] = data
        return {"jsonrpc": "2.0", "id": req_id, "error": error}

    def _audit(self, tool: str, ok: bool, started: float,
               arg_keys: Sequence[str], error: str | None = None) -> None:
        entry: JsonObject = {"tool": tool, "ok": ok,
                             "ms": round((time.monotonic() - started) * 1000, 2),
                             "arg_keys": sorted(arg_keys)}
        if error:
            entry["error"] = error
        self.audit.append(entry)
        if self.audit_sink:
            try:
                self.audit_sink.write(json.dumps(entry) + "\n")
                self.audit_sink.flush()
            except (OSError, ValueError):
                # A full disk or a closed log file must not turn a
                # completed read-only call into a failure. The entry
                # stays in the in-memory audit; the drop is counted
                # so the loss is visible rather than silent.
                self.audit_dropped += 1

    # -- entry points --------------------------------------------------
    def handle_line(self, line: str) -> JsonObject | None:
        """One raw stdin line in, one response dict or None out."""
        if len(line.encode("utf-8", "replace")) > MAX_LINE_BYTES:
            return self._error(None, INVALID_REQUEST, "request too large")
        try:
            request = json.loads(line)
        except (ValueError, TypeError):
            return self._error(None, PARSE_ERROR, "parse error")
        return self.handle(request)

    def handle(self, request: Any) -> JsonObject | None:
        # The guard is the point: no shape of input, however malformed,
        # propagates an exception out of here and kills the server.
        try:
            return self._handle(request)
        except Exception:  # noqa: BLE001 - deliberate last-resort guard
            req_id = request.get("id") if isinstance(request, dict) else None
            if not _valid_id(req_id):
                req_id = None
            if isinstance(request, dict) and "id" not in request:
                return None  # notifications stay silent even here
            return self._error(req_id, INTERNAL_ERROR, "internal error")

    def _handle(self, request: Any) -> JsonObject | None:
        if isinstance(request, list):
            return self._error(None, INVALID_REQUEST,
                               "batch requests are not supported")
        if not isinstance(request, dict):
            return self._error(None, INVALID_REQUEST,
                               "request must be an object")
        is_notification = "id" not in request
        # Notifications never get a response, known or not, whatever
        # their params look like. Only the initialized notification
        # after a completed initialize changes state.
        if is_notification:
            if (request.get("method") == "notifications/initialized"
                    and self._initialize_done):
                self._ready = True
            return None
        req_id = request.get("id")
        if not _valid_id(req_id):
            # An id we cannot echo faithfully is an invalid request;
            # JSON-RPC ids are strings or numbers, and null, floats and
            # booleans are none of those in MCP.
            return self._error(None, INVALID_REQUEST,
                               "id must be a string or an integer")
        if request.get("jsonrpc") != "2.0" or \
                not isinstance(request.get("method"), str):
            return self._error(req_id, INVALID_REQUEST,
                               "expected jsonrpc 2.0 and a method")
        method = request["method"]
        params = request.get("params", {})
        if not isinstance(params, dict):
            return self._error(req_id, INVALID_PARAMS,
                               "params must be an object")

        if method == "initialize":
            return self._initialize(req_id, params)
        if method == "ping":
            return self._result(req_id, {})
        if method in ("tools/list", "tools/call"):
            if not self._initialize_done:
                return self._error(
                    req_id, INVALID_REQUEST,
                    "server not initialized: send initialize first")
            if method == "tools/list":
                tools = [{"name": name,
                          "description": spec["description"],
                          "inputSchema": spec["inputSchema"],
                          "outputSchema": spec["outputSchema"],
                          "annotations": spec["annotations"]}
                         for name, spec in sorted(TOOLS.items())]
                return self._result(req_id, {"tools": tools})
            return self._call_tool(req_id, params)
        return self._error(req_id, METHOD_NOT_FOUND,
                           f"unknown method {method!r}")

    def _initialize(self, req_id: Any, params: JsonObject) -> JsonObject:
        if self._initialize_done:
            return self._error(req_id, INVALID_REQUEST,
                               "already initialized")
        problems = []
        if not isinstance(params.get("protocolVersion"), str):
            problems.append("params.protocolVersion must be a string")
        if "capabilities" in params and not isinstance(params["capabilities"], dict):
            problems.append("params.capabilities must be an object")
        client_info = params.get("clientInfo")
        if client_info is not None:
            if not isinstance(client_info, dict):
                problems.append("params.clientInfo must be an object")
            else:
                for field_name in ("name", "version"):
                    if not isinstance(client_info.get(field_name), str):
                        problems.append(
                            f"params.clientInfo.{field_name} must be a string")
        if problems:
            return self._error(req_id, INVALID_PARAMS,
                               "invalid initialize params", data=problems)
        # Version negotiation: answer with the version this server
        # speaks. A client that cannot speak it disconnects, per spec.
        self._initialize_done = True
        return self._result(req_id, {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": SERVER_INFO,
            "instructions": "Read-only tools over synthetic data. "
                            "Search first, fetch by id, and treat "
                            "transcript actions as candidates to "
                            "review, not facts.",
        })

    def _call_tool(self, req_id: Any, params: JsonObject) -> JsonObject:
        started = time.monotonic()
        name = params.get("name")
        arguments = params.get("arguments", {})
        # Type-check before anything touches .keys() or a dict lookup:
        # a list name or string arguments used to crash the process.
        if not isinstance(name, str):
            return self._error(req_id, INVALID_PARAMS,
                               "params.name must be a string")
        if not isinstance(arguments, dict):
            return self._error(req_id, INVALID_PARAMS,
                               "params.arguments must be an object")
        if name not in TOOLS:
            self._audit(name, False, started, [], "unknown tool")
            return self._error(req_id, INVALID_PARAMS,
                               f"unknown tool {name!r}",
                               data={"tools": sorted(TOOLS)})
        # Validate before rate limiting, so malformed calls cannot burn
        # the bucket and block the valid calls behind them.
        problems = validate(TOOLS[name]["inputSchema"], arguments)
        if problems:
            self._audit(name, False, started, list(arguments.keys()),
                        "invalid arguments")
            return self._error(req_id, INVALID_PARAMS,
                               "invalid arguments", data=problems)
        if not self.limiter.allow():
            self._audit(name, False, started, list(arguments.keys()),
                        "rate limited")
            return self._result(req_id, {
                "content": [{"type": "text",
                             "text": "rate limit reached, slow down"}],
                "isError": True,
            })
        try:
            output = TOOLS[name]["fn"](**arguments)
        except ToolError as exc:
            # Audit the category, not the message: messages can quote
            # argument values back, and values stay out of the log.
            self._audit(name, False, started, list(arguments.keys()), "tool error")
            return self._result(req_id, {
                "content": [{"type": "text", "text": str(exc)}],
                "isError": True,
            })
        # Enforce the advertised outputSchema before the result leaves.
        # A violation is this server's bug, not the caller's, so it is
        # an internal error and the malformed output is withheld. The
        # audit records the category only, never the offending values.
        output_problems = validate(TOOLS[name]["outputSchema"], output,
                                   path="result")
        if output_problems:
            self._audit(name, False, started, list(arguments.keys()),
                        "output schema violation")
            return self._error(req_id, INTERNAL_ERROR,
                               "tool returned output that does not match "
                               "its advertised schema")
        self._audit(name, True, started, list(arguments.keys()))
        return self._result(req_id, {
            "content": [{"type": "text",
                         "text": json.dumps(output, indent=2)}],
            "structuredContent": output,
            "isError": False,
        })


def _valid_id(req_id: Any) -> bool:
    return isinstance(req_id, str) or (
        isinstance(req_id, int) and not isinstance(req_id, bool))


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(
            "rate per minute must be a positive integer")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--audit-log", metavar="PATH",
                        help="append one JSON line per tool call "
                             "(argument keys only, never values)")
    parser.add_argument("--rate-per-minute", type=_positive_int,
                        default=120)
    args = parser.parse_args(argv)
    sink = open(args.audit_log, "a", encoding="utf-8") \
        if args.audit_log else None
    server = Server(rate_per_minute=args.rate_per_minute, audit_sink=sink)
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            # One bad line must not end the session: handle_line already
            # guards, and this loop guards the guard.
            try:
                response = server.handle_line(line)
            except Exception:  # noqa: BLE001 - keep serving
                response = {"jsonrpc": "2.0", "id": None,
                            "error": {"code": INTERNAL_ERROR,
                                      "message": "internal error"}}
            if response is not None:
                print(json.dumps(response), flush=True)
    finally:
        if sink:
            sink.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
