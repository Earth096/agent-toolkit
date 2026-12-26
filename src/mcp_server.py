"""Read-only MCP-style tool server over stdio JSON-RPC. No dependencies.

The point of this repo is the safety shape, not the tools themselves:

- Every tool is read-only. There is no delete, send or update tool, and
  adding one should be a deliberate decision, not a default.
- Each tool declares a JSON Schema. Arguments are validated against that
  schema before the tool runs, so the schema a client sees in tools/list
  is the same contract the server enforces.
- Protocol problems (bad JSON, unknown method, schema violations) come
  back as JSON-RPC errors. Tool problems (a note that does not exist)
  come back as a normal result with isError set, because the model can
  recover from those by trying something else.
- Calls are rate limited and audit logged with argument keys only,
  never values, so the log is safe to keep.

Hand-rolled instead of using the official MCP SDK on purpose: the
protocol stays visible. For real use, take the SDK and keep these
rules. Synthetic data only.
"""

import argparse
import collections
import json
import re
import sys
import time

PROTOCOL_VERSION = "2025-03-26"
SERVER_INFO = {"name": "agent-toolkit", "version": "0.2.0"}

MAX_LINE_BYTES = 256 * 1024
MAX_AUDIT_ENTRIES = 1000

# JSON-RPC error codes used here. -32700 parse error, -32600 invalid
# request, -32601 method not found, -32602 invalid params.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602


# ---------------------------------------------------------------- notes

NOTES = [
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


def _snippet(body, query, width=90):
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


def search_notes(query, limit=5, tag=None):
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
        {"id": note["id"], "title": note["title"], "tags": note["tags"],
         "score": score, "snippet": _snippet(note["body"], query)}
        for score, note in scored[:limit]
    ]
    return {"query": query, "total": len(scored), "results": results}


class ToolError(Exception):
    """A failure the caller can recover from. Returned with isError."""


def get_note(note_id):
    for note in NOTES:
        if note["id"] == note_id:
            return dict(note)
    raise ToolError("no note with id %r" % note_id)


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


def _parse_turns(text):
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


def summarise_transcript(text):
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
                "source": "%s: %s" % (turn["speaker"], turn["text"]),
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

TOOLS = {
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
        "annotations": {"readOnlyHint": True, "destructiveHint": False,
                        "idempotentHint": True, "openWorldHint": False},
        "fn": summarise_transcript,
    },
}


# ------------------------------------------------------- schema checking

def validate(schema, value, path="arguments"):
    """Validate the small JSON Schema subset the tool specs use.

    Returns a list of problems, empty when valid. Keeping this generic
    means the advertised schema and the enforced schema cannot drift.
    """
    problems = []
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(value, dict):
            return ["%s must be an object" % path]
        props = schema.get("properties", {})
        for required in schema.get("required", []):
            if required not in value:
                problems.append("%s.%s is required" % (path, required))
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in props:
                    problems.append("%s.%s is not a known argument"
                                    % (path, key))
        for key, subschema in props.items():
            if key in value:
                problems += validate(subschema, value[key],
                                     "%s.%s" % (path, key))
    elif kind == "string":
        if not isinstance(value, str):
            problems.append("%s must be a string" % path)
        else:
            if len(value) < schema.get("minLength", 0):
                problems.append("%s is too short" % path)
            if len(value) > schema.get("maxLength", 1 << 30):
                problems.append("%s is too long" % path)
            if "pattern" in schema and not re.match(schema["pattern"], value):
                problems.append("%s does not match %s"
                                % (path, schema["pattern"]))
    elif kind == "integer":
        # bool is a subclass of int in Python, and True is not a limit.
        if not isinstance(value, int) or isinstance(value, bool):
            problems.append("%s must be an integer" % path)
        else:
            if value < schema.get("minimum", -(1 << 30)):
                problems.append("%s is below the minimum" % path)
            if value > schema.get("maximum", 1 << 30):
                problems.append("%s is above the maximum" % path)
    if "enum" in schema and value not in schema["enum"]:
        problems.append("%s must be one of %s"
                        % (path, ", ".join(schema["enum"])))
    return problems


# ---------------------------------------------------------------- server

class RateLimiter:
    """Simple token bucket. One client, one bucket: this server is a
    local stdio process, so per-client buckets would be theatre."""

    def __init__(self, per_minute=120, clock=time.monotonic):
        self.capacity = per_minute
        self.tokens = float(per_minute)
        self.refill_per_second = per_minute / 60.0
        self.clock = clock
        self.last = clock()

    def allow(self):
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
    def __init__(self, rate_per_minute=120, audit_sink=None, clock=None):
        self.limiter = RateLimiter(rate_per_minute,
                                   clock or time.monotonic)
        self.audit = collections.deque(maxlen=MAX_AUDIT_ENTRIES)
        self.audit_sink = audit_sink
        self.initialised = False

    # -- plumbing ------------------------------------------------------
    def _result(self, req_id, result):
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _error(self, req_id, code, message, data=None):
        error = {"code": code, "message": message}
        if data is not None:
            error["data"] = data
        return {"jsonrpc": "2.0", "id": req_id, "error": error}

    def _audit(self, tool, ok, started, arg_keys, error=None):
        entry = {"tool": tool, "ok": ok,
                 "ms": round((time.monotonic() - started) * 1000, 2),
                 "arg_keys": sorted(arg_keys)}
        if error:
            entry["error"] = error
        self.audit.append(entry)
        if self.audit_sink:
            self.audit_sink.write(json.dumps(entry) + "\n")
            self.audit_sink.flush()

    # -- entry points --------------------------------------------------
    def handle_line(self, line):
        """One raw stdin line in, one response dict or None out."""
        if len(line.encode("utf-8", "replace")) > MAX_LINE_BYTES:
            return self._error(None, INVALID_REQUEST, "request too large")
        try:
            request = json.loads(line)
        except (ValueError, TypeError):
            return self._error(None, PARSE_ERROR, "parse error")
        return self.handle(request)

    def handle(self, request):
        if isinstance(request, list):
            return self._error(None, INVALID_REQUEST,
                               "batch requests are not supported")
        if not isinstance(request, dict):
            return self._error(None, INVALID_REQUEST,
                               "request must be an object")
        req_id = request.get("id")
        is_notification = "id" not in request
        if request.get("jsonrpc") != "2.0" or \
                not isinstance(request.get("method"), str):
            if is_notification:
                return None
            return self._error(req_id, INVALID_REQUEST,
                               "expected jsonrpc 2.0 and a method")
        method = request["method"]
        params = request.get("params") or {}
        if not isinstance(params, dict):
            return self._error(req_id, INVALID_PARAMS,
                               "params must be an object")

        if is_notification:
            # Notifications never get a response, known or not.
            if method == "notifications/initialized":
                self.initialised = True
            return None

        if method == "initialize":
            return self._result(req_id, {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
                "instructions": "Read-only tools over synthetic data. "
                                "Search first, fetch by id, and treat "
                                "transcript actions as candidates to "
                                "review, not facts.",
            })
        if method == "ping":
            return self._result(req_id, {})
        if method == "tools/list":
            tools = [{"name": name,
                      "description": spec["description"],
                      "inputSchema": spec["inputSchema"],
                      "annotations": spec["annotations"]}
                     for name, spec in sorted(TOOLS.items())]
            return self._result(req_id, {"tools": tools})
        if method == "tools/call":
            return self._call_tool(req_id, params)
        return self._error(req_id, METHOD_NOT_FOUND,
                           "unknown method %r" % method)

    def _call_tool(self, req_id, params):
        started = time.monotonic()
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if name not in TOOLS:
            self._audit(str(name), False, started, [], "unknown tool")
            return self._error(req_id, INVALID_PARAMS,
                               "unknown tool %r" % (name,),
                               data={"tools": sorted(TOOLS)})
        if not self.limiter.allow():
            self._audit(name, False, started, arguments.keys(),
                        "rate limited")
            return self._result(req_id, {
                "content": [{"type": "text",
                             "text": "rate limit reached, slow down"}],
                "isError": True,
            })
        problems = validate(TOOLS[name]["inputSchema"], arguments)
        if problems:
            self._audit(name, False, started, arguments.keys(),
                        "invalid arguments")
            return self._error(req_id, INVALID_PARAMS,
                               "invalid arguments", data=problems)
        try:
            output = TOOLS[name]["fn"](**arguments)
        except ToolError as exc:
            # Audit the category, not the message: messages can quote
            # argument values back, and values stay out of the log.
            self._audit(name, False, started, arguments.keys(), "tool error")
            return self._result(req_id, {
                "content": [{"type": "text", "text": str(exc)}],
                "isError": True,
            })
        self._audit(name, True, started, arguments.keys())
        return self._result(req_id, {
            "content": [{"type": "text",
                         "text": json.dumps(output, indent=2)}],
            "structuredContent": output,
            "isError": False,
        })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audit-log", metavar="PATH",
                        help="append one JSON line per tool call "
                             "(argument keys only, never values)")
    parser.add_argument("--rate-per-minute", type=int, default=120)
    args = parser.parse_args(argv)
    sink = open(args.audit_log, "a", encoding="utf-8") \
        if args.audit_log else None
    server = Server(rate_per_minute=args.rate_per_minute, audit_sink=sink)
    for line in sys.stdin:
        if not line.strip():
            continue
        response = server.handle_line(line)
        if response is not None:
            print(json.dumps(response), flush=True)
    if sink:
        sink.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
