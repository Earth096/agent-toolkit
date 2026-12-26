# agent-toolkit

A read-only MCP-style tool server over stdio JSON-RPC, plus a meeting
transcript extractor. No dependencies, synthetic data only.

The tools are deliberately small. The point is the safety shape around
them, because tool access is where agents stop being demos and start
being incidents.

## The rules this server follows

1. **Read-only by default.** There is no delete, send or update tool.
   Every tool in `tools/list` carries `readOnlyHint: true`, and a test
   fails if a write-shaped tool name ever appears. Adding a write tool
   should be a decision someone makes on purpose, behind explicit
   approval, not something that drifts in.
2. **The advertised schema is the enforced schema.** Each tool declares
   a JSON Schema, and arguments are validated against that same schema
   before the tool runs: required fields, types, length caps, numeric
   bounds, enums, patterns, and no unknown extra arguments. The schema
   a client sees cannot drift from the contract the server checks.
3. **Protocol errors and tool errors are different things.** Bad JSON,
   an unknown method or a schema violation is a JSON-RPC error
   (`-32700`, `-32601`, `-32602`). A note that does not exist is a
   normal result with `isError: true`, because the model can recover
   from that by searching again. Collapsing the two makes agents worse
   at recovering.
4. **Every call is auditable without leaking data.** The optional audit
   log records tool, success, duration and argument *keys*. Never
   values, and never error messages that might quote a value back.
5. **Bounded everything.** Request lines are capped at 256 KB,
   transcripts at 50k characters, search limits at 20, and calls are
   rate limited by a token bucket (120/minute by default). A rate limit
   hit comes back as a tool error the model can react to, not a crash.

## Tools

- `search_notes(query, limit?, tag?)`: ranked keyword search over a
  small synthetic note set. Title hits beat tag hits beat body hits.
- `get_note(note_id)`: fetch one note by id. The id pattern is
  `^n[0-9]+$`, so a path traversal attempt fails schema validation
  before it gets anywhere near a lookup.
- `summarise_transcript(text)`: extraction only. Speaker turns (with
  optional `[mm:ss]` timestamps), talk share, action candidates with
  owner and due-date hints, decisions and questions. A model summarises
  on top of this; the regex over-collects on purpose, because missing
  an action is worse than reviewing an extra line, and every candidate
  keeps its source line so a human can check it.

## Run it

```bash
python3 src/mcp_server.py < examples/requests.jsonl
python3 src/mcp_server.py --audit-log audit.jsonl --rate-per-minute 60
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 src/conformance.py
```

The example session runs the full flow: `initialize`, the
`notifications/initialized` notification (correctly answered with
silence), `tools/list`, then one call per tool. Five responses come
back for six requests, which is the protocol working as intended.

The transcript call returns structured content like this:

```json
{
  "turns": 3,
  "speakers": {
    "Sam": {"turns": 2, "words": 11, "share": 0.611},
    "Jo": {"turns": 1, "words": 7, "share": 0.389}
  },
  "action_candidates": [
    {"owner": "Sam", "task": "send the draft by Friday",
     "due": "by Friday",
     "source": "Sam: I will send the draft by Friday"},
    {"owner": null, "task": "chase the invoice", "due": null,
     "source": "Sam: Action: chase the invoice"}
  ],
  "decisions": [{"speaker": "Jo",
                 "text": "agreed. Can you also book the room?"}],
  "questions": [{"speaker": "Jo",
                 "text": "agreed. Can you also book the room?"}]
}
```

## Conformance suite

`examples/conformance.jsonl` holds 22 labelled protocol cases: the
handshake, notifications, unknown tools and methods, every schema
violation shape, a path-shaped note id, batch requests, unparseable
input. `src/conformance.py` runs each against a fresh server and exits
non-zero on any mismatch, so it can gate a change the same way an eval
set gates a prompt change. 27 unit tests cover the rest, including
rate limit refill and the audit log never containing argument values.

## Tradeoffs

Hand-rolled JSON-RPC instead of the official MCP SDK keeps the protocol
visible, which is the point of the exercise. It implements the subset
that matters here (initialize, ping, tools/list, tools/call,
notifications) and rejects the rest cleanly rather than pretending.
For real use, take the SDK, add auth, and keep the five rules above.

The schema validator covers the subset the tool specs use (object,
string, integer, enum, pattern, bounds). It is not a general JSON
Schema implementation and does not claim to be.

## Limits

No auth, no persistence, synthetic notes, one local client. The
transcript extractor is regex: it will miss actions phrased unusually
and flag some lines that are not actions. That is the right failure
direction for a review queue, and the wrong one for anything automated
without a human in the loop. Not a production server.
