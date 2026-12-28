# agent-toolkit

Read-only MCP tool server over stdio JSON-RPC, with schema validation, rate limiting, audit logging and a transcript extractor.

## Design

- Read-only tools, `readOnlyHint: true` on every entry in `tools/list`
- Advertised JSON Schema enforced before execution: required fields, types, bounds, enums, patterns, unknown arguments rejected
- Protocol errors separated from tool errors
- Audit log records tool, outcome, duration and argument keys
- Bounded inputs, token-bucket rate limiting

## Tools

- `search_notes(query, limit?, tag?)`: ranked keyword search
- `get_note(note_id)`: note lookup with pattern-validated IDs
- `summarise_transcript(text)`: speaker turns, talk share, action candidates, decisions, questions, each with source line

## Usage

```bash
python3 src/mcp_server.py < examples/requests.jsonl
python3 src/mcp_server.py --audit-log audit.jsonl --rate-per-minute 60
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 src/conformance.py
```

Conformance suite: 22/22. Unit tests: 27/27.
