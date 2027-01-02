# agent-toolkit

Read-only MCP tool server over stdio JSON-RPC, with schema validation, rate limiting, audit logging and a transcript extractor. MCP protocol version 2025-06-18 throughout, including `structuredContent` results and the `outputSchema` advertised per tool.

## Design

- Read-only tools, `readOnlyHint: true` on every entry in `tools/list`
- Advertised JSON Schema enforced before execution: required fields, types (including string-or-null), bounds including exclusive bounds, enums, const, patterns, item and property counts, unknown arguments rejected, NaN and Infinity refused. The validator covers a documented subset; no `$ref`, `allOf` or `format`
- Advertised `outputSchema` enforced on the way out too: a tool that breaks its own schema returns an internal error and the malformed output is withheld, rather than handing the client a result it cannot trust
- Lifecycle enforced: `initialize` first, then tools; a second `initialize` is refused; notifications never get a response
- Malformed requests (wrong types for `name`, `arguments`, `params` or `id`) return JSON-RPC errors and never kill the process; the main loop is guarded per line
- Protocol errors separated from tool errors
- Rate limiting counts validated calls only, so malformed calls cannot exhaust the bucket; a nonsensical rate fails at startup instead of refusing every call forever
- Audit log records tool, outcome, duration and argument keys, never values; a failing audit file is counted and dropped, it does not fail the call it was logging
- Bounded inputs, token-bucket rate limiting

## Tools

- `search_notes(query, limit?, tag?)`: ranked keyword search
- `get_note(note_id)`: note lookup with pattern-validated IDs
- `summarise_transcript(text)`: speaker turns, talk share, action candidates, decisions, questions, each with source line

## Usage

```bash
pip install .
agent-toolkit < examples/requests.jsonl
agent-toolkit --audit-log audit.jsonl --rate-per-minute 60
python3 src/mcp_server.py < examples/requests.jsonl
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 src/conformance.py
```

Self-authored conformance cases: 35/35. Unit tests: 47/47. The conformance cases are written by hand against the spec lifecycle and error codes; they are not external certification.

## Limitations

Hand-rolled protocol instead of the official MCP SDK, on purpose, so the wire format stays visible. Synthetic notes only, one local stdio client, in-memory rate limiting and audit.
