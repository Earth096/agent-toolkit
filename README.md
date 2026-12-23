# agent-toolkit

Small MCP-style tool server over stdio JSON-RPC, plus a meeting transcript pipeline. No dependencies, synthetic data only, read-only by default.

## Why read-only first

Tool access is where agents stop being demos and start being incidents. My rule from production work: read-only tools by default, write tools behind explicit approval, and every tool narrow enough that a wrong call is boring. There is deliberately no delete, send or update tool here.

## What is in it

- `search_notes`: keyword search over a tiny synthetic note set
- `summarise_transcript`: speaker counts and action candidates from a transcript, extraction only, a model summarises on top
- JSON-RPC handling for tools/list and tools/call, unknown tools error cleanly

## Run it

```bash
python3 src/mcp_server.py < examples/requests.jsonl
PYTHONPATH=src python3 -m pytest -q
```

## Tradeoffs

Hand-rolled JSON-RPC instead of an SDK keeps the protocol visible, which is the point of the exercise. For real use, take the official MCP SDK, add auth, rate limits and audit logging per tool call. Transcript action extraction is regex, it over-collects on purpose: missing an action is worse than reviewing an extra line.

## Limits

No auth, no persistence, synthetic notes. Not a production server.
