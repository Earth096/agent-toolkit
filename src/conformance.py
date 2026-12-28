"""Self-authored protocol conformance checks for the tool server.

Each case in examples/conformance.jsonl is one request (or a raw line,
for the parse error case) plus what a well-behaved server should do:

    expect: "result"          a result, isError not set
            "tool_error"      a result with isError true
            "no_response"     a notification, silence is correct
            "error:<code>"    a JSON-RPC error with that code

These cases are written by hand against the MCP 2025-06-18 lifecycle
and JSON-RPC error codes; passing them is not external certification.
A fresh server per case, so rate limits and handshake state from one
case cannot leak into the next. Cases run the initialize handshake
first, as a real client must, unless they set "handshake": false to
test the pre-initialize behaviour itself. Exits non-zero if any case
fails, so it can gate a change the same way an eval set gates a
prompt change.

    python3 src/conformance.py
"""
from __future__ import annotations

import json
import os
import sys
from collections.abc import Sequence
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mcp_server import PROTOCOL_VERSION, Server  # noqa: E402

DEFAULT_CASES = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "..", "examples", "conformance.jsonl")


def _handshake(server: Server) -> None:
    server.handle({
        "jsonrpc": "2.0", "id": 0, "method": "initialize",
        "params": {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                   "clientInfo": {"name": "conformance", "version": "0"}},
    })
    server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"})


def check(case: dict[str, Any]) -> tuple[bool, dict[str, Any] | None]:
    server = Server()
    if "raw" in case:
        response = server.handle_line(case["raw"])
    else:
        request = case["request"]
        # Notifications and initialize itself are tested as they arrive;
        # everything else goes through the lifecycle a client must use.
        # An explicit "handshake": true forces the handshake even for an
        # initialize case, which is how the second-initialize case works.
        if (case.get("handshake", True) and "id" in request
                and (request.get("method") != "initialize"
                     or case.get("handshake") is True)):
            _handshake(server)
        response = server.handle(request)
    expect = case["expect"]
    if expect == "no_response":
        return response is None, response
    if response is None:
        return False, response
    if expect.startswith("error:"):
        code = int(expect.split(":", 1)[1])
        return response.get("error", {}).get("code") == code, response
    if expect == "tool_error":
        return response.get("result", {}).get("isError") is True, response
    if expect == "result":
        result = response.get("result")
        return result is not None and not result.get("isError"), response
    raise ValueError(f"unknown expect {expect!r}")


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    path = args[0] if args else DEFAULT_CASES
    passed = failed = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            case = json.loads(line)
            ok, response = check(case)
            if ok:
                passed += 1
                print(f"pass  {case['name']}")
            else:
                failed += 1
                print(f"FAIL  {case['name']}  expected {case['expect']}, got "
                      f"{json.dumps(response)}")
    print(f"\n{passed}/{passed + failed} conformance cases passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
