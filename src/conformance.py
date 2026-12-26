"""Protocol conformance checks for the tool server.

Each case in examples/conformance.jsonl is one request (or a raw line,
for the parse error case) plus what a well-behaved server should do:

    expect: "result"          a result, isError not set
            "tool_error"      a result with isError true
            "no_response"     a notification, silence is correct
            "error:<code>"    a JSON-RPC error with that code

A fresh server per case, so rate limits and handshake state from one
case cannot leak into the next. Exits non-zero if any case fails, so it
can gate a change the same way an eval set gates a prompt change.

    python3 src/conformance.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mcp_server import Server  # noqa: E402

DEFAULT_CASES = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "..", "examples", "conformance.jsonl")


def check(case):
    server = Server()
    if "raw" in case:
        response = server.handle_line(case["raw"])
    else:
        response = server.handle(case["request"])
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
    raise ValueError("unknown expect %r" % expect)


def main(argv=None):
    path = (argv or sys.argv[1:2] or [DEFAULT_CASES])[0]
    passed = failed = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            case = json.loads(line)
            ok, response = check(case)
            if ok:
                passed += 1
                print("pass  %s" % case["name"])
            else:
                failed += 1
                print("FAIL  %s  expected %s, got %s"
                      % (case["name"], case["expect"],
                         json.dumps(response)))
    print("\n%d/%d conformance cases passed" % (passed, passed + failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
