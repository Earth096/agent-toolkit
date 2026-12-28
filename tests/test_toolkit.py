"""Tests run with no dependencies:

    PYTHONPATH=src python3 -m unittest discover -s tests -v

pytest runs them too.
"""

import io
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import conformance  # noqa: E402
from mcp_server import (  # noqa: E402
    PROTOCOL_VERSION,
    Server,
    get_note,
    search_notes,
    summarise_transcript,
    validate,
)


def ready(server=None):
    """A server that has completed the initialize lifecycle."""
    server = server or Server()
    server.handle({
        "jsonrpc": "2.0", "id": 0, "method": "initialize",
        "params": {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                   "clientInfo": {"name": "tests", "version": "0"}},
    })
    server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"})
    return server


def call(server, name, arguments, req_id=1):
    return server.handle({
        "jsonrpc": "2.0", "id": req_id, "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    })


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.server = ready()

    def test_initialize_advertises_tools_only(self):
        r = Server().handle({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": PROTOCOL_VERSION,
                       "capabilities": {},
                       "clientInfo": {"name": "tests", "version": "0"}}})
        self.assertEqual(r["result"]["protocolVersion"], "2025-06-18")
        self.assertEqual(r["result"]["serverInfo"]["name"], "agent-toolkit")
        self.assertIn("tools", r["result"]["capabilities"])
        self.assertNotIn("resources", r["result"]["capabilities"])

    def test_tools_list_carries_schema_and_read_only_hint(self):
        r = self.server.handle({"jsonrpc": "2.0", "id": 1,
                                "method": "tools/list"})
        tools = {t["name"]: t for t in r["result"]["tools"]}
        self.assertEqual(sorted(tools), ["get_note", "search_notes",
                                         "summarise_transcript"])
        for tool in tools.values():
            self.assertTrue(tool["annotations"]["readOnlyHint"])
            self.assertFalse(tool["annotations"]["destructiveHint"])
            self.assertEqual(tool["inputSchema"]["type"], "object")
            self.assertEqual(tool["outputSchema"]["type"], "object")

    def test_no_write_shaped_tool_exists(self):
        r = self.server.handle({"jsonrpc": "2.0", "id": 1,
                                "method": "tools/list"})
        names = [t["name"] for t in r["result"]["tools"]]
        for banned in ("delete", "send", "update", "write", "create"):
            self.assertFalse(any(banned in n for n in names), names)

    def test_notification_gets_no_response(self):
        server = Server()
        # Before initialize the notification is still silence, but it
        # does not initialise anything.
        self.assertIsNone(server.handle(
            {"jsonrpc": "2.0", "method": "notifications/initialized"}))
        self.assertFalse(server.initialised)
        ready(server)
        self.assertTrue(server.initialised)
        self.assertIsNone(server.handle(
            {"jsonrpc": "2.0", "method": "notifications/unknown",
             "params": [1, 2]}))

    def test_ping(self):
        r = self.server.handle({"jsonrpc": "2.0", "id": "a",
                                "method": "ping"})
        self.assertEqual(r, {"jsonrpc": "2.0", "id": "a", "result": {}})

    def test_unknown_method_and_tool(self):
        r = self.server.handle({"jsonrpc": "2.0", "id": 1,
                                "method": "resources/list"})
        self.assertEqual(r["error"]["code"], -32601)
        r = call(self.server, "delete_all", {})
        self.assertEqual(r["error"]["code"], -32602)
        self.assertIn("search_notes", r["error"]["data"]["tools"])

    def test_parse_error_and_batch_and_oversize(self):
        self.assertEqual(self.server.handle_line("not json")
                         ["error"]["code"], -32700)
        self.assertEqual(self.server.handle_line('[{"jsonrpc":"2.0"}]')
                         ["error"]["code"], -32600)
        big = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping",
                          "params": {"pad": "x" * 300000}})
        self.assertEqual(self.server.handle_line(big)["error"]["code"],
                         -32600)

    def test_string_id_is_echoed(self):
        r = call(self.server, "search_notes", {"query": "eval"},
                 req_id="req-9")
        self.assertEqual(r["id"], "req-9")


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.server = ready()

    def assert_invalid(self, name, arguments):
        r = call(self.server, name, arguments)
        self.assertEqual(r["error"]["code"], -32602, r)
        self.assertTrue(r["error"]["data"])

    def test_missing_required(self):
        self.assert_invalid("search_notes", {})

    def test_wrong_types(self):
        self.assert_invalid("search_notes", {"query": 42})
        self.assert_invalid("search_notes", {"query": "eval",
                                             "limit": "five"})
        self.assert_invalid("search_notes", {"query": "eval",
                                             "limit": True})

    def test_unknown_argument_rejected_not_ignored(self):
        self.assert_invalid("search_notes", {"query": "eval",
                                             "admin": True})

    def test_bounds_and_lengths(self):
        self.assert_invalid("search_notes", {"query": ""})
        self.assert_invalid("search_notes", {"query": "x" * 201})
        self.assert_invalid("search_notes", {"query": "eval", "limit": 0})
        self.assert_invalid("search_notes", {"query": "eval", "limit": 21})
        self.assert_invalid("summarise_transcript",
                            {"text": "x" * 50001})

    def test_enum_and_pattern(self):
        self.assert_invalid("search_notes", {"query": "eval",
                                             "tag": "secrets"})
        self.assert_invalid("get_note", {"note_id": "../../etc/passwd"})
        self.assert_invalid("get_note", {"note_id": "n1; DROP"})

    def test_validator_is_generic(self):
        schema = {"type": "object",
                  "properties": {"a": {"type": "string", "minLength": 2}},
                  "required": ["a"], "additionalProperties": False}
        self.assertEqual(validate(schema, {"a": "ok"}), [])
        self.assertEqual(len(validate(schema, {"a": "x", "b": 1})), 2)
        self.assertEqual(len(validate(schema, "nope")), 1)


class ToolTests(unittest.TestCase):
    def test_search_ranks_title_above_body(self):
        out = search_notes("shadow")
        self.assertEqual(out["results"][0]["id"], "n2")
        self.assertGreaterEqual(out["results"][0]["score"], 3)

    def test_search_tag_filter_and_limit(self):
        out = search_notes("e", tag="evals", limit=2)
        self.assertLessEqual(len(out["results"]), 2)
        for result in out["results"]:
            self.assertIn("evals", result["tags"])
        self.assertGreaterEqual(out["total"], len(out["results"]))

    def test_search_no_hits_is_empty_not_error(self):
        out = search_notes("zzzz")
        self.assertEqual(out, {"query": "zzzz", "total": 0, "results": []})

    def test_get_note_round_trip_and_missing(self):
        self.assertEqual(get_note("n1")["title"], "Eval gates")
        server = ready()
        r = call(server, "get_note", {"note_id": "n99"})
        self.assertTrue(r["result"]["isError"])
        self.assertIn("n99", r["result"]["content"][0]["text"])

    def test_result_has_text_and_structured_content(self):
        r = call(ready(), "search_notes", {"query": "eval"})
        self.assertFalse(r["result"]["isError"])
        self.assertEqual(json.loads(r["result"]["content"][0]["text"]),
                         r["result"]["structuredContent"])


class TranscriptTests(unittest.TestCase):
    def test_speakers_share_and_actions(self):
        out = summarise_transcript(
            "[00:12] Sam: I will send the draft by Friday\n"
            "[00:31] Jo: agreed, that works. Can you book the room?\n"
            "[00:40] Sam: Action: chase the invoice")
        self.assertEqual(out["turns"], 3)
        self.assertEqual(out["speakers"]["Sam"]["turns"], 2)
        self.assertAlmostEqual(
            sum(s["share"] for s in out["speakers"].values()), 1.0,
            places=2)
        owners = {a["owner"] for a in out["action_candidates"]}
        self.assertIn("Sam", owners)
        self.assertIn(None, owners)  # the bare Action: line
        due = [a["due"] for a in out["action_candidates"] if a["due"]]
        self.assertEqual(due, ["by Friday"])
        self.assertEqual(len(out["decisions"]), 1)
        self.assertEqual(len(out["questions"]), 1)

    def test_named_owner_pattern(self):
        out = summarise_transcript("Jo: Priya to update the runbook")
        self.assertEqual(out["action_candidates"][0]["owner"], "Priya")

    def test_continuation_lines_join_the_turn(self):
        out = summarise_transcript(
            "Sam: first part of the thought\nand the rest of it\n"
            "Jo: ok")
        self.assertEqual(out["turns"], 2)
        self.assertGreater(out["speakers"]["Sam"]["words"], 5)

    def test_no_speakers_still_extracts(self):
        out = summarise_transcript("TODO: water the plants")
        self.assertEqual(out["action_candidates"][0]["owner"], None)


class SafetyTests(unittest.TestCase):
    def test_rate_limit_returns_tool_error_not_crash(self):
        server = ready(Server(rate_per_minute=2))
        self.assertFalse(call(server, "search_notes", {"query": "eval"})
                         ["result"]["isError"])
        self.assertFalse(call(server, "search_notes", {"query": "eval"})
                         ["result"]["isError"])
        third = call(server, "search_notes", {"query": "eval"})
        self.assertTrue(third["result"]["isError"])
        self.assertIn("rate limit", third["result"]["content"][0]["text"])

    def test_rate_limit_refills(self):
        now = [1000.0]
        server = ready(Server(rate_per_minute=60, clock=lambda: now[0]))
        for _ in range(60):
            call(server, "ping_tool", {})  # unknown, does not consume
        for _ in range(60):
            call(server, "search_notes", {"query": "eval"})
        self.assertTrue(call(server, "search_notes", {"query": "eval"})
                        ["result"]["isError"])
        now[0] += 61
        self.assertFalse(call(server, "search_notes", {"query": "eval"})
                         ["result"]["isError"])

    def test_audit_logs_keys_never_values(self):
        sink = io.StringIO()
        server = ready(Server(audit_sink=sink))
        call(server, "search_notes", {"query": "sensitive words here"})
        call(server, "get_note", {"note_id": "n99"})
        logged = sink.getvalue()
        self.assertNotIn("sensitive", logged)
        self.assertNotIn("n99", logged)
        entries = [json.loads(line) for line in logged.splitlines()]
        self.assertEqual(entries[0]["arg_keys"], ["query"])
        self.assertTrue(entries[0]["ok"])
        self.assertFalse(entries[1]["ok"])


class ConformanceTests(unittest.TestCase):
    def test_every_conformance_case_passes(self):
        path = os.path.join(os.path.dirname(__file__), "..", "examples",
                            "conformance.jsonl")
        with open(path, encoding="utf-8") as handle:
            cases = [json.loads(line) for line in handle if line.strip()]
        self.assertGreaterEqual(len(cases), 20)
        for case in cases:
            ok, response = conformance.check(case)
            self.assertTrue(ok, f"{case['name']}: {response}")


if __name__ == "__main__":
    unittest.main()


class MalformedRequestTests(unittest.TestCase):
    """P0 regressions: one malformed request must not kill the server."""

    def setUp(self):
        self.server = ready()

    def test_malformed_name_arguments_params_return_32602(self):
        bad_params = [
            {"name": ["search_notes"], "arguments": {}},
            {"name": 42, "arguments": {}},
            {"name": "search_notes", "arguments": "eval"},
            {"name": "search_notes", "arguments": ["eval"]},
            {"name": "search_notes", "arguments": None},
            ["search_notes"],
            "search_notes",
            None,
        ]
        for params in bad_params:
            r = self.server.handle({"jsonrpc": "2.0", "id": 1,
                                    "method": "tools/call",
                                    "params": params})
            self.assertEqual(r["error"]["code"], -32602, params)
        # And the server still serves the next valid request.
        r = call(self.server, "search_notes", {"query": "eval"})
        self.assertFalse(r["result"]["isError"])

    def test_malformed_lines_do_not_kill_the_session(self):
        lines = [
            '{"jsonrpc": "2.0", "id": 1, "method": "tools/call",'
            ' "params": {"name": ["x"], "arguments": "y"}}',
            "not json",
            '{"jsonrpc": "2.0", "id": 2, "method": "ping"}',
        ]
        responses = [self.server.handle_line(line) for line in lines]
        self.assertEqual(responses[0]["error"]["code"], -32602)
        self.assertEqual(responses[1]["error"]["code"], -32700)
        self.assertEqual(responses[2]["result"], {})

    def test_invalid_ids_are_invalid_requests(self):
        for bad_id in (None, 1.5, True, ["x"], {"x": 1}):
            r = self.server.handle({"jsonrpc": "2.0", "id": bad_id,
                                    "method": "ping"})
            self.assertEqual(r["error"]["code"], -32600, bad_id)
            self.assertIsNone(r["id"])

    def test_lifecycle_is_enforced(self):
        server = Server()
        r = call(server, "search_notes", {"query": "eval"})
        self.assertEqual(r["error"]["code"], -32600)
        r = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        self.assertEqual(r["error"]["code"], -32600)
        # Garbage initialize params are refused and do not initialise.
        r = server.handle({"jsonrpc": "2.0", "id": 2, "method": "initialize",
                           "params": {"protocolVersion": 42}})
        self.assertEqual(r["error"]["code"], -32602)
        self.assertFalse(server.initialised)
        ready(server)
        # A second initialize is refused.
        r = server.handle({
            "jsonrpc": "2.0", "id": 3, "method": "initialize",
            "params": {"protocolVersion": PROTOCOL_VERSION,
                       "capabilities": {},
                       "clientInfo": {"name": "tests", "version": "0"}}})
        self.assertEqual(r["error"]["code"], -32600)

    def test_rate_limit_counts_only_valid_calls(self):
        server = ready(Server(rate_per_minute=1))
        for _ in range(5):
            r = call(server, "search_notes", {"query": 42})
            self.assertEqual(r["error"]["code"], -32602)
        r = call(server, "search_notes", {"query": "eval"})
        self.assertFalse(r["result"]["isError"])

    def test_validator_pattern_is_unanchored_search(self):
        schema = {"type": "string", "pattern": "n[0-9]+"}
        self.assertEqual(validate(schema, "xx n42 yy"), [])
        anchored = {"type": "string", "pattern": r"^n[0-9]+$"}
        self.assertEqual(len(validate(anchored, "xx n42 yy")), 1)

    def test_validator_enum_with_non_string_members(self):
        schema = {"type": "integer", "enum": [1, 2, 3]}
        self.assertEqual(validate(schema, 2), [])
        problems = validate(schema, 9)
        self.assertEqual(len(problems), 1)
        self.assertIn("1", problems[0])

    def test_validator_array_number_boolean(self):
        schema = {"type": "object",
                  "properties": {
                      "tags": {"type": "array",
                               "items": {"type": "string"}},
                      "score": {"type": "number", "minimum": 0},
                      "flag": {"type": "boolean"}},
                  "additionalProperties": False}
        self.assertEqual(validate(schema, {"tags": ["a"], "score": 1.5,
                                           "flag": True}), [])
        self.assertTrue(validate(schema, {"tags": [1]}))
        self.assertTrue(validate(schema, {"score": True}))
        self.assertTrue(validate(schema, {"flag": "yes"}))

    def test_get_note_returns_a_copy(self):
        note = get_note("n1")
        note["tags"].append("mutated")
        self.assertNotIn("mutated", get_note("n1")["tags"])
