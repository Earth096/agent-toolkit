import sys; sys.path.insert(0,"src")
from mcp_server import handle, summarise_transcript
def test_list(): assert "search_notes" in handle({"id":1,"method":"tools/list"})["result"]["tools"]
def test_call():
    r=handle({"id":2,"method":"tools/call","params":{"name":"search_notes","arguments":{"query":"eval"}}})
    assert r["result"][0]["id"]=="n1"
def test_unknown_tool_errors():
    assert "error" in handle({"id":3,"method":"tools/call","params":{"name":"delete_all","arguments":{}}})
def test_transcript():
    s=summarise_transcript("George: I will send the draft\nSam: sounds good")
    assert s["action_candidates"] and s["speakers"]["George"]==1
