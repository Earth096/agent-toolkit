"""Minimal MCP-style server over stdio JSON-RPC. No dependencies.
Tools: search_notes, summarise_transcript. Synthetic data only.
Read-only by default: no tool here writes anywhere."""
import json, sys, re, collections
NOTES=[{"id":"n1","title":"Eval gates","body":"Ground truth sets gate model changes."},
       {"id":"n2","title":"Shadow mode","body":"Measure audited accuracy before auto-routing."}]
def search_notes(query):
    q=query.lower()
    return [n for n in NOTES if q in (n["title"]+" "+n["body"]).lower()]
def summarise_transcript(text):
    lines=[l.strip() for l in text.splitlines() if l.strip()]
    actions=[l for l in lines if re.search(r"\b(action|todo|will|send|book)\b",l,re.I)]
    speakers=collections.Counter(l.split(":")[0] for l in lines if ":" in l)
    return {"lines":len(lines),"speakers":dict(speakers),"action_candidates":actions}
TOOLS={"search_notes":search_notes,"summarise_transcript":summarise_transcript}
def handle(req):
    if req.get("method")=="tools/list":
        return {"jsonrpc":"2.0","id":req.get("id"),"result":{"tools":sorted(TOOLS)}}
    if req.get("method")=="tools/call":
        name=req["params"]["name"]; args=req["params"].get("arguments",{})
        if name not in TOOLS:
            return {"jsonrpc":"2.0","id":req.get("id"),"error":{"code":-32602,"message":"unknown tool"}}
        return {"jsonrpc":"2.0","id":req.get("id"),"result":TOOLS[name](**args)}
    return {"jsonrpc":"2.0","id":req.get("id"),"error":{"code":-32601,"message":"unknown method"}}
if __name__=="__main__":
    for line in sys.stdin:
        if line.strip(): print(json.dumps(handle(json.loads(line))),flush=True)
