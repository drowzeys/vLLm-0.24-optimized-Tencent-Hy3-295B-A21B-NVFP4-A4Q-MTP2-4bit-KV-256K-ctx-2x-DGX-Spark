import json, time, threading, urllib.request
URL = "http://10.100.10.1:8000/v1/chat/completions"
def req(msgs, max_tok=256, tools=None):
    b={"model":"hy3-nvfp4","messages":msgs,"max_tokens":max_tok,"temperature":0.7}
    if tools: b["tools"]=tools
    r=urllib.request.Request(URL, json.dumps(b).encode(), {"Content-Type":"application/json"})
    t0=time.time(); resp=json.load(urllib.request.urlopen(r,timeout=900)); dt=time.time()-t0
    return dt, resp["usage"]["completion_tokens"], resp["choices"][0]["message"]
# 1. coherence + REASONING PARSER (the critical test)
d,n,m = req([{"role":"user","content":"In exactly 2 sentences, why is the sky blue?"}], 2048)
rc = m.get("reasoning_content") or ""
print(f"REASONING PARSER: reasoning_content={len(rc)}ch | {'WORKS' if rc else 'EMPTY'}")
print("  reasoning:", rc.replace(chr(10)," ")[:130])
print("  content:", (m.get("content") or "").replace(chr(10)," ")[:180])
# 2. TOOL PARSER
tools=[{"type":"function","function":{"name":"route_task","description":"Route a task to a worker agent","parameters":{"type":"object","properties":{"agent":{"type":"string","enum":["coder","researcher","writer"]},"task":{"type":"string"}},"required":["agent","task"]}}}]
d,n,m = req([{"role":"user","content":"Delegate: write a Python CSV parser."}], 2048, tools)
print("TOOL PARSER:", json.dumps(m.get("tool_calls"))[:200] if m.get("tool_calls") else f"NO TOOL CALL: {(m.get('content') or '')[:100]}")
# 3. speed
d,n,_ = req([{"role":"user","content":"Write a detailed essay about the history of computing."}])
print(f"C1: {n/d:.1f} tok/s")
res=[]
def w(i):
    dd,nn,_=req([{"role":"user","content":f"Write a detailed plan for project #{i}."}])
    res.append(nn)
t0=time.time(); ths=[threading.Thread(target=w,args=(i,)) for i in range(32)]
[x.start() for x in ths]; [x.join() for x in ths]
wall=time.time()-t0
print(f"C32: {sum(res)} tok in {wall:.1f}s = {sum(res)/wall:.1f} tok/s aggregate")
