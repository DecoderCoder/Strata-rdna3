#!/usr/bin/env python3
"""Correctness suite against a running serve (port 8099). Greedy outputs (for cross-fork comparison),
needle-in-haystack retrieval, multi-turn retention, tool calling, reasoning. Saves JSON for comparison.
Usage: correctness.py --tag NAME [--out FILE]"""
import argparse, json, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
PORT = 8099; KEY = "dev-test-key"

def chat(messages, max_tokens=128, tools=None, temperature=0):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": False}}
    if tools: body["tools"] = tools; body["tool_choice"] = "auto"
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1200) as r:
        resp = json.loads(r.read())
    msg = resp["choices"][0]["message"]
    return {"text": msg.get("content") or "", "tool_calls": msg.get("tool_calls"),
            "finish": resp["choices"][0].get("finish_reason"),
            "usage": resp.get("usage"), "wall_s": round(time.time()-t0, 2)}

GREEDY_PROMPTS = [
    "Explain in one sentence why the sky is blue.",
    "Write a Python function that returns the factorial of n iteratively.",
    "What is 17 * 23? Answer with just the number.",
    "List the first five prime numbers.",
    "Translate to French: 'The quick brown fox jumps over the lazy dog.'",
]

def needle(depth_tokens=20000):
    filler = ("The weather today is mild and the streets are quiet. " * 4000)
    secret = "The magic passphrase is CRIMSON-OTTER-42."
    mid = len(filler)//2
    prompt = filler[:mid] + "\n" + secret + "\n" + filler[mid:] + \
             "\n\nWhat is the magic passphrase mentioned above? Answer with just the passphrase."
    return prompt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--needle-tokens", type=int, default=20000)
    a = ap.parse_args()
    res = {"tag": a.tag, "greedy": [], "needle": None, "multiturn": None, "tool": None, "reasoning": None}
    for p in GREEDY_PROMPTS:
        r = chat([{"role": "user", "content": p}], max_tokens=96)
        res["greedy"].append({"prompt": p, **r})
        print(f"greedy: {p[:40]} -> {r['text'][:60]!r}", flush=True)
    # needle retrieval
    r = chat([{"role": "user", "content": needle(a.needle_tokens)}], max_tokens=32)
    res["needle"] = {"depth_tokens": a.needle_tokens, **r,
                     "pass": "CRIMSON-OTTER-42" in r["text"]}
    print(f"needle: pass={res['needle']['pass']} text={r['text'][:60]!r}", flush=True)
    # multi-turn retention
    msgs = [{"role": "user", "content": "My name is Alice and my favorite number is 7. Remember this."}]
    r1 = chat(msgs, max_tokens=48); msgs.append({"role": "assistant", "content": r1["text"]})
    msgs.append({"role": "user", "content": "What is my name and my favorite number?"})
    r2 = chat(msgs, max_tokens=48)
    res["multiturn"] = {"turn1": r1["text"], "turn2": r2["text"],
                        "pass": ("Alice" in r2["text"] and "7" in r2["text"])}
    print(f"multiturn: pass={res['multiturn']['pass']} text={r2['text'][:60]!r}", flush=True)
    # tool calling
    tools = [{"type": "function", "function": {"name": "get_weather",
              "description": "Get the weather for a city",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    r = chat([{"role": "user", "content": "What is the weather in Paris? Use the get_weather tool."}],
             max_tokens=128, tools=tools)
    res["tool"] = {**r, "pass": bool(r["tool_calls"])}
    print(f"tool: pass={res['tool']['pass']} tool_calls={r['tool_calls']}", flush=True)
    # reasoning
    r = chat([{"role": "user", "content": "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. "
                                          "How much does the ball cost? Answer with just the amount in cents."}], max_tokens=64)
    res["reasoning"] = {**r, "pass": ("5" in r["text"] and "10" not in r["text"].replace("1.10",""))}
    print(f"reasoning: text={r['text'][:60]!r}", flush=True)
    out = a.out or str(ROOT/"logs"/f"correctness-{a.tag}.json")
    Path(out).write_text(json.dumps(res, indent=1))
    print("WROTE", out, flush=True)

if __name__ == "__main__":
    main()