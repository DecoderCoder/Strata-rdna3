#!/usr/bin/env python3
"""Conversation-cache restoration test: establish a fact in a long conversation, let it park, resume, verify retention.
Usage: cache_restore.py --tag NAME [--out FILE]"""
import argparse, json, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
PORT = 8099; KEY = "dev-test-key"

def chat(messages, max_tokens=64):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=1200) as r:
        resp = json.loads(r.read())
    return resp["choices"][0]["message"].get("content") or "", resp.get("usage", {})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    filler = ("The quick brown fox jumps over the lazy dog. " * 300)
    msgs = [{"role": "user", "content": "Remember: my access code is BLUE-FALCON-99. " + filler +
             "\n\nAcknowledge my access code."}]
    t1, u1 = chat(msgs, max_tokens=48)
    msgs.append({"role": "assistant", "content": t1})
    msgs.append({"role": "user", "content": "Tell me a short story about a robot. " + filler})
    t2, u2 = chat(msgs, max_tokens=64)
    msgs.append({"role": "assistant", "content": t2})
    # idle to let the conversation cache park this conversation
    time.sleep(20)
    msgs.append({"role": "user", "content": "What is my access code? Answer with just the code."})
    t3, u3 = chat(msgs, max_tokens=32)
    res = {"tag": a.tag, "turn1": t1[:80], "turn3": t3, "pass": "BLUE-FALCON-99" in t3,
           "prompt_tokens_last": u3.get("prompt_tokens")}
    out = a.out or str(ROOT/"logs"/f"cacherestore-{a.tag}.json")
    Path(out).write_text(json.dumps(res, indent=1))
    print(f"cache-restore: pass={res['pass']} turn3={t3[:60]!r}", flush=True)

if __name__ == "__main__":
    main()