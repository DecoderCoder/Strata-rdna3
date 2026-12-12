#!/usr/bin/env python3
"""Vision test: generate an image with a passphrase, send to a vision-enabled serve, check the model reads it.
Usage: vision_test.py --tag NAME [--out FILE]"""
import argparse, base64, io, json, time, urllib.request
from pathlib import Path
from PIL import Image, ImageDraw
ROOT = Path(__file__).resolve().parent.parent
PORT = 8099; KEY = "dev-test-key"
SECRET = "VISION-TEST-7749"

def make_image():
    img = Image.new("RGB", (640, 200), "white")
    d = ImageDraw.Draw(img)
    d.text((30, 80), SECRET, fill="black")
    d.text((30, 120), "Read the code above.", fill="black")
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    b64 = make_image()
    body = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "What code is written in this image? Answer with just the code."},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}],
        "max_tokens": 48, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    t0 = time.time(); err = None; text = ""
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            resp = json.loads(r.read())
        text = resp["choices"][0]["message"].get("content") or ""
    except Exception as e:
        err = str(e)
    res = {"tag": a.tag, "secret": SECRET, "text": text, "pass": SECRET in text,
           "wall_s": round(time.time()-t0, 2), "error": err}
    out = a.out or str(ROOT/"logs"/f"vision-{a.tag}.json")
    Path(out).write_text(json.dumps(res, indent=1))
    print(f"vision: pass={res['pass']} text={text[:60]!r} err={err}", flush=True)

if __name__ == "__main__":
    main()