#!/usr/bin/env python3
"""Krater reference tokenizer IDs for a corpus, reading tokenizer metadata from a Basalt pack."""
import argparse, json, struct, sys, pathlib
KRATER_SRC = "/home/decode/AI/krater-original/src"
sys.path.insert(0, str(pathlib.Path(KRATER_SRC) / "tools"))
from tokenizer import Tokenizer  # type: ignore

def read_meta(path):
    with open(path, "rb") as f:
        head = f.read(65536)
        magic, ver, n, total, res = struct.unpack_from("<8sIIQ40s", head, 0)
        if magic != b"BASALTMF" or ver != 2:
            raise ValueError("not a Basalt v2 pack")
        secs = {}
        for i in range(n):
            name, off, size, digest, r = struct.unpack_from("<64sQQ32s16s", head, 64 + i * 128)
            secs[name.rstrip(b"\0").decode()] = (off, size)
        f.seek(secs["meta"][0])
        meta = json.loads(f.read(secs["meta"][1]))
    return meta

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--corpus", required=True)
    a = ap.parse_args()
    meta = read_meta(a.pack)
    kv = meta["gguf_kv"]
    md = {k: v for k, v in kv.items() if k.startswith("tokenizer.ggml.") or k == "tokenizer.chat_template"}
    tk = Tokenizer.from_metadata(md)
    print(f"krater tokenizer pre={tk.pre} vocab={len(tk.tokens)} n_special={tk.num_special_tokens if hasattr(tk,'num_special_tokens') else '?'}", file=sys.stderr)
    idx = 0
    for line in pathlib.Path(a.corpus).read_text(encoding="utf-8").splitlines():
        if not line or line[0] == "#":
            continue
        ids = tk.encode(line)
        print(f"{idx}\t{len(ids)} " + " ".join(map(str, ids)))
        idx += 1

if __name__ == "__main__":
    main()
