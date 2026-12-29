#!/usr/bin/env python3
"""Read-only inventory of NemoChonk base/MTP/EAGLE-3 candidate checkpoints.

Parses GGUF metadata/tensor headers and safetensors headers without modifying
any artifact. Emits JSON for provenance and loader-compatibility triage.
"""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

GGUF_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 31: "Q4_0_4_4", 32: "Q4_0_4_8", 33: "Q4_0_8_8",
    34: "TQ1_0", 35: "TQ2_0", 36: "IQ4_NL_4_4", 37: "IQ4_NL_4_8",
    38: "IQ4_NL_8_8", 39: "MXFP4",
}
GGUF_SCALARS = {
    0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4), 5: ("i", 4),
    6: ("f", 4), 7: ("?", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8),
}


def read_string(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def read_value(f, typ):
    if typ == 8:
        return read_string(f)
    if typ == 9:
        sub = struct.unpack("<I", f.read(4))[0]
        count = struct.unpack("<Q", f.read(8))[0]
        vals = [read_value(f, sub) for _ in range(count)]
        # Keep large token arrays compact in JSON.
        if len(vals) > 64:
            return {"type": GGUF_TYPES.get(sub, sub), "count": count,
                    "first": vals[:8], "last": vals[-8:]}
        return vals
    if typ in GGUF_SCALARS:
        fmt, size = GGUF_SCALARS[typ]
        return struct.unpack("<" + fmt, f.read(size))[0]
    raise ValueError(f"unknown GGUF value type {typ}")


def open_gguf(path):
    path = Path(path)
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: not GGUF")
        version = struct.unpack("<I", f.read(4))[0]
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
        kv = {}
        for _ in range(n_kv):
            key = read_string(f)
            typ = struct.unpack("<I", f.read(4))[0]
            kv[key] = read_value(f, typ)
        tensors = []
        for _ in range(n_tensors):
            name = read_string(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack("<" + "Q" * nd, f.read(8 * nd)))
            dtype = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            tensors.append({"name": name, "shape": dims,
                            "dtype": GGUF_TYPES.get(dtype, f"T{dtype}"),
                            "offset": off})
        data_start = f.tell()
        align = int(kv.get("general.alignment", 32))
        data_start = (data_start + align - 1) // align * align
    return {"path": str(path), "size": path.stat().st_size, "version": version,
            "metadata": kv, "tensors": tensors, "data_start": data_start}


def open_safetensors(path):
    path = Path(path)
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data_start = 8 + n
    tensors = []
    for name, t in header.items():
        if name == "__metadata__":
            continue
        a, b = t["data_offsets"]
        tensors.append({"name": name, "shape": t["shape"], "dtype": t["dtype"],
                        "offset": a, "bytes": b - a})
    return {"path": str(path), "size": path.stat().st_size,
            "metadata": header.get("__metadata__", {}), "tensors": sorted(tensors, key=lambda x: x["name"]),
            "data_start": data_start}


def payload_sha(path, start, size):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(start)
        left = size
        while left:
            chunk = f.read(min(left, 16 * 1024 * 1024))
            if not chunk:
                break
            h.update(chunk)
            left -= len(chunk)
    return h.hexdigest()


def summarize_gguf(path, hashes=False):
    g = open_gguf(path)
    meta = g["metadata"]
    keys = [
        "general.architecture", "general.name", "general.file_type",
        "general.source.url", "general.source.repo_url", "general.basename",
        "nemochonk.block_count", "nemochonk.embedding_length",
        "nemochonk.feed_forward_length", "nemochonk.expert_count",
        "nemochonk.expert_used_count", "nemochonk.vocab_size",
        "nemochonk.context_length", "nemochonk.attention.layer_norm_rms_epsilon",
        "nemochonk.nextn_predict_layers", "nemochonk.nextn_depth",
        "nemochonk.residual.stream_count", "nemochonk.activation_clamp",
        "nemochonk.expert_weights_scale", "nemochonk.layer_pattern",
        "tokenizer.ggml.model", "tokenizer.ggml.pre",
        "tokenizer.chat_template",
    ]
    out = {"path": g["path"], "size": g["size"], "version": g["version"],
           "data_start": g["data_start"],
           "metadata_summary": {k: meta[k] for k in keys if k in meta},
           "metadata_other_keys": sorted(k for k in meta if k not in keys),
           "tensor_count": len(g["tensors"]), "tensors": g["tensors"]}
    if "tokenizer.chat_template" in out["metadata_summary"]:
        tpl = out["metadata_summary"]["tokenizer.chat_template"]
        out["metadata_summary"]["tokenizer.chat_template"] = {
            "length": len(tpl), "sha256": hashlib.sha256(tpl.encode()).hexdigest()}
    if hashes:
        for t in out["tensors"]:
            # Only hash tensor payloads for reasonably small files / explicit request.
            t["sha256"] = payload_sha(g["path"], g["data_start"] + t["offset"],
                                      _gguf_tensor_bytes(t, path, g))
    return out


def _gguf_tensor_bytes(t, path, g):
    # Derive packed byte size from next tensor offset or EOF when offsets are ordered.
    ts = sorted(g["tensors"], key=lambda x: x["offset"])
    for i, x in enumerate(ts):
        if x["name"] == t["name"]:
            nxt = ts[i + 1]["offset"] if i + 1 < len(ts) else g["size"] - g["data_start"]
            return nxt - x["offset"]
    raise KeyError(t["name"])


def summarize_safetensors(path, hashes=False):
    s = open_safetensors(path)
    out = dict(s)
    if hashes:
        for t in out["tensors"]:
            t["sha256"] = payload_sha(path, out["data_start"] + t["offset"], t["bytes"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hash-tensors", action="store_true")
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args()
    report = []
    for p in a.paths:
        pp = Path(p)
        if pp.is_file() and pp.suffix == ".gguf":
            report.append(summarize_gguf(pp, a.hash_tensors))
        elif pp.is_file() and pp.suffix == ".safetensors":
            report.append(summarize_safetensors(pp, a.hash_tensors))
        else:
            raise SystemExit(f"unsupported input: {p}")
    Path(a.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {a.out} ({len(report)} files)")


if __name__ == "__main__":
    main()
