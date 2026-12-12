#!/usr/bin/env python3
"""Convert a BF16 dense trunk to F16 (BF16->f32->F16, exact for weights within F16 range).
Keeps Q8/F32/F16 tensors and all metadata. Writes a new GGUF. Reports max abs error."""
import sys, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import add_gguf_py
add_gguf_py()
import gguf

def main(src, out):
    r = gguf.GGUFReader(src)
    w = gguf.GGUFWriter(out, arch="qwen4exp")
    w.data_alignment = r.alignment
    for key, f in r.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        vt = gguf.GGUFValueType(f.types[0])
        st = gguf.GGUFValueType(f.types[1]) if len(f.types) > 1 else None
        w.add_key_value(key, f.contents(), vt, st)
    BF16 = gguf.GGMLQuantizationType.BF16
    F16 = gguf.GGMLQuantizationType.F16
    max_err = 0.0; nconv = 0
    for t in r.tensors:
        data = t.data
        if t.tensor_type == BF16:
            f32 = (data.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
            if not np.isfinite(f32).all():
                raise SystemExit(f"{t.name}: non-finite BF16 values")
            if np.max(np.abs(f32)) > 65504.0:
                raise SystemExit(f"{t.name}: BF16 value exceeds F16 range ({np.max(np.abs(f32))})")
            h = f32.astype(np.float16)
            err = float(np.max(np.abs(h.astype(np.float32) - f32))) if f32.size else 0.0
            max_err = max(max_err, err); nconv += 1
            w.add_tensor(t.name, h, raw_dtype=F16)
        else:
            w.add_tensor(t.name, data, raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    print(f"wrote {out}: converted {nconv} BF16->F16 tensors, max_abs_err={max_err:.3e}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])