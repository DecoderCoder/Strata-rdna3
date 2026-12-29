#!/usr/bin/env python3
"""Build the near-32K capacity prompt from the existing Hamburg fixture (no download).

Insert a 26,000-character slice of the earlier source body before the final question;
the resulting chat prompt is ~31K tokens, leaving room for generation in ctx32768.
"""
import pathlib, sys

src = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else
    "/home/decode/AI/strata-rdna3/src-nemochonk/rdna3/nemochonk-tp/tools/fixtures/krater/prompts/hamburg_prompt.txt")
dst = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "hamburg_near32k_prompt.txt")
text = src.read_text(encoding="utf-8")
q = "What is the storage code of Hamburg? Answer with the number only."
i = text.rfind(q)
if i < 0:
    raise SystemExit("Hamburg question marker not found")
head = text[:i]
out = head + "\n" + head[:26000] + "\n" + text[i:]
dst.write_text(out, encoding="utf-8")
print(f"wrote {dst} bytes={len(out.encode('utf-8'))}")
