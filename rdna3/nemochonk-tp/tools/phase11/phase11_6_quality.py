#!/usr/bin/env python3
"""Decode finalist token IDs with the target tokenizer and check answer constraints."""
import argparse, json, pathlib, re, subprocess

DETOK = "/home/decode/AI/strata-rdna3/build-nemochonk-phase-compact/phase11_6_detok"
MODELS = {
    "stock": "/home/decode/AI/models/Krater-Mistral-5-Nano-Basalt/Mistral-5-Nano-Preview-MXFP4.basalt",
    "uncensored": "/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE",
}


def label(cfg):
    s = f"{cfg.get('target')}:{cfg.get('variant')}"
    if cfg.get("mtp_gguf"):
        b = pathlib.Path(cfg["mtp_gguf"]).name
        s += ":v10" if "v10" in b else ":v9"
    if cfg.get("extra_env", {}).get("STRATA_NC_MTP_DEFER_OFF") == "1":
        s += "+defer"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    a = ap.parse_args()
    d = pathlib.Path(a.dir)
    recs = [json.loads(x) for x in open(d / "cases.jsonl", encoding="utf-8") if x.strip()]
    outdir = d / "decoded"; outdir.mkdir(exist_ok=True)
    summary = {}
    for r in recs:
        if not r.get("valid"):
            continue
        task = r["request"]["prompt_label"]
        # Decode only novel validation prompts and sampled writes (skip dev prompts absent here).
        if not (task.startswith("val_") or task.startswith("write_")):
            continue
        ids = ",".join(str(x) for x in r["tokens"])
        txt = subprocess.check_output([DETOK, MODELS[r["config"]["target"]], ids], text=True, errors="replace")
        (outdir / (r["id"] + ".txt")).write_text(txt, encoding="utf-8")
        checks = {}
        if task == "val_code":
            checks["has_def_merge_intervals"] = "def merge_intervals" in txt
            checks["has_fence"] = "```" in txt
        elif task == "val_structured":
            s = txt.strip()
            if s.startswith("```"):
                s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S)
            try:
                j = json.loads(s)
                checks["json_valid"] = isinstance(j, dict)
                checks["json_keys"] = set(j.keys()) == {"id", "priority", "tags", "estimate_hours"} if isinstance(j, dict) else False
            except Exception:
                checks["json_valid"] = False
                checks["json_keys"] = False
        elif task == "val_multiturn":
            checks["mentions_15"] = bool(re.search(r"\b15\b", txt))
        elif task == "val_hard":
            low = txt.lower()
            checks["mentions_even"] = "even" in low
            checks["mentions_odd"] = "odd" in low
        lb = label(r["config"])
        summary.setdefault(lb, {}).setdefault(task, []).append({
            "id": r["id"], "gen_tokens": r["gen_tokens"], "finished": r["finished"],
            "chars": len(txt), "checks": checks,
            "preview": txt[:260].replace("\n", "\\n"),
        })
    (d / "quality.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for lb, tasks in summary.items():
        print("##", lb)
        for task in ("val_code", "val_structured", "val_multiturn", "val_hard"):
            if task in tasks:
                print(task, tasks[task][0]["checks"], tasks[task][0]["finished"], tasks[task][0]["gen_tokens"])
        for task in sorted(t for t in tasks if t.startswith("write_")):
            x = tasks[task][0]
            print(task, x["finished"], x["gen_tokens"], "chars", x["chars"])


if __name__ == "__main__":
    main()
