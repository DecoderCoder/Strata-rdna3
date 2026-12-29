#!/usr/bin/env python3
"""Phase 11.6 persistent-process experiment runner.

A compatible load group owns ONE engine process; independent requests are sent
through the real --serve generation loop with RESET + GEN ... fresh=1 stats=1.
Pre-rendered token IDs come from the CPU-only phase11_6_render helper, which
mirrors the CLI's BOS/chat-template/reasoning paths exactly.

Subcommands:
  quick     Phase 11.5 six-write workload (off + shared stock v9 auto5s), 2 loads
  finalist  frozen finalist manifest (see build_finalist_manifest)
  run       run a JSON manifest
  verify    X -> unrelated Y -> X serve isolation check against fresh CLI
"""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, queue, shutil, signal, subprocess, sys, threading, time

HARNESS_VERSION = "phase11_6_runner_v1"
ROOT = "/home/decode/AI/strata-rdna3"
SRC = ROOT + "/src-nemochonk"
COMP = SRC + "/rdna3/nemochonk-tp"
BUILD = ROOT + "/build-nemochonk-phase-compact"
BIN = BUILD + "/strata-nemochonk-pr"
RENDER = BUILD + "/phase11_6_render"
EPROF = COMP + "/tools/nemochonk.eprof.mixed"
FIX = COMP + "/tools/fixtures/krater/prompts"
DIAG = BUILD + "/results-opt/phase11/diagnostic/workloads"
RESULTS = BUILD + "/results-opt/phase11_6"
STOCK_MODEL = "/home/decode/AI/models/Krater-Mistral-5-Nano-Basalt/Mistral-5-Nano-Preview-MXFP4.basalt"
STOCK_MTP = STOCK_MODEL + ".mtp"
UNC_MODEL = "/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE"
UNC_V10 = "/home/decode/AI/models/NemoChonk-MTP-EAGLE3-v10.gguf"
STOCK_MANIFEST = BUILD + "/results-opt/phase11_5_stock/manifest.txt"
TRUSTED = RESULTS + "/trusted_models.json"

BASE_ENV_KEYS = ("PATH", "HOME", "LANG")


def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def parse_kv(line):
    out = {}
    for tok in line.split():
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        if k == "mtp_policy":
            out[k] = v
            continue
        try:
            if any(c in v for c in ".eE"):
                out[k] = float(v)
            else:
                out[k] = int(v)
        except ValueError:
            out[k] = v
    return out


def load_trusted_models():
    """Trusted model identity manifest; stock entries seeded from Phase 11.5."""
    os.makedirs(RESULTS, exist_ok=True)
    data = {}
    if os.path.exists(TRUSTED):
        with open(TRUSTED, encoding="utf-8") as f:
            data = json.load(f)
    # Seed the stock pack/sidecar hashes from the trusted Phase 11.5 manifest.
    if os.path.exists(STOCK_MANIFEST):
        for line in pathlib.Path(STOCK_MANIFEST).read_text(encoding="utf-8").splitlines():
            if line.startswith(("pack=", "sidecar=")):
                key = line.split("=", 1)[0]
                path = STOCK_MODEL if key == "pack" else STOCK_MTP
                import re
                mb = re.search(r"bytes=(\d+)\s+sha256=([0-9a-f]{64})", line)
                if mb and os.path.exists(path) and os.path.getsize(path) == int(mb.group(1)):
                    data[path] = {"type": "file", "size": int(mb.group(1)),
                                  "sha256": mb.group(2), "source": "phase11_5_stock/manifest.txt"}
    return data


def save_trusted_models(data):
    tmp = TRUSTED + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, TRUSTED)


def model_identity(path, trusted, update=False):
    """Identity keyed by trusted SHA-256 manifest; hashes only a previously unseen file once."""
    p = os.path.abspath(path)
    if os.path.isdir(p):
        files = sorted(os.path.join(p, n) for n in os.listdir(p) if n.endswith(".gguf"))
        if not files:
            raise RuntimeError(f"no .gguf files in model directory {p}")
        parts = [{"name": os.path.basename(f), **model_identity(f, trusted, update)} for f in files]
        return {"type": "dir", "files": parts,
                "id": hashlib.sha256(canonical(parts).encode()).hexdigest()}
    if not os.path.exists(p):
        raise RuntimeError(f"model identity path missing: {p}")
    st = os.stat(p)
    ent = trusted.get(p)
    if ent and ent.get("type") == "file" and ent.get("size") == st.st_size:
        if update or ent.get("sha256"):
            return {"type": "file", "size": st.st_size, "sha256": ent["sha256"], "path": p}
    if not update:
        # Identity cache is populated explicitly with --trust-models or on first run.
        ent_sha = sha256_file(p)
        trusted[p] = {"type": "file", "size": st.st_size, "sha256": ent_sha,
                      "mtime_ns": st.st_mtime_ns, "source": "computed_once"}
        save_trusted_models(trusted)
        return {"type": "file", "size": st.st_size, "sha256": ent_sha, "path": p}
    ent_sha = sha256_file(p)
    trusted[p] = {"type": "file", "size": st.st_size, "sha256": ent_sha,
                  "mtime_ns": st.st_mtime_ns, "source": "computed_once"}
    save_trusted_models(trusted)
    return {"type": "file", "size": st.st_size, "sha256": ent_sha, "path": p}


def ensure_renderer():
    if not os.path.exists(RENDER) or os.path.getmtime(RENDER) < os.path.getmtime(COMP + "/tools/phase11/phase11_6_render.cpp"):
        subprocess.run(["g++", "-O2", "-std=c++17", "-I", COMP + "/engine/src/nemochonk",
                        COMP + "/tools/phase11/phase11_6_render.cpp", "-o", RENDER], check=True)


def render_prompt(model_path, kind, reasoning, input_path, cache):
    key = canonical({"model": model_identity(model_path, cache["trusted"]),
                     "kind": kind, "reasoning": reasoning,
                     "input_sha256": sha256_file(input_path)})
    if key in cache["prompts"]:
        return cache["prompts"][key]
    ensure_renderer()
    out = subprocess.check_output([RENDER, model_path, kind, reasoning, input_path], text=True, timeout=180).strip()
    ids = [int(x) for x in out.split()] if out else []
    cache["prompts"][key] = ids
    return ids


def base_config(target="stock", model=None, mtp_gguf=None, variant="off", profile="C",
                spill=46, stage=16, ring=1, ctx=8192, chunk=192, kv="bf16",
                reasoning="none", lookup=0, lookup_max_t=5, temp=0.0,
                top_p=1.0, min_p=0.005, top_k=0, seed=42, extra_env=None,
                extra_args=None, cpu_threads=32, cuda_graph=0):
    if model is None:
        model = STOCK_MODEL if target == "stock" else UNC_MODEL
    cfg = {
        "target": target, "model": model, "mtp_gguf": mtp_gguf, "variant": variant,
        "profile": profile, "spill": spill, "stage": stage, "ring": ring,
        "ctx": ctx, "chunk": chunk, "kv": kv, "cpu_threads": cpu_threads,
        "cuda_graph": cuda_graph, "lookup": lookup, "lookup_max_t": lookup_max_t,
        "extra_env": dict(extra_env or {}), "extra_args": list(extra_args or []),
    }
    return cfg


def load_spec(cfg, mtp_loaded=None):
    """Return (variant args, env additions, mtp_loaded bool) for a load config."""
    variant = cfg["variant"]
    env = {}
    args = ["--model", cfg["model"], "--gpus", "2", "--tp", "2",
            "--ctx", str(cfg["ctx"]), "--chunk", str(cfg["chunk"]), "--kv", cfg["kv"],
            "--profile", cfg["profile"], "--expert-profile", EPROF,
            "--reasoning", "none", "--temp", "0", "--top-p", "1.0", "--min-p", "0.005",
            "--top-k", "0", "--seed", "42", "--cuda-graph", str(cfg["cuda_graph"]),
            "--cpu-threads", str(cfg["cpu_threads"])]
    env.update({"LD_LIBRARY_PATH": "/opt/rocm/core-10.2/lib:/opt/rocm/lib",
                "HIP_VISIBLE_DEVICES": "0,1",
                "STRATA_NC_TP_SPILL": str(cfg["spill"]),
                "STRATA_NC_TP_SPILL_STAGE": str(cfg["stage"]),
                "STRATA_NC_SPILL_DECODE_RING": str(cfg["ring"])})
    if cfg["lookup"] > 0:
        args += ["--lookup-max-t", str(cfg["lookup_max_t"])]
    if variant == "off":
        args += ["--mtp", "0"]
        if cfg["lookup"] > 0:
            args += ["--lookup", str(cfg["lookup"])]
            env["STRATA_NC_VERIFY_DIRECT"] = "1"
        mtp_on = cfg["lookup"] > 0
    elif variant == "plain":
        args += ["--mtp", "1", "--mtp-depth", "3", "--mtp-adaptive", "0", "--mtp-sample", "1"]
        env["STRATA_NC_VERIFY_DIRECT"] = "1"
        mtp_on = True
    elif variant.startswith("d") and variant[1:].isdigit():
        depth = int(variant[1:])
        args += ["--mtp", "1", "--mtp-gguf", cfg["mtp_gguf"], "--mtp-depth", str(depth),
                 "--mtp-adaptive", "0", "--mtp-sample", "1"]
        env["STRATA_NC_EAGLE3"] = "1"
        env["STRATA_NC_VERIFY_DIRECT"] = "1"
        mtp_on = True
    elif variant == "adapt":
        args += ["--mtp", "1", "--mtp-gguf", cfg["mtp_gguf"], "--mtp-depth", "3",
                 "--mtp-adaptive", "1", "--mtp-sample", "1"]
        env["STRATA_NC_EAGLE3"] = "1"
        env["STRATA_NC_VERIFY_DIRECT"] = "1"
        mtp_on = True
    elif variant.startswith("auto"):
        import re
        m = re.match(r"auto(\d)(s?)$", variant)
        if not m:
            raise RuntimeError(f"bad auto variant {variant}")
        depth = int(m.group(1)); suffix = bool(m.group(2))
        args += ["--mtp", "1", "--mtp-gguf", cfg["mtp_gguf"], "--mtp-depth", str(depth),
                 "--mtp-adaptive", "0", "--mtp-policy", "auto", "--mtp-sample", "1"]
        if suffix:
            args += ["--lookup", str(cfg["lookup"] or 3)]
        env["STRATA_NC_EAGLE3"] = "1"
        env["STRATA_NC_VERIFY_DIRECT"] = "1"
        mtp_on = True
    elif variant == "loaded0":
        args += ["--mtp", "1", "--mtp-gguf", cfg["mtp_gguf"], "--mtp-depth", "0",
                 "--mtp-adaptive", "0", "--mtp-sample", "1"]
        env["STRATA_NC_EAGLE3"] = "1"
        env["STRATA_NC_VERIFY_DIRECT"] = "1"
        mtp_on = True
    else:
        raise RuntimeError(f"unknown variant {variant}")
    env.update({k: str(v) for k, v in cfg["extra_env"].items()})
    args += [str(x) for x in cfg["extra_args"]]
    return args, env, mtp_on


def load_group_identity(cfg, trusted, bin_sha):
    args, env, mtp_on = load_spec(cfg)
    model_id = model_identity(cfg["model"], trusted)
    mtp_id = None
    if cfg.get("mtp_gguf"):
        mtp_id = model_identity(cfg["mtp_gguf"], trusted)
    return {
        "binary": {"path": BIN, "sha256": bin_sha},
        "model": {"path": cfg["model"], "identity": model_id},
        "mtp_gguf": {"path": cfg.get("mtp_gguf"), "identity": mtp_id} if cfg.get("mtp_gguf") else None,
        "args": args, "env": dict(sorted(env.items())),
        "target": cfg["target"], "variant": cfg["variant"],
    }


def render_request_ids(req, cfg, prompt_cache):
    kind = req["prompt_kind"]
    if kind == "ids":
        return list(req["ids"])
    model = cfg["model"]  # request tokenizer is the target's own tokenizer
    # chat/prompt/turns content is pre-rendered once using the target's tokenizer.
    return render_prompt(model, kind, req.get("reasoning", "none"),
                         req["prompt_path"], prompt_cache)


def make_case(cid, cfg, req, repeat=1):
    return {"id": cid, "config": cfg, "request": req, "repeat": repeat}


def build_quick_manifest(out_dir=None):
    tasks = ["write_reasoning_1", "write_reasoning_2", "write_new_code",
             "write_edit_a_file", "write_json", "write_prose"]
    cases = []
    for variant in ("off", "auto5s"):
        cfg = base_config(target="stock",
                          mtp_gguf=None if variant == "off" else STOCK_MTP,
                          variant=variant, profile="C",
                          spill=46, stage=16, ring=1, lookup=3 if variant == "auto5s" else 0,
                          lookup_max_t=5)
        for task in tasks:
            req = {"prompt_label": task, "prompt_kind": "chat",
                   "prompt_path": f"{FIX}/{task}.txt", "reasoning": "low",
                   "gen": 400, "temp": 1.0, "top_p": 0.95, "min_p": 0.005, "top_k": 0,
                   "seed": 42}
            cases.append(make_case(f"quick_{variant}_{task}_seed42", cfg, req, repeat=1))
    return {"schema": 1, "profile": "quick", "description":
            "Phase 11.5 six write tasks x off/auto5s, sampled seed42, stock target",
            "cases": cases, "blocks": 1}


def build_finalist_manifest(out_dir=None):
    """Frozen finalist manifest (validation prompts, seed 43 kept out of development)."""
    pdir = COMP + "/tools/phase11/phase11_6_prompts"
    groups = [
        ("stock_off", base_config(target="stock", variant="off", profile="C")),
        ("stock_v9_auto5", base_config(target="stock", mtp_gguf=STOCK_MTP, variant="auto5",
                                       profile="C", lookup=0)),
        ("stock_v9_auto5_defer", base_config(target="stock", mtp_gguf=STOCK_MTP, variant="auto5",
                                             profile="C", lookup=0,
                                             extra_env={"STRATA_NC_MTP_DEFER_OFF": "1",
                                                        "STRATA_NC_MTP_DEFER_OFF_LIMIT": "16"})),
        ("unc_off", base_config(target="uncensored", variant="off", profile="C")),
        ("unc_v9_auto5", base_config(target="uncensored", mtp_gguf=STOCK_MTP, variant="auto5",
                                     profile="C", lookup=0)),
        ("unc_v9_auto5_defer", base_config(target="uncensored", mtp_gguf=STOCK_MTP, variant="auto5",
                                           profile="C", lookup=0,
                                           extra_env={"STRATA_NC_MTP_DEFER_OFF": "1",
                                                      "STRATA_NC_MTP_DEFER_OFF_LIMIT": "16"})),
        ("unc_v10_auto5s", base_config(target="uncensored", mtp_gguf=UNC_V10, variant="auto5s",
                                       profile="C", lookup=3)),
    ]
    val_specs = [
        ("val_prose", "chat", pdir + "/val_prose.txt", 128),
        ("val_code", "chat", pdir + "/val_code.txt", 192),
        ("val_structured", "chat", pdir + "/val_structured.txt", 128),
        ("val_multiturn", "turns", pdir + "/val_multiturn.tsv", 128),
        ("val_sustained", "chat", pdir + "/val_sustained.txt", 256),
        ("val_hard", "chat", pdir + "/val_hard.txt", 160),
    ]
    writes = ["write_reasoning_1", "write_reasoning_2", "write_new_code",
              "write_edit_a_file", "write_json", "write_prose"]
    cases = []
    for tag, cfg in groups:
        for label, kind, path, gen in val_specs:
            req = {"prompt_label": label, "prompt_kind": kind, "prompt_path": path,
                   "reasoning": "none", "gen": gen, "temp": 0.0, "top_p": 1.0,
                   "min_p": 0.005, "top_k": 0, "seed": 43}
            cases.append(make_case(f"final_{tag}_{label}_seed43", cfg, req, repeat=1))
        for task in writes:
            req = {"prompt_label": task, "prompt_kind": "chat",
                   "prompt_path": f"{FIX}/{task}.txt", "reasoning": "low",
                   "gen": 400, "temp": 1.0, "top_p": 0.95, "min_p": 0.005,
                   "top_k": 0, "seed": 43}
            cases.append(make_case(f"final_{tag}_{task}_seed43", cfg, req, repeat=1))
    return {"schema": 1, "profile": "finalist", "description":
            "Frozen validation prompts + six original writes, seed43; both targets, off and finalists",
            "cases": cases, "blocks": 1}


def build_verify_manifest():
    """Isolation + fresh-CLI parity cases (stock C auto5s + sampled off)."""
    # X/Y prompts: english/json/russian chats; EOS: multi-turn fixture (31 tokens, EOS);
    # burst: english auto5s gen64 likely contains multi-token rounds.
    specs = [
        ("greedy_auto5s", base_config(target="stock", mtp_gguf=STOCK_MTP, variant="auto5s",
                                      profile="C", lookup=3), "greedy"),
        ("sampled_off", base_config(target="stock", variant="off", profile="C"), "sampled"),
    ]
    cases = []
    prompts = [
        ("english", "chat", f"{DIAG}/english.txt", "none"),
        ("json", "chat", f"{DIAG}/json.txt", "none"),
        ("multi_eos", "turns", f"{DIAG}/multi.tsv", "none"),
    ]
    for group, cfg, mode in specs:
        for rep in (1, 2):
            for label, kind, path, reasoning in prompts:
                req = {"prompt_label": label, "prompt_kind": kind, "prompt_path": path,
                       "reasoning": reasoning, "gen": 128 if label != "multi_eos" else 128,
                       "temp": 0.0 if mode == "greedy" else 1.0,
                       "top_p": 1.0 if mode == "greedy" else 0.95,
                       "min_p": 0.005, "top_k": 0, "seed": 42}
                cases.append(make_case(f"{group}_{label}_r{rep}", cfg, req, repeat=1))
    return {"schema": 1, "profile": "verify", "cases": cases, "blocks": 1}


class ServeClient:
    def __init__(self, cmd, env, cwd, err_path):
        self.cmd = cmd
        self.env = env
        self.err_path = err_path
        self.log_file = open(err_path, "wb")
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=self.log_file,
                                     text=True, bufsize=1)
        self.q = queue.Queue()
        self.reader = threading.Thread(target=self._read_stdout, daemon=True)
        self.reader.start()
        self.ready_t = None
        self.start_wall = t0
        deadline = time.perf_counter() + 600
        info = None
        while time.perf_counter() < deadline:
            try:
                line, ts = self.q.get(timeout=0.5)
            except queue.Empty:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"engine exited before READY rc={self.proc.returncode}; see {err_path}")
                continue
            if line.startswith("INFO "):
                info = parse_kv(line[5:])
            if line.startswith("READY "):
                self.ready_t = ts
                self.ready_line = line.strip()
                self.info = info or {}
                return
        self.stop()
        raise RuntimeError(f"engine did not become READY; see {err_path}")

    def _read_stdout(self):
        try:
            for line in self.proc.stdout:
                self.q.put((line.rstrip("\r\n"), time.perf_counter()))
        finally:
            self.q.put((None, time.perf_counter()))

    def _wait_line(self, timeout=300):
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            try:
                line, ts = self.q.get(timeout=0.5)
            except queue.Empty:
                if self.proc.poll() is not None:
                    return None, time.perf_counter()
                continue
            if line is None:
                return None, ts
            return line, ts
        raise TimeoutError("serve response timeout")

    def reset(self, timeout=60):
        self.proc.stdin.write("RESET\n")
        self.proc.stdin.flush()
        line, _ = self._wait_line(timeout)
        if line != "OK RESET":
            raise RuntimeError(f"RESET failed: {line!r}")

    def generate(self, ids_csv, gen, temp, top_p, min_p, top_k, seed, timeout=600):
        opts = (f"temperature={temp:.9g} top_p={top_p:.9g} min_p={min_p:.9g} "
                f"top_k={top_k} seed={seed} fresh=1 stats=1")
        line_cmd = f"GEN {gen} {opts} {ids_csv}\n"
        t0 = time.perf_counter()
        self.proc.stdin.write(line_cmd)
        self.proc.stdin.flush()
        tokens = []
        first_t = None
        pp_lines = []
        done_line = None
        done_t = None
        stats_line = None
        stats_t = None
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            line, ts = self._wait_line(max(1, deadline - time.perf_counter()))
            if line is None:
                raise RuntimeError(f"engine EOF during GEN rc={self.proc.poll()}; see {self.err_path}")
            if line.startswith("PP "):
                pp_lines.append((line, ts))
            elif line.startswith("T "):
                if first_t is None:
                    first_t = ts
                tokens.append(int(line.split()[1]))
            elif line.startswith("RESUME "):
                raise RuntimeError(f"unexpected prefix reuse: {line}")
            elif line.startswith("ERR "):
                return {"error": line, "tokens": tokens, "send_t": t0,
                        "done_t": ts, "stats": None, "done": None}
            elif line.startswith("DONE "):
                done_line = line
                done_t = ts
                if stats_line is not None:
                    break
            elif line.startswith("STATS "):
                stats_line = line
                stats_t = ts
                if done_line is not None:
                    break
        if done_line is None:
            raise TimeoutError("DONE timeout")
        if stats_line is None:
            # stats may already be queued immediately after DONE
            line, ts = self._wait_line(5)
            if line and line.startswith("STATS "):
                stats_line, stats_t = line, ts
        return {"error": None, "tokens": tokens, "first_t": first_t, "send_t": t0,
                "done_t": done_t, "pp_lines": pp_lines,
                "done": done_line.split(), "stats": parse_kv(stats_line[6:]) if stats_line else None}

    def stop(self, timeout=20):
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=timeout)
        except Exception:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        finally:
            try:
                self.log_file.close()
            except Exception:
                pass


def check_fatal_text(text):
    low = text.lower()
    for pat in ("device lost", "ring timeout", "gpu reset", "gpu recovery failed",
                "hiperror", "cuda error", "out of memory", "cannot allocate",
                "segmentation fault", "aborted"):
        if pat in low:
            return pat
    return None


def run_case_on_client(client, case, cfg, req, ids, group_key, out_dir, cache):
    ids_csv = ",".join(str(x) for x in ids)
    response = client.generate(ids_csv, req["gen"], req.get("temp", 0.0), req.get("top_p", 1.0),
                               req.get("min_p", 0.005), req.get("top_k", 0), req.get("seed", 42))
    stats = response.get("stats") or {}
    done = response.get("done") or []
    toks = response.get("tokens") or []
    valid = response.get("error") is None and done and stats.get("fresh") == 1 and stats.get("reused") == 0
    reason = ""
    if response.get("error"):
        valid = False; reason = response["error"]
    elif not done:
        valid = False; reason = "missing_DONE"
    elif not stats:
        valid = False; reason = "missing_STATS"
    elif len(toks) != int(done[1]):
        valid = False; reason = f"token_count_mismatch_done={done[1]}_stream={len(toks)}"
    if valid:
        variant = cfg["variant"]
        spec_allowed = variant != "off" or cfg.get("lookup", 0) > 0
        mtp_on = spec_allowed
        if variant == "off" and cfg.get("lookup", 0) == 0 and (stats.get("mtp_steps", 0) or stats.get("lookup_steps", 0)):
            valid = False; reason = "off_had_speculation_counters"
        if mtp_on and variant != "loaded0" and req["gen"] > 2 and stats.get("mtp_steps", 0) == 0 and stats.get("lookup_steps", 0) == 0:
            valid = False; reason = "spec_config_missing_spec_counters"
        if variant == "off" and stats.get("mtp_steps", 0) != 0:
            valid = False; reason = "off_had_mtp_counters"
        if req.get("temp", 0.0) > 0.0:
            if stats.get("sampled_initial") != 1:
                valid = False; reason = "sampled_run_missing_initial_sample_counter"
            if mtp_on:
                if stats.get("mtp_sample_calls", 0) == 0 and stats.get("lookup_steps", 0) == 0:
                    valid = False; reason = "sampled_spec_missing_mtp_sample_calls"
            elif stats.get("sampled_decode_calls", 0) == 0:
                valid = False; reason = "sampled_off_missing_forward_and_sample_calls"
        else:
            if stats.get("sampled_initial", 0) != 0 or stats.get("sampled_decode_calls", 0) != 0:
                valid = False; reason = "greedy_run_had_sample_calls"
            if mtp_on and stats.get("mtp_greedy_calls", 0) == 0 and stats.get("lookup_steps", 0) == 0:
                valid = False; reason = "greedy_spec_missing_step_mtp_greedy_calls"
        finish = done[5] if len(done) > 5 else ""
        if finish not in ("length", "stop"):
            valid = False; reason = f"bad_finish={finish}"
        if done and int(done[1]) == 0:
            valid = False; reason = "zero_generated"
    gen_cnt = int(done[1]) if len(done) > 1 else 0
    prompt_tokens = int(done[2]) if len(done) > 2 else None
    pp_ms = float(done[3]) if len(done) > 3 else None
    tg_ms = float(done[4]) if len(done) > 4 else None
    finish = done[5] if len(done) > 5 else None
    rec = {
        "id": case["id"], "profile": cache.get("profile"),
        "config_id": group_key["config_id"], "config": cfg,
        "request": {k: v for k, v in req.items() if k != "ids"},
        "request_ids_sha256": hashlib.sha256(ids_csv.encode()).hexdigest(),
        "request_ids_count": len(ids), "repeat": case.get("repeat", 1),
        "fresh": True,
        "rc": 0, "valid": bool(valid), "invalid_reason": reason,
        "finished": finish, "gen_tokens": gen_cnt, "prompt_tokens": prompt_tokens, "tokens": toks,
        "output_sha256": hashlib.sha256(" ".join(str(x) for x in toks).encode()).hexdigest(),
        "response_sha256": None,
        "internal_prefill_ms": pp_ms,
        "engine_decode_ms": tg_ms,
        "decode_tps": ((gen_cnt - 1) * 1000.0 / tg_ms) if (tg_ms and gen_cnt > 0) else None,
        "consumer_ttft_ms": (response["first_t"] - response["send_t"]) * 1000.0 if response.get("first_t") else None,
        "total_request_ms": (response["done_t"] - response["send_t"]) * 1000.0 if response.get("done_t") else None,
        "stats": stats,
        "mtp_accepted": int(done[6]) if len(done) > 6 else None,
        "mtp_drafted": int(done[7]) if len(done) > 7 else None,
        "mtp_accept_pct": (100.0 * int(done[6]) / max(1, int(done[7]))) if len(done) > 7 and int(done[7]) > 0 else None,
        "mtp_tokens_per_round": ((int(done[6]) + int(stats.get("mtp_steps", 0))) / max(1, int(stats.get("mtp_steps", 0)))) if stats.get("mtp_steps", 0) > 0 else None,
        "expert_hits": int(done[9]) if len(done) > 9 else None,
        "expert_lookups": int(done[10]) if len(done) > 10 else None,
        "cached": False, "new_run": True,
    }
    return rec


def emit_jsonl_line(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")


def summarize(records, suite_elapsed, load_count, process_wall, out_dir, manifest, loads):
    valid = [r for r in records if r.get("valid")]
    invalid = [r for r in records if not r.get("valid")]
    new_valid = [r for r in valid if not r.get("cached")]
    groups = {}
    for r in valid:
        key = r["config_id"]
        g = groups.setdefault(key, {"config": r["config"], "runs": [], "cached_runs": 0})
        if r.get("cached"):
            g["cached_runs"] += 1
        g["runs"].append(r)
    # Per-config/per-task short aggregate (keep only key numbers)
    summary_groups = {}
    for cid, g in groups.items():
        runs = g["runs"]
        req_times = [r["total_request_ms"] for r in runs if r.get("total_request_ms") is not None]
        dec = [r["decode_tps"] for r in runs if r.get("decode_tps") is not None]
        ttft = [r["consumer_ttft_ms"] for r in runs if r.get("consumer_ttft_ms") is not None]
        summary_groups[cid] = {
            "target": g["config"].get("target"), "variant": g["config"].get("variant"),
            "model": g["config"].get("model"), "mtp_gguf": g["config"].get("mtp_gguf"),
            "runs_valid": len([r for r in runs if not r.get("cached")]),
            "cached_runs": g["cached_runs"],
            "mean_total_request_ms": (sum(req_times) / len(req_times)) if req_times else None,
            "mean_decode_tps": (sum(dec) / len(dec)) if dec else None,
            "mean_consumer_ttft_ms": (sum(ttft) / len(ttft)) if ttft else None,
            "mean_internal_prefill_ms": (sum(r["internal_prefill_ms"] for r in runs if r.get("internal_prefill_ms") is not None) /
                                          max(1, len([r for r in runs if r.get("internal_prefill_ms") is not None]))),
            "mean_engine_decode_ms": (sum(r["engine_decode_ms"] for r in runs if r.get("engine_decode_ms") is not None) /
                                       max(1, len([r for r in runs if r.get("engine_decode_ms") is not None]))),
            "mtp_accepted": sum(r["mtp_accepted"] or 0 for r in runs),
            "mtp_drafted": sum(r["mtp_drafted"] or 0 for r in runs),
        }
    summary = {
        "harness_version": HARNESS_VERSION,
        "profile": manifest.get("profile"),
        "records_total": len(records),
        "new_runs": sum(1 for r in records if not r.get("cached")),
        "new_valid_runs": sum(1 for r in new_valid),
        "cached_records": sum(1 for r in records if r.get("cached")),
        "invalid_runs": len(invalid),
        "invalid_ids": [r["id"] for r in invalid],
        "invalid_reasons": {r["id"]: r.get("invalid_reason") for r in invalid},
        "suite_elapsed_s": round(suite_elapsed, 3),
        "load_count": load_count,
        "process_wall_s": round(process_wall, 3),
        "load_s_total": round(sum(x.get("load_s", 0.0) or 0.0 for x in loads), 3),
        "groups": summary_groups,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")
    return summary


def run_manifest(manifest, out_dir, resume=True, trust_models=False):
    suite_t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "cache"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "fresh_cli"), exist_ok=True)
    bin_sha = sha256_file(BIN)
    harness_sha = sha256_file(os.path.abspath(__file__))
    trusted = load_trusted_models()
    prompt_cache_path = os.path.join(out_dir, "rendered_prompts.json")
    try:
        prompt_cache = json.load(open(prompt_cache_path, encoding="utf-8")) if os.path.exists(prompt_cache_path) else {}
    except Exception:
        prompt_cache = {}
    prompt_cache.setdefault("trusted", trusted)
    prompt_cache.setdefault("prompts", {})
    prompt_cache["trusted"] = trusted

    # Assign stable config ids and pre-render request IDs (CPU only, before GPU start).
    config_ids = {}
    expanded = []
    for case in manifest["cases"]:
        cfg = case["config"]
        group_identity = load_group_identity(cfg, trusted, bin_sha)
        gkey = canonical(group_identity)
        cid = config_ids.setdefault(gkey, hashlib.sha256(gkey.encode()).hexdigest()[:16])
        req = dict(case["request"])
        if "prompt_path" in req:
            ids = render_request_ids(req, cfg, prompt_cache)
        else:
            ids = list(req.get("ids", []))
        if not ids:
            raise RuntimeError(f"empty request ids for {case['id']}")
        req_resolved = dict(req); req_resolved["ids"] = ids
        cache_key_material = {
            "harness_version": HARNESS_VERSION, "harness_sha256": harness_sha,
            "binary_sha256": bin_sha, "group_identity": group_identity,
            "config_id": cid, "request": {
                "ids_sha256": hashlib.sha256(",".join(str(x) for x in ids).encode()).hexdigest(),
                "ids_count": len(ids), "gen": req["gen"],
                "temp": req.get("temp", 0.0), "top_p": req.get("top_p", 1.0),
                "min_p": req.get("min_p", 0.005), "top_k": req.get("top_k", 0),
                "seed": req.get("seed", 42), "fresh": True,
            },
            "repeat": case.get("repeat", 1),
        }
        cache_key = hashlib.sha256(canonical(cache_key_material).encode()).hexdigest()
        expanded.append({"case": case, "cfg": cfg, "req": req_resolved, "ids": ids,
                         "identity": group_identity, "config_id": cid,
                         "cache_key": cache_key})
    with open(prompt_cache_path, "w", encoding="utf-8") as f:
        json.dump(prompt_cache, f, sort_keys=True)
    manifest_effective = dict(manifest); manifest_effective["cases"] = [
        {"id": e["case"]["id"], "config_id": e["config_id"], "config": e["cfg"],
         "request": {k: v for k, v in e["req"].items() if k != "ids"},
         "ids_sha256": hashlib.sha256(",".join(str(x) for x in e["ids"]).encode()).hexdigest(),
         "ids_count": len(e["ids"]), "repeat": e["case"].get("repeat", 1)}
        for e in expanded]
    with open(os.path.join(out_dir, "effective_manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"harness_version": HARNESS_VERSION, "harness_sha256": harness_sha,
                   "binary": BIN, "binary_sha256": bin_sha,
                   "manifest": manifest_effective}, f, indent=2, sort_keys=True)
        f.write("\n")

    # Group by immutable load configuration; keep configs in first-appearance order.
    group_order = []
    groups = {}
    for e in expanded:
        cid = e["config_id"]
        if cid not in groups:
            group_order.append(cid)
            groups[cid] = {"identity": e["identity"], "entries": []}
        groups[cid]["entries"].append(e)

    # Optional rotating blocks: partition repeat indices across blocks and rotate group order.
    blocks = max(1, int(manifest.get("blocks", 1)))
    all_records = []
    loads = []
    load_count = 0
    process_wall = 0.0
    run_log = os.path.join(out_dir, "cases.jsonl")
    # Start a fresh cases file per invocation; cache holds persisted results.
    open(run_log, "w", encoding="utf-8").close()
    fatal = None
    try:
        for b in range(blocks):
            order = group_order[b % len(group_order):] + group_order[:b % len(group_order)] if group_order else []
            for cid in order:
                g = groups[cid]
                entries = [e for e in g["entries"] if ((e["case"].get("repeat", 1) - 1) % blocks) == b]
                if not entries:
                    continue
                pending = []
                for e in entries:
                    cpath = os.path.join(out_dir, "cache", e["cache_key"] + ".json")
                    if resume and os.path.exists(cpath):
                        try:
                            rec = json.load(open(cpath, encoding="utf-8"))
                            if rec.get("cache_key") == e["cache_key"] and rec.get("valid"):
                                rec["cached"] = True; rec["new_run"] = False
                                rec["profile"] = manifest.get("profile")
                                all_records.append(rec)
                                emit_jsonl_line(run_log, rec)
                                print(json.dumps({"cached": True, "id": rec["id"], "config_id": cid,
                                                  "sha": rec.get("output_sha256", "")[:12]}), flush=True)
                                continue
                        except Exception:
                            pass
                    pending.append(e)
                if not pending:
                    continue
                if fatal:
                    continue
                args, env_add, mtp_on = load_spec(pending[0]["cfg"])
                env = {k: os.environ.get(k, "") for k in BASE_ENV_KEYS}
                env["LD_LIBRARY_PATH"] = "/opt/rocm/core-10.2/lib:/opt/rocm/lib"
                env["HIP_VISIBLE_DEVICES"] = "0,1"
                env.update(env_add)
                cmd = [BIN, "--serve"] + args
                log_path = os.path.join(out_dir, "logs", f"serve_{cid}.err")
                with open(os.path.join(out_dir, "logs", f"serve_{cid}.cmd.json"), "w", encoding="utf-8") as f:
                    json.dump({"cmd": cmd, "env_allowlist": env, "identity": pending[0]["identity"]},
                              f, indent=2, sort_keys=True)
                client = None
                proc_t0 = time.perf_counter()
                try:
                    client = ServeClient(cmd, env, BUILD, log_path)
                    load_obs_s = client.ready_t - proc_t0
                    load_count += 1
                    internal_load = None
                    # stderr is written by engine; parse load line after stop.
                    print(json.dumps({"started_group": cid, "target": pending[0]["cfg"]["target"],
                                      "variant": pending[0]["cfg"]["variant"],
                                      "ready_wall_s": round(load_obs_s, 3),
                                      "requests": len(pending)}), flush=True)
                    for e in pending:
                        # Explicit protocol reset, then a fresh=1 request; both reject state carryover.
                        client.reset()
                        rec = run_case_on_client(client, e["case"], e["cfg"], e["req"],
                                                 e["ids"], {"config_id": cid}, pending[0]["out_dir"] if "out_dir" in pending[0] else out_dir, prompt_cache)
                        rec["cache_key"] = e["cache_key"]
                        rec["profile"] = manifest.get("profile")
                        rec["config_id"] = cid
                        rec["load_observed_wall_s"] = round(load_obs_s, 3)
                        if rec.get("valid"):
                            cpath = os.path.join(out_dir, "cache", e["cache_key"] + ".json")
                            with open(cpath, "w", encoding="utf-8") as f:
                                json.dump(rec, f, indent=2, sort_keys=True)
                                f.write("\n")
                        all_records.append(rec)
                        emit_jsonl_line(run_log, rec)
                        print(json.dumps({k: rec.get(k) for k in
                                          ("id", "config_id", "valid", "invalid_reason", "gen_tokens",
                                           "finished", "internal_prefill_ms", "engine_decode_ms",
                                           "decode_tps", "consumer_ttft_ms", "total_request_ms",
                                           "mtp_accepted", "mtp_drafted", "output_sha256")}), flush=True)
                        if not rec.get("valid"):
                            if rec.get("invalid_reason", "").startswith("ERR") or "engine EOF" in rec.get("invalid_reason", ""):
                                fatal = rec["invalid_reason"]
                                break
                    proc_t1 = time.perf_counter()
                    client.stop()
                    process_wall += time.perf_counter() - proc_t0
                    log_text = pathlib.Path(log_path).read_text(encoding="utf-8", errors="replace")
                    fatal_pat = check_fatal_text(log_text)
                    # Parse internal load duration from engine log.
                    import re
                    ml = re.search(r"Loaded TP=\d+\+EP=\d+ in ([\d.]+)s", log_text)
                    load_s = float(ml.group(1)) if ml else None
                    loads.append({"config_id": cid, "load_s": load_s,
                                  "ready_wall_s": round(load_obs_s, 3),
                                  "requests": len(pending)})
                    # Silent downgrade (e.g. load OOM fallback to chunk128) invalidates the group.
                    downgraded = ("out of memory" in log_text.lower() and "retry" in log_text.lower())
                    if downgraded:
                        for rec in reversed(all_records):
                            if rec.get("config_id") == cid and rec.get("valid") and not rec.get("cached"):
                                rec["valid"] = False
                                rec["invalid_reason"] = "silent_load_downgrade"
                                cpath = os.path.join(out_dir, "cache", rec.get("cache_key", "") + ".json")
                                if rec.get("cache_key") and os.path.exists(cpath):
                                    os.remove(cpath)
                        print(json.dumps({"group_degraded": cid, "reason": "silent_load_downgrade"}), flush=True)
                    if fatal_pat:
                        fatal = f"fatal device/GPU pattern {fatal_pat!r} in {log_path}"
                        print(json.dumps({"FATAL_GPU_ERROR": fatal}), flush=True)
                        break
                except Exception as ex:
                    process_wall += time.perf_counter() - proc_t0
                    if client is not None:
                        client.stop()
                    fatal = f"group {cid} failed: {ex}"
                    print(json.dumps({"group_error": cid, "error": str(ex)}), flush=True)
                    break
        # Rewrite cache-consistent cases.jsonl and summary after possible invalidation
        with open(run_log, "w", encoding="utf-8") as f:
            for r in all_records:
                f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
        suite_elapsed = time.perf_counter() - suite_t0
        summary = summarize(all_records, suite_elapsed, load_count, process_wall, out_dir,
                            manifest, loads)
        summary["loads"] = loads
        summary["fatal"] = fatal
        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
            f.write("\n")
        print(json.dumps({"summary": {k: summary[k] for k in
                                      ("profile", "records_total", "new_runs", "new_valid_runs",
                                       "cached_records", "invalid_runs", "suite_elapsed_s",
                                       "load_count", "load_s_total", "process_wall_s", "fatal")}}), flush=True)
        if fatal:
            raise SystemExit(2)
        return summary
    finally:
        if "prompt_cache" in locals():
            with open(prompt_cache_path, "w", encoding="utf-8") as f:
                json.dump(prompt_cache, f, sort_keys=True)


def fresh_cli_ids(cfg, req, ids, out_dir, label):
    """Run the existing fresh CLI and return its generated token IDs via --ids-out."""
    args, env_add, _ = load_spec(cfg)
    env = {k: os.environ.get(k, "") for k in BASE_ENV_KEYS}
    env["LD_LIBRARY_PATH"] = "/opt/rocm/core-10.2/lib:/opt/rocm/lib"
    env["HIP_VISIBLE_DEVICES"] = "0,1"
    env.update(env_add)
    ids_out = os.path.join(out_dir, f"{label}.ids")
    if os.path.exists(ids_out):
        os.remove(ids_out)
    cmd = [BIN] + args + ["--ids", ",".join(str(x) for x in ids), "--gen", str(req["gen"]),
                          "--temp", str(req.get("temp", 0.0)), "--top-p", str(req.get("top_p", 1.0)),
                          "--min-p", str(req.get("min_p", 0.005)), "--top-k", str(req.get("top_k", 0)),
                          "--seed", str(req.get("seed", 42)), "--ids-out", ids_out]
    t0 = time.perf_counter()
    pr = subprocess.run(cmd, cwd=BUILD, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
    wall = time.perf_counter() - t0
    (pathlib.Path(out_dir) / f"{label}.err").write_bytes(pr.stderr)
    if pr.returncode != 0:
        raise RuntimeError(f"fresh CLI failed rc={pr.returncode} see {label}.err")
    toks = [int(x) for x in pathlib.Path(ids_out).read_text().split()]
    return toks[len(ids):], wall


def verify_isolation(out_dir):
    manifest = build_verify_manifest()
    os.makedirs(out_dir, exist_ok=True)
    # First run manifest through normal runner (all new; no cache reuse for verification).
    shutil.rmtree(os.path.join(out_dir, "cache"), ignore_errors=True)
    summary = run_manifest(manifest, out_dir, resume=False)
    records = [json.loads(x) for x in open(os.path.join(out_dir, "cases.jsonl"), encoding="utf-8") if x.strip()]
    by_id = {r["id"]: r for r in records}
    checks = {}
    # X -> Y -> X: compare r1 vs r2 per prompt/config.
    for group in ("greedy_auto5s", "sampled_off"):
        for label in ("english", "json", "multi_eos"):
            a = by_id[f"{group}_{label}_r1"]; b = by_id[f"{group}_{label}_r2"]
            checks[f"{group}_{label}_XYX_equal"] = (a["valid"] and b["valid"] and a["tokens"] == b["tokens"])
    # MTP burst: auto5s English must have an actual multi-token round (accepted > 0 and gen > rounds emitted).
    r = by_id["greedy_auto5s_english_r1"]
    burst = bool(r["valid"] and r["mtp_accepted"] and r["stats"].get("mtp_steps", 0) and
                 r["gen_tokens"] > r["stats"].get("mtp_steps", 0) + 1)
    checks["actual_mtp_burst"] = burst
    # EOS case: multi_eos should finish stop with fewer than gen tokens.
    eos = by_id["greedy_auto5s_multi_eos_r1"]
    checks["eos_stop"] = bool(eos["valid"] and eos["finished"] == "stop" and eos["gen_tokens"] < 128)
    # Fresh CLI parity on first occurrence of each group/prompt (and X second occurrence).
    trusted = load_trusted_models()
    pcs = {"trusted": trusted, "prompts": {}}
    fresh_dir = os.path.join(out_dir, "fresh_cli")
    os.makedirs(fresh_dir, exist_ok=True)
    for group, variant_cfg, prompts in (
        ("greedy_auto5s", {"target": "stock", "mtp_gguf": STOCK_MTP, "variant": "auto5s",
                           "profile": "C", "lookup": 3}, ("english", "json", "multi_eos")),
        ("sampled_off", {"target": "stock", "variant": "off", "profile": "C"},
         ("english",)),
    ):
        cfg = base_config(**variant_cfg)
        for label in prompts:
            case_id = f"{group}_{label}_r1"
            case = next(c for c in manifest["cases"] if c["id"] == case_id)
            req = dict(case["request"])
            if "prompt_path" in req:
                ids = render_request_ids(req, cfg, pcs)
            else:
                ids = req["ids"]
            fresh_toks, fresh_wall = fresh_cli_ids(cfg, req, ids, fresh_dir, f"{group}_{label}")
            rec = by_id[case_id]
            same = bool(rec["valid"] and rec["tokens"] == fresh_toks)
            checks[f"fresh_cli_{group}_{label}"] = same
            checks[f"fresh_cli_{group}_{label}_tokens"] = {"fresh": len(fresh_toks),
                                                            "serve": len(rec["tokens"]),
                                                            "fresh_wall_s": round(fresh_wall, 3)}
            print(json.dumps({"fresh_check": f"{group}_{label}", "equal": same,
                              "serve_tokens": len(rec["tokens"]), "fresh_tokens": len(fresh_toks),
                              "fresh_wall_s": round(fresh_wall, 3)}), flush=True)
    result = {"checks": checks, "all_pass": all(v for k, v in checks.items() if isinstance(v, bool)),
              "summary": summary}
    with open(os.path.join(out_dir, "verify.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({"verify_all_pass": result["all_pass"], "checks": checks}, indent=2))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="?", choices=("quick", "finalist", "run", "verify"))
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--trust-models", action="store_true")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    if args.trust_models:
        trusted = load_trusted_models()
        for p in (STOCK_MODEL, STOCK_MTP, UNC_MODEL, UNC_V10):
            if os.path.exists(p):
                model_identity(p, trusted, update=True)
        print(json.dumps({"trusted_models": TRUSTED}))
        return
    if not args.command:
        raise SystemExit("command required (quick|finalist|run|verify)")
    if args.command == "quick":
        out = args.out_dir or os.path.join(RESULTS, "quick")
        run_manifest(build_quick_manifest(), out, resume=not args.no_resume)
    elif args.command == "finalist":
        out = args.out_dir or os.path.join(RESULTS, "finalist")
        run_manifest(build_finalist_manifest(), out, resume=not args.no_resume)
    elif args.command == "verify":
        out = args.out_dir or os.path.join(RESULTS, "verify_isolation")
        verify_isolation(out)
    else:
        if not args.manifest:
            raise SystemExit("--manifest required for run")
        manifest = json.load(open(args.manifest, encoding="utf-8"))
        out = args.out_dir or os.path.join(RESULTS, manifest.get("profile", "run"))
        run_manifest(manifest, out, resume=not args.no_resume)


if __name__ == "__main__":
    main()
