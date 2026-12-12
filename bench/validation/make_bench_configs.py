#!/usr/bin/env python3
"""Generate benchmark configs for the three forks (baseline / modified / Jordan), Q8 + BF16, 512K and 1M.
All logs/profiles redirect into the dev workspace; production install and Jordan data are read-only."""
import json, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
INSTALL = pathlib.Path("/home/decode/AI/strata-rdna3")
JORDAN = pathlib.Path("/home/decode/AI/strata-jordan/strata-qwen4")
JDATA = pathlib.Path("/home/decode/AI/strata-jordan/strata-qwen4-data")
MODELS = pathlib.Path("/home/decode/AI/models/Qwen4-35B-A3B-abliterated/UD-Q8_K_XL")
SHARD1 = str(MODELS / "Qwen4-35B-A3B-abliterated-UD-Q8_K_XL-00001-of-00002.gguf")
SHARD2 = str(MODELS / "Qwen4-35B-A3B-abliterated-UD-Q8_K_XL-00002-of-00002.gguf")
CFG = ROOT / "data/configs"
CFG.mkdir(parents=True, exist_ok=True)

def setflag(a, flag, val):
    if flag in a: a[a.index(flag)+1] = str(val)
    else: a.extend([flag, str(val)])

def delflag(a, flag):
    if flag in a:
        i = a.index(flag); del a[i:i+2]

def base_serve(name, exe, cwd, pack, native, tokenizer, drafting):
    c = {
        "exe": str(exe), "cwd": str(cwd), "args": [], "tokenizer": str(tokenizer),
        "model_name": "qwen4-35b-a3b", "log": str(ROOT/"logs"/f"{name}.engine.log"),
        "lib_dirs": ["/opt/rocm/lib"], "port": 8099, "host": "127.0.0.1",
        "api_key": "dev-test-key", "gpu": [0,1], "gpus_asked": True, "backend": "hip",
        "open_browser": False, "drafting": drafting,
    }
    return c

def common_args(c, maxctx, kvres=65536):
    a = c["args"]
    a.extend(["--expert-cache","auto","--kv","int8","--kv-resident",str(kvres),
              "--max-context",str(maxctx),"--vram-reserve-mib","1024",
              "--conversation-cache-mib","2048","--conversation-cache-slots","2",
              "--conversation-cache-min-tokens","2000","--conversation-cache-min-free-mib","2048",
              "--prompt-cache-spread","--ple-io","direct",
              "--mmap-experts","--resident-budget-gib","32"])
    # budget 32G keeps ~32/34G of experts in RAM (fast prefill) and leaves room for the 1M KV host copy
    return a

# ---- baseline (original Strata-rdna3, install build, read-only) : TP2 + DFlash2 ----
def baseline(name, maxctx):
    c = base_serve(name, INSTALL/"build/strata", INSTALL/"src",
                   INSTALL/"data/packs/UD-Q8-TP", INSTALL/"data/models/qwen4-q8-trunk40-dense-q8.gguf",
                   INSTALL/"data/packs/UD-Q8-TP/tokenizer", "dflash2")
    a = common_args(c, maxctx)
    a.extend(["--pack",str(INSTALL/"data/packs/UD-Q8-TP"),
              "--native",str(INSTALL/"data/models/qwen4-q8-trunk40-dense-q8.gguf"),
              "--native-dense-gguf",str(INSTALL/"data/models/qwen4-q8-trunk40-dense-q8.gguf"),
              "--ple-gguf",SHARD2,
              "--tensor-parallel","2","--prefill","16384","--spec","8","--draft-conf","0.35",
              "--draft","dflash2","--draft-model",str(INSTALL/"data/dflash2/qwen4-dflash2-q8_0.pack"),
              "--draft-fallback","none","--mtp-draft-vocab",str(INSTALL/"data/dflash2/draft_vocab_full.bin"),
              "--expert-profile",str(ROOT/"data/qwen4-expert-profile.bin"),
              "--expert-profile-save",str(ROOT/"data/bench-profiles"/f"{name}.bin")])
    c["layer_split"] = "20"
    c["env"] = {"STRATA_NO_ARENA_THP":"1","GPU_MAX_HW_QUEUES":"8","STRATA_REFILL_SDMA":"0"}
    c["dflash2"] = {"pack":str(INSTALL/"data/dflash2/qwen4-dflash2-q8_0.pack"),"family":"qwen4","tap":"block-input"}
    (CFG/f"{name}.json").write_text(json.dumps(c, indent=1))

# ---- modified Q8 (dev build) : TP2 + DFlash2 ----
def mod_q8(name, maxctx):
    c = base_serve(name, ROOT/"build/strata", ROOT/"src",
                   ROOT/"data/packs/UD-Q8-TP", ROOT/"data/models/qwen4-q8-trunk40-dense-q8.gguf",
                   ROOT/"data/packs/UD-Q8-TP/tokenizer", "dflash2")
    a = common_args(c, maxctx)
    a.extend(["--pack",str(ROOT/"data/packs/UD-Q8-TP"),
              "--native",str(ROOT/"data/models/qwen4-q8-trunk40-dense-q8.gguf"),
              "--native-dense-gguf",str(ROOT/"data/models/qwen4-q8-trunk40-dense-q8.gguf"),
              "--ple-gguf",SHARD2,
              "--tensor-parallel","2","--prefill","16384","--spec","8","--draft-conf","0.35",
              "--draft","dflash2","--draft-model",str(ROOT/"data/dflash2/qwen4-dflash2-q8_0.pack"),
              "--draft-fallback","none","--mtp-draft-vocab",str(ROOT/"data/dflash2/draft_vocab_full.bin"),
              "--expert-profile",str(ROOT/"data/qwen4-expert-profile.bin"),
              "--expert-profile-save",str(ROOT/"data/bench-profiles"/f"{name}.bin")])
    c["layer_split"] = "20"
    c["env"] = {"STRATA_NO_ARENA_THP":"1","GPU_MAX_HW_QUEUES":"8","STRATA_REFILL_SDMA":"0"}
    c["dflash2"] = {"pack":str(ROOT/"data/dflash2/qwen4-dflash2-q8_0.pack"),"family":"qwen4","tap":"block-input"}
    (CFG/f"{name}.json").write_text(json.dumps(c, indent=1))

# ---- modified BF16 (dev build) : TP2 + DFlash2, native BF16 dense ----
def mod_bf16(name, maxctx):
    c = base_serve(name, ROOT/"build/strata", ROOT/"src",
                   ROOT/"data/packs/Q8X-BF16", ROOT/"data/models/qwen4-bf16-trunk40-noexperts.gguf",
                   ROOT/"data/packs/Q8X-BF16/tokenizer", "dflash2")
    a = common_args(c, maxctx)
    a.extend(["--pack",str(ROOT/"data/packs/Q8X-BF16"),
              "--native",str(ROOT/"data/models/qwen4-bf16-trunk40-noexperts.gguf"),
              "--native-dense-gguf",str(ROOT/"data/models/qwen4-bf16-trunk40-noexperts.gguf"),
              "--ple-gguf",SHARD2,
              "--tensor-parallel","2","--prefill","16384","--spec","8","--draft-conf","0.35",
              "--draft","dflash2","--draft-model",str(ROOT/"data/dflash2/qwen4-dflash2-q8_0.pack"),
              "--draft-fallback","none","--mtp-draft-vocab",str(ROOT/"data/dflash2/draft_vocab_full.bin"),
              "--expert-profile",str(ROOT/"data/qwen4-expert-profile.bin"),
              "--expert-profile-save",str(ROOT/"data/bench-profiles"/f"{name}.bin")])
    c["layer_split"] = "20"
    c["env"] = {"STRATA_NO_ARENA_THP":"1","GPU_MAX_HW_QUEUES":"8","STRATA_REFILL_SDMA":"0"}
    c["dflash2"] = {"pack":str(ROOT/"data/dflash2/qwen4-dflash2-q8_0.pack"),"family":"qwen4","tap":"block-input"}
    (CFG/f"{name}.json").write_text(json.dumps(c, indent=1))

# ---- modified F16 (dev build) : TP2 + DFlash2, native F16 dense (F16 pack arena; BF16 trunk for embd/head/norms) ----
def mod_f16(name, maxctx):
    c = base_serve(name, ROOT/"build/strata", ROOT/"src",
                   ROOT/"data/packs/Q8X-F16", ROOT/"data/models/qwen4-bf16-trunk40-noexperts.gguf",
                   ROOT/"data/packs/Q8X-F16/tokenizer", "dflash2")
    a = common_args(c, maxctx)
    a.extend(["--pack",str(ROOT/"data/packs/Q8X-F16"),
              "--native",str(ROOT/"data/models/qwen4-bf16-trunk40-noexperts.gguf"),
              "--native-dense-gguf",str(ROOT/"data/models/qwen4-bf16-trunk40-noexperts.gguf"),
              "--ple-gguf",SHARD2,
              "--tensor-parallel","2","--prefill","16384","--spec","8","--draft-conf","0.35",
              "--draft","dflash2","--draft-model",str(ROOT/"data/dflash2/qwen4-dflash2-q8_0.pack"),
              "--draft-fallback","none","--mtp-draft-vocab",str(ROOT/"data/dflash2/draft_vocab_full.bin"),
              "--expert-profile",str(ROOT/"data/qwen4-expert-profile.bin"),
              "--expert-profile-save",str(ROOT/"data/bench-profiles"/f"{name}.bin")])
    c["layer_split"] = "20"
    c["env"] = {"STRATA_NO_ARENA_THP":"1","GPU_MAX_HW_QUEUES":"8","STRATA_REFILL_SDMA":"0"}
    c["dflash2"] = {"pack":str(ROOT/"data/dflash2/qwen4-dflash2-q8_0.pack"),"family":"qwen4","tap":"block-input"}
    (CFG/f"{name}.json").write_text(json.dumps(c, indent=1))

# ---- Jordan Strata-Qwen4 (UD-Q8_K_XL) : MTP spec3 + layer-split auto (its optimal dual config) ----
def jordan(name, maxctx):
    src = json.loads((JDATA/"configs/qwen4-q8-dual.json").read_text())
    src["log"] = str(ROOT/"logs"/f"{name}.engine.log")
    src["port"] = 8099; src["host"] = "127.0.0.1"; src["api_key"] = "dev-test-key"
    a = src["args"]
    setflag(a, "--max-context", maxctx)
    setflag(a, "--expert-profile-save", str(ROOT/"data/bench-profiles"/f"{name}.bin"))
    setflag(a, "--conversation-cache-mib", 2048)
    setflag(a, "--conversation-cache-min-free-mib", 2048)
    setflag(a, "--resident-budget-gib", 32)   # Jordan default budget 32 (most experts in RAM)
    setflag(a, "--ple-io", "direct")
    (CFG/f"{name}.json").write_text(json.dumps(src, indent=1))

(ROOT/"data/bench-profiles").mkdir(parents=True, exist_ok=True)
for ctx, tag in [(524288,"512k"),(1048576,"1m")]:
    baseline(f"bench-baseline-q8-{tag}", ctx)
    mod_q8(f"bench-mod-q8-{tag}", ctx)
    mod_bf16(f"bench-mod-bf16-{tag}", ctx)
    mod_f16(f"bench-mod-f16-{tag}", ctx)
    jordan(f"bench-jordan-{tag}", ctx)
print("wrote configs:", sorted(p.name for p in CFG.glob("bench-*.json")))