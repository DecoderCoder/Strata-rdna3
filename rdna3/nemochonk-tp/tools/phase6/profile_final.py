#!/usr/bin/env python3
"""Bounded rocprofv3 kernel+copy trace for frozen Hamburg prefill (Phase 6)."""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import krater_local_probe as probe
from krater_fixtures import load_fixtures

def sha(p: Path):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1<<20), b''): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--bin', type=Path, required=True)
    ap.add_argument('--env', action='append', default=[])
    ap.add_argument('--out-dir', type=Path, default=probe.BUILD/'results-opt/phase6/profiles')
    ap.add_argument('--timeout', type=float, default=600.0)
    a=ap.parse_args()
    cfg=dict(probe.READ_CONFIGS['fastest'])
    exe=a.bin.resolve(strict=True)
    run=a.out_dir/a.tag; run.mkdir(parents=True, exist_ok=True)
    prompt=load_fixtures()['read']['prompt']
    cmd=[str(exe),'--model',str(probe.MODEL),'--gen','2','--gpus','2','--tp','2',
         '--ctx',str(cfg['ctx']),'--chunk',str(cfg['chunk']),'--mtp','0','--cuda-graph','0',
         '--cpu-threads','32','--reasoning','low','--temp','0','--top-p','1.0','--kv','bf16',
         '--expert-profile',str(probe.PROFILE),'--chat',prompt]
    env=probe.selected_env(cfg,None,1)
    # selected_env strips STRATA_NC_* from the parent; apply explicit overrides last.
    for item in a.env:
        k,v=item.split('=',1); env[k]=v
    meta={'tag':a.tag,'config':cfg,'binary':str(exe),'binary_sha256':sha(exe),
          'env':{k:v for k,v in env.items() if k.startswith(('STRATA_NC_','HIP_VISIBLE','GPU_MAX','LD_LIBRARY'))}}
    (run/'command.json').write_text(json.dumps(meta,indent=2)+'\n')
    rp=['/opt/rocm/bin/rocprofv3','--kernel-trace','--memory-copy-trace','--output-format','csv',
        '--output-directory',str(run),'-o','trace','--',*cmd]
    with (run/'run.out').open('wb') as fo, (run/'run.err').open('wb') as fe:
        try:
            rc=subprocess.run(rp,env=env,stdout=fo,stderr=fe,timeout=a.timeout).returncode
        except subprocess.TimeoutExpired:
            rc=124
    print(f'rc={rc} dir={run}')
    return 0 if rc==0 else 1
if __name__=='__main__':
    raise SystemExit(main())
