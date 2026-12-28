#!/usr/bin/env python3
"""Run our CLI on Krater's six write fixtures and its ~25K random-code read fixture."""
import json, os, random, re, subprocess, sys, time
from pathlib import Path

ROOT = Path('/home/decode/AI/strata-rdna3')
BUILD = ROOT / 'build-nemochonk-phase-compact'
PROBE = BUILD / 'results-opt/phase4/krater_probe'
BIN = BUILD / 'strata-nemochonk-pr'
MODEL = '/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE'
PROFILE = ROOT / 'src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed'
CODE = (PROBE / 'dflash2_vocab_map.hpp').read_text(encoding='utf-8')[:4500]
TASKS = [
    ("reasoning 1", "Our REST API sometimes returns duplicate orders when a client retries a POST. Explain the likely causes and design a fix with idempotency keys, including the database schema.", True),
    ("reasoning 2", "A Python asyncio worker pool hangs on shutdown about once in 50 runs. List the probable reasons in order of likelihood and show a corrected implementation.", True),
    ("new code", "Write a complete C++20 thread pool with futures, work stealing and graceful shutdown. Code only.", False),
    ("edit a file", "Rename the main class in this file to DraftVocabMap and return the complete file, nothing else.\n```cpp\n" + CODE + "\n```", False),
    ("json", "Generate 25 fictional customers as a JSON array with id, name, address (street, zip, city) and orders (item, quantity, price). JSON only.", False),
    ("prose", "Write a factual essay about the history of the printing press.", False),
]

def env(write=True):
    e = os.environ.copy()
    e.update({
        'LD_LIBRARY_PATH': '/opt/rocm/core-10.2/lib:/opt/rocm/lib',
        'HIP_VISIBLE_DEVICES': '0,1', 'GPU_MAX_HW_QUEUES': '8', 'STRATA_NO_ARENA_THP': '1',
        'STRATA_NC_DENSE_Q8': '1', 'STRATA_NC_DENSE_Q4': '1', 'STRATA_NC_PROGRESS': '0',
        'STRATA_NC_ENABLE_SPILL_STATS': '0', 'STRATA_NC_Q4_WMMA_DECODE': '0',
        'STRATA_NC_TP_PHASE_RESIDENT': '0',
    })
    if write:
        e.update({'STRATA_NC_TP_SPILL': '0', 'STRATA_NC_TP_SPILL_STAGE': '20'})
    else:
        e.update({'STRATA_NC_TP_SPILL': '16', 'STRATA_NC_TP_SPILL_STAGE': '10',
                  'STRATA_NC_SPILL_DECODE_RING': '1'})
    return e

def run(tag, prompt, gen, ctx, chunk, write, temp, top_p):
    args = [str(BIN), '--model', MODEL, '--chat', prompt, '--gen', str(gen),
            '--gpus', '2', '--tp', '2', '--ctx', str(ctx), '--chunk', str(chunk),
            '--mtp', '0', '--cuda-graph', '0', '--cpu-threads', '32',
            '--reasoning', 'low', '--temp', str(temp), '--top-p', str(top_p), '--kv', 'bf16']
    if not write:
        args += ['--expert-profile', PROFILE]
    t0 = time.perf_counter()
    p = subprocess.run(args, env=env(write), capture_output=True, text=True, timeout=300)
    wall = time.perf_counter() - t0
    (PROBE / f'{tag}.out').write_text(p.stdout, encoding='utf-8', errors='replace')
    (PROBE / f'{tag}.err').write_text(p.stderr, encoding='utf-8', errors='replace')
    line = ''
    for l in p.stderr.splitlines():
        if l.startswith('[nc] pp:'):
            line = l
    m_pp = re.search(r'pp: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\)', line)
    m_tg = re.search(r'tg: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\)', line)
    return {'tag': tag, 'rc': p.returncode, 'wall_s': round(wall, 3), 'line': line,
            'prompt_tok': int(m_pp.group(1)) if m_pp else None,
            'pp_s': float(m_pp.group(2)) if m_pp else None,
            'pp_tps': float(m_pp.group(3)) if m_pp else None,
            'gen_tok': int(m_tg.group(1)) if m_tg else None,
            'tg_s': float(m_tg.group(2)) if m_tg else None,
            'tg_tps': float(m_tg.group(3)) if m_tg else None}

out = []
random.seed(4242)
what = sys.argv[1] if len(sys.argv) > 1 else 'all'
if what in ('all', 'write'):
    for name, prompt, thinking in TASKS:
        tag = 'write_' + re.sub(r'[^a-z0-9]+', '_', name)
        full = prompt if name == 'edit a file' else f"{prompt}\n(run {random.random()})"
        r = run(tag, full, 400, 8192, 192, True, 1.0, 0.95)
        out.append({'kind': 'write', 'task': name, **r})
        print(json.dumps({'kind': 'write', 'task': name, **r}), flush=True)
if what in ('all', 'read'):
    src_files = ['session_engine.cpp', 'batch_round.cpp', 'protocol.cpp']
    source = ''.join((PROBE / f).read_text(encoding='utf-8') for f in src_files) * 6
    read = 25000
    half, code = int(read * 1.9), random.randint(10000, 99999)
    prompt = (f"Run {random.random()}.\n{source[:half]}\n// The storage code of Hamburg is {code}.\n{source[half:2 * half]}\n\nWhat is the storage code of Hamburg? Answer with the number only.")
    r = run('read_25k', prompt, 500, 32768, 512, False, 1.0, 0.95)
    found = str(code) in (PROBE / 'read_25k.out').read_text(encoding='utf-8', errors='replace')
    r.update({'code': code, 'found': found})
    out.append({'kind': 'read', 'task': '25k retrieval', **r})
    print(json.dumps({'kind': 'read', 'task': '25k retrieval', **r}), flush=True)
(PROBE / f'phase4_results_{what}.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
