#!/usr/bin/env python3
"""Independent NumPy forward of the one-layer native MTP block.

Teacher-forces the target hidden states dumped by STRATA_NC_MTP_DUMP_DIR and computes
one draft step from the GGUF/safetensors weights without calling Strata GPU kernels.
Compares final hidden / intermediate tensors with STRATA_NC_MTP_DUMP_DRAFT_DIR dumps.
"""
import argparse
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import inventory_checkpoints as inv  # noqa: E402

H, L, I, E, K = 3072, 768, 4096, 512, 10
EPS = 1e-5
LUT = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0.0, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def bf16(x):
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    r = ((u >> 16) & 1).astype(np.uint32)
    return (((u + np.uint32(0x7fff) + r) & np.uint32(0xffff0000))).view(np.float32)


def bf16_file(path):
    return (np.frombuffer(pathlib.Path(path).read_bytes(), dtype='<u2').astype(np.uint32) << 16).view('<f4').astype(np.float32)


def rms(x, w):
    x = np.asarray(x, np.float32)
    return bf16(x * (1.0 / math.sqrt(float(np.mean(x * x)) + EPS)) * w.astype(np.float32))


def gelu(x):
    return x


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


class GG:
    def __init__(self, path):
        self.g = inv.open_gguf(path)
        self.path = path
        self.ts = {t['name']: t for t in self.g['tensors']}
        self.f = open(path, 'rb')

    def name(self, suffix):
        for n in self.ts:
            if n.endswith(suffix):
                return n
        raise KeyError(suffix)

    def raw(self, suffix_or_name):
        n = suffix_or_name if suffix_or_name in self.ts else self.name(suffix_or_name)
        t = self.ts[n]
        nb = self.g['size'] - self.g['data_start'] if False else None
        self.f.seek(self.g['data_start'] + t['offset'])
        dt = t['dtype']
        shape = t['shape']
        if dt == 'BF16':
            numel = int(np.prod([s for s in shape if s > 1] or [1]))
            b = np.frombuffer(self.f.read(numel * 2), dtype='<u2')
            return (b.astype(np.uint32) << 16).view('<f4').astype(np.float32).copy()
        if dt == 'F32':
            numel = int(np.prod([s for s in shape if s > 1] or [1]))
            return np.frombuffer(self.f.read(numel * 4), dtype='<f4').astype(np.float32).copy()
        if dt == 'U8':
            numel = 1
            for s in shape:
                numel *= s
            return np.frombuffer(self.f.read(numel), dtype=np.uint8).copy()
        raise ValueError((n, dt))

    def mat(self, suffix, N, Kin):
        a = self.raw(suffix)
        if a.size != N * Kin:
            raise ValueError((suffix, a.shape, N, Kin))
        return a.reshape(N, Kin)

    def vec(self, suffix):
        return self.raw(suffix)


def q8_head_rows(path, tensor, row0, n, Kdim=H):
    """Dequantize GGUF Q8_0 rows, then apply the BF16 RN rounding Strata uses on load."""
    nb = Kdim // 32
    row_bytes = nb * 34
    with open(path, 'rb') as f:
        f.seek(tensor['data_start'] + tensor['off'] + row0 * row_bytes)
        raw = f.read(n * row_bytes)
    u = np.frombuffer(raw, dtype=np.uint8).reshape(n, nb, 34)
    sc = u[:, :, :2].copy().view('<f2').astype(np.float32)
    q = u[:, :, 2:].view(np.int8).astype(np.float32)
    return bf16((q * sc).reshape(n, Kdim))


class Experts:
    """MXFP4_BLK (GGUF type 39) routed experts read from the same GGUF Strata loads.

    Each expert slice is rows contiguous, each row has K/32 blocks of 17 bytes:
    1 UE8M0 scale + 16 packed bytes (low nibbles = cols 0..15, high = cols 16..31).
    """
    def __init__(self, gg):
        self.gg = gg
        self.ts = {t['name']: t for t in gg.g['tensors']}
        self.f = open(gg.path, 'rb')
        self.cache = {}
        self.up = next(t for n, t in self.ts.items() if n.endswith('ffn_up_exps.weight'))
        self.dn = next(t for n, t in self.ts.items() if n.endswith('ffn_down_exps.weight'))

    def _slice(self, t, e, rows, Kdim):
        nb = Kdim // 32
        raw_bytes = rows * nb * 17
        base = self.gg.g['data_start'] + t['offset'] + e * raw_bytes
        self.f.seek(base)
        a = np.frombuffer(self.f.read(raw_bytes), np.uint8).reshape(rows, nb, 17)
        sc = np.exp2(a[:, :, 0].astype(np.float32) - 127.0)
        nib = np.empty((rows, nb, 32), np.uint8)
        nib[:, :, :16] = a[:, :, 1:] & 0x0F
        nib[:, :, 16:] = a[:, :, 1:] >> 4
        vals = LUT[nib.astype(np.int32)].reshape(rows, Kdim)
        return (vals * np.repeat(sc, 32, axis=1)).astype(np.float32)

    def weights(self, e):
        if e in self.cache:
            return self.cache[e]
        w1 = self._slice(self.up, e, I, L)   # [I, L]
        w2 = self._slice(self.dn, e, L, I)   # [L, I]
        self.cache[e] = (w1, w2)
        return w1, w2


class MTP:
    def __init__(self, g, exps):
        self.g = g
        self.exps = exps
        self.enorm = g.vec('.nextn.enorm.weight')
        self.hnorm = g.vec('.nextn.hnorm.weight')
        self.eh = g.mat('.nextn.eh_proj.weight', H, 2 * H)
        self.attn_norm = g.mat('.attn_norm.weight', H, 1).reshape(H)
        self.ffn_norm = g.mat('.ffn_norm.weight', H, 1).reshape(H)
        self.shortcut_norm = g.mat('.ffn_pre_exp_norm.weight', H, 1).reshape(H)
        self.final_norm = g.mat('.nextn.shared_head_norm.weight', H, 1).reshape(H)
        self.wq = g.mat('.attn_q.weight', 16 * 256, H)
        self.wk = g.mat('.attn_k.weight', 256, H)
        self.wv = g.mat('.attn_v.weight', 256, H)
        self.wo = g.mat('.attn_output.weight', H, 16 * 256)
        self.gate = g.mat('.ffn_gate_inp.weight', E, H)
        self.bias = g.vec('.exp_probs_b.bias')
        self.latent_down = g.mat('.ffn_latent_down.weight', L, H)
        self.latent_norm = g.vec('.ffn_routed_norm.weight')
        self.latent_up = g.mat('.ffn_latent_up.weight', H, L)
        self.sh1 = g.mat('.ffn_up_shexp.weight', I, H)
        self.sh2 = g.mat('.ffn_down_shexp.weight', H, I)
        self.fuse = g.mat('.nextn.fuse.weight', H, 3 * H)

    def pre_x(self, tok_emb_bf16, h):
        e = rms(tok_emb_bf16, self.enorm)
        hn = rms(h.astype(np.float32), self.hnorm)
        cat = np.concatenate([e, hn]).astype(np.float32)
        x = bf16(cat @ self.eh.T)
        return x, e, hn, cat

    def kv(self, attn_in):
        q = bf16(attn_in @ self.wq.T)
        k = bf16(attn_in @ self.wk.T)
        v = bf16(attn_in @ self.wv.T)
        return q, k, v

    def step(self, tok_emb, h, Kcache, Vcache, pos):
        x, en, hn, cat = self.pre_x(tok_emb, h)
        a = rms(x, self.attn_norm)
        q, k, v = self.kv(a)
        # causal dense MTP attention over positions 0..pos; caller's cache arrays are [capacity,256]
        Kcache[pos] = k
        Vcache[pos] = v
        keys = Kcache[:pos + 1]
        vals = Vcache[:pos + 1]
        qh = q.astype(np.float32).reshape(16, 256)
        scores = (qh @ keys.T) * 0.0625
        scores = scores - scores.max(axis=1, keepdims=True)
        p = np.exp(scores)
        p /= p.sum(axis=1, keepdims=True)
        attn = (p @ vals).reshape(-1)
        aout = bf16(attn)
        mix = bf16(aout @ self.wo.T)
        res = bf16(x + mix)
        fn = rms(res, self.ffn_norm)
        # shared expert
        sh_inter = bf16(fn @ self.sh1.T)
        c = bf16(16.0 * np.tanh(sh_inter * (1.0 / 16.0)))
        sq = bf16(np.where(c > 0, c * c, 0.0))
        sh_out = bf16(sq @ self.sh2.T)
        # routed experts on shortcut norm(x)
        sc = rms(x, self.shortcut_norm)
        logits = sc @ self.gate.T
        scores = sigmoid(logits)
        keys_r = bf16(scores + self.bias) if False else (scores + self.bias)
        idx = np.argsort(-keys_r, kind='stable')[:K]
        wts = scores[idx]
        # Base GGUF nemochonk.expert_weights_scale = 3.16; Krater applies the same
        # g.routed_scale to trunk MoE and the MTP layer (session_forward.cpp:286).
        wts = (wts / wts.sum() * 3.16).astype(np.float32)
        latent_in = rms(x, self.shortcut_norm)
        latent_in = bf16(latent_in @ self.latent_down.T)
        lat_acc = np.zeros(L, np.float32)
        for e, w in zip(idx, wts):
            w1, w2 = self.exps.weights(int(e))
            # w1: [I,L] but safetensors might be [L,I]? check using dimensions from rows
            if w1.shape == (I, L):
                hid = latent_in @ w1.T
                cc = bf16(16.0 * np.tanh(hid * (1.0 / 16.0)))
                sqe = bf16(np.where(cc > 0, cc * cc, 0.0))
                out = sqe @ w2.T if w2.shape[0] == L else sqe @ w2
            else:
                raise ValueError(('expert shape', w1.shape, w2.shape))
            lat_acc += np.asarray(out, np.float32) * w
        lat_norm = bf16(lat_acc * (1.0 / math.sqrt(float(np.mean(lat_acc * lat_acc)) + EPS)) * self.latent_norm.astype(np.float32))
        routed = bf16(lat_norm @ self.latent_up.T)
        ffn = bf16(routed + sh_out)
        res2 = bf16(res + ffn)
        out_h = rms(res2, self.final_norm)
        dbg = dict(e=en, hn=hn, cat=cat, x=x, attn_in=a, q=q, k=k, v=v, mixer=mix, res=res,
                   ffn_in=fn, sh_inter=sq, sh_out=sh_out, latent_in=latent_in,
                   lat_acc=lat_acc, routed=routed, ffn=ffn, res2=res2, final_h=out_h,
                   topk_ids=idx, topk_wts=wts)
        return out_h, dbg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--mtp-gguf', required=True)
    ap.add_argument('--experts', required=True)
    ap.add_argument('--dump-dir', required=True)
    ap.add_argument('--draft-dir', required=True)
    ap.add_argument('--tokens-file', required=True)
    ap.add_argument('--pos', type=int, default=2)
    ap.add_argument('--depth', type=int, default=1)
    ap.add_argument('--out', required=True)
    ap.add_argument('--with-head', action='store_true')
    ap.add_argument('--eagle3', action='store_true')
    a = ap.parse_args()
    toks = [int(x) for x in pathlib.Path(a.tokens_file).read_text().split()]
    dump = pathlib.Path(a.dump_dir)
    ddir = pathlib.Path(a.draft_dir)
    g = GG(a.mtp_gguf)
    exps = Experts(g)
    mtp = MTP(g, exps)

    # Base GGUF embedding row (Q8_0) dequantized+BF16-rounded like stage_token_embeddings.
    shards = []
    base_dir = pathlib.Path(a.model)
    import hashlib
    for p in sorted(base_dir.glob('*.gguf')):
        gg = inv.open_gguf(str(p))
        shards.append((str(p), gg))
    def base_tensor(name):
        for p, gg in shards:
            for t in gg['tensors']:
                if t['name'] == name:
                    return p, gg, t
        raise KeyError(name)
    ep, egg, et = base_tensor('token_embd.weight')
    def emb(tok):
        arr = q8_head_rows(ep, {'data_start': egg['data_start'], 'off': et['offset']}, tok, 1, H)
        return arr[0]

    # Target final hidden dumps are p000... from probe loop (p=position after token p).
    fused_cache = {}
    fuse_cmp = {}
    def th(p):
        fh = bf16_file(dump / f'p{p:03d}_final_h.bin')
        if not a.eagle3:
            return fh
        if p in fused_cache:
            return fused_cache[p]
        taps = bf16_file(dump / f'p{p:03d}_taps.bin')
        got = bf16(fh + mtp.fuse @ taps)
        fp = dump / f'p{p:03d}_fused_h.bin'
        if fp.exists():
            ref = bf16_file(fp)
            d = np.abs(got - ref)
            fuse_cmp[str(p)] = {'max_abs': float(d.max()), 'mean_abs': float(d.mean()),
                                'cos': float(np.dot(got, ref) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-30))}
        fused_cache[p] = got
        return got

    # Build MTP KV history for positions 0..pos-2 (entry i reads token i+1 and target h_i).
    Kc = np.zeros((len(toks) + a.depth + 2, 256), np.float32)
    Vc = np.zeros_like(Kc)
    hist = []
    for i in range(max(0, a.pos - 1)):
        e = emb(toks[i + 1])
        x, *_ = mtp.pre_x(e, th(i))
        aa = rms(x, mtp.attn_norm)
        _, k, v = mtp.kv(aa)
        Kc[i] = k
        Vc[i] = v
        hist.append({'pos': i, 'k_norm': float(np.linalg.norm(k)), 'v_norm': float(np.linalg.norm(v))})

    p = a.pos
    tok = toks[p]
    h_in = th(p - 1)
    preds = []
    dbg = None
    for j in range(a.depth):
        e = emb(tok)
        out_h, dbg = mtp.step(e, h_in, Kc, Vc, p - 1 + j)
        # HEAD prediction needs LM head; report top1 only if requested below.
        preds.append({'depth': j + 1, 'final_h_norm': float(np.linalg.norm(out_h)), 'topk_ids': [int(x) for x in dbg['topk_ids']], 'topk_wts': [float(x) for x in dbg['topk_wts']]})
        # Need next token for recursive draft; without head cannot recurse unless depth=1.
        tok = -1
        h_in = out_h
        if j + 1 < a.depth:
            raise SystemExit('depth>1 requires head greedy; run depth=1 or extend')
    report = {'pos': p, 'depth': a.depth, 'eagle3': a.eagle3, 'token_in': [int(x) for x in toks[p:p+a.depth]], 'history': hist, 'preds': preds}
    if a.eagle3:
        report['fuse_compare'] = fuse_cmp
    # Compare with Strata dumped draft buffers.
    def dump_arr(name, n=None, bf=True):
        return bf16_file(ddir / name)[:n] if bf else np.frombuffer((ddir / name).read_bytes(), dtype='<f4')[:n]
    comps = {
        'draft_concat.bin': (dbg['cat'], None, 'bf'),
        'draft_x.bin': (dbg['x'], H, 'bf'),
        'draft_shortcut.bin': (rms(dbg['x'], mtp.shortcut_norm), H, 'bf'),
        'draft_attn_norm_in.bin': (dbg['attn_in'], H, 'bf'),
        'draft_mixer_out.bin': (dbg['mixer'], H, 'bf'),
        'draft_res.bin': (dbg['res'], H, 'bf'),
        'draft_ffn_norm_in.bin': (dbg['ffn_in'], H, 'bf'),
        'draft_shared_inter.bin': (dbg['sh_inter'], I // 2, 'bf'),
        'draft_routed_out.bin': (dbg['routed'], H, 'bf'),
        'draft_latent_accum.bin': (dbg['lat_acc'], L, 'f32'),
        'draft_final_h.bin': (dbg['final_h'], H, 'bf'),
    }
    cmp_out = {}
    for fn, (ref, n, typ) in comps.items():
        f = ddir / fn
        if not f.exists():
            cmp_out[fn] = {'missing': True}
            continue
        got = dump_arr(fn, n, typ == 'bf')
        ref = np.asarray(ref, np.float32).reshape(-1)
        m = min(len(ref), len(got))
        d = np.abs(ref[:m] - got[:m])
        cos = float(np.dot(ref[:m], got[:m]) / (np.linalg.norm(ref[:m]) * np.linalg.norm(got[:m]) + 1e-30))
        cmp_out[fn] = {'n': m, 'max_abs': float(d.max()), 'mean_abs': float(d.mean()), 'cos': cos,
                       'ref_norm': float(np.linalg.norm(ref[:m])), 'got_norm': float(np.linalg.norm(got[:m])),
                       'first_ref': [float(x) for x in ref[:4]], 'first_got': [float(x) for x in got[:4]]}
    report['compare'] = cmp_out
    # Strata topk ids/wts dumps
    for nm, dt in [('draft_topk_ids.bin', '<i4'), ('draft_topk_wts.bin', '<f4')]:
        f = ddir / nm
        if f.exists():
            report[nm] = np.frombuffer(f.read_bytes(), dtype=dt)[:K].tolist()
    report['ind_topk_ids'] = [int(x) for x in dbg['topk_ids']]
    report['ind_topk_wts'] = [float(x) for x in dbg['topk_wts']]

    if a.with_head:
        # Base LM head is Q8_0; evaluate chunks and top-k. This is the original-head reference,
        # closer to EAGLE training than Strata's additional dense Q4/S8_K quantization.
        hp, hg, ht = base_tensor('output.weight')
        row_bytes = (H // 32) * 34
        stride = 16384
        logits = np.zeros(262144, np.float32)
        fin = dbg['final_h'].astype(np.float32)
        with open(hp, 'rb') as hf:
            for r0 in range(0, 262144, stride):
                nr = min(stride, 262144 - r0)
                hf.seek(hg['data_start'] + ht['offset'] + r0 * row_bytes)
                raw = hf.read(nr * row_bytes)
                u = np.frombuffer(raw, np.uint8).reshape(nr, H // 32, 34)
                sc = u[:, :, :2].copy().view('<f2').astype(np.float32)
                qv = u[:, :, 2:].view(np.int8).astype(np.float32)
                w = bf16((qv * sc).reshape(nr, H))
                logits[r0:r0+nr] = w @ fin
        top = np.argsort(-logits, kind='stable')[:10]
        report['head_top10'] = [int(x) for x in top]
        report['head_top10_logits'] = [float(logits[x]) for x in top]
        report['head_margin'] = float(logits[top[0]] - logits[top[1]])

    pathlib.Path(a.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ('history',)}, indent=2)[:12000])


if __name__ == '__main__':
    main()
