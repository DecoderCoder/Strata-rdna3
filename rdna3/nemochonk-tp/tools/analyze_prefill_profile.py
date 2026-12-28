#!/usr/bin/env python3
"""Summarize a rocprofv3 kernel/copy trace for one or more prefill forwards."""
import argparse, csv, json, re
from collections import defaultdict

def short(name):
    s = name
    for p in ("void strata::nemochonk::s8k::", "void strata::nemochonk::", "strata::nemochonk::", "void "):
        if s.startswith(p):
            s = s[len(p):]
            break
    s = s.split("(")[0]
    # keep template arguments but canonicalize const/unsigned
    s = s.replace("__hip_bfloat16", "bf16").replace("unsigned char", "u8").replace("signed char", "i8")
    return s

def category(n):
    if "k_q4_prefill_wmma_lds" in n or "k_q4_prefill_wmma_v2" in n: return "dense_q4_wmma"
    if "k_mxfp4_w2_wmma_col" in n: return "expert_w2_wmma"
    if "k_q4_gemv" in n: return "dense_q4_gemv"
    if "k_s8k_pp" in n or "k_s8k_gemv" in n or "k_s8k_act_prep" in n or "k_s8k_pp_xq" in n: return "dense_s8k"
    if "k_quant_bf16_to_q4" in n or "k_quant_bf16_to_s8k" in n: return "load_quant"
    if "k_moe_plan_" in n: return "routing_plan"
    if "k_mxfp4_w2_partial_reduce" in n: return "expert_w2_reduce"
    if "k_mxfp4_fp16_tile128" in n:
        return "expert_w1_wmma" if "<true," in n else "expert_w2_wmma"
    if "k_mxfp4_fp16_w1_tile64" in n: return "expert_w1_wmma"
    if "k_mxfp4_fp16_w2_tile64" in n: return "expert_w2_wmma"
    if "k_mxfp4_w2_wmma_warp_private" in n or "k_mxfp4_w2_wmma_sliced" in n: return "expert_w2_wmma"
    if "k_mxfp4_wmma_grouped" in n:
        return "expert_w1_wmma" if "<1, true>" in n or "<4, true>" in n or "<8, true>" in n else "expert_w2_wmma"
    if "k_mxfp4" in n: return "expert_other"
    if "k_mqa_" in n: return "attention"
    if "k_dsa_indexer" in n or "k_dsa_idx" in n: return "sparse_indexer"
    if "k_dsa_radix_topk" in n or "k_dsa_topk" in n: return "sparse_index_topk"
    if "k_dsa_sort_topk" in n: return "sparse_index_sort"
    if "k_dsa_" in n: return "sparse_index_other"
    if "kv_cache" in n or "idx_" in n: return "kv_index"
    if "gdp_" in n: return "gdp"
    if "wide_read_rmsnorm" in n or "wide_write" in n or "rmsnorm_tmpl" in n or "layernorm" in n: return "norm_wide"
    if "clamped_relu2" in n: return "relu2"
    if "ar_add" in n or "ar_" in n: return "allreduce_kernel"
    if "router_topk" in n: return "router"
    if n.startswith("Cijk_") or "hipblas" in n.lower() or "rocblas" in n.lower(): return "dense_bf16_hipblas"
    if "split_" in n or "add_bf16" in n or "cast" in n or "argmax" in n or "embed" in n or "sigmoid" in n or "softplus" in n or "silu" in n or "conv" in n: return "elementwise_misc"
    if "rocclr" in n: return "runtime_memop"
    return "other"

def merge_stats(intervals, lo, hi):
    clipped = sorted((max(s, lo), min(e, hi)) for s, e in intervals if min(e, hi) > max(s, lo))
    merged = []
    raw = sum(e-s for s,e in clipped)
    for s,e in clipped:
        if not merged or s > merged[-1][1]: merged.append([s,e])
        elif e > merged[-1][1]: merged[-1][1] = e
    union = sum(e-s for s,e in merged)
    gaps=[]; cur=lo
    for s,e in merged:
        if s>cur: gaps.append((cur,s))
        cur=max(cur,e)
    if cur<hi: gaps.append((cur,hi))
    return {"window_ms":(hi-lo)/1e6,"union_busy_ms":union/1e6,"raw_kernel_sum_ms":raw/1e6,
            "same_agent_overlap_ms":(raw-union)/1e6,"idle_gap_ms":(hi-lo-union)/1e6,
            "busy_pct":100*union/(hi-lo),"gap_count":len(gaps),"max_gap_ms":max((e-s for s,e in gaps),default=0)/1e6}, gaps

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--kernel-csv",required=True); ap.add_argument("--copy-csv"); ap.add_argument("--json"); ap.add_argument("--top",type=int,default=35)
    a=ap.parse_args()
    rows=[]
    with open(a.kernel_csv,newline="",encoding="utf-8",errors="replace") as f:
        for r in csv.DictReader(f):
            try:
                rows.append({"agent":r["Agent_Id"],"stream":r.get("Stream_Id",""),"name":r["Kernel_Name"],"s":int(r["Start_Timestamp"]),"e":int(r["End_Timestamp"]),"vgpr":r.get("VGPR_Count",""),"sgpr":r.get("SGPR_Count",""),"wg":r.get("Workgroup_Size_X",""),"grid":r.get("Grid_Size_X",""),"gridy":r.get("Grid_Size_Y",""),"lds":r.get("LDS_Block_Size","")})
            except (KeyError,ValueError): continue
    # Forward window = first embed_to_wide_streams through final argmax; fall back to named anchors.
    emb=[r for r in rows if "k_embed_to_wide_streams" in r["name"]]
    if not emb: raise SystemExit("no embed anchors")
    # use last cluster of embed launches to exclude any load-time occurrences (none expected)
    lo=min(r["s"] for r in emb); hi=max(r["e"] for r in rows if r["e"]>lo)
    # trim trailing fill/copy runtime memops after argmax if any
    post=[r for r in rows if r["s"]>=lo and ("argmax_f32_p2" in r["name"])]
    if post: hi=max(r["e"] for r in post)
    sel=[r for r in rows if r["s"]>=lo and r["e"]<=hi]
    agents=sorted({r["agent"] for r in sel})
    rep={"window_ms":(hi-lo)/1e6,"kernel_rows":len(sel),"agents":{},"top_by_agent":{},"categories_ms_both":{}}
    agent_gaps={}
    for ag in agents:
        ar=[r for r in sel if r["agent"]==ag]
        st,gaps=merge_stats([(r["s"],r["e"]) for r in ar],lo,hi)
        rep["agents"][ag]=st; agent_gaps[ag]=gaps
        agg=defaultdict(lambda:[0,0.0,0.0,None])
        for r in ar:
            base=short(r["name"]); d=(r["e"]-r["s"])/1e6
            v=agg[base]; v[0]+=1; v[1]+=d; v[2]=max(v[2],d)
            if v[3] is None: v[3]={"vgpr":r["vgpr"],"sgpr":r["sgpr"],"wg":r["wg"],"grid":r["grid"],"gridy":r["gridy"],"lds":r["lds"]}
        rep["top_by_agent"][ag]=[{"kernel":k,"calls":v[0],"sum_ms":round(v[1],3),"pct_busy":round(100*v[1]/(st["union_busy_ms"] or 1),2),"avg_us":round(1000*v[1]/v[0],2),"max_us":round(1000*v[2],2),"sample_launch":v[3]} for k,v in sorted(agg.items(),key=lambda kv:-kv[1][1])[:a.top]]
    cats=defaultdict(float); catcalls=defaultdict(int); percat=defaultdict(lambda:defaultdict(float))
    for r in sel:
        c=category(r["name"]); d=(r["e"]-r["s"])/1e6; cats[c]+=d; catcalls[c]+=1; percat[c][r["agent"]]+=d
    rep["categories_ms_both"]={k:{"ms":round(v,3),"calls":catcalls[k],"by_agent":{ag:round(x,3) for ag,x in percat[k].items()},"pct_of_raw_sum":round(100*v/sum(cats.values()),2)} for k,v in sorted(cats.items(),key=lambda kv:-kv[1])}
    # Gap listings (top 12 each agent)
    rep["largest_gaps"]={ag:[{"ms":round((e-s)/1e6,3),"after_ms":round((s-lo)/1e6,3),"from_start":True} for s,e in sorted(gaps,key=lambda x:-(x[1]-x[0]))[:12]] for ag,gaps in agent_gaps.items()}
    # Category by phase over time using sliding windows? Print coarse histogram of raw kernel sums per 10% of window.
    nb=10; hist={}
    for ag in agents:
        hist[ag]=[defaultdict(float) for _ in range(nb)]
        for r in sel:
            if r["agent"]!=ag: continue
            mid=(r["s"]+r["e"])/2
            bi=min(nb-1,max(0,int(nb*(mid-lo)/(hi-lo))))
            hist[ag][bi][category(r["name"])]+= (r["e"]-r["s"])/1e6
    rep["timeline_deciles_ms"]={ag:[{k:round(v,2) for k,v in sorted(d.items(),key=lambda kv:-kv[1])} for d in hist[ag]] for ag in agents}
    if a.copy_csv:
        copies=[]
        with open(a.copy_csv,newline="",encoding="utf-8",errors="replace") as f:
            for r in csv.DictReader(f):
                try:
                    s=int(r.get("Start_Timestamp","0")); e=int(r.get("End_Timestamp","0"))
                    if e>=lo and s<=hi:
                        src=r.get("Source_Agent_Id", r.get("Agent_Id",""))
                        dst=r.get("Destination_Agent_Id","")
                        copies.append({"src":src,"dst":dst,
                                       "agent":dst or src,"dir":r.get("Direction",r.get("Copy_Direction", "")),
                                       "s":max(s,lo),"e":min(e,hi),"name":r.get("Name",r.get("Copy_Name",""))})
                except ValueError: continue
        crep=defaultdict(lambda:[0,0.0,0.0])
        for c in copies:
            k=(c["src"],c["dst"],c["dir"]); crep[k][0]+=1; d=(c["e"]-c["s"])/1e6; crep[k][1]+=d; crep[k][2]=max(crep[k][2],d)
        rep["memory_copies"]=[{"source_agent":k[0],"dest_agent":k[1],"direction":k[2],"calls":v[0],"sum_ms":round(v[1],3),"max_us":round(v[2]*1000,2)} for k,v in sorted(crep.items())]
        # Copy-engine activity is not kernel compute.  For each GPU, attribute
        # copies where it is the GPU destination (H2D/D2D) or source (D2H) and
        # measure overlap with that GPU's compute-kernel union and the residual
        # wall-clock outside kernels+copies.
        copy_by_agent={}
        for ag in agents:
            iv=[(c["s"],c["e"]) for c in copies if c["dst"]==ag or c["src"]==ag]
            st_c,gaps_c=merge_stats(iv,lo,hi)
            kiv=[(r["s"],r["e"]) for r in sel if r["agent"]==ag]
            # Subtract kernel intervals from merged copy intervals.
            kmerged=[]
            for ks,ke in sorted(kiv):
                if not kmerged or ks>kmerged[-1][1]: kmerged.append([ks,ke])
                elif ke>kmerged[-1][1]: kmerged[-1][1]=ke
            cmerged=[]
            for cs,ce in sorted((max(s,lo),min(e,hi)) for s,e in iv if min(e,hi)>max(s,lo)):
                if not cmerged or cs>cmerged[-1][1]: cmerged.append([cs,ce])
                elif ce>cmerged[-1][1]: cmerged[-1][1]=ce
            exposed=0.0
            for cs,ce in cmerged:
                cur=cs
                for ks,ke in kmerged:
                    if ke<=cur: continue
                    if ks>=ce: break
                    if ks>cur: exposed+=ks-cur
                    cur=max(cur,ke)
                    if cur>=ce: break
                if cur<ce: exposed+=ce-cur
            st_all,_=merge_stats(kiv+iv,lo,hi)
            copy_by_agent[ag]={"calls":len(iv),"copy_sum_ms":round(st_c["raw_kernel_sum_ms"],3),
                               "copy_union_ms":round(st_c["union_busy_ms"],3),
                               "copy_overlap_kernel_ms":round(st_c["union_busy_ms"]-exposed/1e6,3),
                               "copy_exposed_ms":round(exposed/1e6,3),
                               "kernel_plus_copy_union_ms":round(st_all["union_busy_ms"],3),
                               "residual_idle_ms":round(st_all["idle_gap_ms"],3),
                               "residual_idle_pct":round(st_all["busy_pct"] and 100*(1-st_all["busy_pct"]/100),2)}
            copy_by_agent[ag]["residual_idle_pct"]=round(100*st_all["idle_gap_ms"]/rep["window_ms"],2)
        rep["copy_by_agent"]=copy_by_agent
        rep["copy_columns_sample"]=copies[0] if copies else None
    txt=json.dumps(rep,indent=2)
    if a.json: open(a.json,"w",encoding="utf-8").write(txt)
    # readable summary
    print(f"window {rep['window_ms']:.3f} ms, kernel rows {len(sel)}")
    for ag,st in rep["agents"].items(): print(ag, json.dumps(st))
    print("--- categories both agents (ms, raw-sum share)")
    for k,v in rep["categories_ms_both"].items(): print(f"{k:20s} {v['ms']:9.3f} ms {v['calls']:6d} calls {v['pct_of_raw_sum']:5.1f}% by_agent={v['by_agent']}")
    for ag in agents:
        print(f"--- top kernels {ag}")
        for v in rep["top_by_agent"][ag][:22]: print(f"{v['sum_ms']:9.3f} ms {v['pct_busy']:5.1f}% {v['calls']:5d} calls avg {v['avg_us']:8.2f} us  {v['kernel'][:105]}  {v['sample_launch']}")
        print("gaps top:", rep["largest_gaps"][ag][:6])
    if "memory_copies" in rep:
        print("--- copies", rep["memory_copies"], rep["copy_columns_sample"])
        print("--- copy_by_agent", json.dumps(rep.get("copy_by_agent", {}), sort_keys=True))
    print("--- deciles (ms per category)")
    for ag in agents:
        print(ag)
        for i,d in enumerate(rep["timeline_deciles_ms"][ag]): print(i, d)

if __name__=="__main__": main()
