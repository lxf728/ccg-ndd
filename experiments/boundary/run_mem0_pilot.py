#!/usr/bin/env python3
"""Exp7: Mem0 real-system baseline. Ingest each cluster's memories (hub + marked) through Mem0's own
LLM-driven write/update/dedup policy, then (1) measure whether Mem0 collapses distinct non-contradictory
memories (supersession/merge), and (2) answer q_T (repair) and q_C (preservation, the non-disposable
confuser's own query) end-to-end via Mem0 retrieval. Shows whether a deployed memory manager destroys
the non-disposable confuser like naive deletion."""
import os, json, sys, random, collections
os.environ["ANONYMIZED_TELEMETRY"] = "False"; os.environ["MEM0_TELEMETRY"] = "False"
os.environ.setdefault("no_proxy", "127.0.0.1,localhost"); os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eval.answer import answer_and_judge
from mem0 import Memory

ROOT = Path(__file__).resolve().parents[2]
store = {str(r["entry_id"]): r for r in (json.loads(l) for l in open(ROOT/"data/suite/processed/cluster_store.jsonl") if l.strip())}
traps = [json.loads(l) for l in open(ROOT/"data/suite/processed/cluster_trap_suite.jsonl") if l.strip()]
OUT = ROOT/"results/mem0_baseline"; SEEDS=(13,42)
CHROMA = str(ROOT/"runs/mem0_chroma")

# group traps by cluster; pick clusters with >=2 distinct marked targets so we can add several memories
by_cluster = collections.defaultdict(list)
for t in traps: by_cluster[t["cluster_id"]].append(t)
clusters = list(by_cluster.keys()); random.Random(13).shuffle(clusters)
clusters = clusters[:40]

CFG = {"llm":{"provider":"openai","config":{"model":"Qwen/Qwen3-8B","openai_base_url":"http://127.0.0.1:8001/v1","api_key":"dummy","temperature":0,"max_tokens":512}},
       "embedder":{"provider":"huggingface","config":{"model":os.environ.get("CCG_EMBEDDER_MODEL","BAAI/bge-m3")}},
       "vector_store":{"provider":"chroma","config":{"collection_name":"ccg_exp7","path":CHROMA}}}
print("loading Mem0 (embedder once) ...", flush=True)
MEM = Memory.from_config(CFG)   # one instance; isolate clusters by user_id

def text(i): return str(store[i].get("text","")).replace("User: ","").strip()
def ans(question, gold, entries, seed):
    return bool(answer_and_judge(question=question, gold=gold, entries=entries, is_abstention=False, seed=seed).correct)
def stable(vs): return bool(vs) and all(vs)

rows=[]; collapse=[]
for ci, cl in enumerate(clusters):
    ts = by_cluster[cl]
    hub = ts[0]["confuser_id"]
    marked = list(dict.fromkeys(t["target_id"] for t in ts))[:4]   # distinct marked memories in this cluster
    added_ids = [hub] + marked
    added_texts = [text(i) for i in added_ids]
    uid = f"u_{cl}"
    try:
        for txt in added_texts:
            MEM.add(txt, user_id=uid)
        got = MEM.get_all(filters={"user_id":uid})
        items = got.get("results", got) if isinstance(got, dict) else got
        n_stored = len(items)
    except Exception as e:
        print(f"[{cl}] mem0 error: {repr(e)[:160]}", flush=True); continue
    n_added = len(added_texts)
    collapse.append({"cluster":cl,"added":n_added,"stored":n_stored,"collapsed":n_added-n_stored})
    # end-to-end: for one q_T (marked) and the hub's q_C, retrieve from Mem0 and answer
    tA = ts[0]  # use first trap: q_T needs target marked, q_C needs hub
    for direction, q in (("q_T", tA["q_T"]), ("q_C", tA["q_C"])):
        try:
            sr = MEM.search(q["question"], filters={"user_id":uid}, limit=5)
            mems = sr.get("results", sr) if isinstance(sr, dict) else sr
            ents = [{"entry_id":f"mem{k}","text":it.get("memory",str(it)),"retrieval_score":1.0/(k+1)} for k,it in enumerate(mems)]
        except Exception as e:
            ents=[]
        ok = stable([ans(q["question"], q["gold"], ents, s) for s in SEEDS])
        rows.append({"cluster":cl,"dir":direction,"ok":ok,"n_retrieved":len(ents)})
    if ci % 10 == 0: print(f"  ...{ci+1}/{len(clusters)} clusters", flush=True)

N = len(set(r["cluster"] for r in rows))
qt = [r for r in rows if r["dir"]=="q_T"]; qc=[r for r in rows if r["dir"]=="q_C"]
repair = sum(1 for r in qt if r["ok"])/len(qt) if qt else 0
preserve = sum(1 for r in qc if r["ok"])/len(qc) if qc else 0
tot_added=sum(c["added"] for c in collapse); tot_stored=sum(c["stored"] for c in collapse)
collapsed_clusters=sum(1 for c in collapse if c["collapsed"]>0)
report={
  "n_clusters": N,
  "memory_collapse": {
     "total_memories_added": tot_added, "total_memories_stored_by_mem0": tot_stored,
     "collapse_rate": round(1 - tot_stored/tot_added, 3) if tot_added else 0,
     "clusters_with_any_collapse": f"{collapsed_clusters}/{len(collapse)}",
     "note": "Mem0's LLM write/update policy merges/supersedes distinct non-contradictory memories; collapsed memories are lost (non-destructive disambiguation would keep all)."},
  "end_to_end": {
     "qT_repair_rate": round(repair,3), "qC_preservation_rate": round(preserve,3),
     "net_lambda1": round(repair+preserve-1,3),
     "note": "q_T = does Mem0 fix the confusion (repair the target query)? q_C = does Mem0 preserve the non-disposable confuser (answer its own query)? Compare to schema-NDD (repair ~0.55, preserve ~1.0)."},
  "per_cluster_collapse": collapse[:20],
}
OUT.mkdir(parents=True, exist_ok=True)
json.dump(report, open(OUT/"report.json","w"), indent=2)
print("\n=== Exp7: Mem0 real-system baseline ===")
print(f"  clusters: {N}")
print(f"  memory collapse: {tot_stored}/{tot_added} stored (rate {report['memory_collapse']['collapse_rate']:.1%}); clusters w/ collapse {report['memory_collapse']['clusters_with_any_collapse']}")
print(f"  q_T repair: {repair:.1%}   q_C preservation: {preserve:.1%}   net(λ1): {report['end_to_end']['net_lambda1']}")
print("written:", OUT/"report.json")
