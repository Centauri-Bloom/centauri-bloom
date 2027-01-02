#!/usr/bin/env python3
"""Export graded benchmark results into docs/benchmarks/ for the website.

Example:
  python evals/bloom-benchmark-v0.1/export_web_data.py --id chat-0.5 --model "Bloom Chat 0.5" \
    --date 2027-02-01 --bloom results/bloom.json --arithmetic results/arith.json --external results/lm.json
Any test can be omitted if that model was not run on it.
"""
import argparse, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs" / "benchmarks"
TASKS = {"hellaswag":"HellaSwag","arc_easy":"ARC-Easy","arc_challenge":"ARC-Challenge","piqa":"PIQA",
         "winogrande":"WinoGrande","lambada_openai":"LAMBADA (OpenAI)","boolq":"BoolQ","sciq":"SciQ"}
BUCKETS = {"addition":"Addition","multiplication":"Multiplication",
           "subtraction_nonnegative":"Subtraction, nonnegative answer",
           "subtraction_negative":"Subtraction, negative answer"}

def load(p):
    return json.loads(Path(p).read_text()) if p else None

def dump(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")

def save(d):
    idx_path = DOCS / "index.json"
    idx = load(idx_path) if idx_path.exists() else {"schema_version":1,"models":[]}
    file = "results/%s.json" % d["id"]
    dump(DOCS / file, d)
    idx["models"] = [m for m in idx["models"] if m["id"] != d["id"]] + [{"id":d["id"],"file":file}]
    docs = {m["id"]:load(DOCS / m["file"]) for m in idx["models"]}
    idx["models"].sort(key=lambda m:(docs[m["id"]]["date"],m["id"]))
    dump(idx_path, idx)

def breakdown(source):
    return [{"name":BUCKETS.get(k,k),"correct":source[k]["correct"],"n":source[k]["n"]}
            for k in list(BUCKETS)+[k for k in source if k not in BUCKETS] if k in source]

def bloom_data(b):
    if any(r.get("score") not in (0,1,2) for r in b["rows"]):
        raise SystemExit("Grade every Bloom Benchmark answer with 0, 1 or 2 before exporting.")
    cats={}
    for r in b["rows"]:
        c=cats.setdefault(r["category"],{"correct":0,"max":0})
        c["correct"]+=r["score"]; c["max"]+=2
    g=b.get("grading") or {}
    return {"total":sum(r["score"] for r in b["rows"]),"max":2*len(b["rows"]),
            "graded_by":g.get("graded_by","manual"),"categories":cats,
            "rows":[{"n":r["n"],"category":r["category"],"prompt":r["prompt"],"output":r["output"],
                     "score":r["score"],"note":r.get("grader_note","")} for r in b["rows"]]}

def external_data(e):
    out={}
    for k,t in e["tasks"].items():
        m=t["metrics"]
        out[k]={"name":TASKS.get(k,k),"split":t.get("split",""),"n":t["n"],"chance":t.get("random_chance"),
                "acc":m.get("acc,none"),"acc_norm":m.get("acc_norm,none")}
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id",required=True); ap.add_argument("--model",required=True)
    ap.add_argument("--date",required=True,help="evaluation date, YYYY-MM-DD")
    ap.add_argument("--bloom"); ap.add_argument("--arithmetic"); ap.add_argument("--external")
    ap.add_argument("--report",default="",help="repository path of the written report")
    a=ap.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*",a.id): raise SystemExit("Invalid id")
    b,ar,e=load(a.bloom),load(a.arithmetic),load(a.external)
    revision=next((x.get("revision") for x in (b,ar,e) if x and x.get("revision")),"")
    d={"schema_version":1,"id":a.id,"model":a.model,"date":a.date,"revision":revision,"report":a.report}
    if b and b.get("parameters"): d["parameters"]=b["parameters"]
    if b: d["bloom"]=bloom_data(b)
    if ar:
        d["arithmetic"]={"correct":ar["result"]["correct"],"n":ar["result"]["n"],
            "breakdown":breakdown(ar["result"]["by_bucket"]),
            "rows":[{"id":r["id"],"prompt":r["prompt"],"expected":r["answer"],"output":r["response"],
                     "correct":r["exact"]} for r in ar["rows"]]}
    if e: d["public"]={"tasks":external_data(e)}
    save(d)
    print("wrote docs/benchmarks/results/%s.json" % a.id)

if __name__=="__main__":
    main()
