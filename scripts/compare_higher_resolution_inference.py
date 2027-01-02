"""AutoInspect AI — Day 34: controlled 480px versus 640px inference.

Reuse Day 32's evaluator and each checkpoint's locked 480px confidence
vectors at BOTH resolutions. Reproduce the archived 480px counts and
per-object events before evaluating 640px. No policy search, training,
label/weight changes or TEST evaluation. --dry-run creates no reports.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

MODELS = ("Day 20", "Day 25", "Day 30")
SIZES = (480, 640)
NAMES = ("dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat")
COUNTS = (501, 728, 177, 135, 141, 62)
POLICIES = ("fixed_025", "best_global_f1", "crack_override", "classwise_f1", "pooled_f1_optimal")
GT_EVENTS = ("true_positive", "classification_error", "localization_error",
             "classification_and_localization_error", "missed_ground_truth")
EVENTS = (*GT_EVENTS[:4], "extra_overlapping_prediction", "unmatched_prediction", GT_EVENTS[-1])
STRATA = ("small_and_thin", "small_only", "thin_only", "neither")
GROUPS = tuple((n, (i,)) for i, n in enumerate(NAMES)) + (
    ("weak classes", (0, 1, 2)), ("all classes", tuple(range(6))))
WEAK_GROUPS = GROUPS[:3] + (GROUPS[6],)
KEY = ("model", "evaluation_resolution", "policy")
COUNT_FIELDS = ("ground_truth", "predictions", "true_positives", "false_positives", "false_negatives")
METRICS = ("precision_percent", "recall_percent", "f1_percent")
OVERALL_DELTA = (*COUNT_FIELDS, *METRICS, "macro_f1_percent", "weak_class_recall_percent",
                 "crack_true_positives", "crack_false_positives", "crack_false_negatives",
                 "crack_precision_percent", "crack_recall_percent", "crack_f1_percent")
CLASS_DELTA = (*COUNT_FIELDS, *METRICS)
TRANSITIONS = ("both_matched", "480_only", "640_only", "neither_matched")
TP, MISS = GT_EVENTS[0], GT_EVENTS[-1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index(rows, make_key):
    ans = {}
    for row in rows:
        k = make_key(row)
        require(k not in ans, f"Duplicate report key: {k}")
        ans[k] = row
    return ans


def key(row):
    return row["model"], int(row["evaluation_resolution"]), row["policy"]


def object_key(row):
    return row["image"], int(row["gt_index"])


def area_stratum(row):
    small, thin = bool(int(row["small"])), bool(int(row["thin"]))
    return STRATA[0 if small and thin else 1 if small else 2 if thin else 3]


def object_identity(row):
    g = (int(row["class_id"]), int(row["image_width"]), int(row["image_height"]),
         float(row["projected_area"]), float(row["projected_short_side"]),
         int(row["small"]), int(row["thin"]))
    require(0 <= g[0] < 6 and row["class"] == NAMES[g[0]]
            and g[1] > 0 and g[2] > 0
            and all(math.isfinite(x) and x > 0 for x in g[3:5])
            and g[5:] == (int(g[3] < 1024), int(g[4] < 16)),
            f"Invalid original GT geometry/class: {object_key(row)}")
    return g


def pct(n, d):
    return round(100 * n / d, 4) if d else ""


def transition(before, after):
    a, b = before == TP, after == TP
    return TRANSITIONS[0 if a and b else 1 if a else 2 if b else 3]


def event_counts(h):
    total = sum(h[e] for e in GT_EVENTS)
    tp = h[TP]
    return dict(ground_truth=total, true_positives=tp, false_negatives=total-tp,
                recall_percent=pct(tp,total), **{e:h[e] for e in GT_EVENTS[1:]})


def paired_counts(h):
    n = sum(h[t] for t in TRANSITIONS)
    a = h["both_matched"]+h["480_only"]
    b = h["both_matched"]+h["640_only"]
    return dict(ground_truth=n, **{t:h[t] for t in TRANSITIONS},
                true_positives_480=a, true_positives_640=b,
                net_tp_change=b-a, recall_480_percent=pct(a,n),
                recall_640_percent=pct(b,n),
                delta_recall_pp=round(100*(b-a)/n,4) if n else "")


def deltas(a,b,fields):
    return {f"delta_{f}":int(b[f])-int(a[f]) if f in COUNT_FIELDS or
            f in ("crack_true_positives","crack_false_positives","crack_false_negatives")
            else round(float(b[f])-float(a[f]),4) for f in fields}


def full_preflight(args, direct, day33):
    # Reconstruct all eight Day 33 reports and verify the archived provenance;
    # direct.verify_inputs separately verifies current on-disk checkpoints,
    # labels, validation paths, software and the exact old threshold plan.
    run33 = args.day33_dir.resolve()
    _reports, snapshots = day33.validate(run33)
    meta33 = read_json(run33/"experiment_settings.json")
    run32 = Path(meta33["source_verification_dir"]).resolve()
    meta32 = read_json(run32/"experiment_settings.json")
    verified = direct.verify_inputs(SimpleNamespace(
        plan_dir=Path(meta32["plan_dir"]), day31_dir=Path(meta32["day31_dir"]),
        day25_dir=Path(meta32["day25_dir"]), day26_dir=Path(meta32["day26_dir"]),
        day30_dir=Path(meta32["day30_dir"]), limit=args.limit))
    require(tuple(direct.MODELS)==MODELS and tuple(direct.NAMES)==NAMES
            and tuple(direct.POLICIES)==POLICIES and tuple(direct.COUNTS)==COUNTS
            and tuple(direct.EVENTS)==EVENTS and tuple(direct.GT_EVENTS)==GT_EVENTS,
            "Historical model, class, policy or event definitions changed")
    require((direct.audit.previous.MATCH_IOU,direct.audit.previous.LOWER_IOU,
             direct.audit.previous.NMS_IOU,direct.audit.previous.MAX_DET,direct.T[0])
            ==(.5,.1,.7,300,.01), "Historical inference/matching protocol changed")
    for k in ("checkpoint_sha256","validation_manifest_sha256","validation_label_sha256"):
        actual = verified.hashes if k=="checkpoint_sha256" else verified.provenance[k]
        require(meta32[k]==meta33[k]==actual,f"Current/archive identity differs: {k}")
    archived = index(meta32["policy_thresholds"],key)
    locked = {}
    for m in MODELS:
        for p in POLICIES:
            v = verified.vectors[m,480,p]
            require(dict(zip(NAMES,v))==archived[m,480,p]["thresholds"],
                    f"Saved baseline vector differs: {m}/{p}")
            locked[m,p] = v
    # Lock the source hashes across this run, including Day 33 outputs.
    for path,h in snapshots.items():
        old=verified.protected.setdefault(str(path.resolve()),h)
        require(old==h,f"Source manifest conflict: {path}")
    direct.recheck_inputs(verified)
    require(all(digest(p)==h for p,h in snapshots.items()),"Day 33 source changed")
    old = {
        "overall":[r for r in read_csv(run32/"policy_comparison.csv") if int(r["evaluation_resolution"])==480],
        "classes":[r for r in read_csv(run32/"per_class_policy_comparison.csv") if int(r["evaluation_resolution"])==480],
        "errors":[r for r in read_csv(run32/"policy_error_types.csv") if int(r["evaluation_resolution"])==480],
        "details":[r for r in read_csv(run32/"ground_truth_policy_details.csv") if int(r["evaluation_resolution"])==480],
    }
    require(tuple(len(old[k]) for k in ("overall","classes","errors","details"))
            ==(15,90,105,26160),"Incomplete archival 480px baseline")
    print("Day 33: all eight report hashes, 13,926 data rows and 1,134 historical checks verified.")
    print("Current checkpoint, validation path/label identities and locked 480px vectors verified.")
    return SimpleNamespace(verified=verified,run33=run33,run32=run32,
                           snapshots=snapshots,locked=locked,old=old)


def compare_baseline(actual, old, smoke):
    """Count and per-object event comparisons against the verified Day 32 480px archive."""
    checks, object_checks = [], []
    if smoke:
        return checks,object_checks
    for group, get_key, fields in (
        ("overall",key,COUNT_FIELDS),
        ("classes",lambda r:(*key(r),int(r["class_id"])),COUNT_FIELDS),
        ("errors",lambda r:(*key(r),r["error_type"]),("count",)),
    ):
        a,b=index(actual[group],get_key),index(old[group],get_key)
        require(set(a)==set(b),f"480px archived {group} keys differ")
        for k in sorted(a):
            for field in fields:
                before,after=int(b[k][field]),int(a[k][field])
                checks.append(dict(model=k[0],evaluation_resolution=480,policy=k[2],
                    scope=group, class_id=k[3] if group=="classes" else "",
                    error_type=k[3] if group=="errors" else "",metric=field,
                    day32_count=before,day34_count=after,difference=after-before,
                    match=int(before==after)))
    a=index(actual["details"],lambda r:(*key(r),*object_key(r)))
    b=index(old["details"],lambda r:(*key(r),*object_key(r)))
    require(set(a)==set(b),"480px archived annotation/policy keys differ")
    tallies=Counter()
    for k,r in a.items():
        o=b[k]
        # Same annotation geometry and event, same GT threshold. Prediction
        # confidence/overlap are not required to be bitwise identical.
        g1,g2=object_identity(r),object_identity(o)
        geo_ok=(g1[:3]==g2[:3] and g1[5:]==g2[5:] and all(
            math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-9) for x,y in zip(g1[3:5],g2[3:5])))
        require(geo_ok and float(r["gt_class_threshold"])==float(o["gt_class_threshold"]),
                f"Current/archive GT identity or cutoff differs: {k}")
        tallies[k[:3],"total"]+=1
        tallies[k[:3],"event_match"]+=int(r["event"]==o["event"])
    for m in MODELS:
        for p in POLICIES:
            k=(m,480,p)
            n,match=tallies[k,"total"],tallies[k,"event_match"]
            require(n==1744,"Incomplete historical per-object check")
            object_checks.append(dict(model=m,evaluation_resolution=480,policy=p,
                gt_event_checks=n,matched=match,differences=n-match))
    require(len(checks)==630 and len(object_checks)==15,"Incomplete baseline checks")
    return checks,object_checks


def evaluate_case(direct, YOLO, model_name, size, files, vectors):
    """Time the existing evaluator's prediction calls without modifying its matcher."""
    timings=[]
    class TimedModel:
        def __init__(self,path):
            self.inner=YOLO(path)
            self.names=self.inner.names
        def predict(self,**kwargs):
            start=time.perf_counter()
            result=self.inner.predict(**kwargs)
            elapsed=(time.perf_counter()-start)*1000
            timings.append(dict(model=model_name,evaluation_resolution=size,
                image=Path(kwargs["source"]).name,call_index=len(timings)+1,
                first_call=int(not timings),predict_wall_ms=round(elapsed,6)))
            return result
    result=direct.evaluate_case(model_name,size,files,vectors,TimedModel)
    require(len(timings)==len(files)
            and [r["image"] for r in timings]==[p.name for p in files],
            "Prediction timing manifest differs")
    result["timings"]=timings
    return result


def combine(results):
    return {k:[r for result in results for r in result[k]] for k in
            ("overall","classes","errors","details","timings")}


def timing_report(rows):
    out=[]
    for m in MODELS:
        for size in SIZES:
            selected=sorted((r for r in rows if r["model"]==m and int(r["evaluation_resolution"])==size),
                            key=lambda r:int(r["call_index"]))
            require(selected and [int(r["call_index"]) for r in selected]==list(range(1,len(selected)+1))
                    and [int(r["first_call"]) for r in selected]==[1]+[0]*(len(selected)-1),
                    "Invalid timing sequence")
            values=[float(r["predict_wall_ms"]) for r in selected]
            require(all(math.isfinite(v) and v>=0 for v in values),"Invalid timing")
            steady=values[1:]
            out.append(dict(model=m,evaluation_resolution=size,images=len(values),
                first_call_ms=round(values[0],4),remaining_calls=len(steady),
                mean_predict_wall_ms=round(statistics.mean(steady),4) if steady else "",
                median_predict_wall_ms=round(statistics.median(steady),4) if steady else "",
                total_predict_wall_seconds=round(sum(values)/1000,6)))
    return out


def summarize(raw,locked):
    """Reconstruct all comparison tables from direct counts and GT events."""
    O=index(raw["overall"],key)
    C=index(raw["classes"],lambda r:(*key(r),int(r["class_id"])))
    E=index(raw["errors"],lambda r:(*key(r),r["error_type"]))
    D=index(raw["details"],lambda r:(*key(r),*object_key(r)))
    keys={(m,s,p) for m in MODELS for s in SIZES for p in POLICIES}
    require(set(O)==keys and set(C)=={(*k,c) for k in keys for c in range(6)}
            and set(E)=={(*k,e) for k in keys for e in EVENTS},"Incomplete direct cases")
    objects={}
    stats=Counter()
    for k,r in D.items():
        require(k[:3] in keys and r["event"] in GT_EVENTS,"Invalid detail row")
        g=object_identity(r)
        require(objects.setdefault(k[3:],g)==g,"GT geometry or class changed between resolutions")
        require(float(r["gt_class_threshold"])==locked[k[0],k[2]][g[0]],
                "Locked GT threshold differs")
        stats[k[:3],g[0],r["event"]]+=1
    require(len(D)==len(objects)*30,"Incomplete GT records")
    for k in keys:
        for c in range(6):
            r=C[*k,c]
            require(float(r["threshold"])==locked[k[0],k[2]][c],"Policy threshold changed")
            gt,tp,fp,fn,pred=(int(r[f]) for f in ("ground_truth","true_positives",
                            "false_positives","false_negatives","predictions"))
            require(min(gt,tp,fp,fn,pred)>=0 and gt==tp+fn and pred==tp+fp and
                    gt==sum(g[0]==c for g in objects.values()) and
                    gt==sum(stats[k,c,e] for e in GT_EVENTS) and tp==stats[k,c,TP],
                    "Per-class count accounting differs")
        require(all(int(O[k][f])==sum(int(C[*k,c][f]) for c in range(6)) for f in COUNT_FIELDS),
                "Overall class count accounting differs")
        require(all(int(E[*k,e]["count"])==sum(stats[k,c,e] for c in range(6)) for e in GT_EVENTS),
                "GT event count accounting differs")
        pair=sum(int(E[*k,e]["count"]) for e in GT_EVENTS[1:4])
        require(int(O[k]["false_positives"])==pair+sum(int(E[*k,e]["count"]) for e in EVENTS[4:6])
                and int(O[k]["false_negatives"])==pair+int(E[*k,MISS]["count"]),
                "Error FP/FN accounting differs")
    overall_effect, class_effect, error_effect=[],[],[]
    geometry_rows, paired_rows, paired_geometry, event_rows, crack_rows=[],[],[],[],[]
    pattern_rows, pattern_summary=[],[]
    for m in MODELS:
        for p in POLICIES:
            a,b=(m,480,p),(m,640,p)
            label=dict(model=m,policy=p,baseline_resolution=480,candidate_resolution=640)
            overall_effect.append({**label,**deltas(O[a],O[b],OVERALL_DELTA)})
            for c,n in enumerate(NAMES):
                class_effect.append({**label,"class_id":c,"class":n,
                    "threshold":locked[m,p][c],**deltas(C[*a,c],C[*b,c],CLASS_DELTA)})
            for e in EVENTS:
                x,y=int(E[*a,e]["count"]),int(E[*b,e]["count"])
                error_effect.append({**label,"error_type":e,"count_480":x,"count_640":y,"delta":y-x})
            grouped=Counter()
            weak_geom=Counter()
            changes=Counter()
            for obj,g in sorted(objects.items()):
                c=g[0]
                r0,r1=D[*a,*obj],D[*b,*obj]
                geo=area_stratum(r0)
                before,after=r0["event"],r1["event"]
                t=transition(before,after)
                for group,ids in GROUPS:
                    if c not in ids: continue
                    grouped[group,t]+=1
                    if c in (0,1,2) and group!="all classes":
                        weak_geom[group,geo,480,before]+=1
                        weak_geom[group,geo,640,after]+=1
                        changes[group,geo,t]+=1
                        changes[group,before,after]+=1
                if c==2:
                    crack_rows.append({**label,"image":obj[0],"gt_index":obj[1],
                        "geometry_stratum":geo,"baseline_event":before,
                        "candidate_event":after,"transition":t})
            for group,ids in GROUPS:
                h={t:grouped[group,t] for t in TRANSITIONS}
                r=paired_counts(h)
                require(r["true_positives_480"]==sum(int(C[*a,c]["true_positives"]) for c in ids)
                    and r["true_positives_640"]==sum(int(C[*b,c]["true_positives"]) for c in ids),
                        "Paired resolution counts differ")
                paired_rows.append({**label,"class_group":group,**r})
            for group,_ in WEAK_GROUPS:
                for g in STRATA:
                    h={t:changes[group,g,t] for t in TRANSITIONS}
                    r=paired_counts(h)
                    paired_geometry.append({**label,"class_group":group,"geometry_stratum":g,**r})
                    for s in SIZES:
                        v=event_counts({e:weak_geom[group,g,s,e] for e in GT_EVENTS})
                        require(v["ground_truth"]==r["ground_truth"] and
                                v["true_positives"]==r[f"true_positives_{s}"],"Geometry pair mismatch")
                        geometry_rows.append(dict(model=m,evaluation_resolution=s,policy=p,
                            class_group=group,geometry_stratum=g,**v))
                for before in GT_EVENTS:
                    for after in GT_EVENTS:
                        event_rows.append({**label,"class_group":group,
                            "baseline_event":before,"candidate_event":after,
                            "count":changes[group,before,after]})

        # Object-level persistent failures: matched by any of the FIVE unchanged
        # policies at 480 vs 640. This is a diagnostic union, not an ensemble.
        hist=Counter()
        for obj,g in sorted(objects.items()):
            c=g[0]
            if c not in (0,1,2): continue
            rs=[[D[m,s,p,*obj]["event"] for p in POLICIES] for s in SIZES]
            a,b=[sum(e==TP for e in events) for events in rs]
            miss_a,miss_b=[int(all(e==MISS for e in events)) for events in rs]
            state=("both_resolutions" if a and b else "480_only" if a
                   else "640_only" if b else "neither_resolution")
            geo=area_stratum(D[m,480,POLICIES[0],*obj])
            pattern_rows.append(dict(model=m,image=obj[0],gt_index=obj[1],
                class_id=c,**{"class":NAMES[c]},geometry_stratum=geo,
                policies_matched_480=a,policies_matched_640=b,
                missed_all_480=miss_a,missed_all_640=miss_b,match_pattern=state))
            for group in (NAMES[c],"weak classes"):
                for selected in (geo,"all_geometry"):
                    hist[group,selected,state]+=1
                    hist[group,selected,"missed_all_480"]+=miss_a
                    hist[group,selected,"missed_all_640"]+=miss_b
        for group,_ in WEAK_GROUPS:
            for geo in (*STRATA,"all_geometry"):
                values={state:hist[group,geo,state] for state in
                        ("both_resolutions","480_only","640_only","neither_resolution")}
                n=sum(values.values())
                never480=values["640_only"]+values["neither_resolution"]
                never640=values["480_only"]+values["neither_resolution"]
                pattern_summary.append(dict(model=m,class_group=group,geometry_stratum=geo,
                    ground_truth=n,**values,never_matched_480=never480,never_matched_640=never640,
                    missed_all_480=hist[group,geo,"missed_all_480"],
                    missed_all_640=hist[group,geo,"missed_all_640"],
                    recovered_from_never_matched_480=values["640_only"],
                    recovered_percent_of_never_matched_480=pct(values["640_only"],never480)))

    return {
        "resolution_effect.csv":overall_effect,
        "per_class_resolution_effect.csv":class_effect,
        "resolution_error_effect.csv":error_effect,
        "weak_geometry_failure_breakdown.csv":geometry_rows,
        "paired_resolution_summary.csv":paired_rows,
        "paired_geometry_summary.csv":paired_geometry,
        "weak_resolution_event_transitions.csv":event_rows,
        "crack_resolution_transitions.csv":crack_rows,
        "weak_persistent_resolution_patterns.csv":pattern_rows,
        "weak_persistent_resolution_summary.csv":pattern_summary,
        "prediction_timing_summary.csv":timing_report(raw["timings"]),
    }


def main():
    import verify_class_specific_confidence as direct
    import visualize_weak_class_localization as day33
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day33-dir",type=Path,
        default=direct.audit.EVAL/"day33_weak_class_localization",
        help="Full verified Day 33 report directory, not a smoke output")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run",action="store_true")
    mode.add_argument("--limit",type=int,help="Use first N sorted validation images; separate smoke reports")
    args=parser.parse_args()
    print("===== AUTOINSPECT AI - DAY 34 CONTROLLED HIGHER-RESOLUTION INFERENCE =====")
    source=full_preflight(args,direct,day33)
    verified,locked=source.verified,source.locked
    files=verified.files
    smoke=args.limit is not None
    distinct_per_resolution=sum(len({locked[m,p] for p in POLICIES}) for m in MODELS)
    print(f"Models: {MODELS} | resolutions: {SIZES} | five locked 480px vectors per model")
    print(f"Images per checkpoint/resolution: {len(files)} | six prediction cases | 30 logical policy cases")
    if not smoke:
        print("Full validation: 810 unique images, 1,744 unique GT annotations; 52,320 GT event records.")
        print("480px baseline target: 630 count checks + 26,160 per-annotation/policy event checks.")
    print(f"Prediction calls: {len(files)*6:,} | distinct rematch calls: {len(files)*2*distinct_per_resolution:,}")
    for m in MODELS:
        print(f"\n{m} - identical vectors at 480px and 640px:")
        for p in POLICIES:
            print(f"  {p:23} "+" / ".join(f"{v:.2f}" for v in locked[m,p]))
    print("Confidence floor 0.01 | Match IoU 0.50 | diagnostic overlap 0.10 | NMS 0.70 | max_det 300")
    print("Nominal 480px geometry strata unchanged. No training, threshold search, AP/mAP or TEST evaluation.")
    if args.dry_run:
        direct.recheck_inputs(verified)
        print("Dry run completed successfully! No inference performed or reports created.")
        return
    import torch
    import ultralytics
    from ultralytics import YOLO
    started=time.perf_counter()
    results=[]
    # First evaluate all 480px cases and fail before 640px if archival
    # count or per-object event reproducibility does not hold.
    for size in SIZES:
        for m in MODELS:
            vectors={p:locked[m,p] for p in POLICIES}
            results.append(evaluate_case(direct,YOLO,m,size,files,vectors))
        if size==480:
            baseline=combine(results)
            checks,object_checks=compare_baseline(baseline,source.old,smoke)
            if smoke:
                print("Smoke: archived full-validation count comparison skipped.")
            else:
                n=sum(r["gt_event_checks"] for r in object_checks)
                good=sum(r["matched"] for r in object_checks)
                matched=sum(r["match"] for r in checks)
                print(f"480px baseline: {matched}/{len(checks)} count checks and {good}/{n} GT events matched.")
                if matched!=len(checks) or good!=n:
                    for r in [x for x in checks if not x["match"]][:8]:
                        print("Count mismatch:", r)
                    for r in [x for x in object_checks if x["differences"]][:8]:
                        print("GT event mismatch:", r)
                require(matched==630 and good==n==26160,
                        "Historical 480px baseline differs; stopped before new resolution. No reports committed.")
    direct.check_gt_identity(results)
    raw=combine(results)
    cases=[r["case"] for r in results]
    totals=tuple(cases[0]["class_counts"][n] for n in NAMES)
    require(all(r["class_counts"]==cases[0]["class_counts"] for r in cases)
            and (smoke or totals==COUNTS),"Validation GT totals differ")
    require(len(raw["details"])==sum(totals)*30,"Unexpected GT detail count")
    require(len(raw["timings"])==len(files)*6
            and sum(r["inference_calls"] for r in cases)==len(files)*6
            and sum(r["rematch_calls"] for r in cases)==len(files)*2*distinct_per_resolution,
            "Inference/rematch accounting differs")
    reports=summarize(raw,locked)
    reports.update({
        "policy_comparison.csv":raw["overall"],"per_class_policy_comparison.csv":raw["classes"],
        "policy_error_types.csv":raw["errors"],"ground_truth_resolution_details.csv":raw["details"],
        "image_prediction_timings.csv":raw["timings"],
        "baseline_count_check.csv":checks,"baseline_gt_event_check.csv":object_checks,
    })
    expected_fixed={"resolution_effect.csv":15,"per_class_resolution_effect.csv":90,
        "resolution_error_effect.csv":105,"weak_geometry_failure_breakdown.csv":480,
        "paired_resolution_summary.csv":120,"paired_geometry_summary.csv":240,
        "weak_resolution_event_transitions.csv":1500,"crack_resolution_transitions.csv":15*totals[2],
        "weak_persistent_resolution_patterns.csv":3*sum(totals[:3]),
        "weak_persistent_resolution_summary.csv":60,"prediction_timing_summary.csv":6,
        "policy_comparison.csv":30,"per_class_policy_comparison.csv":180,
        "policy_error_types.csv":210,"ground_truth_resolution_details.csv":sum(totals)*30,
        "image_prediction_timings.csv":len(files)*6,"baseline_count_check.csv":0 if smoke else 630,
        "baseline_gt_event_check.csv":0 if smoke else 15}
    require({n:len(r) for n,r in reports.items()}==expected_fixed,"Unexpected report row counts")
    # Keep the Day 33 persistent-failure baseline synchronized, not merely count-matched.
    if not smoke:
        prior=index(read_csv(source.run33/"weak_policy_pattern_summary.csv"),
                    lambda r:(r["model"],int(r["evaluation_resolution"]),r["class_group"],r["geometry_stratum"]))
        for row in reports["weak_persistent_resolution_summary.csv"]:
            old=prior[row["model"],480,row["class_group"],row["geometry_stratum"]]
            require(int(old["ground_truth"])==row["ground_truth"]
                    and int(old["never_matched"])==row["never_matched_480"]
                    and int(old["missed_by_every_policy"])==row["missed_all_480"],
                    "Day 33 persistent baseline differs")
    direct.recheck_inputs(verified)
    require(all(digest(p)==h for p,h in source.snapshots.items()),"Historical reports changed")
    out=direct.audit.EVAL/"day34_higher_resolution_inference"
    if smoke: out=out.with_name(out.name+"_smoke")
    if out.exists(): out=out.with_name(f"{out.name}_{datetime.now():%Y%m%d_%H%M%S_%f}")
    headers={
        "baseline_count_check.csv":["model","evaluation_resolution","policy","scope","class_id","error_type",
                                    "metric","day32_count","day34_count","difference","match"],
        "baseline_gt_event_check.csv":["model","evaluation_resolution","policy","gt_event_checks","matched","differences"],
        "crack_resolution_transitions.csv":["model","policy","baseline_resolution","candidate_resolution",
                                           "image","gt_index","geometry_stratum","baseline_event","candidate_event","transition"],
        "weak_persistent_resolution_patterns.csv":["model","image","gt_index","class_id","class","geometry_stratum",
                                                "policies_matched_480","policies_matched_640","missed_all_480",
                                                "missed_all_640","match_pattern"],
        "ground_truth_resolution_details.csv":["model","evaluation_resolution","policy","image","gt_index",
            "class_id","class","image_width","image_height","projected_area","projected_short_side","small","thin",
            "event","gt_class_threshold","paired_prediction_class","paired_prediction_confidence",
            "paired_prediction_threshold","event_iou_or_overlap"],
    }
    meta=dict(day=34,stage="locked_480_policy_resolution_comparison",dataset_split="validation",
        smoke_test=smoke,training_performed=False,test_evaluated=False,independent_test_result=False,
        thresholds_changed=False,threshold_reoptimization=False,models=list(MODELS),
        evaluation_resolutions=list(SIZES),policy_source_resolution=480,policies=list(POLICIES),
        policy_thresholds=[dict(model=m,policy=p,thresholds=dict(zip(NAMES,v))) for (m,p),v in locked.items()],
        original_validation_images=810,original_validation_annotations=1744,
        evaluated_images=len(files),evaluated_annotations=sum(totals),evaluated_class_counts=dict(zip(NAMES,totals)),
        evaluated_image_names=[p.name for p in files],
        checkpoint_sha256=verified.hashes,validation_manifest_sha256=verified.provenance["validation_manifest_sha256"],
        validation_label_sha256=verified.provenance["validation_label_sha256"],
        source_day33_dir=str(source.run33),source_day32_dir=str(source.run32),
        source_sha256={str(p):h for p,h in source.snapshots.items()},
        inference_confidence=.01,match_iou=.50,lower_iou=.10,nms_iou=.70,max_det=300,device="cpu",
        geometry_projection=480,small_area_threshold=1024,thin_short_side_threshold=16,
        ultralytics_version=ultralytics.__version__,pytorch_version=str(torch.__version__),
        cases=cases,inference_calls=len(raw["timings"]),rematch_calls=sum(r["rematch_calls"] for r in cases),
        baseline_count_check=dict(status="not_checked_smoke" if smoke else "match",checks=len(checks),differences=0),
        baseline_gt_event_check=dict(status="not_checked_smoke" if smoke else "match",
            checks=sum(r["gt_event_checks"] for r in object_checks),differences=0),
        protected_input_files_unchanged=True,label_hashes_unchanged=True,
        elapsed_seconds=round(time.perf_counter()-started,2),report_rows=expected_fixed,
        limitations=["Validation reuse: no independent generalization or statistical significance.",
            "480px-selected policies are locked; not optimized at 640px. No AP/mAP measured.",
            "Geometry strata use nominal 480px projection at both sizes; not physical damage measurements.",
            "Timing measures sequential predict-call wall time, including I/O, preprocessing, inference and postprocessing; excludes model construction and matching. First call excluded from mean/median.",
            "480px cases execute first; cache, CPU temperature and background load can affect timings.",
            "Each policy filters minimum-confidence retained post-NMS detections; max_det can truncate candidates.",
            "Any-policy match union is retrospective diagnostic coverage, not a deployable ensemble."])
    # Write atomically from a temporary sibling; never overwrite history or smoke output.
    with TemporaryDirectory(prefix=".day34_",dir=out.parent) as tmp:
        staged=Path(tmp)/"reports"
        staged.mkdir()
        for name,rows in reports.items():
            fieldnames=list(rows[0]) if rows else headers[name]
            with (staged/name).open("x",encoding="utf-8",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
        meta["report_sha256"]={name:digest(staged/name) for name in reports}
        (staged/"experiment_settings.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
        require(not out.exists(),"Output path unexpectedly exists")
        staged.rename(out)
    print("\n===== LOCKED POLICY RESOLUTION COMPARISON =====")
    print("Model   Policy                     F1@480    F1@640    Delta pp   TP Delta  FP Delta")
    O=index(raw["overall"],key)
    for r in reports["resolution_effect.csv"]:
        m,p=r["model"],r["policy"]
        print(f"{m:7} {p:24} {O[m,480,p]['f1_percent']:7.2f}% {O[m,640,p]['f1_percent']:7.2f}% "
              f"{r['delta_f1_percent']:+9.2f} {r['delta_true_positives']:+9d} {r['delta_false_positives']:+9d}")
    print("\n===== DAY 30 PERSISTENT WEAK-CLASS FAILURES =====")
    for r in reports["weak_persistent_resolution_summary.csv"]:
        if r["model"]=="Day 30" and r["geometry_stratum"]=="all_geometry":
            print(f"{r['class_group']:14} never matched 480: {r['never_matched_480']}/{r['ground_truth']} | "
                  f"640: {r['never_matched_640']}/{r['ground_truth']} | "
                  f"recovered from previous never-matched: {r['640_only']} | lost: {r['480_only']}")
    print("\n===== PREDICTION WALL TIME (FIRST CALL EXCLUDED) =====")
    for r in reports["prediction_timing_summary.csv"]:
        print(f"{r['model']} / {r['evaluation_resolution']}px: mean {r['mean_predict_wall_ms']} ms | "
              f"median {r['median_predict_wall_ms']} ms | first {r['first_call_ms']} ms")
    print(f"Repeated GT event records: {len(raw['details']):,} for {sum(totals):,} unique annotations across 30 policy cases.")
    print(f"Reports: {len(reports)} CSVs / {sum(expected_fixed.values()):,} analytical data rows + settings JSON")
    print(f"Prediction calls: {meta['inference_calls']}; direct rematch calls: {meta['rematch_calls']}")
    print(f"Reports saved: {out}")
    print("Smoke test completed; not a full evaluation." if smoke else
          "Day 34 controlled inference comparison completed. No labels, weights or policies changed.")


if __name__=="__main__":
    main()
