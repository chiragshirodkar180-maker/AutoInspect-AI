"""AutoInspect AI — Day 32: verify selected class-specific confidence policies.

Re-filter real minimum-confidence post-NMS detections and directly rematch
every saved policy on the original validation split. Never train or evaluate
the reserved test split. Full predictions/counts are checked against the
Day 32 table-derived plan; cross-class diagnostic error types are measured
anew. Smoke test is separate and never compared with full validation counts.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import compare_crack_focused_confidence as audit
import visualize_crack_focused_confidence as prior_charts
import optimize_class_specific_confidence as planner

ROOT = audit.ROOT
OUTPUT = audit.EVAL / "day32_class_specific_confidence_verification"
POLICIES = planner.POLICIES
NAMES = tuple(audit.NAMES)
MODELS = audit.MODELS
SIZES = audit.RESOLUTIONS
T = audit.THRESHOLDS
EVENTS = ("true_positive", *audit.previous.ERROR_TYPES)
GT_EVENTS = audit.GT_EVENTS
COUNTS = audit.COUNTS
WEAK = audit.WEAK
BASELINE = "best_global_f1"
STRATA = audit.STRATA
TRANSITIONS = ("both_matched", "baseline_only", "candidate_only", "neither_matched")
GROUPS = tuple((name, (i,)) for i, name in enumerate(NAMES)) + (
    ("weak classes", WEAK), ("all classes", tuple(range(len(NAMES)))),
)
PLAN_FILES = (
    "experiment_settings.json", "policy_comparison.csv",
    "per_class_policy_comparison.csv", "policy_effect_vs_best_global.csv",
    "pooled_optimizer_trace.csv",
)
KEY = ("model", "evaluation_resolution", "policy")
DELTA_FIELDS = (
    "true_positives", "false_positives", "false_negatives",
    "precision_percent", "recall_percent", "f1_percent", "macro_f1_percent",
    "weak_class_recall_percent", "crack_true_positives", "crack_false_positives",
    "crack_false_negatives", "crack_precision_percent", "crack_recall_percent",
    "crack_f1_percent",
)
require = audit.require


def policy_key(row):
    return row["model"], int(row["evaluation_resolution"]), row["policy"]


def index_unique(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        require(k not in result, f"Duplicate row: {k}")
        result[k] = row
    return result


def policy_rows(case, name, options):
    """Same count schema as the planning script; options may be live counts."""
    identity = {**case, "policy": name}
    pooled = planner.metrics(options, audit.score, WEAK)
    per = [audit.score(o.tp, o.fp, o.gt - o.tp) for o in options]
    require(all(sum(r[k] for r in per) == pooled[k] for k in planner.COUNT_KEYS),
            f"Inconsistent pooled totals: {identity}")
    c = per[2]
    overall = {**identity, **pooled,
               **{"crack_" + k: c[k] for k in (
                   "true_positives", "false_positives", "false_negatives",
                   "precision_percent", "recall_percent", "f1_percent")}}
    classes = [{**identity, "class_id": i, "class": NAMES[i],
                "threshold": o.threshold, **per[i]} for i, o in enumerate(options)]
    return overall, classes


def effect_rows(overall):
    indexed = index_unique(overall, policy_key)
    return [
        {"model": m, "evaluation_resolution": size, "baseline_policy": BASELINE,
         "policy": p, **{"delta_" + k: round(indexed[m,size,p][k] -
                                             indexed[m,size,BASELINE][k],4)
                        for k in DELTA_FIELDS}}
        for m in MODELS for size in SIZES for p in POLICIES if p != BASELINE
    ]


def verify_inputs(args):
    """Reconstruct every saved policy and verify current input identity."""
    plan_dir = args.plan_dir.resolve()
    require(plan_dir.is_dir(), f"Missing Day 32 plan directory: {plan_dir}")
    plan_hashes = {name: audit.digest(plan_dir / name) for name in PLAN_FILES}
    plan = audit.read_json(plan_dir / "experiment_settings.json")
    expected = {
        "day":32, "stage":"policy_planning", "dataset_split":"validation",
        "table_derived":True, "new_inference_calls":0, "test_evaluated":False,
        "independent_test_result":False, "training_performed":False,
        "protected_input_files_unchanged":True, "label_hashes_unchanged":True,
        "models":list(MODELS), "evaluation_resolutions":list(SIZES),
        "evaluated_images":810, "evaluated_annotations":1744,
        "class_names":list(NAMES), "class_counts":dict(zip(NAMES,COUNTS)),
        "thresholds":list(T), "inference_confidence":T[0],
        "fixed_comparison_threshold":audit.FIXED,
        "match_iou":audit.previous.MATCH_IOU, "lower_iou":audit.previous.LOWER_IOU,
        "nms_iou":audit.previous.NMS_IOU, "max_det":audit.previous.MAX_DET,
        "policies":planner.POLICY_DESCRIPTION,
        "grid_combinations_per_model_resolution":len(T)**len(NAMES),
        "source_count_reproducibility":{"checks":1680,"differences":0},
    }
    for k,v in expected.items():
        require(plan.get(k)==v, f"Unexpected Day 32 plan setting: {k}")
    day31_dir = Path(args.day31_dir or plan["validated_source_day31"]).resolve()
    source_hashes = {n:audit.digest(day31_dir/n) for n in planner.SOURCE_FILES}
    require(plan.get("day31_source_sha256")==source_hashes,
            "A Day 31 source report differs from the policy planning run")
    source_args = SimpleNamespace(limit=None, **{
        k:Path(getattr(args,k) or plan[k]).resolve()
        for k in ("day25_dir","day26_dir","day30_dir")
    })
    (files, hashes, provenance, _, _, full, loaded, val,
     old_report, protected) = audit.verify_inputs(source_args)
    require(len(files)==810 and plan["checkpoint_sha256"]==hashes
            and plan["validation_manifest_sha256"]==provenance["validation_manifest_sha256"]
            and plan["validation_label_sha256"]==provenance["validation_label_sha256"],
            "Day 32 policy plan no longer matches checkpoint/dataset identities")
    meta31 = audit.read_json(day31_dir/"experiment_settings.json")
    require(meta31["checkpoint_sha256"]==hashes
            and meta31["validation_manifest_sha256"]==provenance["validation_manifest_sha256"]
            and meta31["validation_label_sha256"]==provenance["validation_label_sha256"],
            "Day 31 metadata differs from current verified inputs")
    oi, ci, old_errors, *_ = prior_charts.load_reports(day31_dir, source_args.day26_dir)
    planned, planned_class, trace, vectors = [], [], [], {}
    for m in MODELS:
        for size in SIZES:
            case = dict(model=m,evaluation_resolution=size)
            groups = tuple(tuple(planner.Option(t,
                    int(ci[m,size,t,c]["ground_truth"]),
                    int(ci[m,size,t,c]["true_positives"]),
                    int(ci[m,size,t,c]["false_positives"])) for t in T)
                           for c in range(len(NAMES)))
            selected, steps = planner.select_policies(groups,T,audit.FIXED)
            require(steps[-1]["maximum_integer_residual"]==0,"Invalid optimizer certificate")
            trace.extend({**case,**r} for r in steps)
            for p, opts in selected.items():
                vectors[m,size,p] = tuple(o.threshold for o in opts)
                a,b=policy_rows(case,p,opts)
                planned.append(a)
                planned_class.extend(b)
                if p in ("fixed_025",BASELINE):
                    require(planner.count_tuple(a)==planner.count_tuple(oi[m,size,opts[0].threshold]),
                            f"Global policy differs from Day 31: {m}/{size}/{p}")
    expected_vectors = {k:dict(zip(NAMES,v)) for k,v in vectors.items()}
    saved_vectors = index_unique(plan["policy_thresholds"],policy_key)
    require(set(saved_vectors)==set(expected_vectors) and all(
        saved_vectors[k]["thresholds"]==v for k,v in expected_vectors.items()),
        "Saved Day 32 threshold vectors differ from recomputed optimum")
    prior_charts.reconcile(plan_dir,"policy_comparison.csv",planned,KEY)
    prior_charts.reconcile(plan_dir,"per_class_policy_comparison.csv",planned_class,
                           (*KEY,"class_id"))
    prior_charts.reconcile(plan_dir,"policy_effect_vs_best_global.csv",effect_rows(planned),
                           (*KEY,"baseline_policy"))
    prior_charts.reconcile(plan_dir,"pooled_optimizer_trace.csv",trace,
                           ("model","evaluation_resolution","iteration"))
    protected.update({str(day31_dir/n):h for n,h in source_hashes.items()})
    protected.update({str(plan_dir/n):h for n,h in plan_hashes.items()})
    audit.comparison.verify_protected(protected)
    require(args.limit is None or 0<args.limit<len(files),
            "--limit must be between 1 and 809")
    print("Day 31 historical checks: 1,680/1,680 matched.")
    print("Day 32 plan rederived: 30 overall rows, 180 class rows, 24 effects,")
    print("30 threshold vectors and all six zero-residual optimizer certificates.")
    print("All planned counts, thresholds and optimizer traces match the saved plan.")
    return SimpleNamespace(files=files if args.limit is None else files[:args.limit],
                           hashes=hashes, provenance=provenance, full=full,loaded=loaded,
                           val=val,old_report=old_report,protected=protected,
                           plan_dir=plan_dir,day31_dir=day31_dir,source_args=source_args,
                           source_hashes=source_hashes,plan_hashes=plan_hashes,
                           planned=index_unique(planned,policy_key),
                           planned_class=index_unique(planned_class,lambda r:(*policy_key(r),int(r["class_id"]))),
                           old_errors=old_errors,vectors=vectors)


def retained_predictions(preds, vector):
    # Exactly reproduce the Day 31 filter: at .01 retain the model's original
    # minimum-threshold detections; all higher thresholds use strict >.
    return [p for p in preds
            if vector[p.class_id]==T[0] or p.confidence>vector[p.class_id]]


def stratum(g):
    return ("small_and_thin" if g["small"] and g["thin"] else
            "small_only" if g["small"] else "thin_only" if g["thin"] else "neither")


def transition(before,after):
    x,y=before=="true_positive",after=="true_positive"
    return ("both_matched" if x and y else "baseline_only" if x else
            "candidate_only" if y else "neither_matched")


def evaluate_case(model_name,size,files,vectors,YOLO):
    """One prediction call per image; each distinct policy rematched once."""
    prev=audit.previous
    model=YOLO(str(audit.CHECKPOINTS[model_name]))
    require(prev.class_names(model.names)==NAMES,"Unexpected checkpoint class mapping")
    case=dict(model=model_name,evaluation_resolution=size)
    counts={p:prev.new_counts() for p in POLICIES}
    hist={p:Counter() for p in POLICIES}
    gt_hist={p:Counter() for p in POLICIES}
    geometry_hist=Counter()
    pair_hist=Counter()
    details,cracks=[],[]
    gt_totals=Counter()
    capped=0
    distinct=len(set(vectors[p] for p in POLICIES))
    start=time.perf_counter()
    print(f"\nEvaluating {model_name} / {size}px: {len(files)} images, {distinct} distinct policies...")
    for i,path in enumerate(files,1):
        result=model.predict(source=str(path),imgsz=size,conf=T[0],iou=prev.NMS_IOU,
                             max_det=prev.MAX_DET,device="cpu",verbose=False,save=False)[0]
        height,width=result.orig_shape
        gt=prev.read_ground_truth(prev.LABELS/(path.stem+".txt"),width,height)
        preds=prev.read_predictions(result)
        capped+=int(len(preds)>=prev.MAX_DET)
        gt_totals.update(g.class_id for g in gt)
        geoms=[prev.geometry(g,width,height) for g in gt]
        cache={}
        records={}
        for p in POLICIES:
            vector=vectors[p]
            if vector not in cache:
                retained=retained_predictions(preds,vector)
                events=prev.match_events(gt,retained,prev.MATCH_IOU,prev.LOWER_IOU)
                cache[vector]=(retained,events)
            retained,events=cache[vector]
            prev.record_events(counts[p],hist[p],gt,retained,events)
            gt_events={}
            for event in events:
                idx=event.gt_index
                if idx is None:
                    continue
                require(idx not in gt_events and event.error_type in GT_EVENTS,
                        "Duplicate or invalid GT event")
                g=gt[idx]
                pred=retained[event.pred_index] if event.pred_index is not None else None
                gt_events[idx]=event.error_type
                gt_hist[p][g.class_id,event.error_type]+=1
                if g.class_id==2:
                    geometry_hist[p,stratum(geoms[idx]),event.error_type]+=1
                details.append({**case,"policy":p,"image":path.name,
                    "gt_index":idx,"class_id":g.class_id,"class":NAMES[g.class_id],
                    "image_width":width,"image_height":height,**geoms[idx],
                    "event":event.error_type,"gt_class_threshold":vector[g.class_id],
                    "paired_prediction_class":NAMES[pred.class_id] if pred is not None else "",
                    "paired_prediction_confidence":pred.confidence if pred is not None else "",
                    "paired_prediction_threshold":vector[pred.class_id] if pred is not None else "",
                    "event_iou_or_overlap":event.iou if event.iou is not None else ""})
            require(set(gt_events)==set(range(len(gt))),"Missing GT event")
            records[p]=gt_events
        # Compare the same annotated object within a model/resolution case.
        for p in POLICIES:
            if p==BASELINE:
                continue
            for idx,g in enumerate(gt):
                before,after=records[BASELINE][idx],records[p][idx]
                state=transition(before,after)
                for group,ids in GROUPS:
                    if g.class_id in ids:
                        pair_hist[p,group,state]+=1
                if g.class_id==2:
                    cracks.append({**case,"baseline_policy":BASELINE,"policy":p,
                                   "image":path.name,"gt_index":idx,**geoms[idx],
                                   "baseline_event":before,"candidate_event":after,
                                   "transition":state})
        if i==1 or i%50==0 or i==len(files):
            print(f"Processed {i}/{len(files)}")
    overall,classes,errors,geometry,paired=[],[],[],[],[]
    by_policy={}
    pc={}
    total_gt=sum(gt_totals.values())
    for p in POLICIES:
        opts=[]
        for c,h in enumerate(counts[p]):
            require(h["gt"]==gt_totals[c] and h["tp"]+h["fn"]==h["gt"]
                    and h["tp"]+h["fp"]==h["pred"],"Direct class count mismatch")
            require(sum(gt_hist[p][c,e] for e in GT_EVENTS)==h["gt"]
                    and gt_hist[p][c,"true_positive"]==h["tp"],"Detailed GT count mismatch")
            opts.append(planner.Option(vectors[p][c],h["gt"],h["tp"],h["fp"]))
        a,b=policy_rows(case,p,tuple(opts))
        h=hist[p]
        pair=sum(h[e] for e in audit.previous.ERROR_TYPES[:3])
        require(a["ground_truth"]==total_gt and a["true_positives"]==h["true_positive"]
                and a["false_positives"]==pair+h["extra_overlapping_prediction"]+h["unmatched_prediction"]
                and a["false_negatives"]==pair+h["missed_ground_truth"],"Direct error counts disagree")
        overall.append(a)
        classes.extend(b)
        by_policy[p]=a
        pc[p]=b
        errors.extend({**case,"policy":p,"error_type":e,"count":h[e]} for e in EVENTS)
        for s in STRATA:
            subtotal={e:geometry_hist[p,s,e] for e in GT_EVENTS}
            n=sum(subtotal.values())
            tp=subtotal["true_positive"]
            geometry.append({**case,"policy":p,"stratum":s,"ground_truth":n,
                             "true_positives":tp,"false_negatives":n-tp,
                             "recall_percent":round(100*tp/n,4) if n else "",
                             **{e:subtotal[e] for e in GT_EVENTS[1:]}})
        gs=geometry[-len(STRATA):]
        require(sum(r["ground_truth"] for r in gs)==b[2]["ground_truth"]
                and sum(r["true_positives"] for r in gs)==b[2]["true_positives"],
                "Exclusive crack stratum totals disagree")
        print(f"{p:23} Pooled F1 {a['f1_percent']:.2f}% | Macro F1 {a['macro_f1_percent']:.2f}% "
              f"| Crack F1 {a['crack_f1_percent']:.2f}%")
    for p in POLICIES:
        if p==BASELINE:
            continue
        for group,ids in GROUPS:
            h={t:pair_hist[p,group,t] for t in TRANSITIONS}
            n=sum(h.values())
            a=h["both_matched"]+h["baseline_only"]
            b=h["both_matched"]+h["candidate_only"]
            require(n==sum(gt_totals[c] for c in ids)
                    and a==sum(pc[BASELINE][c]["true_positives"] for c in ids)
                    and b==sum(pc[p][c]["true_positives"] for c in ids),
                    "Paired policy totals disagree")
            paired.append({**case,"baseline_policy":BASELINE,"policy":p,
                           "class_group":group,"ground_truth":n,**h,
                           "baseline_true_positives":a,"candidate_true_positives":b,
                           "net_tp_change":b-a})
    require(len(details)==len(POLICIES)*total_gt and
            len(cracks)==(len(POLICIES)-1)*gt_totals[2],"Unexpected GT detail length")
    if capped:
        print(f"WARNING: {capped} images reached max_det at initial confidence.")
    return dict(overall=overall,classes=classes,errors=errors,details=details,
                geometry=geometry,paired=paired,cracks=cracks,
                case={**case,"checkpoint":audit.CHECKPOINTS[model_name].relative_to(ROOT).as_posix(),
                      "images_analyzed":len(files),"ground_truth_annotations":total_gt,
                      "class_counts":dict(zip(NAMES,[gt_totals[c] for c in range(len(NAMES))])),
                      "images_reaching_max_det":capped,"distinct_policies":distinct,
                      "inference_calls":len(files),"rematch_calls":distinct*len(files),
                      "elapsed_seconds":round(time.perf_counter()-start,2)})


def count_checks(overall,classes,planned,planned_class):
    rows=[]
    for scope,actual,expected in (
        ("overall",index_unique(overall,policy_key),planned),
        ("class",index_unique(classes,lambda r:(*policy_key(r),int(r["class_id"]))),planned_class),
    ):
        require(set(actual)==set(expected),"Direct policy count identities differ")
        for k,row in actual.items():
            for metric in planner.COUNT_KEYS:
                a,b=int(expected[k][metric]),int(row[metric])
                rows.append({"model":k[0],"evaluation_resolution":k[1],"policy":k[2],
                             "scope":scope,"class_id":k[3] if scope=="class" else "",
                             "metric":metric,"planned_count":a,"direct_count":b,
                             "difference":b-a,"match":int(a==b)})
    return rows


def global_error_checks(errors,vectors,old_errors):
    rows=[]
    actual=index_unique(errors,lambda r:(*policy_key(r),r["error_type"]))
    for m in MODELS:
        for size in SIZES:
            for p in ("fixed_025",BASELINE):
                vector=vectors[m,size,p]
                require(len(set(vector))==1,"Global policy is not uniform")
                threshold=vector[0]
                for e in EVENTS:
                    a=old_errors[m,size,threshold,e]
                    b=actual[m,size,p,e]["count"]
                    rows.append(dict(model=m,evaluation_resolution=size,policy=p,
                                     threshold=threshold,error_type=e,day31_count=a,
                                     direct_count=b,difference=b-a,match=int(a==b)))
    return rows


def check_gt_identity(results):
    reference=None
    for result in results:
        identities={}
        for row in result["details"]:
            key=row["image"],row["gt_index"]
            value=tuple(row[k] for k in ("class_id","image_width","image_height",
                         "projected_area","projected_short_side","small","thin"))
            require(identities.setdefault(key,value)==value,"GT geometry differs across policies")
        require(len(identities)==result["case"]["ground_truth_annotations"],"Missing GT identity")
        if reference is None:
            reference=identities
        require(identities==reference,"GT identity differs between model/resolution cases")


def recheck_inputs(verified):
    audit.comparison.verify_protected(verified.protected)
    after=audit.comparison.day30.verify_labels(verified.full,verified.loaded,
                                               verified.val,verified.old_report)
    require(all(verified.provenance[k]==v for k,v in after.items()),
            "Original/selected label hashes changed")
    _,path_hash,label_hash=audit.previous.val_paths_and_hashes()
    require((path_hash,label_hash)==(verified.provenance["validation_manifest_sha256"],
                                      verified.provenance["validation_label_sha256"]),
            "Validation path or label identity changed")
    require(all(audit.digest(p)==verified.hashes[m] for m,p in audit.CHECKPOINTS.items()),
            "Checkpoint changed")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir",type=Path,default=planner.OUTPUT)
    parser.add_argument("--day31-dir",type=Path)
    for name in ("day25","day26","day30"):
        parser.add_argument(f"--{name}-dir",type=Path)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run",action="store_true")
    mode.add_argument("--limit",type=int,help="Use first N sorted validation images in a separate smoke run.")
    args=parser.parse_args()
    print("===== AUTOINSPECT AI - DAY 32 DIRECT MIXED-CONFIDENCE VERIFICATION =====")
    verified=verify_inputs(args)
    files=verified.files
    smoke=args.limit is not None
    print(f"Checkpoints: {len(MODELS)} | evaluation resolutions: {SIZES}")
    print(f"Policies: {len(POLICIES)} | logical cases: {len(verified.vectors)}")
    print(f"Images per model/size: {len(files)} | inference calls: {len(files)*len(MODELS)*len(SIZES)}")
    print(f"Initial confidence: {T[0]:.2f}; per-class post-NMS filtering; match IoU: {audit.previous.MATCH_IOU:.2f}")
    print("No training, label changes or reserved TEST evaluation.")
    if args.dry_run:
        recheck_inputs(verified)
        print("Dry run completed successfully! No inference performed or reports created.")
        return
    import torch
    import ultralytics
    from ultralytics import YOLO
    started=time.perf_counter()
    results=[]
    for m in MODELS:
        for size in SIZES:
            vectors={p:verified.vectors[m,size,p] for p in POLICIES}
            results.append(evaluate_case(m,size,files,vectors,YOLO))
    check_gt_identity(results)
    all_rows={k:[row for result in results for row in result[k]]
              for k in ("overall","classes","errors","details","geometry","paired","cracks")}
    cases=[r["case"] for r in results]
    require(len(cases)==6 and len(all_rows["overall"])==30 and len(all_rows["classes"])==180
            and len(all_rows["errors"])==210 and len(all_rows["geometry"])==120
            and len(all_rows["paired"])==192,"Missing policy results")
    totals=tuple(cases[0]["class_counts"][n] for n in NAMES)
    require(all(r["class_counts"]==cases[0]["class_counts"] for r in cases),"GT class totals differ")
    require(smoke or totals==COUNTS,"Unexpected full validation annotation totals")
    require(len(all_rows["details"])==sum(totals)*30
            and len(all_rows["cracks"])==totals[2]*24,"Incomplete policy GT or crack transition rows")
    comparisons=[] if smoke else count_checks(all_rows["overall"],all_rows["classes"],
                                               verified.planned,verified.planned_class)
    historical=[] if smoke else global_error_checks(all_rows["errors"],verified.vectors,verified.old_errors)
    require(smoke or (len(comparisons)==1050 and len(historical)==84),"Missing count verification checks")
    differences=sum(not r["match"] for r in comparisons)
    error_differences=sum(not r["match"] for r in historical)
    status="not_checked_smoke" if smoke else "match" if differences+error_differences==0 else "different"
    recheck_inputs(verified)

    out=OUTPUT.with_name(OUTPUT.name+"_smoke") if smoke else OUTPUT
    if out.exists():
        out=out.with_name(f"{out.name}_{datetime.now():%Y%m%d_%H%M%S_%f}")
    out.mkdir(parents=True,exist_ok=False)
    for filename,rows in (
        ("policy_comparison.csv",all_rows["overall"]),
        ("per_class_policy_comparison.csv",all_rows["classes"]),
        ("policy_error_types.csv",all_rows["errors"]),
        ("policy_effect_vs_best_global.csv",effect_rows(all_rows["overall"])),
        ("ground_truth_policy_details.csv",all_rows["details"]),
        ("crack_geometry_recall.csv",all_rows["geometry"]),
        ("paired_policy_summary.csv",all_rows["paired"]),
    ):
        audit.write_csv(out/filename,rows)
    audit.write_csv(out/"crack_policy_transitions.csv",all_rows["cracks"],
        ["model","evaluation_resolution","baseline_policy","policy","image","gt_index",
         "projected_area","projected_short_side","small","thin","baseline_event",
         "candidate_event","transition"])
    audit.write_csv(out/"planned_count_check.csv",comparisons,
        ["model","evaluation_resolution","policy","scope","class_id","metric",
         "planned_count","direct_count","difference","match"])
    audit.write_csv(out/"global_error_check.csv",historical,
        ["model","evaluation_resolution","policy","threshold","error_type",
         "day31_count","direct_count","difference","match"])
    meta=dict(day=32,stage="direct_policy_verification",dataset_split="validation",
              table_derived=False,smoke_test=smoke,training_performed=False,
              test_evaluated=False,independent_test_result=False,
              models=list(MODELS),evaluation_resolutions=list(SIZES),
              policies=planner.POLICY_DESCRIPTION,
              policy_thresholds=[dict(model=m,evaluation_resolution=size,policy=p,
                                      thresholds=dict(zip(NAMES,v)))
                                 for (m,size,p),v in verified.vectors.items()],
              plan_dir=str(verified.plan_dir),day31_dir=str(verified.day31_dir),
              day25_dir=str(verified.source_args.day25_dir),
              day26_dir=str(verified.source_args.day26_dir),
              day30_dir=str(verified.source_args.day30_dir),
              day31_source_sha256=verified.source_hashes,
              day32_plan_sha256=verified.plan_hashes,
              checkpoint_sha256=verified.hashes,
              validation_manifest_sha256=verified.provenance["validation_manifest_sha256"],
              validation_label_sha256=verified.provenance["validation_label_sha256"],
              original_validation_images=810,original_validation_annotations=1744,
              evaluated_images=len(files),evaluated_annotations=sum(totals),
              evaluated_class_counts=dict(zip(NAMES,totals)),
              inference_confidence=T[0],match_iou=audit.previous.MATCH_IOU,
              lower_iou=audit.previous.LOWER_IOU,nms_iou=audit.previous.NMS_IOU,
              max_det=audit.previous.MAX_DET,device="cpu",geometry_projection=480,
              small_area_threshold=1024,thin_short_side_threshold=16,
              threshold_grid=list(T),fixed_comparison_threshold=audit.FIXED,
              ultralytics_version=ultralytics.__version__,pytorch_version=str(torch.__version__),
              cases=cases,inference_calls=sum(r["inference_calls"] for r in cases),
              rematch_calls=sum(r["rematch_calls"] for r in cases),
              protected_input_files_unchanged=True,label_hashes_unchanged=True,
              planned_count_check=dict(status="not_checked_smoke" if smoke else
                                       "match" if differences==0 else "different",
                                       checks=len(comparisons),differences=differences),
              global_error_check=dict(status="not_checked_smoke" if smoke else
                                      "match" if error_differences==0 else "different",
                                      checks=len(historical),differences=error_differences),
              elapsed_seconds=round(time.perf_counter()-started,2),
              note="One fresh minimum-confidence inference per image per checkpoint/resolution. "
                   "Class-specific filters applied to retained post-NMS predictions, then the "
                   "Day 31 matcher rerun for each distinct threshold vector; identical vectors "
                   "share a matching result. Counts and cross-class diagnostic errors use direct "
                   "predictions, not AP/mAP. All thresholds were selected on this same validation "
                   "split in the planning stage; exact agreement is reproducibility, not independent "
                   "test evidence. No deployment threshold changes. The test split remains unused.")
    with (out/"experiment_settings.json").open("x",encoding="utf-8") as f:
        json.dump(meta,f,indent=2)
        f.write("\n")
    print("\n===== DIRECT VALIDATION POLICY COMPARISON =====")
    print("Model   Size   Policy                    Pooled F1    Macro F1    Crack F1     TP     FP     FN")
    for r in all_rows["overall"]:
        print(f"{r['model']:7} {r['evaluation_resolution']:4}px {r['policy']:23} "
              f"{r['f1_percent']:10.2f}% {r['macro_f1_percent']:10.2f}% {r['crack_f1_percent']:10.2f}% "
              f"{r['true_positives']:6} {r['false_positives']:6} {r['false_negatives']:6}")
    if not smoke:
        print("\n===== DAY 30 / 480PX CRACK TRADE-OFF =====")
        for r in all_rows["overall"]:
            if r["model"]=="Day 30" and r["evaluation_resolution"]==480:
                print(f"{r['policy']:23} Crack TP {r['crack_true_positives']}/177 | "
                      f"FP {r['crack_false_positives']} | FN {r['crack_false_negatives']} | "
                      f"F1 {r['crack_f1_percent']:.2f}%")
    print(f"Planned policy counts: {meta['planned_count_check']}")
    print(f"Day 31 global errors: {meta['global_error_check']}")
    print(f"Fresh inference calls: {meta['inference_calls']}; direct rematch calls: {meta['rematch_calls']}")
    print(f"Reports saved: {out}")
    if smoke:
        print("Smoke test completed. No full-run reproducibility claims.")
    elif status=="match":
        print("Day 32 direct verification completed successfully. No labels or weights changed.")
    else:
        raise SystemExit("Direct count/error differences found. Reports retained for investigation; verification NOT passed.")


if __name__=="__main__":
    main()
