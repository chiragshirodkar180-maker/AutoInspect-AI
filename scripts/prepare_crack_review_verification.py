"""AutoInspect AI Day 28: targeted human review of Day 27 crack annotations.

Read-only training inputs. Produce a local HTML review packet with prior
judgments hidden, plus an exportable decision record. No label edits,
training, inference, new subset, or validation/test image access.
Requires the existing Day 23/27 audit and visualization scripts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import audit_crack_annotations as audit
import visualize_crack_annotation_audit as previous

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data/processed/evaluation/day27_crack_annotation_audit"
OUTPUT = ROOT / "data/processed/evaluation/day28_crack_review_verification"
SEED = 28
STRATA = previous.STRATA
CANDIDATE_QUOTAS = (2, 2, 1, 1)
EXPECTED = Counter(correct=34, ambiguous_class=8, loose_box=2,
                   incomplete_box=1, unclear_damage=1, uncertain=2)
DECISIONS = ("accept", "box_needs_review", "class_needs_review",
             "both_need_review", "unclear")
FIELDS = ("task_id", "review_id", "image", "annotation_index", "group",
          "geometry_stratum", "day27_status", "x_center", "y_center",
          "box_width", "box_height", "width", "height")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)),
                f"Malformed CSV header: {path}")
        rows = list(reader)
    require(rows and all(None not in r and None not in r.values() for r in rows),
            f"Malformed or empty CSV: {path}")
    return rows


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pick_cases(review):
    require(len(review) == 48 and len({r["image"] for r in review}) == 47,
            "Unexpected Day 27 review sample.")
    require(Counter(r["review_status"] for r in review) == EXPECTED,
            "Day 27 provisional review status counts changed.")
    flagged = [r for r in review if r["review_status"] != "correct"]
    used_images = {r["image"] for r in flagged}
    rng = random.Random(SEED)
    controls = []
    for stratum, quota in zip(STRATA, CANDIDATE_QUOTAS):
        available = sorted((r for r in review
                            if r["review_status"] == "correct"
                            and r["geometry_stratum"] == stratum),
                           key=lambda r: r["review_id"])
        rng.shuffle(available)
        chosen = []
        for row in available:
            if row["image"] not in used_images:
                chosen.append(row)
                used_images.add(row["image"])
                if len(chosen) == quota:
                    break
        require(len(chosen) == quota, f"Insufficient unique comparison cases for {stratum}.")
        controls.extend(chosen)
    cases = [(r, "priority") for r in flagged] + [(r, "comparison") for r in controls]
    rng.shuffle(cases)
    require(len(cases) == 20 and len({r["review_id"] for r, _ in cases}) == 20,
            "Unexpected verification selection.")
    return cases


def prepare_inputs():
    details, _, _, _, review = previous.load_reports(RUN)
    cases = pick_cases(review)
    report_index = {(r["image"], int(r["annotation_index"])): r for r in details}
    print("Day 27 reports and seeded review selection: verified.")
    images, current, _, records, label_hash, version = audit.load_dataset()
    images = images.resolve()
    require(label_hash == previous.LABEL_HASH, "Original training labels differ from Day 27.")
    live = {(r["image"], r["annotation_index"]): r for r in current}
    require(set(live) == set(report_index), "Original crack annotation identities changed.")
    manifest, display = [], []
    for i, (row, group) in enumerate(cases, 1):
        key = (row["image"], int(row["annotation_index"]))
        old, now = report_index[key], live[key]
        for field in ("day20", "day24", "width", "height", "exif_orientation",
                      "geometry_stratum"):
            require(str(now[field]) == old[field], f"Metadata changed: {key} {field}")
        for field in ("x_center", "y_center", "box_width", "box_height"):
            require(abs(float(old[field]) - float(now[field])) <= 1e-10,
                    f"Box coordinates changed: {key} {field}")
        require(now["exif_orientation"] == 1, f"Unsupported image orientation: {key}")
        image = (images / row["image"]).resolve()
        require(image.is_file() and image.is_relative_to(images), f"Invalid training path: {image}")
        rec = records[row["image"]]
        require(rec[key[1] - 1][0] == 2, f"Original target is not YOLO crack class 2: {key}")
        task_id = f"V{i:03d}"
        # Keep previous judgments in the private manifest, not in the review page.
        m = dict(task_id=task_id, review_id=row["review_id"], image=row["image"],
                 annotation_index=key[1], group=group,
                 geometry_stratum=row["geometry_stratum"], day27_status=row["review_status"])
        m.update({f: now[f] for f in ("x_center", "y_center", "box_width", "box_height",
                                     "width", "height")})
        manifest.append(m)
        other = []
        target = None
        for j, box in enumerate(rec, 1):
            left, top, right, bottom = audit.corners(box)
            coordinates = [left, top, right-left, bottom-top]
            if j == key[1]:
                target = coordinates
            else:
                other.append(coordinates)
        require(target is not None, f"Missing target: {key}")
        relative = Path(os.path.relpath(image, OUTPUT)).as_posix()
        display.append(dict(id=task_id, src=quote(relative, safe="/"),
                            width=now["width"], height=now["height"],
                            target=target, other=other))
    # Include selection and metadata in hash; also identify exact review CSV.
    packet_id = hashlib.sha256(json.dumps(
        {"manifest": manifest, "source_label_digest": label_hash,
         "review_csv_digest": digest(RUN / "review_completed.csv")},
        sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    settings = dict(day=28, split="train", seed=SEED, source_training_label_digest_sha256=label_hash,
                    source_review_csv_sha256=digest(RUN/"review_completed.csv"),
                    packet_id=packet_id, queue_size=len(manifest),
                    priority_cases=14, comparison_cases=6,
                    comparison_strata_quotas=dict(zip(STRATA,CANDIDATE_QUOTAS)),
                    ultralytics_version=version,
                    source_image_bytes_not_fingerprinted_on_day27=True,
                    decisions=list(DECISIONS), prior_judgments_hidden_on_review_page=True)
    return manifest, display, settings


HTML = r"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AutoInspect AI | Day 28 annotation verification</title>
<style>
:root{color-scheme:light;--ink:#173047;--muted:#52697b;--line:#dce5ed;--accent:#116f72}
*{box-sizing:border-box}body{margin:0;background:#edf2f6;color:var(--ink);font:15px system-ui,sans-serif}main{max-width:1450px;margin:auto;padding:24px}
h1{font-size:24px;margin:0 0 6px}h2{font-size:19px;margin:0 0 12px}p{line-height:1.5;margin:7px 0}.muted{color:var(--muted)}
header,.panel{background:white;border:1px solid var(--line);border-radius:14px;padding:18px}
header{margin-bottom:16px;display:flex;gap:24px;align-items:flex-start;justify-content:space-between;flex-wrap:wrap}
.layout{display:grid;grid-template-columns:minmax(0,1.65fr) minmax(320px,1fr);gap:16px}.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
button,a.button{font:inherit;border:1px solid #b8c8d3;background:white;color:var(--ink);border-radius:8px;padding:9px 12px;cursor:pointer;text-decoration:none}
button.primary{background:var(--accent);color:white;border-color:var(--accent)}button:disabled{opacity:.45;cursor:not-allowed}button:focus-visible,input:focus-visible,textarea:focus-visible,a:focus-visible{outline:3px solid #7ac5c6;outline-offset:2px}
.progress{height:8px;border-radius:99px;background:#e4ecef;overflow:hidden;margin:8px 0}.progress div{height:100%;background:var(--accent);transition:width .15s}
.viewport{overflow:auto;max-height:67vh;background:#122332;border-radius:9px;margin:12px 0;border:1px solid #bacbd5}
.stage{position:relative;width:100%;line-height:0}.stage img{width:100%;height:auto;display:block}.stage svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
svg rect{fill:none;vector-effect:non-scaling-stroke;stroke-width:2px}
svg .target{stroke:#00e4cf;stroke-width:3px}svg .other{stroke:#ffb65a;stroke-dasharray:4 3}label.option{display:block;border:1px solid var(--line);padding:10px 12px;margin:6px 0;border-radius:8px;cursor:pointer}
label.option small{display:block;color:var(--muted);margin-left:24px;margin-top:4px;line-height:1.35}label.option:has(input:checked){border-color:var(--accent);background:#eaf7f5}
textarea,input[type=text]{display:block;width:100%;padding:10px;border:1px solid #b8c8d3;border-radius:8px;font:inherit}
textarea{min-height:100px;resize:vertical;margin:6px 0 12px}input[type=text]{margin-top:6px}.error{color:#a22c27;min-height:20px}.status{min-height:20px;color:var(--accent)}
nav{display:grid;grid-template-columns:repeat(10,1fr);gap:4px;margin-top:16px}nav button{padding:8px 2px;font-size:12px}nav button.done{background:#e0f2ed;color:#175b49}nav button.current{border:2px solid var(--accent)}
.footer{margin-top:16px}.footer h2{margin-bottom:6px}.hidden{display:none}hr{border:0;border-top:1px solid var(--line);margin:16px 0}
@media(max-width:850px){main{padding:12px}.layout{grid-template-columns:1fr}.viewport{max-height:65vh}header{gap:8px}nav{grid-template-columns:repeat(10,1fr)}}
</style></head><body><main>
<header><div><h1>AutoInspect AI · Day 28</h1><p class="muted">Human verification of crack annotations</p></div>
<div style="min-width:230px"><b id="progressText">0 / 20 saved</b><div class="progress"><div id="progressBar" style="width:0"></div></div><small>Review one target box at a time.</small></div></header>
<div class="layout">
<section class="panel"><div class="row" style="justify-content:space-between"><h2 id="caseTitle">Case</h2><a id="originalLink" class="button" target="_blank" rel="noopener">Open original image</a></div>
<p class="muted">Teal = target crack label. Hide overlays to inspect the unmarked image.</p>
<div class="row"><label><input id="showTarget" type="checkbox" checked> Target box</label><label><input id="showOther" type="checkbox"> Other boxes</label><label>Zoom <input id="zoom" type="range" min="1" max="4" value="1" step=".25"> <span id="zoomValue">1×</span></label></div>
<div class="viewport" id="viewport"><div class="stage" id="stage"><img id="photo" alt="Original vehicle damage image"><svg id="overlay" viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true"></svg></div></div>
<p id="imageStatus" class="muted"></p><p id="imageError" class="error"></p>
<div class="row"><button id="prev">Previous</button><button id="next">Next</button></div>
<nav id="caseNav" aria-label="Review cases"></nav>
</section>
<section class="panel"><h2>Review decision</h2><p>Inspect the original image and the target box. Do not assume a large opening, overlap, thin box or nearby scratch is an error. If uncertain, leave the label for expert review.</p><form id="reviewForm">
<label class="option"><input name="decision" type="radio" value="accept"> Accept existing crack annotation<small>The visible crack is plausible and the box reasonably localizes the target.</small></label>
<label class="option"><input name="decision" type="radio" value="box_needs_review"> Bounding box needs review<small>Crack appears plausible, but the box appears loose, incomplete or misplaced.</small></label>
<label class="option"><input name="decision" type="radio" value="class_needs_review"> Damage class needs review<small>The damage may not qualify as a crack under a consistent rubric.</small></label>
<label class="option"><input name="decision" type="radio" value="both_need_review"> Both class and box need review<small>There is visual evidence suggesting both should be checked.</small></label>
<label class="option"><input name="decision" type="radio" value="unclear"> Unclear / needs expert review<small>Image evidence is insufficient to make a reliable judgment.</small></label>
<label for="notes"><b>Evidence notes (required)</b></label>
<textarea id="notes" placeholder="Describe the visible damage and why the decision follows from the image."></textarea>
<button class="primary" id="save" type="submit">Save decision &amp; next</button><p class="status" id="message" role="status"></p></form>
<hr><label for="reviewer"><b>Reviewer name or initials</b></label><input type="text" id="reviewer" maxlength="80" placeholder="Your name or initials">
<p class="muted">Decisions are kept in memory. Export a progress file before closing or refreshing.</p>
<div class="row"><button id="exportProgress">Export progress</button><button id="importBtn">Resume from file</button><input type="file" id="importFile" accept=".json,application/json" hidden></div>
<p><button id="exportComplete" class="primary" disabled>Export completed review</button></p><p class="error" id="exportError" role="alert"></p>
</section></div>
<section class="panel footer"><h2>Review boundaries</h2><p class="muted">Prior review outcomes are withheld from this page. Decisions are advisory, not automatic label corrections. Do not modify original CarDD labels and do not use reserved validation or test images. Keep the generated review files local.</p></section>
</main>
<script>
const DATA = __DATA__;
const IDS = DATA.cases.map(c=>c.id);
const ALLOWED = ["accept","box_needs_review","class_needs_review","both_need_review","unclear"];
const $ = id=>document.getElementById(id);
let position=0, saved={}, imageOK=false, dirty=false;
const form=$("reviewForm");
function copyDraft(){let chosen=form.querySelector("input[name=decision]:checked");return {decision:chosen?chosen.value:"",notes:$("notes").value.trim()}}
function hasUnsaved(){const cur=copyDraft(), old=saved[IDS[position]]||{decision:"",notes:""};return cur.decision!==old.decision||cur.notes!==old.notes}
function update(){
 const n=Object.keys(saved).length;
 $("progressText").textContent=n+" / "+IDS.length+" saved";
 $("progressBar").style.width=(100*n/IDS.length)+"%";
 $("exportComplete").disabled=n!==IDS.length||!$("reviewer").value.trim();
 $("caseNav").replaceChildren();
 IDS.forEach((id,i)=>{const b=document.createElement("button");b.type="button";b.textContent=id;b.className=(saved[id]?"done ":"")+(i===position?"current":"");b.onclick=()=>go(i);$("caseNav").append(b)});
 $("prev").disabled=position===0;$("next").disabled=position===IDS.length-1;
 $("save").disabled=!imageOK;
}
function draw(){
 const item=DATA.cases[position], svg=$("overlay");
 svg.replaceChildren();
 const rect=(coords,cls)=>{const r=document.createElementNS("http://www.w3.org/2000/svg","rect");["x","y","width","height"].forEach((key,i)=>r.setAttribute(key,coords[i]));r.setAttribute("class",cls);svg.append(r)};
 if($("showOther").checked)item.other.forEach(c=>rect(c,"other"));
 if($("showTarget").checked)rect(item.target,"target");
}
function show(){
 const item=DATA.cases[position], original=$("photo");
 $("caseTitle").textContent=item.id+" · "+(position+1)+" of "+IDS.length;
 imageOK=false;$("imageError").textContent="";$("message").textContent="";
 $("imageStatus").textContent="Loading original image…";
 original.onload=()=>{if(original.naturalWidth!==item.width||original.naturalHeight!==item.height){$("imageError").textContent="Image dimensions differ from audited metadata. Stop this case.";imageOK=false}else{imageOK=true;$("imageStatus").textContent="Original dimensions: "+item.width+" × "+item.height+" px";}update()};
 original.onerror=()=>{imageOK=false;$("imageError").textContent="Original image could not load. Open this page from its generated project folder.";update()};
 original.src=item.src;$("originalLink").href=item.src;
 $("zoom").value="1";$("stage").style.width="100%";$("zoomValue").textContent="1×";$("viewport").scrollLeft=0;$("viewport").scrollTop=0;
 $("showTarget").checked=true;$("showOther").checked=false;draw();
 form.querySelectorAll("input[name=decision]").forEach(r=>r.checked=r.value===(saved[item.id]||{}).decision);
 $("notes").value=(saved[item.id]||{}).notes||"";
 update();
}
function go(i){if(i<0||i>=IDS.length||i===position)return;if(hasUnsaved()&&!confirm("Discard the unsaved changes to this case?"))return;position=i;show()}
$("prev").onclick=()=>go(position-1);$("next").onclick=()=>go(position+1);
$("showTarget").onchange=draw;$("showOther").onchange=draw;
$("zoom").oninput=()=>{$("stage").style.width=(100*Number($("zoom").value))+"%";$("zoomValue").textContent=$("zoom").value+"×"};
$("reviewer").oninput=()=>{dirty=true;update()};
form.onsubmit=e=>{e.preventDefault();if(!imageOK)return;const v=copyDraft();
 if(!ALLOWED.includes(v.decision)||!v.notes){$("message").textContent="Select a decision and enter evidence notes.";return}
 saved[IDS[position]]=v;dirty=true;
 let next=IDS.findIndex((id,i)=>i>position&&!saved[id]);if(next<0)next=IDS.findIndex(id=>!saved[id]);
 if(next>=0){position=next;show()}else{$("message").textContent="All cases saved. Enter reviewer name and export completed review.";update()}};
function exportFile(complete){
 $("exportError").textContent="";
 if(hasUnsaved()){ $("exportError").textContent="Save the current case or discard its draft before exporting.";return}
 const reviewer=$("reviewer").value.trim();
 if(complete&&(Object.keys(saved).length!==IDS.length||!reviewer)){ $("exportError").textContent="Complete every case and enter reviewer name.";return}
 const data={schema:1,packet_id:DATA.packet_id,reviewer,decisions:IDS.filter(id=>saved[id]).map(id=>({task_id:id,decision:saved[id].decision,notes:saved[id].notes}))};
 const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));
 const a=document.createElement("a");a.href=url;a.download=complete?"review_decisions.json":"review_progress.json";document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);dirty=false;
 $("message").textContent="Export requested. Check your download folder.";
}
$("exportProgress").onclick=()=>exportFile(false);$("exportComplete").onclick=()=>exportFile(true);
$("importBtn").onclick=()=>$("importFile").click();
$("importFile").onchange=async()=>{let file=$("importFile").files[0];if(!file)return;try{
 if((dirty||hasUnsaved())&&!confirm("Replace current progress with the imported file?"))return;
 const obj=JSON.parse(await file.text());
 if(obj.schema!==1||obj.packet_id!==DATA.packet_id||typeof obj.reviewer!=="string"||!Array.isArray(obj.decisions)||obj.decisions.length>IDS.length)throw Error("Wrong review packet.");
 let restored={};for(const r of obj.decisions){if(!IDS.includes(r.task_id)||restored[r.task_id]||!ALLOWED.includes(r.decision)||typeof r.notes!=="string"||!r.notes.trim())throw Error("Invalid decision row.");restored[r.task_id]={decision:r.decision,notes:r.notes.trim()}}
 saved=restored;$("reviewer").value=obj.reviewer;position=Math.max(0,IDS.findIndex(id=>!saved[id]));dirty=false;show();$("exportError").textContent="";
 }catch(e){$("exportError").textContent=e.message}finally{$("importFile").value=""}};
window.addEventListener("beforeunload",e=>{if(dirty||hasUnsaved()){e.preventDefault();e.returnValue=""}});
show();
</script></body></html>"""


def render_html(display, settings):
    payload = json.dumps(dict(cases=display, packet_id=settings["packet_id"]),
                         ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")
    require(HTML.count("__DATA__") == 1, "HTML data placeholder changed.")
    return HTML.replace("__DATA__", payload)


def save_packet(manifest, display, settings):
    require(not OUTPUT.exists(), f"Output already exists: {OUTPUT}. Preserve it before rerunning.")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".day28_review_", dir=OUTPUT.parent))
    try:
        write_csv(stage/"review_manifest.csv", manifest, FIELDS)
        (stage/"review_settings.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
        (stage/"review.html").write_text(render_html(display,settings),encoding="utf-8")
        require(not OUTPUT.exists(),"Output appeared during generation.")
        stage.rename(OUTPUT)
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True)
        raise


def verify_decisions(path, manifest, settings):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    require(isinstance(data,dict) and data.get("schema")==1
            and data.get("packet_id")==settings["packet_id"],"Decision file is from another packet.")
    reviewer=data.get("reviewer")
    require(isinstance(reviewer,str) and bool(reviewer.strip()) and len(reviewer.strip())<=80,
            "Reviewer name or initials are required.")
    rows=data.get("decisions")
    require(isinstance(rows,list) and len(rows)==len(manifest),"Review must contain all 20 decisions.")
    idx={}
    valid_ids={m["task_id"] for m in manifest}
    for row in rows:
        require(isinstance(row,dict),"Invalid decision record.")
        key=row.get("task_id")
        require(isinstance(key,str) and key in valid_ids and key not in idx,"Unexpected or duplicate task ID.")
        decision,notes=row.get("decision"),row.get("notes")
        require(isinstance(decision,str) and decision in DECISIONS,"Unknown decision.")
        require(isinstance(notes,str) and bool(notes.strip()),"Missing evidence notes.")
        idx[key]=(decision,notes.strip())
    require(set(idx)==valid_ids,"Decision identities do not match packet.")
    result=[]
    for m in manifest:
        decision,notes=idx[m["task_id"]]
        result.append(dict(m,reviewer=reviewer.strip(),human_decision=decision,evidence_notes=notes))
    return result


def save_results(rows, settings, path):
    target=OUTPUT/"review_results"
    require(not target.exists(),f"Results already exist: {target}. Preserve them before rerunning.")
    stage=Path(tempfile.mkdtemp(prefix=".results_",dir=OUTPUT))
    try:
        write_csv(stage/"human_review_completed.csv",rows,(*FIELDS,"reviewer","human_decision","evidence_notes"))
        totals=Counter(r["human_decision"] for r in rows)
        groups={g:{d:sum(r["group"]==g and r["human_decision"]==d for r in rows)
                   for d in DECISIONS} for g in ("priority","comparison")}
        summary=dict(packet_id=settings["packet_id"],decision_file_sha256=digest(path),
                     reviewed_annotations=len(rows),decision_counts={d:totals[d] for d in DECISIONS},
                     groups=groups,original_labels_changed=False,
                     independent_expert_ground_truth=False,
                     interpretation="Targeted human review; no dataset-wide error rate, no automatic correction.")
        (stage/"verification_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        require(not target.exists(),"Results appeared during validation.")
        stage.rename(target)
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True)
        raise
    print("Validated human review decision counts:")
    for d in DECISIONS: print(f"  {d:22s} {totals[d]:2d}")
    print(f"Results saved to: {target}")
    print("No labels changed. Further expert review is required before any correction.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--dry-run",action="store_true",help="Validate source inputs without writing files.")
    group.add_argument("--validate",type=Path,metavar="DECISIONS_JSON",help="Validate and summarize completed human review.")
    args=p.parse_args()
    print("===== AUTOINSPECT AI - DAY 28 HUMAN CRACK REVIEW =====")
    manifest,display,settings=prepare_inputs()
    print(f"Original training label digest: {settings['source_training_label_digest_sha256']}")
    print(f"Review queue: {len(manifest)} annotations in {len({m['image'] for m in manifest})} images")
    print("Priority cases: 14 | Comparison cases: 6 | Seed: 28")
    print("Original labels and both source subset manifests verified.")
    if args.dry_run:
        print("Dry run completed successfully! No files created; no labels changed.")
        return
    if args.validate:
        existing=json.loads((OUTPUT/"review_settings.json").read_text(encoding="utf-8"))
        require(existing==settings,"Review settings differ from original packet.")
        require(read_csv(OUTPUT/"review_manifest.csv")==[{f:str(m[f]) for f in FIELDS} for m in manifest],
                "Review manifest differs from original selection.")
        path=args.validate.resolve()
        save_results(verify_decisions(path,manifest,settings),settings,path)
        return
    save_packet(manifest,display,settings)
    print(f"Review packet saved: {OUTPUT}")
    print(f"Open in your browser: {OUTPUT/'review.html'}")
    print("Day 28 review preparation completed successfully. Human decisions are pending.")


if __name__=="__main__":
    main()
