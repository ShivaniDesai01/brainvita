"use strict";
const $=id=>document.getElementById(id);
const labels={glioma:"Glioma",meningioma:"Meningioma",notumor:"No tumor",pituitary:"Pituitary"};
const order=["glioma","meningioma","notumor","pituitary"];
let file=null,url=null,result=null,busy=false,saved=false,ready=false,recordEpoch=0;
const percent=x=>Number.isFinite(Number(x))?(100*Number(x)).toFixed(2)+"%":"—";
function message(id,text){$(id).textContent=text;}
function el(tag,text,cls){const x=document.createElement(tag);if(text!==undefined)x.textContent=text;if(cls)x.className=cls;return x;}
async function api(path, options={}){
  const res=await fetch(path,{cache:"no-store",...options,headers:{...(options.headers||{}),"X-BrainVita-Request":"1"}});
  let body;
  try{body=await res.json();}catch{throw Error("The local server did not return a valid response.");}
  if(!res.ok)throw Error(body.error?.message||"Request failed.");
  return body;
}
function buttons(){
  $("scan-button").disabled=busy||!file||!ready;
  $("save-button").disabled=busy||!result||saved;
  $("reset").disabled=busy;
  $("choose").disabled=busy;
  $("replace").disabled=busy;
  $("file").disabled=busy;
  $("explain").disabled=busy;
  $("scan-button").textContent=busy?"Running scan…":"Run scan →";
  $("save-button").textContent=saved?"Saved to records":"Save result to records";
}
function clearResult(){
  result=null;saved=false;$("result").hidden=true;$("empty-result").hidden=false;$("explanation-panel").hidden=true;
  $("heatmaps").replaceChildren();$("bars").replaceChildren();message("warnings","");
  $("result-status").textContent=file?"Ready to scan":"Awaiting image";buttons();
}
function loadFile(f){
  if(busy)return;
  if(!f)return;
  if(url)URL.revokeObjectURL(url);
  file=null;url=null;$("file").value="";$("input-preview").removeAttribute("src");$("preview-wrap").hidden=true;$("upload-placeholder").hidden=false;$("file-info").hidden=true;clearResult();
  message("scan-message","");
  if(f.size===0||f.size>16*1024*1024){message("scan-message","Select a nonempty image up to 16 MiB.");return;}
  if(!["image/jpeg","image/png",""].includes(f.type)||(!f.type&&!/\.(jpe?g|png)$/i.test(f.name))){message("scan-message","Only JPEG and PNG images are supported.");return;}
  file=f;url=URL.createObjectURL(f);$("input-preview").src=url;$("preview-wrap").hidden=false;$("upload-placeholder").hidden=true;
  $("file-info").hidden=false;$("file-info").textContent=f.name+" · "+(f.size/1024).toFixed(1)+" KiB";
  $("result-status").textContent="Ready to scan";buttons();
}
function reset(){
  if(busy)return;
  if(url)URL.revokeObjectURL(url);
  file=null;url=null;$("file").value="";$("input-preview").removeAttribute("src");$("file-info").hidden=true;
  $("preview-wrap").hidden=true;$("upload-placeholder").hidden=false;message("scan-message","");clearResult();
}
function addMap(title,base64,detail){
  if(!base64)return;
  const fig=el("figure"),img=el("img");img.src="data:image/png;base64,"+base64;img.alt=title;
  fig.append(img,el("figcaption",title+(detail?" · "+detail:"")));$("heatmaps").append(fig);
}
function renderResult(data){
  const q=data.prediction,m=data.model;
  if(!q||!m||!order.includes(q.class)||typeof q.tumor_flag!=="boolean"||!Number.isFinite(q.calibrated_tumor_probability))throw Error("Unexpected prediction response.");
  result=data;saved=false;
  $("empty-result").hidden=true;$("result").hidden=false;$("result-status").textContent="Scan complete";
  $("tumor-signal").textContent=q.tumor_flag?"Tumor flagged by model":"No tumor flagged by model";
  $("predicted-class").textContent=labels[q.class];
  $("tumor-score").textContent=percent(q.calibrated_tumor_probability);
  $("decision-note").textContent=q.tumor_flag?"Research classification only. This does not determine malignancy or establish a diagnosis.":"A no-tumor prediction does not rule out disease.";
  $("bars").replaceChildren();
  for(const c of order){
    const v=q.calibrated_class_probabilities[c],row=el("div",undefined,"bar-row"+(q.class===c?" is-decision":""));
    const track=el("div",undefined,"bar-track"),fill=el("div",undefined,"bar-fill");
    fill.style.width=Math.max(0,Math.min(100,Number(v)*100))+"%";
    track.append(fill);row.append(el("span",labels[c]),track,el("span",percent(v),"bar-val"));$("bars").append(row);
  }
  $("result-meta").textContent=m.model_name+" · "+m.preprocessing+" · calibrated decision threshold "+percent(m.calibrated_tumor_threshold)+" · "+Number(data.elapsed_seconds).toFixed(2)+" s";
  $("warnings").textContent=(data.warnings||[]).join(" · ");
  $("heatmaps").replaceChildren();
  addMap("Model input",data.model_input_png_base64,"224 × 224");
  const exp=data.explanation;
  if(exp){
    const detail=v=>v.positive_attribution?"Positive attribution":"No positive attribution";
    addMap("Tumor attribution",exp.tumor.png_base64,detail(exp.tumor));
    addMap("No-tumor attribution",exp.notumor.png_base64,detail(exp.notumor));
    if(exp.subtype)addMap(labels[exp.subtype.label]+" attribution",exp.subtype.png_base64,detail(exp.subtype));
  }
  $("explanation-panel").hidden=!data.model_input_png_base64&&!exp;
  $("map-note").textContent=exp?exp.notice:"Grad-CAM was not requested. Only the preprocessed input is shown.";
  $("explanation-panel").querySelector("h2").textContent=exp?"Visual attribution":"Model input preview";
  $("explanation-panel").querySelector("p").textContent=exp?"Positive coarse Grad-CAM activation, independently normalized. These maps are not tumor boundaries or validated localization.":"The image as prepared by the locked preprocessing pipeline.";
}
async function scan(){
  if(busy||!file||!ready)return;
  clearResult();busy=true;buttons();$("result-status").textContent="Running scan";message("scan-message","Processing locally. The first scan may take longer.");
  try{
    const data=await api("/api/predict?explain="+($("explain").checked?"1":"0"),{method:"POST",headers:{"Content-Type":"application/octet-stream"},body:file});
    renderResult(data);message("scan-message","");
  }catch(e){clearResult();message("scan-message",e.message);$("result-status").textContent="Scan unsuccessful";}
  finally{busy=false;buttons();}
}
async function records(){
  const epoch=++recordEpoch;
  message("records-message","");
  try{
    const data=await api("/api/records");
    if(epoch!==recordEpoch)return;
    const body=$("record-body");body.replaceChildren();
    $("record-count").textContent=data.records.length+" record"+(data.records.length===1?"":"s");
    $("empty-records").hidden=data.records.length>0;
    for(const r of data.records){
      const tr=el("tr"),id=String(r.id).padStart(3,"0"),date=new Date(r.created_at);
      const label=el("td",r.case_label,"label-cell");label.title=r.case_label;
      tr.append(el("td",id),label,el("td",date.toLocaleString([], {dateStyle:"medium",timeStyle:"short"})),el("td",r.tumor_flag?"Tumor flagged":"No tumor flagged"),el("td",labels[r.predicted_class]||r.predicted_class),el("td",percent(r.tumor_probability)));
      const actions=el("td"),del=el("button","Delete","table-delete");del.setAttribute("aria-label","Delete scan "+id);
      del.onclick=async()=>{if(!confirm("Delete scan "+id+"?"))return;del.disabled=true;try{await api("/api/records/"+r.id,{method:"DELETE"});await records();}catch(e){message("records-message",e.message);del.disabled=false;}};
      actions.append(del);tr.append(actions);body.append(tr);
    }
  }catch(e){message("records-message",e.message);}
}
function navigate(){
  const page=["home","scan","records"].includes(location.hash.slice(1))?location.hash.slice(1):"home";
  for(const id of ["home","scan","records"])$(id).hidden=id!==page;
  document.querySelectorAll("nav a").forEach(a=>a.dataset.page===page?a.setAttribute("aria-current","page"):a.removeAttribute("aria-current"));
  $("breadcrumb").textContent={home:"Overview",scan:"New scan",records:"Saved records"}[page];
  if(page==="records")records();
}
async function status(){
  try{const data=await api("/api/status");ready=data.ready===true;$("status-dot").className="status-dot ready";message("engine-status","Engine verified");message("engine-name",data.model.model_name);}
  catch{$("status-dot").className="status-dot offline";message("engine-status","Engine unavailable");message("engine-name","Check the local server");ready=false;}
  buttons();
}
$("choose").onclick=$("replace").onclick=()=>{if(!busy)$("file").click();};
$("file").onchange=e=>loadFile(e.target.files[0]);
$("reset").onclick=reset;$("scan-button").onclick=scan;
$("drop-zone").addEventListener("dragover",e=>{e.preventDefault();if(!busy)$("drop-zone").classList.add("dragging");});
$("drop-zone").addEventListener("dragleave",()=> $("drop-zone").classList.remove("dragging"));
$("drop-zone").addEventListener("drop",e=>{e.preventDefault();$("drop-zone").classList.remove("dragging");loadFile(e.dataTransfer.files[0]);});
document.addEventListener("paste",e=>{if($("scan").hidden||busy||$("save-dialog").open||["INPUT","TEXTAREA"].includes(e.target.tagName))return;const item=[...e.clipboardData.items].find(x=>x.kind==="file"&&x.type.startsWith("image/"));if(item){e.preventDefault();loadFile(item.getAsFile());}});
$("save-button").onclick=()=>{if(result&&!saved){$("case-label").value="";message("save-error","");$("save-dialog").showModal();$("case-label").focus();}};
$("cancel-save").onclick=()=>$("save-dialog").close();
$("save-form").onsubmit=async e=>{
  e.preventDefault();if(!result||saved)return;
  $("confirm-save").disabled=true;$("cancel-save").disabled=true;message("save-error","");
  try{await api("/api/records",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({case_label:$("case-label").value,result_id:result.result_id})});saved=true;$("save-dialog").close();buttons();location.hash="records";}
  catch(e){message("save-error",e.message);}
  finally{$("confirm-save").disabled=false;$("cancel-save").disabled=false;}
};
window.addEventListener("hashchange",navigate);
navigate();status();
