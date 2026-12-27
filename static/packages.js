"use strict";
const $=id=>document.getElementById(id);
let selected, busy=false, registry=[], runs=[];
async function api(url,body){const response=await fetch(url,body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});const result=await response.json();if(!response.ok)throw new Error(typeof result.detail==="string"?result.detail:JSON.stringify(result.detail));return result;}
function showError(error){$("message").textContent=error.message;$("status").textContent="Needs attention";}
function lock(value){busy=value;document.querySelectorAll("button,select,input,textarea").forEach(node=>node.disabled=value);}
async function load(){const reference=$("package").value;if(!reference)return;$("record").hidden=true;
$("record").open=false;
$("status").textContent='Ready';
selected=await api('/api/packages/'+encodeURIComponent(reference));
$("episodes").hidden=!selected.episodes?.length;
$("counts").textContent=`${selected.train.length} practice · ${selected.development.length} development · ${selected.final.length} final cases`;$("contract").textContent=JSON.stringify({instructions:selected.instructions,schema:selected.output_schema,provenance:selected.provenance},null,2);$("input").value=JSON.stringify(selected.train[0].input,null,2);$("expected").value=JSON.stringify(selected.train[0].expected,null,2);$("family").value=selected.train[0].family;$("checkpoint").replaceChildren(new Option('Base model','base'));const info=registry.find(row=>row.reference===reference);runs.filter(row=>row.status==='completed'&&row.adapter_manifest&&['train','adopt'].includes(row.operation)&&row.contract_hash===info.contract_hash).forEach(row=>$("checkpoint").append(new Option(`Checkpoint ${row.id}`,row.id)));$("message").textContent='Package loaded. New inputs have no semantic correctness label until reviewed.';}
function showRun(run) {
  $('record').hidden = false;
  $('result').textContent = JSON.stringify(run, null, 2);
  $('status').textContent = run.status;
  const metrics = run.metrics;
  if (run.status === 'completed' && run.policy === 'majority') {
    $('message').textContent = `Majority baseline accepted on ${metrics.accepted} of ${metrics.count} ${run.evaluation_split || 'final'} cases.`;
  } else if (run.status === 'completed' && run.policy === 'rules') {
    $('message').textContent = `Environment rules succeeded on ${metrics.success} of ${metrics.count} episodes.`;
  } else {
    $('message').textContent = run.error || 'Run recorded. Inspect validity and semantic correctness separately.';
  }
}
async function refresh(preferred){[registry,runs]=await Promise.all([api('/api/packages'),api('/api/package-runs')]);const previous=preferred||$("package").value;$("package").replaceChildren(...registry.map(row=>new Option(`${row.name} · ${row.reference.split('@')[1].slice(0,8)}`,row.reference)));if(registry.some(row=>row.reference===previous))$("package").value=previous;$("runs").replaceChildren(...runs.map(row=>{const tr=document.createElement('tr');[row.id,row.package.split('@')[0],row.operation,row.evaluation_split??(row.operation==='evaluate'?'final (legacy)':'—'),row.policy,row.status,row.metrics?`${row.metrics.accepted??row.metrics.success??'—'} / ${row.metrics.count}`:'—'].forEach(value=>{const td=document.createElement('td');td.textContent=value;tr.append(td);});tr.tabIndex=0;tr.onclick=async()=>{try{showRun(await api('/api/package-runs/'+row.id));}catch(error){showError(error);}};tr.onkeydown=event=>{if(event.key==='Enter')tr.click();};return tr;}));await load();}
async function operation(kind, policy){if(busy||!selected)return;lock(true);try{const model=$('checkpoint').value;let run=await api('/api/package-runs',{reference:$('package').value,operation:kind,policy:policy??(model==='base'?'base':'specialist'),checkpoint:policy||model==='base'?null:model,input:kind==='infer'?JSON.parse($('input').value):null,steps:Number($('steps').value)});$('status').textContent='Running';$('message').textContent=`${run.id} is running. Its snapshot and results are saved locally.`;while(['queued','running'].includes(run.status)){await new Promise(resolve=>setTimeout(resolve,1500));run=await api('/api/package-runs/'+run.id);showRun(run);}await refresh();showRun(run);}catch(error){showError(error);}finally{lock(false);}}
$('package').onchange=()=>load().catch(showError);$('infer').onclick=()=>operation('infer');$('evaluate').onclick=()=>operation('evaluate');$('qualify').onclick=()=>operation('qualify');$('train').onclick=()=>operation('train','base');$('episodes').onclick=()=>operation('episodes','rules');
$('majority').onclick=()=>operation('evaluate','majority');
$('upload').onchange=async()=>{const file=$('upload').files[0];if(!file)return;lock(true);try{const result=await api('/api/packages',JSON.parse(await file.text()));await refresh(result.reference);$('message').textContent='Imported an immutable task package. No model call or training was started.';}catch(error){showError(error);}finally{lock(false);}};
$('correct').onclick=async()=>{lock(true);try{const result=await api('/api/packages/'+encodeURIComponent($('package').value)+'/corrections',{case:{id:'correction-'+Date.now(),family:$('family').value,input:JSON.parse($('input').value),expected:JSON.parse($('expected').value),provenance:$('provenance').value}});await refresh(result.reference);$('message').textContent='Created a new practice-data version. Previous checkpoints and final data remain unchanged.';}catch(error){showError(error);}finally{lock(false);}};
refresh().catch(showError);
