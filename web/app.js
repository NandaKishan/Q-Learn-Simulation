'use strict';
const $=id=>document.getElementById(id), offline=Boolean(window.QLEARN_REPLAY);
const keys=['original','optimised','target'], names=['Original','Retuned','Target'];
const colors=['#b8a0f6','#60dfc2','#ffbd79'],fmt=(x,d=3)=>Number(x).toFixed(d);
let liveDrift=[],v,historyRows=[],ion=0,idx=0,timer=0,busy=false,tab='dynamics',runId='demo';
const prepNames={neel:'Néel',zeros:'All zero',ones:'All one',plus:'Product |+⟩',state1:'State 1',state2:'State 2',local:'Ion 1 excited'};
function metrics(id,pairs){$(id).innerHTML=pairs.map(([k,x])=>'<div class="metric">'+k+'<strong>'+x+'</strong></div>').join('');}
function definitions(id,pairs){$(id).innerHTML=pairs.map(([k,x])=>'<div><dt>'+k+'</dt><dd>'+x+'</dd></div>').join('');}
function table(id,head,rows){$(id).innerHTML='<thead><tr>'+head.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody>';}
function plot(id,x,series,xlabel,ylabel,range=null,marker=null){
  if(!x.length){$(id).replaceChildren();return;}
  const W=900,H=225,L=56,R=16,T=19,B=45;
  const all=series.flatMap(s=>s.y);let [lo,hi]=range||[Math.min(...all),Math.max(...all)];if(hi===lo){hi+=.5;lo-=.5;}
  const x0=x[0], x1=x.length>1?x.at(-1):x0+1;
  const px=z=>L+(W-L-R)*(z-x0)/(x1-x0),py=z=>T+(H-B-T)*(1-(z-lo)/(hi-lo));
  let s='<svg class="plot" viewBox="0 0 '+W+' '+H+'" role="img" aria-label="'+ylabel+' against '+xlabel+'"><g font-family="monospace" font-size="12" fill="#acb7c6">';
  for(let k=0;k<=4;k++){const y=lo+(hi-lo)*k/4; s+='<path stroke="#2a3846" d="M '+L+' '+py(y)+' H '+(W-R)+'"/><text x="'+(L-6)+'" y="'+(py(y)+4)+'" text-anchor="end">'+Number(y.toFixed(hi-lo<.1?5:2))+'</text>';}
  for(let k=0;k<=4;k++){const t=x0+(x1-x0)*k/4;s+='<text x="'+px(t)+'" y="'+(H-24)+'" text-anchor="middle">'+Number(t.toFixed(2))+'</text>';}
  s+='<text x="'+L+'" y="12">'+ylabel+'</text><text x="'+W/2+'" y="'+(H-3)+'" text-anchor="middle">'+xlabel+'</text></g>';
  series.forEach(d=>{s+='<polyline fill="none" stroke="'+d.color+'" stroke-width="2.5" points="'+d.y.map((y,i)=>px(x[i]).toFixed(2)+','+py(y).toFixed(2)).join(' ')+'"/>';if(x.length<10)d.y.forEach((y,i)=>{s+='<circle fill="'+d.color+'" cx="'+px(x[i])+'" cy="'+py(y)+'" r="3"/>';});});
  if(marker!==null)s+='<path stroke="#eaf4f1" stroke-dasharray="3 5" d="M '+px(x[marker])+' '+T+' V '+(H-B)+'"/>';
  $(id).innerHTML=s+'</svg>';
}
function tint(z){const base=[39,54,69],edge=z>=0?[88,223,186]:[150,117,239];return 'rgb('+base.map((n,i)=>Math.round(n+(edge[i]-n)*Math.min(1,Math.abs(z)))).join(',')+')';}
function stop(){clearInterval(timer);timer=0;$('play').textContent='Play';}
function selectTab(name){
  tab=name;stop();stopNN();stopChallenge();document.querySelectorAll('[data-tab]').forEach(b=>{const on=b.dataset.tab===tab;b.setAttribute('aria-pressed',on);$(b.dataset.tab).hidden=!on;});
  if(v&&tab==='dynamics')dynamics();
}
document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>selectTab(b.dataset.tab));
function pairIndex(){let j=Number($('pair').value)-1;if(j===ion){j=(ion+1)%10;$('pair').value=String(j+1);}return v.pairs.findIndex(p=>p[0]===Math.min(ion,j)+1&&p[1]===Math.max(ion,j)+1);}
function setCursor(i){idx=Math.min(v.times.length-1,Math.max(0,i));$('time').value=$('rTime').value=idx;if(tab==='readout')readout();else dynamics();}
function dynamics(){
  const track=v.tracks[$('model').value],t=v.times[idx],axis=$('axis').value.toLowerCase(),isPair=axis==='zz';
  $('timeVal').textContent=fmt(t,2)+' ms';$('pair').hidden=!isPair;
  const k=isPair?pairIndex():ion;
  [...$('ions').children].forEach((b,j)=>{b.style.setProperty('--glow',tint(track.z[idx][j]));b.setAttribute('aria-pressed',j===ion);b.title='Ion '+(j+1)+' · ⟨Z⟩ '+fmt(track.z[idx][j]);});
  $('traceTitle').textContent=isPair?'Pair '+v.pairs[k].join('–')+' · ZZ correlation':'Ion '+(ion+1)+' · ⟨'+axis.toUpperCase()+'⟩';
  definitions('inspect',[['Selected ion',ion+1],['Local ⟨Z⟩',fmt(track.z[idx][ion])],['Target-state overlap',fmt(track.overlap?track.overlap[idx]:1,4)],['Half-chain entropy',fmt(track.entropy[idx])+' bits']]);
  const target=v.tracks.target[axis].map(row=>row[k]);
  const curves=keys.map(name=>v.tracks[name][axis].map(row=>row[k]));
  const errors=curves.map(values=>values.map((value,i)=>value-target[i]));
  const rms=values=>Math.hypot(...values)/Math.sqrt(values.length);
  const delta=$('spinMode').value==='error';
  const magnitude=Math.max(0.0001,...errors.flat().map(Math.abs))*1.08;
  const label=isPair?'⟨ZZ⟩':'⟨'+axis.toUpperCase()+'⟩';
  plot('spinPlot',v.times,(delta?errors:curves).map((y,j)=>({color:colors[j],y})),'Evolution time (ms)',(delta?'Δ':'')+label,delta?[-magnitude,magnitude]:[-1,1],idx);
  metrics('spinErrors',[['Original RMS error',fmt(rms(errors[0]),4)],['Retuned RMS error',fmt(rms(errors[1]),4)],['Target at cursor',fmt(target[idx],4)]]);
  const canvas=$('space'),ctx=canvas.getContext('2d'),w=canvas.width/v.times.length,h=canvas.height/10;
  track.z.forEach((row,time)=>row.forEach((z,site)=>{ctx.fillStyle=tint(z);ctx.fillRect(time*w,site*h,w+1,h-.5);}));
  ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.strokeRect(idx*w+1,ion*h+1,w-2,h-2);
  $('spanTime').textContent='0 – '+v.times.at(-1)+' ms';
}
function identify(){
  const h=historyRows,k=Number($('term').value)||0,latest=h.at(-1);
  metrics('idMetrics',[['Settings admitted',latest?.settings||0],['Identifiable directions',(latest?.rank||0)+' / 100'],['Equation rows',latest?.rows||0],['Archived shots',Number(latest?.shots||0).toLocaleString()]]);
  plot('identPlot',h.map(r=>r.settings),[{color:colors[1],y:h.map(r=>r.coefficients[k])}],'Archived settings admitted',v.labels[k]+' (rad/s)');
  table('fits',['Settings','Equations','Rank','Condition number',v.labels[k]+' (rad/s)'],h.map(d=>[d.settings,d.rows,d.rank,d.condition?fmt(d.condition,2):'Underdetermined',fmt(d.coefficients[k],2)]));
}
function retuning(){
  const s=v.summary,o=s.optimisation,verify=v.verification;
  metrics('lossMetrics',[['Original mismatch',fmt(o.initial,2)],['Retuned mismatch',fmt(o.final,2)],['Reduction',o.reduction_pct===null?'n/a':fmt(o.reduction_pct,1)+'%']]);
  plot('lossPlot',o.history.map((_,i)=>i),[{color:colors[1],y:o.history}],'Accepted iteration','Weighted loss (rad/s)²');
  $('optInfo').textContent=(o.converged?'Converged':'Stopped')+' after '+o.iterations+' iterations. Each coefficient family carries one third of the total weight.';
  table('actuators',['Virtual control','Applied','Bound','Unit'],o.names.map((n,i)=>[n,fmt(o.controls[i],3),'±'+o.bounds[i],o.units[i]]));
  definitions('check',[['Original refit target loss',fmt(verify.original.target_loss,2)],['Retuned refit target loss',fmt(verify.optimised.target_loss,2)],['Shots / setting / time',verify.original.shots_per_setting],['Retuned refit rank',verify.optimised.rank],['Retuned fit-to-plant RMSE',fmt(verify.optimised.coefficient_rmse,2)+' rad/s']]);
  $('compare').innerHTML='<table id="compareTable"></table>';table('compareTable',['Metric','Original','Retuned'],[['Local Z RMSE','z_target_rmse'],['Pair ZZ RMSE','zz_target_rmse'],['Endpoint overlap','endpoint_overlap'],['Endpoint distribution TV','endpoint_tv']].map(([n,k])=>[n,fmt(s.stats.original[k],4),fmt(s.stats.optimised[k],4)]));
  coeff();
}
function coeff(){
  const f=$('family').value,start={B:0,XX:10,YY:55}[f],end={B:10,XX:55,YY:100}[f];
  table('coeff',['Term','Original (rad/s)','Retuned','Design target'],v.labels.slice(start,end).map((n,j)=>[n,...['source','retuned','target'].map(k=>fmt(v[k][j+start],2))]));
}
function readout(){
  const key=$('readModel').value,d=v.tracks[key],n=v.summary.config.shots,pr=d.probability[idx];
  $('rTimeVal').textContent=fmt(v.times[idx],2)+' ms';
  $('hist').innerHTML=d.basis[idx].map((bit,j)=>'<div class="histrow"><span>'+bit.toString(2).padStart(10,'0')+'</span><i style="width:'+100*pr[j]/pr[0]+'%"></i><small>'+fmt(pr[j]*100,2)+'% · '+d.frequencies[idx][j]+' shots</small></div>').join('');
  metrics('readMetrics',[['Shots at this time',n],['Exact ⟨Z₁⟩',fmt(d.z[idx][0])],['Sampled ⟨Z₁⟩',fmt(d.shotZ[idx][0])],['Sampled ⟨Z₁Z₂⟩',fmt(d.shotZZ[idx][0])],['Exact ⟨Z₁Z₂⟩',fmt(d.zz[idx][0])]]);
}
function drift(rows){
  if(!rows.length)return;
  const rms=k=>Math.sqrt(rows.reduce((s,r)=>s+r[k]**2,0)/rows.length);
  metrics('driftMetrics',[['Control cycle',rows.length],['Open-loop RMS',fmt(rms('drift'),1)+' rad/s'],['Post-update RMS',fmt(rms('residual'),1)+' rad/s']]);
  plot('driftPlot',rows.map(r=>r.cycle),['drift','residual','command'].map((k,i)=>({color:colors[i],y:rows.map(r=>r[k])})),'Feedback cycle','Field offset (rad/s)');
  table('driftTable',['Cycle','Pre-update residual','Shot-based estimate','New command','Post-update residual'],rows.map(r=>[r.cycle,...['prior_residual','estimate','command','residual'].map(k=>fmt(r[k],1))]));
}
function pulses(){
  const p=v.pulse;for(const id of ['pulsePlot','pulseTable','pulseMetrics','pulseInfo'])$(id).replaceChildren();
  if(!p){$('pulseInfo').textContent='The GRAPE experiment was disabled for this run.';return;}
  metrics('pulseMetrics',[['Static endpoint overlap',fmt(p.initial,5)],['Shaped endpoint overlap',fmt(p.verified_final,5)],['Slice duration',fmt(p.slice_ms,3)+' ms']]);
  plot('pulsePlot',p.history.map((_,i)=>i),[{color:colors[1],y:p.history}],'Accepted GRAPE iteration','Squared state overlap');
  $('pulseTable').innerHTML='<table id="pulseValues"></table>';table('pulseValues',['Slice','Gradient Z (rad/s)','Staggered Z (rad/s)'],p.pulses.map((r,i)=>[i+1,...r.map(x=>fmt(x,2))]));
  $('pulseInfo').textContent=(p.converged?'Converged':'Stopped')+' after '+p.iterations+' accepted iterations. Limits ±250 rad/s per channel. The final pulse sequence was propagated independently to check the overlap. Solver status: '+p.message;
}
let nnRows=[],nnIndex=0,nnTimer=0;
const modeDirect='Direct neural';
function stopNN(){clearInterval(nnTimer);nnTimer=0;$('cyclePlay').textContent='Play cycles';}
let challengeRows = [], challengeIndex = 3, challengeTimer, challengeSeed, challengeShots;
const referenceCycleCount = 14;

function stopChallenge() {
  clearInterval(challengeTimer);
  challengeTimer = null;
  $('challengePlay').textContent = 'Play challenge';
}

function inspectCycle(index) {
  challengeIndex = Math.max(0, Math.min(index, challengeRows.length - 1));
  renderChallenge();
}

function challengeChart() {
  const width = Math.min(960, Math.max(340, document.documentElement.clientWidth - 60));
  const height = width < 500 ? 235 : 260, left = 42, right = width - 17;
  const top = 52, bottom = height - 36;
  const x = cycle => left + (cycle - 1) * (right - left) / (referenceCycleCount - 1);
  const values = challengeRows.flatMap(r => [r.off_rmse, r.before_rmse, r.post_rmse]);
  const peak = Math.max(5, 5 * Math.ceil(Math.max(...values) / 5));
  const y = value => bottom - value * (bottom - top) / peak;
  let svg = '<svg class="challenge-svg" role="img" aria-label="Hamiltonian RMS error in rad/s over feedback cycles, comparing feedback off, before command and after command" viewBox="0 0 '+width+' '+height+'"><g font-family="system-ui" font-size="12" fill="#adbdc9">';
  svg += '<rect x="'+x(4)+'" y="24" width="'+(x(11)-x(4))+'" height="'+(bottom-24)+'" fill="#ffbd79" opacity=".065"/>';
  for (const [cycle, label] of [[1,'Quiet'],[4,'Drift applied'],[11,'Released']]) {
    svg += '<text x="'+(x(cycle)+3)+'" y="19">'+label+'</text>';
    if (cycle>1) svg += '<path stroke="#96734f" stroke-dasharray="3 4" d="M '+x(cycle)+' 24 V '+bottom+'"/>';
  }
  for (let i=0;i<=4;i++) {
    const val=peak*i/4;
    svg+='<path stroke="#31404c" d="M '+left+' '+y(val)+' H '+right+'"/><text x="'+(left-6)+'" y="'+(y(val)+4)+'" text-anchor="end">'+Number(val.toFixed(2))+'</text>';
  }
  svg+='<text x="4" y="40">rad/s</text>';
  for(const cycle of [1,4,7,10,14]) svg+='<text x="'+x(cycle)+'" y="'+(bottom+17)+'" text-anchor="middle">'+cycle+'</text>';
  svg+='<text x="'+(width/2)+'" y="'+(height-1)+'" text-anchor="middle">Feedback cycle</text></g>';
  for (const [field,color] of [['off_rmse',colors[2]],['before_rmse',colors[0]],['post_rmse',colors[1]]]) {
    let path='';
    challengeRows.forEach((r,i)=>{
      if(!i) path='M '+x(r.cycle)+' '+y(r[field]);
      else if(field==='off_rmse') path+=' H '+x(r.cycle)+' V '+y(r[field]);
      else path+=' L '+x(r.cycle)+' '+y(r[field]);
    });
    svg+='<path d="'+path+'" fill="none" stroke="'+color+'" stroke-width="2.7"'+(field==='before_rmse'?' stroke-dasharray="6 4"':'')+'/>';
  }
  const r=challengeRows[challengeIndex];
  svg+='<path stroke="#ced7dd" stroke-dasharray="2 4" d="M '+x(r.cycle)+' '+top+' V '+bottom+'"/>';
  for(const [field,color] of [['off_rmse',colors[2]],['before_rmse',colors[0]],['post_rmse',colors[1]]]) {
    svg+='<circle cx="'+x(r.cycle)+'" cy="'+y(r[field])+'" r="4" stroke="#101820" fill="'+color+'"/>';
  }
  const panel=$('challengePlot');
  panel.innerHTML=svg+'</svg>';
  panel.firstElementChild.onclick=e=>{
    if(busy)return;
    const bounds=e.currentTarget.getBoundingClientRect();
    const p=(e.clientX-bounds.left)*width/bounds.width;
    stopChallenge();inspectCycle(Math.round((p-left)*13/(right-left)));
  };
}

function renderChallenge() {
  if(!challengeRows.length)return;
  const r=challengeRows[challengeIndex], component=Number($('challengeDirection').value);
  $('challengeCycle').max=challengeRows.length;
  $('challengeCycle').value=r.cycle;
  $('challengeCursor').textContent=r.cycle+' / '+referenceCycleCount;
  for(const [id,start,end] of [['jumpQuiet',1,3],['jumpOn',4,10],['jumpOff',11,14]]) {
    $(id).setAttribute('aria-pressed',r.cycle>=start&&r.cycle<=end);
    $(id).disabled=busy||challengeRows.length<start;
  }
  challengeChart();
  const unit=value=>fmt(value,2)+' rad/s';
  metrics('challengeNumbers',[['Feedback off',unit(r.off_rmse)],['Before this command',unit(r.before_rmse)],['After neural command',unit(r.post_rmse)]]);
  $('challengeInfo').textContent='Hamiltonian RMS deviation from the experimental reference across 100 terms; 28 can move. Seed '+challengeSeed+' · '+challengeShots+' shots per basis. Cycles 4–10 inject +84 rad/s uniform Z, −44 rad/s Z gradient and +40.5 rad/s nearest-neighbour XY. With zero injected drift, finite-shot estimates can still trigger a correction.';
  const xs=challengeRows.map(row=>row.cycle);
  plot('challengeIdentify',xs,[['observed',colors[2]],['estimate',colors[0]],['corrected',colors[1]]].map(([key,color])=>({color,y:challengeRows.map(row=>row[key][component])})),'Feedback cycle','Drift (rad/s)',null,challengeIndex);
  metrics('challengeTerms',[['True drift at probe',unit(r.observed[component])],['Network estimate',unit(r.estimate[component])],['New actuator setting',unit(r.command[component])],['Residual after command',unit(r.corrected[component])]]);
}

function challengeEvidence() {
  const n=v.neural, b=n.benchmark, paired=n.paired_evidence;
  if(!paired){$('challengeEvidence').replaceChildren();return;}
  const rows=Object.entries(paired).map(([name,p])=>{
    const baseline=name==='Feedback off'?b.open_rms:b.aggregate[name].rms;
    return [name,fmt(baseline,2),fmt(b.aggregate[modeDirect].rms,2),fmt(p.gain,2)+'%',
            fmt(p.ci[0],2)+'% to '+fmt(p.ci[1],2)+'%',p.wins+' / '+p.runs];
  });
  table('challengeEvidence',['Compare with','Baseline rad/s','Trained rad/s','RMS reduction','95% paired interval','Runs won'],rows);
}

function loadChallenge(data) {
  const exists=Boolean(data?.rows?.length);
  $('challenge').querySelectorAll(':scope > .panel').forEach(panel=>{panel.hidden=!exists;});
  $('challengeUnavailable').hidden=exists;
  challengeRows=exists?data.rows:[];
  if(!exists)return;
  challengeSeed=data.seed;challengeShots=data.shots_per_basis;
  inspectCycle(data.first_on-1);
  challengeEvidence();
}

function initChallenge() {
  $('challengeDirection').onchange=renderChallenge;
  $('challengeCycle').oninput=e=>{stopChallenge();inspectCycle(Number(e.target.value)-1);};
  for(const [id,index] of [['jumpQuiet',0],['jumpOn',3],['jumpOff',10]]) {
    $(id).onclick=()=>{stopChallenge();inspectCycle(index);};
  }
  $('challengePlay').onclick=()=>{
    if(challengeTimer){stopChallenge();return;}
    inspectCycle(0);$('challengePlay').textContent='Pause';
    challengeTimer=setInterval(()=>{
      if(challengeIndex+1>=challengeRows.length){stopChallenge();return;}
      inspectCycle(challengeIndex+1);
    },800);
  };
  $('toChallenge').onclick=()=>{selectTab('challenge');$('tabs').scrollIntoView({block:'start'});};
  window.addEventListener('resize',()=>{if(tab==='challenge'&&challengeRows.length)challengeChart();});
}

function nnRender(){
 if(!nnRows.length)return;
 const j=Math.min(nnIndex,nnRows.length-1),r=nnRows[j],term=Number($('nTerm').value)||0;
 $('cycle').max=nnRows.length;$('cycle').value=j+1;$('cycleVal').textContent=(j+1)+' / '+nnRows.length;
 const xs=nnRows.map(x=>x.cycle);
 plot('nPlot',xs,[['true_H',colors[2]],['estimated_H',colors[0]],['implemented_H',colors[1]]].map(([field,color])=>({color,y:nnRows.map(x=>x[field][term])})),'Feedback cycle',v.labels[term]+' (rad/s)',null,j);
 metrics('termNumbers',[['Hidden H',fmt(r.true_H[term],1)],['Estimated H',fmt(r.estimated_H[term],1)],['After feedback',fmt(r.implemented_H[term],1)]]);
 $('controllerNow').innerHTML='<table id="commands"></table>';table('commands',['Direction','Estimate','New command'],['Uniform Z','Z gradient','Nearest XY'].map((label,i)=>[label,fmt(r.estimate[i],2),fmt(r.command[i],2)]));
 definitions('overlapNumbers',[['Units','rad/s'],['100-coefficient residual RMS',fmt(r.post_rmse,2)+' rad/s'],['Probe overlap before → after',fmt(r.before_overlap,5)+' → '+fmt(r.after_overlap,5)],['Fresh-shot audit rank',r.audit_rank+' / 100']]);
 table('currentH',['Term','Hidden at probe','Network estimate','Predicted after','Applied plant','Independent refit'],v.labels.map((l,i)=>[l,...['true_H','estimated_H','inferred_post_H','implemented_H','audit_H'].map(k=>fmt(r[k][i],3))]));
 const dim=Number($('latentDirection').value),amplitude=Math.max(...r.latent.map(Math.abs),1e-10);
 $('latentBar').innerHTML=r.latent.map((h,i)=>'<i tabindex="0" title="Latent '+(i+1)+': '+fmt(h,4)+'" style="background:'+tint(h/amplitude)+'"></i>').join('');
 const ranking=r.attribution.map((a,i)=>[i,a[dim]]).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1]));
 table('latentTable',['Latent coordinate','Activation','Contribution (rad/s)'],ranking.slice(0,5).map(([i,a])=>[i+1,fmt(r.latent[i],4),fmt(a,2)]));
 $('latentMath').textContent='All 48 contributions sum to '+fmt(ranking.reduce((s,a)=>s+a[1],0),2)+' rad/s. Intercept '+fmt(r.intercept[dim],2)+' rad/s. Final bounded estimate '+fmt(r.estimate[dim],2)+' rad/s.';
 $('featureBar').innerHTML=r.features.map((p,i)=>'<i tabindex="0" title="Feature '+(i+1)+': '+fmt(p,3)+'" style="background:'+tint(2*p-1)+'"></i>').join('');
}
function setNN(rows,at){nnRows=rows;nnIndex=Math.max(0,Math.min(at,rows.length-1));nnRender();}
function median(a){const t=[...a].sort((x,y)=>x-y);const k=Math.floor(t.length/2);return t.length%2?t[k]:(t[k-1]+t[k])/2;}
function nnBench(){
 const n=v.neural,b=n.benchmark,group=$('benchScope').value==='many',s=group?b.aggregate:n.scores;
 const open=group?b.open_rms:n.open_rms,main=s[modeDirect];
 metrics('neuralPerf',[['Feedback disabled',fmt(open,2)+' rad/s'],['Neural feedback',fmt(main.rms,2)+' rad/s'],['Residual RMS reduction',fmt(100*(1-main.rms/open),1)+'%']]);
 table('ablation',['Observer','Residual RMS (rad/s)','Estimation RMSE (rad/s)','Candidates / cycle','Observer µs'],Object.entries(s).map(([label,val])=>[label,fmt(val.rms,3),fmt(val.estimate_rmse,3),group?val.candidates:val.candidates/val.cycles,fmt(group?median(b.seeds.map(r=>r.scores[label].median_us)):val.median_us,1)]));
 $('ablationNote').textContent=(group?'12 independent drift and shot seeds, 1,000 shots per basis. ':'Same drift sequence and shot budget in every arm, '+n.shots_per_basis+' shots per basis. ')+'RMS pools 100 coefficients; 28 can move. Candidate counts measure online physics-table work. Timings include the observer only; they exclude measurement, calibration and audit. On 96 separate synthetic probes, direct-head RMSE was '+fmt(b.head_test.trained,3)+' for the trained encoder, '+fmt(b.head_test.raw,3)+' for raw features and '+fmt(b.head_test.random,3)+' rad/s for a random encoder.';
}
function learning(){
 const f=v.native.forecast,c=v.native.cnn,i=Number($('settingId').value)||0,j=Number($('forecastIon').value)||0;
 const observed=f.truth[i].map(row=>row[j]),pred=f.pred[i].map(row=>row[j]);
 plot('forecastPlot',f.times.slice(1),[{color:colors[2],y:observed.slice(1)},{color:colors[1],y:pred},{color:colors[0],y:observed.slice(0,-1)}],'Measured target time (µs)','Ion '+(j+1)+' probability');
 metrics('forecastScores',[['Checkpoint RMSE',fmt(f.rmse,5)],['Persistence RMSE',fmt(f.persistence,5)],['Train-time mean RMSE',fmt(f.time_mean,5)],['Measured transitions',f.examples]]);
 const a=c.curves[Number($('curveId').value)||0],axis=a.actual.map((_,k)=>k);
 $('curveInfo').textContent=(a.preview?'Archived test-preview window. ':'Illustrative archive window; split membership is unknown. ')+a.name+' · start '+a.start+'. Inputs at indices 21–41 are replaced with 0.5.';
 plot('maskPlot',axis,[{color:colors[2],y:a.actual},{color:colors[0],y:a.pred},{color:colors[1],y:a.actual.map((p,k)=>k>=21&&k<42?.5:p)}],'Window index','Probability');
 metrics('maskScores',[['Masked checkpoint RMSE',fmt(a.rmse,4)],['Interpolation RMSE',fmt(a.interpolation,4)],['Latent norm',fmt(a.latent_norm,3)]]);
 plot('learningCurve',f.history.map((_,k)=>k+1),[{color:colors[1],y:f.history}],'Epoch','Monitored RMSE');
 plot('cnnCurve',c.val.map((_,k)=>k+1),[{color:colors[0],y:c.train},{color:colors[1],y:c.val}],'Epoch','Masked MSE');
 $('learnSummary').textContent=f.epochs+' completed epochs · selected checkpoint at epoch '+f.best_epoch+'.';
 $('cnnSummary').textContent='Saved history through epoch '+c.epoch+' · lowest recorded validation loss at epoch '+c.best_epoch+'.';
}
async function inferNow(){
 const task=$('nativeTask').value;
 const cfg=task==='forecast'?{task,setting:Number($('settingId').value),time:Number($('ntSource').value)}:{task,curve:Number($('curveId').value),start:Number($('ntStart').value)};
 $('inferNow').disabled=true;
 try{
  const response=await fetch('/api/infer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(cfg)});
  const a=await response.json();if(!response.ok)throw Error(a.error||'Could not evaluate model');
  const f=task==='forecast',truth=a.actual,series=[{color:colors[2],y:truth},{color:colors[1],y:a.pred},{color:colors[0],y:f?a.prior:a.input}];
  plot('inferPlot',truth.map((_,i)=>f?i+1:i),series,f?'Ion':'Window index','Probability');
  $('inferInfo').textContent=(f?'Fresh 51-ion forecast · setting '+a.setting+' · target time '+a.time_us+' µs.':'Fresh CNN output · masked indices '+a.start+'–'+(a.start+20)+' · masked RMSE '+fmt(a.mask_rmse,4)+'.')+' Gold: measurement · green: output · purple: input. Latent norm '+fmt(Math.hypot(...a.latent),3)+'.';
 }catch(e){$('inferInfo').textContent=e.message;}finally{$('inferNow').disabled=false;}
}
function initNeural(){
 for(let i=0;i<10;i++)$('ntSource').add(new Option(String(i*100)+' µs',i));
 $('nativeTask').onchange=()=>{$('ntWindow').hidden=$('nativeTask').value!=='mask';$('ntTime').hidden=$('nativeTask').value!=='forecast';};
 $('inferNow').onclick=inferNow;
 if(offline){$('inferNow').disabled=true;$('inferInfo').textContent='The offline replay contains the reference predictions. Start the local lab to evaluate new inputs.';}

 v.labels.forEach((name,i)=>$('nTerm').add(new Option(name,i)));
 v.native.forecast.ids.forEach((n,i)=>$('settingId').add(new Option('Setting '+n,i)));
 for(let i=0;i<51;i++)$('forecastIon').add(new Option(String(i+1),i));
 v.native.cnn.curves.forEach((a,i)=>$('curveId').add(new Option((a.preview?'Test preview':a.kind)+' · '+(i+1),i)));
 $('nTerm').onchange=$('latentDirection').onchange=nnRender;$('cycle').oninput=e=>{stopNN();nnIndex=Number(e.target.value)-1;nnRender();};
 $('benchScope').onchange=nnBench;for(const id of ['settingId','forecastIon','curveId'])$(id).onchange=learning;
 $('cyclePlay').onclick=()=>{if(nnTimer){stopNN();return;}if(nnIndex>=nnRows.length-1)nnIndex=0;nnRender();$('cyclePlay').textContent='Pause';
 nnTimer=setInterval(()=>{if(nnIndex>=nnRows.length-1){stopNN();return;}nnIndex++;nnRender();},650);};
}

function showRun(data,id){
  v=data;historyRows=v.history;runId=id;const c=v.summary.config;
  $('runInfo').textContent=prepNames[c.prep]+' preparation · '+c.duration_ms+' ms · '+c.shots+' Z readout shots/time · seed '+c.seed;
  $('exportRun').hidden=offline;$('exportRun').href='/api/download/'+id;
  $('runStatus').textContent=id==='demo'?'Recorded reference run':'Completed local computation';
  $('mode').textContent=offline?'Offline replay':'Local simulator';
  loadChallenge(v.challenge);identify();retuning();readout();pulses();drift(v.tracking.rows);dynamics();setNN(v.neural.rows[modeDirect],0);nnBench();learning();
}
function busyState(on){
  busy=on;stop();$('benchmarkPanel').hidden=on;$('runBtn').disabled=on;$('exportRun').hidden=on||offline;
  document.querySelectorAll('[data-tab]').forEach(b=>{b.disabled=on&&b.dataset.tab!=='identification';});
  $('settingsBtn').disabled=on;
  $('challengePlay').disabled=on;$('challengeCycle').disabled=on;
  $('cyclePlay').disabled=on;if(on){nnRows=[];challengeRows=[];liveDrift=[];selectTab('identification');historyRows=[];identify();$('settings').hidden=true;}
}
function event(e){
  if(e.kind==='native'){selectTab('learning');$('runStatus').textContent='Executed both trained networks · 51-ion RMSE '+fmt(e.rmse,5);}
  else if(e.kind==='challenge_cycle'){
    if(!challengeRows.length){
      selectTab('challenge');
      challengeSeed=offline?v.challenge.seed:Number($('seed').value);
      challengeShots=offline?v.challenge.shots_per_basis:Number($('shots').value);
    }
    challengeRows.push(e);inspectCycle(challengeRows.length-1);
    $('runStatus').textContent='Drift challenge · neural correction applied at cycle '+e.cycle;
  }
  else if(e.kind==='neural_cycle'){if(!nnRows.length)selectTab('neural');nnRows.push(e);nnIndex=nnRows.length-1;nnRender();$('runStatus').textContent='Neural Hamiltonian estimate → control applied · cycle '+e.cycle;}
  else if(e.kind==='identify'){if(!historyRows.length)selectTab('identification');historyRows.push(e);identify();$('runStatus').textContent='Identifying · '+e.settings+' of 200 archived settings';}
  else if(e.kind==='track'){liveDrift.push(e);if(liveDrift.length===1)selectTab('tracking');drift(liveDrift);$('runStatus').textContent='Virtual feedback · cycle '+e.cycle+' · inferred drift '+fmt(e.estimate,1)+' rad/s';}
  else if(e.kind==='optimise')$('runStatus').textContent='Fitting virtual controls · iteration '+e.iteration+' · loss '+fmt(e.loss,2);
  else if(e.kind==='pulse')$('runStatus').textContent='GRAPE · iteration '+e.iteration+' · endpoint overlap '+fmt(e.overlap,5);
  else $('runStatus').textContent=e.text;
}
const delay=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function run(){
  if(!v||busy)return;
  let job;
  try{
    if(offline){
      busyState(true);$('runInfo').textContent='Playing saved identification and neural-control cycles';
      for(const point of v.history){await delay(550);event({kind:'identify',...point});}
      for(const point of v.neural.rows[modeDirect]){await delay(420);event({kind:'neural_cycle',...point});}
      for(const point of v.challenge?.rows||[]){await delay(260);event({kind:'challenge_cycle',...point});}
      busyState(false);showRun(v,'demo');setNN(v.neural.rows[modeDirect],13);selectTab(v.challenge?'challenge':'neural');$('runStatus').textContent='Recorded neural feedback replay complete';return;
    }
    const cfg={prep:$('prep').value,design:$('design').value,duration_ms:Number($('duration').value),seed:Number($('seed').value),shots:Number($('shots').value),verify_shots:Number($('verify').value),grape:$('grape').value==='yes'};
    if(cfg.design==='custom'){
      const f=$('file').files[0];if(!f)throw Error('Select a target JSON in Experiment settings.');cfg.custom=JSON.parse(await f.text());
    }
    const r=await fetch('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(cfg)});const response=await r.json();
    if(!r.ok)throw Error(response.error||'Run request failed');
    job=response.id;busyState(true);$('mode').textContent='Computing live';$('runInfo').textContent='Live local fit on archived data · virtual plant';let offset=0;
    for(;;){
      const res=await fetch('/api/events/'+job+'?after='+offset);if(!res.ok)throw Error('Progress connection failed');
      const current=await res.json();current.events.forEach(event);offset+=current.events.length;
      if(current.status==='failed')throw Error(current.events.at(-1)?.text||'Experiment failed');
      if(current.status==='complete')break;
      await delay(180);
    }
    const result=await fetch('/api/result/'+job);if(!result.ok)throw Error('Could not load the completed run.');
    busyState(false);showRun(await result.json(),job);selectTab(v.challenge?'challenge':'neural');
  }catch(err){busyState(false);showRun(v,runId);$('runStatus').textContent='Run error · '+err.message;}
}
function jsonDownload(obj,name){
  const url=URL.createObjectURL(new Blob([JSON.stringify(obj,null,2)],{type:'application/json'})),a=document.createElement('a');
  a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1500);
}
async function init(){
  for(let i=0;i<10;i++){
    const b=document.createElement('button');b.className='ion';b.innerHTML='<i></i><span>'+String(i+1).padStart(2,'0')+'</span>';b.setAttribute('aria-label','Select ion '+(i+1));b.onclick=()=>{ion=i;dynamics();};$('ions').append(b);
    $('pair').add(new Option('Ion '+(i+1),i+1));
  }
  $('pair').value='2';v=offline?window.QLEARN_REPLAY:await (await fetch('/api/result/demo')).json();
  v.labels.forEach((name,i)=>$('term').add(new Option(name,i)));
  $('runBtn').onclick=run;$('design').onchange=()=>{$('fileLabel').hidden=$('design').value!=='custom';};
  $('settingsBtn').onclick=()=>{$('settings').hidden=!$('settings').hidden;};
  $('targetDownload').onclick=()=>jsonDownload({role:'chosen design target',unit:'rad/s',ion_1_bit:0,labels:v.labels,coefficients:v.target},'target_hamiltonian.json');
  $('model').onchange=$('spinMode').onchange=$('axis').onchange=$('pair').onchange=dynamics;$('term').onchange=identify;$('family').onchange=coeff;$('readModel').onchange=readout;
  $('time').oninput=$('rTime').oninput=e=>setCursor(Number(e.target.value));
  $('space').onclick=e=>{const b=e.target.getBoundingClientRect();ion=Math.max(0,Math.min(9,Math.floor((e.clientY-b.top)*10/b.height)));setCursor(Math.floor((e.clientX-b.left)*v.times.length/b.width));};
  $('play').onclick=()=>{if(timer){stop();return;}$('play').textContent='Pause';if(idx>=80)setCursor(0);timer=setInterval(()=>{if(idx>=80){stop();return;}setCursor(idx+1);},80);};
  if(offline){$('runBtn').textContent='Replay the control loop';$('settingsBtn').hidden=true;$('validationLink').hidden=true;}
  initNeural();initChallenge();showRun(v,'demo');selectTab(v.challenge?'challenge':'neural');
}
init().catch(e=>{$('runStatus').textContent='Could not load experiment · '+e.message;});
