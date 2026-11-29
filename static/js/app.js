const chat = document.getElementById('chat');
const form = document.getElementById('chatForm');
const question = document.getElementById('question');
const trace = document.getElementById('trace');
const sourceUsed = document.getElementById('sourceUsed');
const conversationStorageKey = 'agentic-rag-conversation-id';
let conversationId = null;
let conversationReady = Promise.resolve();
let isSending = false;
let isAuthenticated = false;
let currentRole = null;

async function loadAuthenticationStatus(){
  const controls=document.getElementById('authControls');
  const shell=document.getElementById('appShell');
  const loading=document.getElementById('authLoading');
  const loginGate=document.getElementById('loginGate');
  const showLogin=()=>{
    isAuthenticated=false;
    shell.classList.add('hidden');
    loading.classList.add('hidden');
    loginGate.classList.remove('hidden');
  };
  try{
    const response=await fetch('/api/auth/me',{credentials:'same-origin',cache:'no-store'});
    const data=await response.json();
    if(!response.ok||!data.authenticated||!data.user){showLogin();return;}
    controls.replaceChildren();
    currentRole=data.user.role==='admin'?'admin':'user';
    const name=document.createElement('span');
    name.className='auth-user'; name.textContent=data.user.name||data.user.email||'Signed in';
    name.title=data.user.email||'';
    const form=document.createElement('form');
    form.method='post'; form.action='/auth/logout';
    const button=document.createElement('button');
    button.className='auth-logout'; button.type='submit'; button.textContent='Logout';
    form.appendChild(button);
    controls.append(name);
    if(currentRole==='admin'){
      const badge=document.createElement('span');
      badge.className='auth-role'; badge.textContent='Admin';
      controls.appendChild(badge);
      document.querySelectorAll('.admin-only').forEach(element=>element.classList.remove('role-hidden'));
    }
    controls.appendChild(form);
    isAuthenticated=true;
    loginGate.classList.add('hidden');
    loading.classList.add('hidden');
    shell.classList.remove('hidden');
    conversationReady=resumeConversation().catch(e=>addMessage('assistant',`Error: ${e.message}`));
  }catch{
    showLogin();
  }
}

function escapeHtml(s=''){return s.replace(/[&<>'"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c]));}
function formatText(s=''){return escapeHtml(s).replace(/\n/g,'<br>');}
function safeCitationUrl(value=''){
  if(typeof value!=='string'||!value||/[\u0000-\u0020\u007f\\]/.test(value)||/%(?![0-9a-fA-F]{2})/.test(value))return '';
  try{
    const url=new URL(value);
    if(!['http:','https:'].includes(url.protocol)||!url.hostname||url.username||url.password)return '';
    return url.href;
  }catch{return '';}
}
async function readApiResponse(res){
  const contentType=(res.headers.get('content-type')||'').toLowerCase();
  if(contentType.includes('application/json')){
    try{return await res.json();}catch{}
  }
  return {detail:`Server returned a non-JSON response (HTTP ${res.status}). Check the API route and server logs.`};
}
function apiError(res,data,fallback='Request failed'){
  let message=data.detail||fallback;
  const requestId=res.headers.get('x-request-id');
  if(requestId&&!String(message).includes(requestId)) message+=` (Request ID: ${requestId})`;
  return new Error(message);
}
function addMessage(role, text, source='', citations=[]){
  const wrap=document.createElement('div'); wrap.className=`message ${role}`;
  const avatar=document.createElement('div'); avatar.className='avatar'; avatar.textContent=role==='assistant'?'AI':'You';
  const bubble=document.createElement('div'); bubble.className='bubble';
  bubble.innerHTML=`${formatText(text)}${source?`<div class="answer-source">Source: ${escapeHtml(source)}</div>`:''}`;
  if(Array.isArray(citations)&&citations.length){
    const section=document.createElement('div'); section.className='citations';
    const heading=document.createElement('strong'); heading.textContent='Sources'; section.appendChild(heading); section.appendChild(document.createElement('br'));
    citations.forEach((citation,index)=>{
      if(index)section.appendChild(document.createElement('br'));
      const title=String(citation?.title||citation?.url||'Source');
      const url=safeCitationUrl(citation?.url);
      if(url){const link=document.createElement('a'); link.href=url; link.target='_blank'; link.rel='noopener noreferrer'; link.textContent=title; section.appendChild(link);}
      else{const label=document.createElement('span'); label.textContent=title; section.appendChild(label);}
      if(citation?.excerpt){const excerpt=document.createElement('blockquote'); excerpt.textContent=String(citation.excerpt); section.appendChild(excerpt);}
    });
    bubble.appendChild(section);
  }
  wrap.append(avatar,bubble);
  chat.appendChild(wrap); chat.scrollTop=chat.scrollHeight;
}
function renderTrace(items=[]){trace.innerHTML=items.length?items.map(x=>`<div class="trace-item">${escapeHtml(x)}</div>`).join(''):'<div class="empty">No trace.</div>';}
function showWelcome(){chat.innerHTML='';addMessage('assistant','How can I help with IT support? Try an IT support question or ask about current vendor information.');}
async function createConversation(){
  if(!isAuthenticated) throw new Error('Sign in to start a conversation.');
  const res=await fetch('/api/conversations',{method:'POST'}); const data=await readApiResponse(res);
  if(!res.ok) throw apiError(res,data,'Could not start a conversation');
  conversationId=data.conversation_id; localStorage.setItem(conversationStorageKey,conversationId);
  showWelcome(); renderTrace([]); sourceUsed.textContent='—';
}
async function resumeConversation(){
  const saved=localStorage.getItem(conversationStorageKey);
  if(!saved){await createConversation();return;}
  const res=await fetch(`/api/conversations/${encodeURIComponent(saved)}`);
  if(res.status===403||res.status===404){localStorage.removeItem(conversationStorageKey);await createConversation();return;}
  const data=await readApiResponse(res);
  if(!res.ok) throw apiError(res,data,'Could not resume the conversation');
  conversationId=data.conversation_id; chat.innerHTML='';
  if(!data.messages.length) showWelcome(); else data.messages.forEach(m=>addMessage(m.role,m.content));
}
async function askAgent(q){
  if(!isAuthenticated)return;
  await conversationReady;
  if(isSending) return;
  isSending=true;
  const btn=form.querySelector('button'); const oldButtonText=btn.innerHTML; btn.disabled=true; btn.innerHTML='<span>Thinking</span><span aria-hidden="true">...</span>'; form.setAttribute('aria-busy','true');
  document.querySelectorAll('.example').forEach(button=>button.disabled=true);
  try{
    if(!conversationId) await createConversation();
    addMessage('user',q); question.value=''; question.style.height=''; renderTrace(['Looking through conversation context and trusted sources...']); sourceUsed.textContent='Working';
    const res=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q,conversation_id:conversationId})});
    const data=await readApiResponse(res); if(!res.ok) throw apiError(res,data);
    conversationId=data.conversation_id; localStorage.setItem(conversationStorageKey,conversationId);
    addMessage('assistant',data.answer,data.source_used,data.citations||[]); renderTrace(data.trace||[]); sourceUsed.textContent=data.source_used;
  }catch(e){
    question.value=q;
    question.style.height='';
    addMessage('assistant',`${e.message} Your question is still in the box; you can submit it again when the service is available.`);
    renderTrace(['Request failed']); sourceUsed.textContent='Error';
  }
  finally{btn.disabled=false; btn.innerHTML=oldButtonText; form.removeAttribute('aria-busy'); document.querySelectorAll('.example').forEach(button=>button.disabled=false); isSending=false; question.focus();}
}
form.addEventListener('submit',e=>{e.preventDefault(); const q=question.value.trim(); if(q) askAgent(q);});
question.addEventListener('keydown',event=>{if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();form.requestSubmit();}});
question.addEventListener('input',()=>{question.style.height='auto';question.style.height=`${Math.min(question.scrollHeight,180)}px`;});
document.querySelectorAll('.example').forEach(b=>b.addEventListener('click',()=>askAgent(b.textContent.trim())));
document.getElementById('newConversation').addEventListener('click',async()=>{
  if(!isAuthenticated)return;
  await conversationReady;
  try{await createConversation();}catch(e){addMessage('assistant',`Error: ${e.message}`);}
});
const modal=document.getElementById('uploadModal');
const openUploadButton=document.getElementById('openUpload');
function closeUploadDialog(){modal.classList.add('hidden');openUploadButton.focus();}
function setUploadExpanded(expanded){
  const form=document.getElementById('uploadForm');
  const toggle=document.getElementById('toggleUpload');
  const section=document.getElementById('uploadSection');
  form.hidden=!expanded;
  section.classList.toggle('is-collapsed',!expanded);
  toggle.textContent=expanded?'Hide upload form':'Show upload form';
  toggle.setAttribute('aria-expanded',String(expanded));
  document.getElementById('uploadTitle').textContent=expanded?'Add a company document':'Upload a new document';
  if(expanded)document.getElementById('fileInput').focus();else toggle.focus();
}
document.getElementById('toggleUpload').onclick=()=>setUploadExpanded(document.getElementById('uploadForm').hidden);
openUploadButton.onclick=()=>{if(currentRole!=='admin')return; modal.classList.remove('hidden');setUploadExpanded(true);loadAdminDocuments();};
document.getElementById('closeUpload').onclick=closeUploadDialog;
modal.addEventListener('click',event=>{if(event.target===modal)closeUploadDialog();});
document.addEventListener('keydown',event=>{if(event.key==='Escape'&&!modal.classList.contains('hidden'))closeUploadDialog();});
const accessLevelLabels={shared:'All authenticated users',admin_only:'Administrators only',pending_review:'Pending review — not searchable'};
async function loadAdminDocuments(){
  if(currentRole!=='admin')return;
  const list=document.getElementById('adminDocuments');
  list.replaceChildren();
  try{
    const response=await fetch('/api/admin/documents',{credentials:'same-origin',cache:'no-store'});
    const data=await readApiResponse(response);
    if(!response.ok)throw apiError(response,data,'Could not load documents');
    if(!data.documents?.length){list.textContent='No registered documents.';return;}
    data.documents.forEach(doc=>{
      const row=document.createElement('article'); row.className='document-review-row';
      const heading=document.createElement('div'); heading.className='document-card-heading';
      const name=document.createElement('strong'); name.className='document-card-name'; name.textContent=doc.display_name||doc.source_filename;
      const original=document.createElement('small'); original.className='document-card-original muted'; original.textContent=doc.source_filename; original.title=doc.source_filename;
      const state=document.createElement('span'); state.className=`document-status ${doc.active_generation_id?'is-active':'is-pending'}`; state.textContent=doc.active_generation_id?'Active':'Pending';
      heading.append(name,original,state);
      const nameControls=document.createElement('section'); nameControls.className='document-name-controls';
      const nameInput=document.createElement('input'); nameInput.type='text'; nameInput.maxLength=160; nameInput.value=doc.display_name||doc.source_filename; nameInput.id=`document-name-${doc.document_id}`;
      const nameField=document.createElement('label'); nameField.className='document-control-label'; nameField.textContent='Display name'; nameField.htmlFor=nameInput.id;
      const saveName=document.createElement('button'); saveName.type='button'; saveName.className='secondary-btn'; saveName.textContent='Save name';
      nameControls.append(nameField,nameInput,saveName);
      const accessControls=document.createElement('section'); accessControls.className='document-access-controls';
      const select=document.createElement('select'); select.className='audit-filter';
      select.setAttribute('aria-label','Document access classification');
      Object.entries(accessLevelLabels).forEach(([value,label])=>{const option=document.createElement('option');option.value=value;option.textContent=label;select.appendChild(option);});
      select.value=accessLevelLabels[doc.access_level]?doc.access_level:'pending_review';
      const save=document.createElement('button'); save.type='button'; save.className='secondary-btn'; save.textContent='Save access';
      const status=document.createElement('span'); status.className='document-save-status muted'; status.textContent=`Current: ${accessLevelLabels[doc.access_level]||'Pending review'}`;
      const accessLabel=document.createElement('label'); accessLabel.className='document-control-label'; accessLabel.textContent='Access classification';
      accessControls.append(accessLabel,select,save,status);
      save.onclick=async()=>{
        save.disabled=true; status.textContent='Updating...';
        try{
          const updated=await fetch(`/api/admin/documents/${encodeURIComponent(doc.document_id)}/access-level`,{method:'PATCH',credentials:'same-origin',headers:{'Content-Type':'application/json'},body:JSON.stringify({access_level:select.value})});
          const body=await readApiResponse(updated); if(!updated.ok)throw apiError(updated,body,'Could not update access');
          status.textContent=`Saved: ${accessLevelLabels[body.access_level]}`;
        }catch(error){status.textContent=`Update failed: ${error.message}`;}
        finally{save.disabled=false;}
      };
      saveName.onclick=async()=>{
        saveName.disabled=true; status.textContent='Saving name...';
        try{
          const updated=await fetch(`/api/admin/documents/${encodeURIComponent(doc.document_id)}/display-name`,{method:'PATCH',credentials:'same-origin',headers:{'Content-Type':'application/json'},body:JSON.stringify({display_name:nameInput.value})});
          const body=await readApiResponse(updated); if(!updated.ok)throw apiError(updated,body,'Could not update name');
          name.textContent=body.display_name; status.textContent='Name saved';
        }catch(error){status.textContent=`Name update failed: ${error.message}`;}
        finally{saveName.disabled=false;}
      };
      row.append(heading,nameControls,accessControls); list.appendChild(row);
    });
  }catch(error){list.textContent=`Could not load documents: ${error.message}`;}
}
document.getElementById('uploadBtn').onclick=async()=>{
  if(currentRole!=='admin')return;
  const file=document.getElementById('fileInput').files[0]; const status=document.getElementById('uploadStatus');
  if(!file){status.textContent='Choose a file first.'; return;}
  const button=document.getElementById('uploadBtn');
  button.disabled=true; button.textContent='Indexing...'; status.textContent=`Preparing ${file.name} for indexing...`;
  const fd=new FormData(); fd.append('file',file);
  const displayName=document.getElementById('documentDisplayName').value.trim();
  if(displayName)fd.append('display_name',displayName);
  const selectedAccess=document.getElementById('documentAccess').value;
  if(selectedAccess)fd.append('access_level',selectedAccess);
  try{
    const r=await fetch('/api/ingest',{method:'POST',credentials:'same-origin',body:fd});
    const d=await r.json(); if(!r.ok) throw new Error(typeof d.detail==='string'?d.detail:JSON.stringify(d.detail||'Upload failed'));
    const warningText=d.warnings?.length?`\nWarnings: ${d.warnings.join(' ')}`:'';
    const visionStatus=d.vision_analysis_status||d.vision_status||'unknown';
    const visionLabel={completed:'complete',partial:'partial',failed:'failed',not_configured:'not configured',not_needed:'not needed'}[visionStatus]||visionStatus;
    const textLabel=d.text_ocr_index_status==='completed'?`${d.text_ocr_chunks} text/OCR chunk(s) indexed`:'no text/OCR chunks';
    status.textContent=`Indexed ${d.file}: ${d.chunks} chunks from ${d.pages} page(s). Access: ${accessLevelLabels[d.access_level]||'Pending review'}. Searchable content indexing: ${d.document_index_status||'completed'}. ${textLabel}. Visual analysis: ${visionLabel}.${warningText}`;
    await loadAdminDocuments();
  }catch(e){status.textContent=`Upload failed: ${e.message}`;}
  finally{button.disabled=false; button.textContent='Index document';}
};

const auditDashboard=document.getElementById('auditDashboard');
const chatArea=document.getElementById('chat');
const composerWrap=document.querySelector('.composer-wrap');
const auditStatus=document.getElementById('auditStatus');
const requestRows=document.getElementById('requestRows');
const ingestionRows=document.getElementById('ingestionRows');
const requestPageSize=25;
let requestOffset=0;
let currentAuditItems=[];
let currentIngestionItems=[];
let auditTotal=0;

function showAuditStatus(message,kind=''){
  auditStatus.textContent=message;
  auditStatus.className=`audit-status ${kind}`.trim();
}
function displayTime(value){
  if(!value)return '—';
  const date=new Date(value);
  return Number.isNaN(date.getTime())?escapeHtml(value):escapeHtml(date.toLocaleString());
}
function numberOrDash(value, suffix=''){
  return value===null||value===undefined||!Number.isFinite(Number(value))?'—':`${Number(value).toLocaleString()}${suffix}`;
}
function auditDateBounds(){
  const from=document.getElementById('auditFrom').value;
  const to=document.getElementById('auditTo').value;
  const result={};
  if(from)result.from_ts=`${from}T00:00:00.000+00:00`;
  if(to)result.to_ts=`${to}T23:59:59.999+00:00`;
  return result;
}
function auditFilters(){
  const filters=auditDateBounds();
  const outcome=document.getElementById('auditOutcome').value;
  const route=document.getElementById('auditRoute').value;
  if(outcome)filters.outcome=outcome;
  if(route)filters.selected_route=route;
  return filters;
}
function queryString(values){
  const query=new URLSearchParams();
  Object.entries(values).forEach(([key,value])=>{if(value!==undefined&&value!==null&&value!=='')query.set(key,value);});
  return query.toString();
}
async function auditGet(path){
  const response=await fetch(path,{credentials:'same-origin'});
  const body=await response.json().catch(()=>({}));
  if(!response.ok){
    const message=typeof body.detail==='string'?body.detail:(response.status===403?'Administrator access is required.':'Audit data could not be loaded.');
    throw new Error(message);
  }
  return body;
}
function setMetric(id,value){document.getElementById(id).textContent=value;}
function renderMetrics(data){
  const metrics=data.query_requests||{};
  setMetric('metricTotal',numberOrDash(metrics.total));
  setMetric('metricFailureRate',metrics.failure_rate===null||metrics.failure_rate===undefined?'—':`${(Number(metrics.failure_rate)*100).toFixed(1)}%`);
  setMetric('metricPrivateKb',numberOrDash(metrics.private_kb_requests));
  setMetric('metricWeb',numberOrDash(metrics.web_fallback_requests));
  setMetric('metricInsufficient',numberOrDash(metrics.insufficient_evidence));
  setMetric('metricLatency',metrics.average_latency_ms===null||metrics.average_latency_ms===undefined?'—':`${Number(metrics.average_latency_ms).toFixed(0)} ms`);
}
function renderRequests(data){
  currentAuditItems=data.items||[]; auditTotal=data.total||0;
  document.getElementById('requestCount').textContent=`${auditTotal.toLocaleString()} matching request(s)`;
  if(!currentAuditItems.length){
    requestRows.innerHTML='<tr><td colspan="7" class="empty-cell">No requests match these filters.</td></tr>';
  }else{
    requestRows.innerHTML=currentAuditItems.map((item,index)=>{
      const refs=(item.retrieval_results||[]).slice(0,3).map(ref=>`${ref.source||'unknown'}${ref.page?` p.${ref.page}`:''}`).join(', ');
      const status=item.outcome||'unknown';
      return `<tr><td>${displayTime(item.created_at)}</td><td>${escapeHtml(status.replaceAll('_',' '))}</td><td>${escapeHtml(item.selected_route||'—')}</td><td>${escapeHtml(item.source_used||'—')}</td><td>${numberOrDash(item.latency_ms,' ms')}</td><td>${escapeHtml(refs||'—')}</td><td><button class="secondary-btn request-detail-button" data-index="${index}">Details</button></td></tr>`;
    }).join('');
  }
  const page=Math.floor(requestOffset/requestPageSize)+1;
  document.getElementById('requestPage').textContent=`Page ${page}`;
  document.getElementById('previousRequests').disabled=requestOffset<=0;
  document.getElementById('nextRequests').disabled=requestOffset+requestPageSize>=auditTotal;
}
function renderIngestion(data){
  currentIngestionItems=data.items||[];
  document.getElementById('ingestionCount').textContent=`${(data.total||0).toLocaleString()} job(s)`;
  if(!currentIngestionItems.length){
    ingestionRows.innerHTML='<tr><td colspan="6" class="empty-cell">No ingestion jobs match this date range.</td></tr>';
    return;
  }
  ingestionRows.innerHTML=currentIngestionItems.map(item=>{
    const diagnostics=(item.diagnostics||[]).join('; ');
    return `<tr><td>${displayTime(item.created_at)}</td><td>${escapeHtml(item.source_filename||'—')}<br><small>${escapeHtml(item.document_id||'')}</small></td><td>${escapeHtml(item.status||'—')}</td><td>${escapeHtml(item.vision_status||'—')}</td><td>${numberOrDash(item.latency_ms,' ms')}</td><td>${escapeHtml(diagnostics||item.error_category||'—')}</td></tr>`;
  }).join('');
}
function renderRecentErrors(requestErrorItems=[]){
  const requestErrors=requestErrorItems.map(item=>({
    time:item.created_at,title:`Request ${item.request_id||`#${item.id}`} failed`,
    detail:item.error_category||'Request processing failed',
  }));
  const ingestionErrors=currentIngestionItems.filter(item=>['failed','partial'].includes(item.status)).map(item=>({
    time:item.created_at,title:`Ingestion ${item.status}: ${item.source_filename||item.document_id}`,
    detail:[item.error_category,...(item.diagnostics||[])].filter(Boolean).join(' · ')||'Processing warning',
  }));
  const errors=[...requestErrors,...ingestionErrors].sort((a,b)=>new Date(b.time)-new Date(a.time)).slice(0,8);
  const target=document.getElementById('recentErrors');
  target.innerHTML=errors.length?errors.map(item=>`<div class="audit-list-item"><strong>${escapeHtml(item.title)}</strong><br>${displayTime(item.time)}<br>${escapeHtml(item.detail)}</div>`).join(''):'<div class="empty">No recent failures or partial ingestion jobs in this range.</div>';
}
function renderRequestDetail(item){
  if(!item){document.getElementById('requestDetail').innerHTML='<div class="empty">No request selected.</div>';return;}
  const refs=item.retrieval_results||[];
  const stageEntries=Object.entries(item.stage_timings_ms||{}).sort((a,b)=>b[1]-a[1]);
  const timings=stageEntries.map(([name,ms])=>`<li>${escapeHtml(name.replaceAll('_',' '))} <span class="muted">${Number(ms).toFixed(1)} ms</span></li>`).join('');
  const trace=(item.trace||[]).map(step=>`<li>${escapeHtml(step)}</li>`).join('');
  const evidence=item.evidence||{};
  const supporting=new Set(evidence.supporting_chunk_ids||[]);
  const refHtml=refs.length?`<ul class="reference-list">${refs.map(ref=>`<li>${escapeHtml(ref.source||'Unknown source')}${ref.page?` · page ${escapeHtml(String(ref.page))}`:''}${ref.content_type?` · ${escapeHtml(ref.content_type)}`:''}${ref.chunk_id&&supporting.has(ref.chunk_id)?' · accepted by evidence grader':' · retrieval candidate'}</li>`).join('')}</ul>`:'<div class="empty">No private KB chunks retrieved.</div>';
  const webRefs=evidence.web_references||[];
  const webHtml=webRefs.length?`<ul class="reference-list">${webRefs.map(ref=>`<li>${escapeHtml(ref.title)} · ${escapeHtml(ref.url)}</li>`).join('')}</ul>`:'<div class="empty">No web references recorded.</div>';
  document.getElementById('requestDetail').innerHTML=`
    <div class="detail-meta">
      <div><span>Request ID</span>${escapeHtml(item.request_id||`#${item.id}`)}</div>
      <div><span>Conversation</span>${escapeHtml(item.conversation_id||'—')}</div>
      <div><span>Outcome / source</span>${escapeHtml(item.outcome||'—')} · ${escapeHtml(item.source_used||'—')}</div>
      <div><span>Route / latency</span>${escapeHtml(item.selected_route||'—')} · ${numberOrDash(item.latency_ms,' ms')}</div>
      <div><span>Evidence grades</span>KB: ${escapeHtml(evidence.kb_grade||'—')} · Web: ${escapeHtml(evidence.web_grade||'—')}</div>
      <div><span>Rewrites / retries / fallback</span>${numberOrDash(item.query_rewrite_count)} / ${numberOrDash(item.retry_count)} / ${item.web_fallback?'Yes':'No'}</div>
    </div>
    <strong>Workflow timeline</strong><ol class="timeline">${trace||'<li>No trace recorded.</li>'}</ol>
    <strong>Stage timings</strong><ol class="timeline">${timings||'<li>No stage timings recorded.</li>'}</ol>
    <strong>Retrieved source and page references</strong>${refHtml}
    <strong>External references</strong>${webHtml}
    ${item.error_category?`<strong>Error category:</strong> ${escapeHtml(item.error_category)}`:''}`;
}
async function loadAuditDashboard(){
  if(currentRole!=='admin')return;
  showAuditStatus('Loading audit records…');
  document.getElementById('loadAudit').disabled=true;
  const base=auditFilters();
  const requestParams={...base,limit:requestPageSize,offset:requestOffset};
  const ingestionParams={...auditDateBounds(),limit:25,offset:0};
  try{
    const [metrics,requests,ingestion,recentFailedRequests]=await Promise.all([
      auditGet(`/api/admin/audit/metrics?${queryString(base)}`),
      auditGet(`/api/admin/audit?${queryString(requestParams)}`),
      auditGet(`/api/admin/audit/ingestion?${queryString(ingestionParams)}`),
      auditGet(`/api/admin/audit?${queryString({...auditDateBounds(),selected_route:base.selected_route,outcome:'failed',limit:8,offset:0})}`),
    ]);
    renderMetrics(metrics);renderRequests(requests);renderIngestion(ingestion);renderRecentErrors(recentFailedRequests.items||[]);
    showAuditStatus(`Updated from backend at ${new Date().toLocaleTimeString()}.`,'success');
  }catch(error){
    showAuditStatus(error.message||'Audit data could not be loaded.','error');
    ['metricTotal','metricFailureRate','metricPrivateKb','metricWeb','metricInsufficient','metricLatency'].forEach(id=>setMetric(id,'—'));
    document.getElementById('recentErrors').innerHTML='<div class="empty">Audit data is unavailable.</div>';
    requestRows.innerHTML='<tr><td colspan="7" class="empty-cell">Could not load audit records.</td></tr>';
    ingestionRows.innerHTML='<tr><td colspan="6" class="empty-cell">Could not load ingestion jobs.</td></tr>';
    document.getElementById('requestDetail').innerHTML='<div class="empty">Request details are unavailable.</div>';
  }finally{document.getElementById('loadAudit').disabled=false;}
}
function openAuditDashboard(){
  if(currentRole!=='admin')return;
  chatArea.classList.add('hidden');composerWrap.classList.add('hidden');auditDashboard.classList.remove('hidden');
}
function closeAuditDashboard(){auditDashboard.classList.add('hidden');chatArea.classList.remove('hidden');composerWrap.classList.remove('hidden');}
document.getElementById('openAudit').addEventListener('click',openAuditDashboard);
document.getElementById('closeAudit').addEventListener('click',closeAuditDashboard);
document.getElementById('loadAudit').addEventListener('click',loadAuditDashboard);
document.getElementById('auditFilters').addEventListener('submit',event=>{event.preventDefault();requestOffset=0;loadAuditDashboard();});
document.getElementById('clearAuditFilters').addEventListener('click',()=>{
  document.getElementById('auditFrom').value='';document.getElementById('auditTo').value='';
  document.getElementById('auditOutcome').value='';document.getElementById('auditRoute').value='';requestOffset=0;loadAuditDashboard();
});
document.getElementById('previousRequests').addEventListener('click',()=>{requestOffset=Math.max(0,requestOffset-requestPageSize);loadAuditDashboard();});
document.getElementById('nextRequests').addEventListener('click',()=>{if(requestOffset+requestPageSize<auditTotal){requestOffset+=requestPageSize;loadAuditDashboard();}});
requestRows.addEventListener('click',event=>{
  const button=event.target.closest('.request-detail-button');
  if(button)renderRequestDetail(currentAuditItems[Number(button.dataset.index)]);
});
loadAuthenticationStatus();
