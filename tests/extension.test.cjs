const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const crypto = require('node:crypto');
const assert = require('node:assert/strict');
const {test} = require('node:test');
const repo = path.resolve(__dirname, '..');
const source = name => fs.readFileSync(path.join(repo, 'extension', name), 'utf8');

function setup() {
  const events = [];
  const chrome = {
    runtime: {onInstalled:{addListener(){}}, onMessage:{addListener(){}}, getURL: x=>x,
      getContexts: async()=>[{}], sendMessage: async()=>({success:true,text:'OCR text',confidence:95})},
    contextMenus: {onClicked:{addListener(){}}},
    tabs: {query:async()=>[{id:11,windowId:1}], sendMessage:async(id,message)=>events.push({id,...message}),
      captureVisibleTab:async()=>{events.push({action:'captured'});return 'data:image/png;base64,AA==';}},
    scripting:{insertCSS:async()=>{},executeScript:async()=>{}},
  };
  const context = vm.createContext({chrome, crypto, performance, AbortSignal, setTimeout, URL, console:{log(){},warn(){},error(){}},
    fetch:async()=>({ok:true,json:async()=>({status:'completed',verdict:'insufficient_evidence'})})});
  context.importScripts = (...names) => names.forEach(name => vm.runInContext(source(path.posix.normalize('background/'+name)), context));
  vm.runInContext(source('background/service-worker.js'), context);
  return {context, chrome, events, run: code=>vm.runInContext(code,context)};
}

test('browser and backend share expected normalization and triage cases', () => {
  const {context} = setup();
  const cases = JSON.parse(fs.readFileSync(path.join(__dirname,'fixtures/claims.json')));
  for (const item of cases) {
    const normalized = context.UnFakeClaims.normalize(item.input);
    assert.equal(normalized,item.normalized);
    assert.equal(context.UnFakeClaims.triage(normalized).category,item.category,item.input);
  }
});

test('client triage rejects opinions without any backend request', async()=>{
  const {context,run} = setup();
  context.fetch = async()=>{throw new Error('Unexpected request');};
  const result = await run('callVerifyAPI("In my opinion, adobo is the best dish.","text")');
  assert.equal(result.status,'triage_rejected');
  assert.equal(result.evaluation_method,'client_triage');
});

test('live verification polls short requests until a sourced result is ready', async()=>{
  const {context,run}=setup();
  context.setTimeout=resolve=>resolve();
  const id='a'.repeat(32);
  const calls=[];
  context.fetch=async(url,options)=>{
    calls.push({url,options});
    return {ok:true,json:async()=>calls.length===1 ? {id,status:'pending'} :
      {id,status:'completed',result:{status:'completed',verdict:'supported',evidence:[{id:'S1'}]}}};
  };
  const result=await run('callVerifyAPI("The population of the Philippines was 112 million in 2024.","text")');
  assert.equal(result.verdict,'supported');
  assert.equal(calls.length,2);
  assert.ok(calls[1].url.endsWith('/'+id));
});

test('a dropped connection while polling is retried instead of failing the check', async()=>{
  const {context,run}=setup();
  context.setTimeout=resolve=>resolve();
  const id='b'.repeat(32);
  let n=0;
  context.fetch=async()=>{
    n++;
    if (n===1) return {ok:true,json:async()=>({id,status:'pending'})};
    if (n===2) throw new TypeError('Failed to fetch');
    return {ok:true,json:async()=>({id,status:'completed',result:{status:'completed',verdict:'supported'}})};
  };
  const result=await run('callVerifyAPI("The population of the Philippines was 112 million in 2024.","text")');
  assert.equal(result.verdict,'supported');
  assert.equal(n,3);
});

test('polling gives a clear message when the backend stays unreachable', async()=>{
  const {context,run}=setup();
  context.setTimeout=resolve=>resolve();
  const id='c'.repeat(32);
  let n=0;
  context.fetch=async()=>{
    n++;
    if (n===1) return {ok:true,json:async()=>({id,status:'pending'})};
    throw new TypeError('Failed to fetch');
  };
  const result=await run('callVerifyAPI("The population of the Philippines was 112 million in 2024.","text")');
  assert.equal(result.error,true);
  assert.match(result.explanation,/Lost connection/);
  assert.equal(n,5);
});

test('popup request retains initiating tab across backend delay', async()=>{
  const {context,chrome,events,run} = setup();
  let resolve;
  context.fetch = ()=>new Promise(r=>resolve=r);
  let tab = 11;
  chrome.tabs.query = async()=>[{id:tab,windowId:1}];
  const resultPromise = run('handleVerifyClaim({claim:"Marcos signed the law in 2023."}, {})');
  while (!resolve) await new Promise(r=>setImmediate(r));
  tab = 22;
  resolve({ok:true,json:async()=>({status:'completed'})});
  await resultPromise;
  assert.ok(events.every(e=>e.id===11));
});

test('failed page delivery returns an error instead of success', async()=>{
  const {chrome,run} = setup();
  chrome.tabs.sendMessage=async()=>{throw new Error('No access');};
  chrome.scripting.insertCSS=async()=>{throw new Error('Restricted');};
  await assert.rejects(run('handleVerifyClaim({claim:"Marcos signed the law in 2023."},{tab:{id:11}})'), /cannot display/);
});

test('capture waits for overlay removal and precedes loading UI',async()=>{
  const {events,run}=setup();
  await run('handleCropCompleted({x:1,y:1,width:100,height:100},{id:11,windowId:1})');
  assert.deepEqual(events.slice(0,3).map(e=>e.action),['prepare_capture','captured','show_ocr_loading']);
});

test('capture rejects a changed active tab',async()=>{
  const {chrome,events,run}=setup();
  chrome.tabs.query=async()=>[{id:22}];
  const result=await run('handleCropCompleted({},{id:11,windowId:1})');
  assert.equal(result.success,false);
  assert.ok(!events.some(e=>e.action==='captured'));
});

test('uploaded screenshots run local OCR and deliver editable text to the initiating tab',async()=>{
  const {events,run}=setup();
  const result=await run('handleUploadedScreenshot({imageUrl:"data:image/png;base64,AA==",tabId:22},{})');
  assert.equal(result.success,true);
  assert.deepEqual(events.map(e=>[e.id,e.action]),[[22,'show_ocr_loading'],[22,'show_ocr_review']]);
  assert.equal(events[1].data.text,'OCR text');
});

test('invalid screenshot data is rejected before OCR or page changes',async()=>{
  const {events,run}=setup();
  await assert.rejects(run('handleUploadedScreenshot({imageUrl:"https://example.test/image.png",tabId:11},{})'),/PNG, JPEG, or WebP/);
  assert.equal(events.length,0);
});

test('content helpers can be injected twice',()=>{
  const context=vm.createContext({});
  context.window=context;
  for(const file of ['content/text-selection.js','content/image-crop.js']){
    vm.runInContext(source(file),context);
    vm.runInContext(source(file),context);
  }
});

test('newer request suppresses stale result in the same tab',async()=>{
  const {context,events,run}=setup();
  const resolvers=[];
  context.fetch=()=>new Promise(r=>resolvers.push(r));
  const first=run('handleVerifyClaim({claim:"Marcos signed the law in 2023."},{tab:{id:11}})');
  while(resolvers.length<1)await new Promise(r=>setImmediate(r));
  const second=run('handleVerifyClaim({claim:"DepEd announced classes in 2024."},{tab:{id:11}})');
  while(resolvers.length<2)await new Promise(r=>setImmediate(r));
  resolvers[1]({ok:true,json:async()=>({status:'completed',original_claim:'newer'})});
  assert.equal((await second).success,true);
  resolvers[0]({ok:true,json:async()=>({status:'completed',original_claim:'older'})});
  assert.equal((await first).success,false);
  assert.equal(events.filter(e=>e.action==='show_result').length,1);
});

test('callVerifyAPI forwards validated assumption overrides and rejects bad ISO date overrides',async()=>{
  const {context,run}=setup();
  let sentBody=null;
  context.fetch=async(url,options)=>{
    sentBody=JSON.parse(options.body);
    return {ok:true,json:async()=>({id:'a'.repeat(32),status:'completed',result:{status:'completed',verdict:'insufficient_evidence',evidence:[]}})};
  };
  const bad=await run('callVerifyAPI("Marcos patay na","text",{dateOverride:"11/12/2026"})');
  assert.equal(bad.error,true);
  assert.match(bad.explanation,/YYYY-MM-DD/);

  const ok=await run('callVerifyAPI("Marcos patay na","text",{subjectOverride:"Ferdinand Marcos Jr.",placeOverride:"Quezon City",dateOverride:"2026-11-29"})');
  assert.equal(ok.verdict,'insufficient_evidence');
  assert.equal(sentBody.subject_override,'Ferdinand Marcos Jr.');
  assert.equal(sentBody.place_override,'Quezon City');
  assert.equal(sentBody.date_override,'2026-11-29');
});

test('content.js showResult safely escapes hostile strings across Phase G and evidence fields',()=>{
  function makeEl(tag){
    const node={tagName:tag.toUpperCase(),className:'',id:'',children:[],attrs:{},_text:'',
      style:{},hidden:false,type:'',maxLength:0,placeholder:'',value:'',href:'',target:'',rel:'',
      setAttribute(k,v){this.attrs[k]=String(v);},
      getAttribute(k){return this.attrs[k];},
      appendChild(c){this.children.push(c);return c;},
      append(...cs){cs.forEach(c=>this.appendChild(c));},
      prepend(...cs){this.children.unshift(...cs);},
      addEventListener(){},focus(){},remove(){},
      classList:{add(){},remove(){}},
    };
    Object.defineProperty(node,'textContent',{get(){return node._text;},set(v){node._text=String(v);}});
    let rawHtml='';
    Object.defineProperty(node,'innerHTML',{
      get(){return rawHtml;},
      set(v){
        if(!node.className.includes('unfake-logo-icon')) throw new Error('Unsafe innerHTML write in showResult: '+node.className);
        rawHtml=String(v);
      }
    });
    return node;
  }
  let listener=null;
  const bodyChildren=[];
  const byId=new Map();
  const fakeDoc={
    body:{appendChild(c){bodyChildren.push(c);if(c.id)byId.set(c.id,c);}},
    createElement(tag){return makeEl(tag);},
    createTextNode(txt){return {nodeType:3,textContent:String(txt)};},
    getElementById(id){return byId.get(id)||null;},
    addEventListener(){},removeEventListener(){},
  };
  const ctx=vm.createContext({
    window:{},
    document:fakeDoc,
    URL,
    requestAnimationFrame(){},
    chrome:{runtime:{onMessage:{addListener(fn){listener=fn;}}}},
  });
  ctx.window=ctx;
  vm.runInContext(source('content/content.js'),ctx);
  listener({
    action:'show_result',
    result:{
      status:'completed',
      verdict:'insufficient_evidence',
      original_claim:'Marcos patay na',
      explanation:'<img src=x onerror=alert(1)>',
      slot_outcomes:{
        what:{slot:'what',claim_value:'<script>alert(1)</script>',status:'unknown',user_specified:false},
        where:{slot:'where',claim_value:'<img src=x onerror=alert(2)>',status:'mismatch',user_specified:true},
        when:{slot:'when',claim_value:'2026-11-29',status:'unknown',user_specified:true},
        subject:{slot:'subject',claim_value:'<b>Marcos</b>',status:'partial',user_specified:false},
      },
      assumptions:[{field:'when',raw:'11/12/2026',resolved:'<script>x</script>',ambiguous:true,note:'<img src=x>',user_specified:false}],
      searched_queries:['<script>q</script>'],
      missing_slots:['<img src=x>'],
      discarded_summary:{count:1,reasons:['<script>d</script>']},
      evidence_spans:[{evidence_id:'S1',place:'<script>p</script>',place_span:'<img src=x>',event_date:'2026-11-29',event_date_span:'',event_type:'event',subject:'<script>s</script>'}],
      evidence:[{id:'S1',title:'<img src=x> Title',source_url:'javascript:alert(1)',publisher:'Pub',snippet:'<script>snip</script>',relevance:'contextual',source_type:'web_search'}],
    }
  },{},()=>{});
  const modal=bodyChildren.find(n=>n.id==='unfake-modal');
  assert.ok(modal);
  function collectLinks(n,out=[]){if(n.tagName==='A')out.push(n);for(const c of(n.children||[]))collectLinks(c,out);return out;}
  const links=collectLinks(modal);
  assert.equal(links.length,1);
  assert.equal(links[0].href,'#');

  // Render closest_matches single-source guidance safely
  listener({
    action:'show_result',
    result:{
      status:'completed',
      verdict:'insufficient_evidence',
      original_claim:'Midwife slain, nurse injured in gun attacks in Central Mindanao',
      explanation:'Found 1 matching report: newsinfo.inquirer.net, 2026-11-30. A second independent source is needed for \'supported\'.',
      closest_matches:[{
        publisher:'newsinfo.inquirer.net',
        published_date:'2026-11-30',
        source_tier:'national_news',
        source_url:'https://newsinfo.inquirer.net/2349303/story',
        title:'Midwife slain <script>xss</script>',
        matched_anchors:['what','where','subject'],
        why_not_qualifying:['single_independent_source'],
      }],
      evidence:[],
    }
  },{},()=>{});
  function collectTexts(n,out=[]){if(n._text)out.push(n._text);for(const c of(n.children||[]))collectTexts(c,out);return out;}
  const latest=bodyChildren[bodyChildren.length-1];
  const allTexts=collectTexts(latest).join('\n');
  assert.match(allTexts,/Found 1 matching report: newsinfo\.inquirer\.net, 2026-11-30\./);
  assert.match(allTexts,/single_independent_source/);
});

// ── Headline match: page context and popup rendering ─────────────────

const TRUSTED_PAGE = {url:'https://www.philstar.com/headlines/2026/11/30/1/story', title:'Story', site_name:'Philstar',
  published_time:'2026-11-30T10:00:00+08:00', selection_in_article:true};

test('page context is sent to the backend only for trusted news sites without overrides', async()=>{
  const {context,run}=setup();
  const bodies=[];
  context.fetch=async(url,options)=>{bodies.push(JSON.parse(options.body));return {ok:true,json:async()=>({status:'completed',verdict:'reported'})};};
  const claim='Senate approves rice subsidy for poor families in Mindanao.';
  context.page=TRUSTED_PAGE;
  await run(`callVerifyAPI(${JSON.stringify(claim)},"text",undefined,page)`);
  assert.deepEqual(bodies[0].page_context,{...TRUSTED_PAGE});
  context.page={...TRUSTED_PAGE,url:'https://www.facebook.com/somepost'};
  await run(`callVerifyAPI(${JSON.stringify(claim)},"text",undefined,page)`);
  assert.equal(bodies[1].page_context,undefined);
  context.page=TRUSTED_PAGE;
  await run(`callVerifyAPI(${JSON.stringify(claim)},"text",{placeOverride:"Manila"},page)`);
  assert.equal(bodies[2].page_context,undefined);
  assert.equal(bodies[2].place_override,'Manila');
});

test('the page is read only when the tab is a trusted news site', async()=>{
  const {chrome,run}=setup();
  const injected=[];
  chrome.scripting.executeScript=async(options)=>{
    injected.push(options.files||'func');
    return options.func ? [{result:{...TRUSTED_PAGE}}] : [];
  };
  const trusted=await run('collectPageContext({id:11,url:"https://www.philstar.com/headlines/2026/11/30/1/story"})');
  assert.equal(trusted.url,TRUSTED_PAGE.url);
  assert.equal(injected.length,2);
  const facebook=await run('collectPageContext({id:11,url:"https://www.facebook.com/page/posts/1"})');
  assert.equal(facebook,undefined);
  assert.equal(injected.length,2);
  const lookalike=await run('collectPageContext({id:11,url:"https://philstar.com.evil.example/x"})');
  assert.equal(lookalike,undefined);
  chrome.scripting.executeScript=async()=>{throw new Error('restricted page');};
  assert.equal(await run('collectPageContext({id:11,url:"https://www.philstar.com/a"})'),undefined);
});

test('page-context.js reports article metadata and whether the selection is in the article',()=>{
  const meta={'meta[property="og:type"]':'article','meta[property="og:title"]':'Sara to testify \u0000today',
    'meta[property="og:site_name"]':'Philstar','meta[property="article:published_time"]':'2026-11-30T10:00:00+08:00'};
  const inside={closest:selector=>selector.startsWith('aside')?null:{}};
  const outside={closest:selector=>selector.startsWith('aside')?{}:null};
  let element=inside;
  const document={title:'Fallback',querySelector:selector=>selector in meta?{getAttribute:()=>meta[selector]}:null};
  const context=vm.createContext({document,location:{href:'https://www.philstar.com/a'},
    window:{getSelection:()=>({rangeCount:1,isCollapsed:false,getRangeAt:()=>({commonAncestorContainer:{nodeType:1,...element}})})}});
  vm.runInContext(source('content/page-context.js'),context);
  const collected=vm.runInContext('UnFakePageContext.collect()',context);
  assert.equal(collected.url,'https://www.philstar.com/a');
  assert.equal(collected.title,'Sara to testify today');
  assert.equal(collected.published_time,'2026-11-30T10:00:00+08:00');
  assert.equal(collected.selection_in_article,true);
  element=outside; // selection inside a sidebar / comments block
  assert.equal(vm.runInContext('UnFakePageContext.collect().selection_in_article',context),false);
});

function renderResult(result){
  const make=tag=>{
    const node={tag,className:'',children:[],attrs:{},_text:'',classList:{add(){},remove(){}},
      appendChild(child){this.children.push(child);return child;},
      append(...kids){kids.forEach(k=>this.children.push(typeof k==='string'?{tag:'#text',_text:k,children:[]}:k));},
      setAttribute(name,value){this.attrs[name]=value;},addEventListener(){},remove(){},focus(){}};
    Object.defineProperty(node,'textContent',{get(){return this._text;},set(value){this._text=String(value);}});
    Object.defineProperty(node,'innerHTML',{set(){},get(){return '';}});
    return node;
  };
  let listener=null;
  const added=[];
  const document={createElement:make,createTextNode:text=>({tag:'#text',_text:text,children:[]}),
    body:{appendChild(child){added.push(child);}},getElementById:()=>null,addEventListener(){},removeEventListener(){}};
  const context=vm.createContext({document,URL,requestAnimationFrame:callback=>callback(),
    chrome:{runtime:{onMessage:{addListener:fn=>{listener=fn;}},sendMessage:async()=>({})}}});
  context.window=context;
  vm.runInContext(source('content/content.js'),context);
  listener({action:'show_result',result},{},()=>{});
  const texts=[],links=[];
  const walk=node=>{
    if(node._text)texts.push(node._text);
    if(node.tag==='a')links.push(node);
    (node.children||[]).forEach(walk);
  };
  added.forEach(walk);
  return {text:texts.join(' | '),links};
}

const MATCH={kind:'exact',matched_title:'Senate approves P20 rice subsidy for poor families',
  matched_url:'https://www.philstar.com/nation/2026/11/30/3/rice-subsidy',publisher:'philstar.com',
  published_date:'2026-11-30',source_tier:'national_news',similarity:1,differences:[],also_reported_by:['GMA News'],via:'index'};

test('popup shows a published-report badge, the matched headline and a safe link',()=>{
  const {text,links}=renderResult({status:'completed',verdict:'reported',original_claim:'Senate approves P20 rice subsidy for poor families',
    explanation:'This matches a report published by Philstar on Nov 30, 2026: “VP Sara to testify on Dec. 4”. A matching report shows the statement was published.',
    evidence:[],warnings:[],headline_match:MATCH});
  assert.match(text,/Matches a published report/);
  assert.match(text,/Dec\. 4/);                       // explanation is shown in full, not cut at "Dec."
  assert.match(text,/Also reported by: GMA News/);
  assert.match(text,/does not by itself prove/);
  assert.doesNotMatch(text,/not been calibrated/);
  assert.ok(links.some(l=>l.href===MATCH.matched_url&&l.rel==='noopener noreferrer'));
});

test('popup shows an altered headline side by side and neutralizes unsafe links',()=>{
  const {text,links}=renderResult({status:'completed',verdict:'contradicted',original_claim:'Senate approves P45 rice subsidy',
    explanation:'This looks like an altered headline.',evidence:[],warnings:[],
    headline_match:{...MATCH,kind:'altered',matched_url:'javascript:alert(1)',
      differences:[{field:'number',claim_value:'45',published_value:'20'}]}});
  assert.match(text,/Altered headline/);
  assert.match(text,/Your text \| Published/);
  assert.match(text,/Number \| 45 \| 20/);
  assert.ok(links.every(l=>!String(l.href).startsWith('javascript:')));
});

test('popup flags real but old headlines',()=>{
  const {text}=renderResult({status:'completed',verdict:'reported',original_claim:'Senate approves P20 rice subsidy',
    explanation:'This headline is real but was published on Jun 10, 2025.',evidence:[],
    warnings:['Published Jun 10, 2025; this may be recirculated as new.'],headline_match:{...MATCH,kind:'old',published_date:'2025-06-10'}});
  assert.match(text,/Real but old news/);
  assert.match(text,/may be recirculated/);
});

// ── Everyday claims: "Checked as" ───────────────────────────────────

test('popup shows how the claim was read, only when it differs from what was typed',()=>{
  const base={status:'completed',verdict:'supported',explanation:'Confirmed by reports.',evidence:[],warnings:[]};
  const read=renderResult({...base,original_claim:'Duterte nakulong sa hague',interpreted_claim:'Rodrigo Duterte is imprisoned in The Hague',claim_kind:'ongoing_state',interpretation_source:'gemini'});
  assert.match(read.text,/Checked as:\s+\| Rodrigo Duterte is imprisoned in The Hague/);
  const same=renderResult({...base,original_claim:'Marcos signed the law in 2023.',interpreted_claim:'Marcos signed the law in 2023'});
  assert.doesNotMatch(same.text,/Checked as:/);
});

test('an edited interpretation is forwarded to the backend as an override and skips page context',async()=>{
  const {context,run}=setup();
  const bodies=[];
  context.fetch=async(url,options)=>{bodies.push(JSON.parse(options.body));return {ok:true,json:async()=>({status:'completed',verdict:'supported'})};};
  await run('callVerifyAPI("Duterte nakulong sa hague","text",{interpretationOverride:"Rodrigo Duterte is imprisoned in The Hague\\u0000"})');
  assert.equal(bodies[0].claim_interpretation_override,'Rodrigo Duterte is imprisoned in The Hague');
  assert.equal(bodies[0].page_context,undefined);
  await run('callVerifyAPI("Duterte nakulong sa hague","text",{})');
  assert.equal(bodies[1].claim_interpretation_override,undefined);
});

test('popup no longer shows the standing calibration disclaimer, but keeps a measured reliability',()=>{
  const base={status:'completed',verdict:'supported',original_claim:'Senate approved the rice subsidy bill',
    explanation:'Confirmed by reports.',evidence:[],warnings:[]};
  const plain=renderResult({...base,confidence_kind:'unavailable',confidence:null});
  assert.doesNotMatch(plain.text,/not been calibrated/);
  assert.doesNotMatch(plain.text,/Archive search/);
  const measured=renderResult({...base,confidence_kind:'calibrated_reliability',confidence:0.87});
  assert.match(measured.text,/Calibrated verdict reliability: 87%/);
});
