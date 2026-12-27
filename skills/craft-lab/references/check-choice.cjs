const {webkit}=require('playwright'), assert=require('node:assert/strict');
(async()=>{const b=await webkit.launch();try{
for(const width of [390,1280]){
 const p=await b.newPage({viewport:{width,height:844}}),errors=[];
 p.on('pageerror',e=>errors.push(e.message));p.on('request',r=>{if(!r.url().startsWith("file:"))errors.push('network')});
 await p.route('**/*',route=>route.request().url().startsWith('file:')?route.continue():route.abort());
 await p.goto(require('node:url').pathToFileURL(process.argv[2]).href);
 const check=async()=>assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
 await check();assert(!await p.isVisible('#fallback'));assert(!await p.isVisible('#study'));assert.equal(await p.innerText('#answer'),'');

 await p.focus('#guess button');await p.keyboard.press('Enter');
 assert.match(await p.innerText('#answer'),/Correct!/);
 await p.click('#guess button:last-child');assert.match(await p.innerText('#answer'),/Miss/);
 const prior=await p.innerText('#case');await p.click('#answer button');assert.notEqual(prior,await p.innerText('#case'));assert.equal(await p.innerText('#answer'),'');
 await p.click('#guess button');
 assert.equal(await p.innerText('#summary'),'Vote 381 / 480 correct. Score 396 / 480 correct.');
 await p.selectOption('#slice','unchanged');
 assert.equal(await p.innerText('#summary'),'Vote 266 / 360 correct. Score 276 / 360 correct.');
 await p.getByText('Loss · 10',{exact:true}).click();assert.match(await p.innerText('#answer'),/Ranking lost/);
 const first=await p.innerText('#case');await p.click('#next');assert.notEqual(first,await p.innerText('#case'));await p.click('#prev');assert.equal(first,await p.innerText('#case'));
 await check();
 await p.selectOption('#budget','1');assert.equal(first,await p.innerText('#case'));assert(await p.getByText('Loss · 0',{exact:true}).isDisabled());
 await p.selectOption('#budget','8');await p.getByText('Fix · 20',{exact:true}).click();assert.match(await p.innerText('#answer'),/Ranking fixed/);
 await check();
 const preview=await b.newPage({javaScriptEnabled:false,viewport:{width,height:844}});
 await preview.goto(p.url());assert(await preview.isVisible('#fallback'));await preview.click('#fallback summary');assert.match(await preview.innerText('#fallback'),/Correct/);
 assert.deepEqual(errors,[]);console.log('PASS',width);
}}finally{await b.close()}})().catch(e=>{console.error(e);process.exitCode=1})