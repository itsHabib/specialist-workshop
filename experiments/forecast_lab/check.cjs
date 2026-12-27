// Run with a locally available Playwright WebKit. No network or existing profile.
const {webkit} = require('playwright');
const assert = require("node:assert/strict");
const {pathToFileURL} = require("node:url");
const {join} = require("node:path");
(async () => {
 const browser=await webkit.launch({headless:true});
 const asset=pathToFileURL(process.argv[2]).href;
 const dir=process.argv[3];
 try {
  for (const width of [390,1440,320]) {
   const p=await browser.newPage({viewport:{width,height:width===1440?900:844},hasTouch:true});
   const issues=[];
   p.setDefaultTimeout(4500);
   p.on("console",m=>{if(m.type()==="error") issues.push(m.text())});
   p.on("pageerror",e=>issues.push(e.message));
   const save=async(label,fullPage=false)=>{
    if(!dir)return;
    assert.deepEqual(issues,[]);
    const before=await p.evaluate(()=>document.body.innerText);
    await p.screenshot({caret:'initial',path:join(dir,label+width+'.png'),fullPage});
    assert.equal(await p.evaluate(()=>document.body.innerText),before);
    // WebKit screenshots ask the engine for a temporary stylesheet for forced repaint.
    // Run separately without screenshots to catch every site-generated violation.
    for (const message of issues.splice(0)) {
       assert.match(message,/^Refused to apply a stylesheet|^5  inline style-src-elem $/);
    }
   };
   await p.route("**/*",r=>{
    if(r.request().url()===asset)return r.continue();
    issues.push("Unexpected network request");
    return r.abort();
   });
   await p.addInitScript(()=>{document.addEventListener('securitypolicyviolation',e=>console.error([e.lineNumber,e.sourceFile,e.blockedURI,e.violatedDirective,e.sample].join(' ')))});
   await p.goto(asset);
   assert.deepEqual(issues,[]);
   const fits=async()=>assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
   await fits();
   assert(await p.isVisible("#stage"));
   assert(!await p.isVisible("#answer")&&!await p.isVisible("#evidence")&&await p.isDisabled("#reveal"));
   assert(!/Finish|cost of a miss|your miss/i.test(await p.textContent("#track")));
   await save("open");
   if(width===1440){await p.focus('[data-arm="a"]');await p.keyboard.press('Space');await p.focus('#reveal');await p.keyboard.press('Enter')}
   else{await p.tap('[data-arm="a"]');await p.tap("#reveal")}
   assert(await p.isVisible("#answer")&&await p.isVisible("#evidence"));
   assert.match(await p.innerText("#summary"),/missed/);
   assert.match(await p.innerText("#bars"),/5\.24[\s\S]*2\.11/);
   assert.equal(await p.innerText("#better strong"),"87");
   assert.equal(await p.innerText("#fixed strong"),"87");
   assert.equal(await p.innerText("#broke strong"),"0");
   assert(await p.isDisabled("#broke"));
   assert.equal(await p.innerText("#worse strong"),"9");
   await fits();await save("result",true);
   const id=await p.innerText("#index");
   await p.selectOption("#world","2");
   assert.equal(id,await p.innerText("#index"));
   assert.match(await p.innerText("#bars"),/8\.51/);
   assert.equal(await p.innerText("#worse strong"),"87");
   assert.equal(await p.innerText("#broke strong"),"0");
   await p.tap("#worse");
   assert.match(await p.innerText("#explain"),/farther/);
   await p.selectOption("#world","1");
   assert(await p.isDisabled("#better"));
   assert.match(await p.innerText("#signal"),/No direction/);
   await p.selectOption("#method","nearest");
   assert.equal(await p.innerText("#broke strong"),"68");
   await p.tap("#broke");
   assert.match(await p.innerText("#explain"),/farther/);
   await p.selectOption("#method","risk");
   await p.selectOption("#world","3");
   await p.selectOption("#method","hidden");
   await p.check("#short");
   assert.match(await p.innerText("#counts"),/48 calls/);
   await fits();
   await p.uncheck("#short");await p.selectOption("#world","0");await p.selectOption("#method","nearest");
   await p.tap("#fixed");assert.match(await p.innerText("#explain"),/closer/);
   await p.tap("#undo");
   assert(await p.isDisabled("#reveal")&&!await p.isVisible("#evidence"));
   // WebKit's SVG text locator can disagree with the rendered glyph box.
   // Test the screen coordinate, verifying hit-testing before tapping.
   await p.evaluate(()=>document.querySelector("#track").scrollIntoView({block:"center"}));
   for (const [arm,kind] of [["a","circle"],["direct","text"],["b","text"]]) {
     const where=await p.evaluate(([arm,kind])=>{
      const t=document.querySelector('#track [data-spot='+arm+'] '+kind);
      const b=t.getBoundingClientRect(), x=b.x+b.width/2,y=b.y+b.height/2;
      return {x,y,found:document.elementFromPoint(x,y)?.closest('[data-spot]')?.dataset.spot};
     },[arm,kind]);
     assert.equal(where.found,arm);
     await p.touchscreen.tap(where.x,where.y);
     await p.waitForSelector('[data-arm='+arm+'][aria-pressed=true]',{timeout:2000});
   }
   await p.tap("#reveal");await p.tap("#next");
   assert(!await p.isVisible("#answer"));await p.reload();
   assert(!await p.isVisible("#answer"));assert.deepEqual(issues,[]);
   console.log("Opening, keyboard or touch, result, controls, no overflow",width,"pass");
   await p.close();
  }
  const ns=await browser.newPage({javaScriptEnabled:false});
  await ns.goto(asset);
  assert.match(await ns.innerText('body'),/Would you switch/);
  await ns.click("summary");assert.match(await ns.innerText("body"),/5\.41/);
  console.log("No-script example pass");
 } finally {await browser.close()}
})().catch(err=>{console.error(String(err.stack||err).slice(0,1400));process.exitCode=1});
