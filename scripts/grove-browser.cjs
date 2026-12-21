/* Optional browser contracts. Run against the exported file or the local app.
 * Node.js and Playwright are only needed to run the checks.
 */
"use strict";
const {chromium,webkit} = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const {pathToFileURL} = require("node:url");
const F = require("../static/grove-flight.js");
const L = require("../static/grove-lab.js");
const D = require("../static/grove-dispatch.js");
const {sample} = require("../experiments/grove.cjs");

async function check(browser,url,mobile) {
  const width=mobile?390:1280;
  const p=await browser.newPage({
    viewport:{width,height:mobile?844:720},isMobile:mobile,hasTouch:mobile,
    acceptDownloads:true,reducedMotion:"reduce"
  });
  const errors=[];
  p.setDefaultTimeout(5000);
  p.on("pageerror",e=>errors.push(e.message));
  p.on("console",m=>{if(m.type()==="error")errors.push(m.text())});
  p.on("request",req=>{
    if(/^https?:/.test(req.url()) && !req.url().startsWith("http://127.0.0.1:"))
      errors.push("Unexpected network call "+req.url());
  });
  const get=key=>p.locator(key);
  const button=(act,v)=>get('[data-do="'+act+'"]'+(v===undefined?"":'[data-v="'+v+'"]')+":visible").first();
  const click=async(act,v)=>{
    await button(act,v).click();
    assert.deepEqual(errors,[]);
    assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth),width,"horizontal overflow at "+act);
  };
  async function download(act) {
    const [d]=await Promise.all([p.waitForEvent("download"),click(act)]);
    return JSON.parse(await fs.readFile(await d.path(),"utf8"));
  }
  const run=sample();
  await p.goto(url);
  assert.equal(await get("#panel h2").innerText(),"Teach Pip to fly.");
  await click("windSample");
  const wind=(key,attrs="")=>get('[data-wind="'+key+'"]'+attrs);
  assert.equal(await get(".windTable").count(),0);
  await wind("send",'[data-id="1"]').click();
  assert.deepEqual(await get(".windTag").allTextContents(),["Landed","Hit a rock"]);
  assert.equal(await get(".windChoices :checked").count(),0);
  await get('[name="up"][value="1"]').check();
  await get('[name="down"][value="2"]').check();
  await get(".windLab form button").click();
  assert.deepEqual(await get(".windTag").allTextContents(),["Landed","Landed"]);
  assert.equal(await wind("visit").count(),0);
  await wind("predict",'[data-id="2"]').click();
  assert.match(await get("#windTitle").innerText(),/16 of 16/);
  await wind("visit",'[data-id="8"]').click();
  await wind("edit").click();
  assert.equal(await wind("visit").count(),8);
  assert.equal(await get(".windNumbers b").first().innerText(),"16");
  await get('[name="up"][value="0"]').check();
  await get(".windLab form button").click();
  assert.match(await get("#windTitle").innerText(),/15 of 16/);
  assert.match(await get(".windPanel").innerText(),/replayed/);
  await wind("edit").click();
  await get('[name="up"][value="1"]').check();
  await wind("visit",'[data-id="12"]').click();
  assert.equal(await get('[name="up"][value="1"]').isChecked(),true);
  await get(".windLab form button").click();
  assert.match(await get("#windTitle").innerText(),/16 of 16/);
  await wind("predict",'[data-id="0"]').click();
  assert.match(await get("#windTitle").innerText(),/6 of 16/);
  await wind("edit").click();
  assert.match(await get("#windLog h3").innerText(),/Strong wind/);
  await get(".windLab form button").click();
  assert.equal(await wind("predict").count(),0);
  assert.match(await get("#windTitle").innerText(),/6 of 16/);
  await wind("train",'[data-key="down"]').click();
  assert.equal(await get(".plans").count(),0);
  assert.deepEqual(await get(".windTag").allTextContents(),["Missed","Landed"]);
  await wind("home",'[data-key="light"]').click();
  assert.deepEqual(await get(".windTag").allTextContents(),["Landed","Missed"]);
  assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth),width);
  await wind("deploy",'[data-key="always"]').click();
  assert.match(await get("#windTitle").innerText(),/23 of 32/);
  await wind("revise").click();
  await wind("deploy",'[data-key="strong"]').click();
  assert.match(await get("#windTitle").innerText(),/27 of 32/);
  await wind("conditions",'[data-key="light"]').click();
  assert.equal(await get(".windNumbers b").first().innerText(),"16");
  const [plan]=await Promise.all([p.waitForEvent("download"),wind("program").click()]);
  const choice={up:1,down:2};
  assert.equal(await fs.readFile(await plan.path(),"utf8"),D.planModule(run,choice,D.practice(run,choice,"down"),"strong"));
  assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth),width);
  await wind("exit").click();
  await click("sample");
  await click("windTeam");
  await wind("send").last().click();
  await wind("exit").click();
  assert.deepEqual(await download("notebook"),JSON.parse(JSON.stringify(L.notebook(run))));
  await click("story");
  assert.match(await get("#below").innerText(),/23 earlier landings/);
  assert.match(await get("#panel").innerText(),/12 units higher/);
  await click("inspect","c273");
  await click("beat",16);
  assert.match(await get("#beatInfo").innerText(),/Copied unchanged/);
  await click("beat",17);
  assert.match(await get("#beatInfo").innerText(),/Your lesson/);
  assert.match(await get("#beatInfo").innerText(),/in place of Level/);
  // Beat 19 has a different origin. Both edit actions must track the scrub.
  await get("#seek").evaluate(el=>{
    el.value="600";
    el.dispatchEvent(new Event("input",{bubbles:true}));
  });
  assert.match(await get("#beatsNow").innerText(),/Beat 19 · Level/);
  assert.match(await get("#beatInfo").innerText(),/Flight 75/);
  assert.equal(await get("#beatInfo [data-do=edit]").getAttribute("data-v"),"18");
  await click("edit","");
  assert.match(await get("#deck h3").innerText(),/Beat 19/);
  await click("cancelEdit");await click("up");await click("results");
  await click("catalog","all");
  await get("#records [data-v=c1]").click();await click("beat",23);
  assert.match(await get("#beatsNow").innerText(),/Unreached/);
  await click("edit","");
  assert.match(await get("#deck h3").innerText(),/Beat 24/);
  await click("cancelEdit");await click("up");
  await click("relay");
  const brains=L.transfer(run),worlds=L.relayWorlds(run.world);
  async function legs(stage,team) {
    const forecast=L.crossing(team,worlds,1,true,stage);
    if(stage)await click("phase",stage);
    for(const [i,c] of forecast.plan.picks.entries()) {
      // Identify the actual visible row, independent of any data attributes.
      await get(".legs button").nth(i).click();
      assert.equal(await get("#below h3").first().innerText(),F.pilots[c.pilot].name+" · Leg "+(i+1));
      const saved=L.unpack(await download("relaySave"));
      assert.equal(saved.pilot,c.pilot);
      assert.deepEqual(saved.genes,c.genes);
      if(c.id||c.move) {
        await click("original");
        const original=L.unpack(await download("relaySave"));
        assert.deepEqual(original,team.find(b=>b.pilot===c.pilot));
        await click("original");
      }
    }
  }
  await legs(0,brains);await legs(1,brains);
  await click("lineup");await get("#rest").selectOption("1");await click("replan");
  await legs(2,brains.filter(b=>b.pilot!==1));
  await click("results");await click("new");await click("challenge");await click("size",2);
  const box=await get("#sky").boundingBox();
  const point=[box.x+box.width*.5,box.y+box.height*.25];
  if(mobile)await p.touchscreen.tap(...point);
  else await p.mouse.click(...point);
  await click("release");
  assert.equal(await get("#panel h2").innerText(),"1 of 4 landed.");
  await click("adapt");
  assert.match(await get(".recovery").innerText(),/After practice, 4 of 4 can/);
  const custom=await download("notebook");
  await click("restore");
  await click("measure");
  assert.deepEqual(await download("pairs"),L.pairs(L.measure(run,0)));
  await click("results");await click("save");
  const brain=await download("json");
  assert.deepEqual(L.unpack(brain),brains[0]);
  await click("close");
  const open=data=>get("#file").setInputFiles({
    name:"saved.json",mimeType:"application/json",buffer:Buffer.from(JSON.stringify(data))
  });
  await open({format:"grove-flight-1",brain:{pilot:4}});
  await p.waitForFunction(()=>document.querySelector("#toast").textContent.includes("valid Grove"));
  assert.ok(await get(".result").isVisible());
  await open(brain);
  await p.waitForSelector(".preview");
  await open(custom);
  await p.waitForSelector(".result");
  assert.deepEqual(await download("notebook"),custom);
  await click("weather");await get("#breeze").selectOption("1");await click("applyWind");
  await click("trainAgain");
  const windy=await download("notebook");
  assert.deepEqual(windy.garden.custom,custom.garden.custom);
  assert.equal(windy.garden.breeze,1);
  await click("weather");await get("#keepRock").uncheck();
  await get("#breeze").selectOption("0");await click("applyWind");await click("trainAgain");
  await click("new");await click("reset");
  if(mobile)await p.touchscreen.tap(...point);
  else{
    await p.mouse.move(box.x+box.width*.11,box.y+box.height*.54);
    await p.mouse.down();await p.mouse.move(...point,{steps:16});
    await p.mouse.move(box.x+box.width*.89,box.y+box.height*.41,{steps:16});await p.mouse.up();
  }
  await p.waitForSelector(".result");
  assert.equal((await download("notebook")).demo.pilot,0);
  // This generation has no successful Moss trial, despite a past landing.
  await click("new");await click("reset");await click("garden",3);
  await click("weather");await get("#seed").fill("3");await click("applyWind");
  await click("sample");await click("round",2);
  const moss=get(".wave .roster button").filter({hasText:"Moss"});
  assert.match(await moss.innerText(),/0 of 25 landed/);
  await moss.click();
  assert.match(await get(".inspect .eyebrow").innerText(),/Generation 3 · Flight 234/i);
  for(const number of [274,189,1]){
    await p.goto("about:blank");
    await p.goto(url+"#flight-"+number);
    assert.match(await get("#panel .eyebrow").first().innerText(),new RegExp("Flight "+number+"\\b","i"));
    if(number===274){
      await get("#below [data-do=story]").click();
      assert.match(await get("#below").innerText(),/Ember’s first landing/);
      assert.match(await get("#panel").innerText(),/Flight 189/i);
    }
  }
  const signals=await p.evaluate(()=>{
    const world=GroveFlight.world(), run=GroveLab.train({world,seed:1,active:[0,1,2,3],
      demo:{pilot:0,genes:GroveFlight.teach(world,0,GroveLab.practiceStroke(0))}});
    const root=document.createElement("section");
    document.body.append(root);
    const values=[];
    const host=GroveWind.mount(root,run,{still:true,onView(step,score){
      if(step==="train"||step==="deploy")values.push([step,score.weather,score.landed,score.total]);
    }});
    const click=selector=>root.querySelector(selector).click();
    click('[data-wind="send"][data-id="1"]');
    for(const dir of ["up","down"])click('[name="'+dir+'"][value="1"]');
    click('form button');
    click('[data-wind="predict"]');
    click('[data-wind="predict"]');
    click('[data-wind="train"][data-key="down"]');
    click('[data-wind="home"][data-key="light"]');
    click('[data-wind="deploy"][data-key="strong"]');
    click('[data-wind="conditions"][data-key="light"]');
    host.destroy();root.remove();
    return values;
  });
  assert.deepEqual(signals,[["train","strong",1,2],["train","light",0,2],
    ["deploy","strong",19,32],["deploy","light",19,32]]);
  assert.deepEqual(errors,[]);
  await p.close();
  console.log("Passed at "+width+"px");
}

(async()=>{
  const input=process.argv[2]||"Grove.html";
  const url=input.startsWith("http://127.0.0.1:")?input:pathToFileURL(input).href;
  const browser=process.argv.includes("--webkit")?await webkit.launch():
    await chromium.launch({channel:process.env.GROVE_CHROME_CHANNEL||undefined});
  try{
    for(const mobile of [false,true])await check(browser,url,mobile);
  }finally{await browser.close()}
})().catch(error=>{console.error(error);process.exitCode=1});
