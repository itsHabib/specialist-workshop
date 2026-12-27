const {webkit}=require('playwright'),assert=require('node:assert/strict'),{pathToFileURL}=require('node:url');
(async()=>{
const b=await webkit.launch();
try{
 for (let width of [390,1280]){
 const p=await b.newPage({viewport:{width,height:844},hasTouch:true});p.setDefaultTimeout(3000)
 const errors=[];p.on('pageerror',e=>errors.push(e.message))
 await p.route('**/*',r=>r.request().url().startsWith('file:')?r.continue():r.abort())
 await p.goto(pathToFileURL(process.argv[2]).href)
 const field=()=>p.locator('canvas').screenshot()
 assert(!await p.isVisible('#panel'))
 const first=await field()

 await p.tap('#choices button')
 await p.waitForFunction(()=>document.querySelector('#clock').value==='250')
 assert(!(await field()).equals(first))
 assert.match(await p.innerText('#chart'),/1.30 yd/)
 assert.equal(await p.locator('#chart>span').count(),8)
 assert.equal(await p.locator('#chart>i').count(),4)
 const id=await p.innerText('#id')
 await p.selectOption('#mode','Reversed tendency')
 assert.equal(await p.innerText('#id'),id)
 assert.match(await p.innerText('#chart'),/3.71 yd/)
 await p.focus('#clock');await p.keyboard.press('Home')
 assert.equal(await p.inputValue('#clock'),'0')
 await p.tap('#failure');assert.match(await p.innerText('#note'),/closer/)
 await p.waitForFunction(()=>document.querySelector('#clock').value==='250')
 if(process.argv[3])await p.screenshot({path:process.argv[3]+width+'.png',fullPage:true})
 await p.tap('#next');assert(!await p.isVisible('#panel'))
 assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
 assert.deepEqual(errors,[])
 console.log('PASS',width)
 }
} finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
