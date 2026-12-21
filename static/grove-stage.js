/* Only the flight recorder supplies positions. Drawing never steers a flyer. */
(() => {
  "use strict";
  const A = GroveArt, TAU = Math.PI*2;
  const {sin, cos, min, max} = Math;
  const trim = n => min(1,max(0,n));
  const trails = ["#ce7414","#008f70","#7454cd","#e33e2a"];
  const sheet = new Map();

  // Timeline interpolation uses the elapsed time of each segment, including contacts.
  function at(result,time) {
    const {times,path} = result;
    let step = 1;
    while(step<times.length-1 && times[step]<time)step++;
    const fraction = trim((time-times[step-1]) / (times[step]-times[step-1] || 1));
    const [x,y] = path[step-1], dx=path[step][0]-x, dy=path[step][1]-y;
    return {x:x+dx*fraction,y:y+dy*fraction,tilt:Math.atan2(dy,dx),step,fraction};
  }

  function trace(c,path,color,width,alpha=1,dash=[],tip=null,start=0,end=path.length-1) {
    if(start>=path.length)return;
    c.save();
    c.globalAlpha*=alpha;
    c.strokeStyle=color;
    c.lineWidth=width;
    c.setLineDash(dash);
    c.beginPath();
    c.moveTo(...path[start]);
    for(let i=start+1;i<=(tip?tip.step-1:end);i++)c.lineTo(...path[i]);
    if(tip)c.lineTo(tip.x,tip.y);
    c.stroke();
    c.restore();
  }

  function guide(c,world,stroke,t,hero) {
    const [x,y]=world.from;
    const drawn = stroke && stroke.length;
    const route = [world.from,...(stroke||[]),world.to];
    if(!drawn) {
      // Hint at the gesture, never draw a solved route.
      const bob = sin(t*1.6)*6;
      for(let i=0; i<10; i++){
        const u=i/10, px=x+53+u*157, py=y-18-u*91 + bob*u;
        const r=3.8+.9*sin(i*.82-t*3);
        A.oval(c,px,py+1.4,r+1.3,r+1.3,"#204e4945");
        A.oval(c,px,py,r,r,"#fffef1");
      }
      const ax=x+208, ay=y-108+bob;
      for(const [color,w] of [["#204e4955",9],["#fffef1",5]])
        A.line(c,[ax-15,ay-3,ax,ay,ax-5,ay+14],color,w);
    } else {
      trace(c,route,"#195448",8,.66);
      trace(c,route,"#fff7a4",5);
      c.save(); c.lineDashOffset=-t*22;
      trace(c,route,"#ffffff",3,1,[4,14]); c.restore();
      const [u,v]=stroke.at(-1);
      A.haze(c,u,v,45,"#fff3a6");
      A.oval(c,u,v,10,10,"#fffdf0");
      A.oval(c,u,v,6,6,"#ef9054");
      if(hero)trace(c,hero.result.path,"#0d6857",3,.84,[5,7]);
    }
  }

  function sparkle(c,x,y,age,color,large) {
    const u=trim(age/(large?1.1:.46));
    if(age<0 || u===1)return;
    c.save(); c.globalAlpha*=1-u;
    const n=large?27:7;
    for(let i=0;i<n;i++){
      const a=i*2.4, m=(large?45+i%5*24:10+i%4*4)*Math.sqrt(u);
      const px=x+cos(a)*m, py=y+sin(a)*m+u*u*32-(large?31*u:3*u);
      const tint=i%3===0?color:i%3===1?"#fffdf4":"#ffcf57";
      if(i%2)A.star(c,px,py,large?4+i%5:3,tint,a+u*3);
      else A.oval(c,px,py,large?2.6:1.8,large?5.4:2.6,tint,a+u*7);
    }
    c.restore();
  }

  function sprite(c,id,p,t,r) {
    const phase=Math.floor((t*2.5+id*.2)%1*8);
    const key=id*8+phase;
    if(!sheet.has(key)){
      const b=document.createElement("canvas");
      b.width=b.height=100;
      A.pilot(b.getContext("2d"),id,54,57,27,phase*TAU/8/16+1.18,0);
      sheet.set(key,b);
    }
    c.save(); c.translate(p.x,p.y); c.rotate(p.tilt*.55);
    c.drawImage(sheet.get(key),-r*2,-r*2.11,r*3.7,r*3.7); c.restore();
  }

  function launch(index,count){
    return count>100?.0028*((index*613)%997):.009*((index*13)%49);
  }
  function flock(c,items,sec,t,targets,focus) {
    const air=[];
    const many=items.length>100;
    for(const [i,trial] of items.entries()) {
      const id=trial.pilot, res=trial.result;
      const localTime=sec-launch(i,items.length);
      if(localTime<0)continue;
      const tip=at(res,localTime), age=localTime-res.time;
      const show=focus===null || focus===id;
      if(!many || show)trace(c,res.path,trails[id],many?1.1:1.6,
        many?(age<0?.052:.015):show?(age<0?.22:.095):.05,[],tip);
      if(age>.38)continue;
      if(age>=0){
        if(show && (!many || i%6===0))sparkle(c,tip.x,tip.y,age,A.colors[id],false);
        continue;
      }
      const r=many?(show?6.3:4.5):show?9.4:6.6;
      air.push({id,tip,r,opacity:show?1:.15,i});
      if(show)targets.push({x:tip.x,y:tip.y,trial});
    }
    for(const {id,tip,r,opacity,i} of air) {
      c.globalAlpha=opacity;
      sprite(c,id,tip,t+i*.091,r);
    }
    c.globalAlpha=1;
  }

  function pathEnd(c,result,color) {
    const [x,y]=result.path.at(-1);
    A.oval(c,x,y,9,9,"#fffffa");
    if(result.success)A.oval(c,x,y,5,5,color);
    else {
      for(const i of [-1,1])A.line(c,[x-4,y+i*4,x+4,y-i*4],color,3);
    }
  }

  function single(c,trial,sec,t,ghost,highlight,targets,spark) {
    const {result:r,pilot:id}=trial;
    const p=at(r,sec), age=sec-r.time;
    const color=ghost?"#ae4144":trails[id];
    if(ghost){
      trace(c,r.path,"#fffcf4",6,.87,[8,9]);
      trace(c,r.path,color,3.3,.97,[8,9]);
      pathEnd(c,r,color);
      if(age<0){
        c.globalAlpha=.62;
        sprite(c,id,p,t+.1,21);
        c.globalAlpha=1;
      }
      return;
    }

    trace(c,r.path,"#154744",3.1,.4,[1,10]);
    trace(c,r.path,"#fffdf4",9,.95,[],p);
    trace(c,r.path,color,4.6,.99,[],p);
    if(highlight && highlight[0]<r.path.length-1){
      const a=highlight[0], b=min(highlight[1],r.path.length-1);
      trace(c,r.path,"#173d36",11,.97,[],null,a,b);
      trace(c,r.path,"#fcdf60",6,1,[],null,a,b);
      for(let i=a;i<=b;i++){
        A.oval(c,...r.path[i],5,5,"#1b5045");
        A.oval(c,...r.path[i],2.8,2.8,"#fff5bb");
      }
    }
    if(spark || age<0){
      for(let j=0;j<9;j++){
        const prev=at(r,sec-.041*j);
        const v=prev.y+sin(t*7+j)*8;
        A.star(c,prev.x-9,v,1.9+(9-j)*.48,"#fff6c4",j);
      }
    }
    const arrived=age>=0 && r.success;
    if(arrived)sparkle(c,p.x,p.y,age,A.colors[id],true);
    if(age>=0 && !r.success){
      sparkle(c,p.x,p.y,age,"#ff8164",false);
      pathEnd(c,r,color);
    }
    const x=p.x-(arrived?48:age>=0?33:0)*trim(age*6);
    const y=p.y-(arrived?22:age>=0?16:0)*trim(age*6)+sin(t*3)*2;
    A.haze(c,x,y,57,"#fffac3",.59);
    A.pilot(c,id,x,y,age>=0?31:28,t,p.tilt*.48*(1-trim(age*6)),arrived?"happy":age>=0?"rest":"fly");
    if(spark) {
      A.haze(c,x+25,y-7,35,"#fff193",.95);
      A.star(c,x+25,y-7,12,"#fffbd0",t);
      A.star(c,x+25,y-7,7,"#ffac26",t);
    }
    targets.push({x,y,trial});
  }

  function create(canvas) {
    let art, current;
    const targets=[];
    function paint({world, hero, ghost, wave, drop, sec=0, lead=0, hint=false, stroke=null,
                    focus=null, highlight=null, spark=false, gusts=false},t) {
      if(current!==world){
        art=A.scene(canvas,world);
        current=world;
      }
      targets.length=0;
      let charge=0;
      if(wave)charge=min(.8,wave.filter((c,i)=>c.result.success && c.result.time+launch(i,wave.length)<=sec).length*.075);
      else if(hero?.result.success && !hint)charge=trim((sec-hero.result.time)*4);
      const c=art.draw(t,charge,gusts);
      if(drop){
        trace(c,hero.result.path,"#174839",9,.74);
        trace(c,hero.result.path,"#fff5b3",5,1,[8,9]);
        const {x,y,r}=drop;
        A.haze(c,x,y,r+32,"#ffe186",.92);
        A.extra(c,world.index,drop);
        c.save(); c.setLineDash([7,8]); c.lineDashOffset=-t*13;
        c.beginPath();c.arc(x,y,r+7,0,TAU);c.strokeStyle="#14493e";c.lineWidth=6;c.stroke();
        c.strokeStyle="#ffef85";c.lineWidth=3;c.stroke();c.restore();
        A.pilot(c,hero.pilot,...world.from,33,t,0,"rest");
      }else if(hint){
        if(ghost)single(c,ghost,9,t,true);
        guide(c,world,stroke,t,hero);
        A.pilot(c,lead,world.from[0],world.from[1]+sin(t*2.7)*3,33,t,-.03,"rest");
      } else if(wave)flock(c,wave,sec,t,targets,focus);
      else {
        if(ghost)single(c,ghost,sec,t,true);
        if(stroke)trace(c,[world.from,...stroke,world.to],"#fffef3",3,.92,[5,7]);
        if(hero)single(c,hero,sec,t,false,highlight,targets,spark);
      }
      if(gusts){
        for(const r of world.rocks){
          c.beginPath(); c.arc(r.x,r.y,r.r,0,TAU);
          c.strokeStyle="#fffdec";c.lineWidth=3;c.stroke();
        }
        for(const y of [40,540])trace(c,[[0,y],[1000,y]],"#813b31",2,.76,[8,8]);
        c.beginPath();c.arc(...world.to,world.radius,0,TAU);
        c.strokeStyle="#185450";c.lineWidth=3;c.stroke();
      }
    }
    function nearest([x,y],threshold) {
      let best=null;
      for(const item of targets){
        const d=Math.hypot(x-item.x,y-item.y);
        if(d<threshold){threshold=d;best=item.trial}
      }
      return best;
    }
    return {paint,nearest};
  }
  globalThis.GroveStage={create,at};
})();
