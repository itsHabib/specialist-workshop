/* Original canvas illustration. The terrain is cached; motion is drawn at display time. */
(() => {
  "use strict";
  const TAU = 2 * Math.PI;
  const {sin, cos} = Math;
  const colors = ["#ffc044", "#39d5ad", "#ae99fe", "#ff7853"];
  const inks = ["#88500d", "#00664f", "#6144a5", "#b13719"];
  const coats = [
    ["#fffdec", "#ffedaf", "#efad50", "#ee6241", "#197656"],
    ["#ddffcd", "#65ddb0", "#10897a", "#ffd367", "#0c675b"],
    ["#fff2ff", "#cec5fc", "#766dcc", "#8b5fcd", "#6849b5"],
    ["#ffdaa5", "#ff975f", "#d2442c", "#095561", "#ad3424"]
  ];
  const gardens = [
    {name:"Sunbell Vale", sky:["#66c7dd","#ceeddf","#fff1c8"], far:"#8cc6be", mid:"#60b3a6", near:"#2d9384",
      shine:"#fff9ca", mist:"#fffbe3", leaf:["#145650","#248566","#5dab57","#a5d459","#e4ee84"],
      rock:["#193f4a","#345a5a","#57786a","#8ca484","#b3b67e"], petals:"#fff3a4"},
    {name:"Amber Reach", sky:["#f5907d","#ffd29a","#fff2bd"], far:"#d09688", mid:"#ad7881", near:"#805b77",
      shine:"#fff7b4", mist:"#fff0cf", leaf:["#653960","#ae4e50","#ea7442","#ffb544","#ffe082"],
      rock:["#3a3554","#5f4561","#92606a","#c88267","#eda770"], petals:"#ffc352"},
    {name:"Bluebell Pass", sky:["#7e91d6","#c8cffa","#fff1da"], far:"#939fc9", mid:"#707fb4", near:"#385f92",
      shine:"#fff6d9", mist:"#f3f3ff", leaf:["#163b60","#2c7394","#42a2a1","#93d7ca","#c4f9dc"],
      rock:["#283765","#3c4e7c","#596b95","#8096ae","#b0cbd2"], petals:"#fddfff"},
    {name:"Orchid Drift", sky:["#495595","#b5a6ee","#f8d9cd"], far:"#907fbb", mid:"#7068a7", near:"#464c85",
      shine:"#ffe4e0", mist:"#f4deff", leaf:["#403270","#69519b","#9e62b3","#ed8cc6","#ffd1dd"],
      rock:["#22274c","#3b4166","#4a5b7d","#6c8b98","#91c5bf"], petals:"#ffeffc"}
  ];
  function random(seed) {
    let n = seed | 0;
    return () => ((n = Math.imul(1664525, n) + 1013904223 | 0) >>> 0) / 4294967296;
  }
  function gradient(c, x1, y1, x2, y2, fill) {
    const g = c.createLinearGradient(x1,y1,x2,y2);
    fill.forEach((f,i) => g.addColorStop(i/(fill.length-1),f));
    return g;
  }
  function haze(c, x, y, r, col, opacity=1) {
    const g = c.createRadialGradient(x,y,0,x,y,r);
    g.addColorStop(0,col); g.addColorStop(1,col.slice(0,7)+"00");
    c.save(); c.globalAlpha *= opacity; c.fillStyle=g; c.fillRect(x-r,y-r,r*2,r*2); c.restore();
  }
  function oval(c, x,y, w,h, fill, angle=0) {
    c.beginPath(); c.ellipse(x,y,w,h,angle,0,TAU); c.fillStyle=fill; c.fill();
  }
  function line(c, pts, stroke, width=1) {
    c.beginPath(); c.moveTo(pts[0],pts[1]);
    for(let i=2;i<pts.length;i+=2)c.lineTo(pts[i],pts[i+1]);
    c.strokeStyle=stroke; c.lineWidth=width; c.stroke();
  }
  function poly(c, pts, fill) {
    c.beginPath(); c.moveTo(pts[0],pts[1]);
    for(let i=2;i<pts.length;i+=2)c.lineTo(pts[i],pts[i+1]);
    c.closePath(); c.fillStyle=fill; c.fill();
  }
  const paths = new Map();
  function shape(c, d, fill, edge, width=1) {
    if(!paths.has(d))paths.set(d,new Path2D(d));
    const path=paths.get(d);
    if(fill){c.fillStyle=fill;c.fill(path)}
    if(edge){c.strokeStyle=edge;c.lineWidth=width;c.stroke(path)}
  }
  function star(c,x,y,r,col,angle=0) {
    c.save(); c.translate(x,y); c.rotate(angle); c.scale(r,r);
    shape(c,"M0 -1.3Q.11 -.12 1 0Q.11 .12 0 1.3Q-.11 .12 -1 0Q-.11 -.12 0 -1.3",col);
    c.restore();
  }
  // Ground the character at (x,y), with one unit of scale per unit of body radius.
  function pilot(c,id,x,y,r,t,tilt=0,expression="fly") {
    const [lit,coat,shade,scarf,accent]=coats[id];
    const flap=sin(t*16+id*2), flutter=sin(6*t+id);
    const ink="#192f3a";
    const smile=expression==="happy", idle=expression==="rest";
    c.save(); c.translate(x,y); c.rotate(tilt); c.scale(r/28,r/28);
    c.lineJoin="round"; c.lineCap="round";
    const outline=shade;
    // Far wing, streaming scarf and tail.
    c.save(); c.rotate((idle?.09:.47)+flap*.5);
    shape(c,"M5 1Q-6 -34 -30 -28Q-38 -23 -29 -14Q-36 -11 -24 -5Q-22 4 5 5Z",lit,outline,1.2);
    c.restore();
    c.save(); c.translate(-11,15); c.rotate(flutter*.12);
    shape(c,"M1 0C-15 -12 -26 -2 -39 -8L-34 -1L-41 2C-29 8 -18 -1 -1 9Z",scarf);
    shape(c,"M-32 -5L-35 3L-31 4L-28 -4Z","#fff7ceaa");
    c.restore();
    for(const dx of [-7,11])oval(c,dx,24,4.8,3,"#bf682b",.2);
    const body=c.createRadialGradient(9,-19,2,-3,-5,37);
    body.addColorStop(0,lit); body.addColorStop(.64,coat); body.addColorStop(1,shade);
    if(id===2){
      shape(c,"M-22 -9Q-30 -29 -21 -38Q-12 -34 -8 -17M14 -14Q21 -31 28 -30Q30 -18 24 -6",body,outline,1.3);
      oval(c,-18,-26,2.8,8,"#fbafca",-.42);
    }else if(id===3){
      shape(c,"M-22 -10L-26 -33Q-16 -31 -6 -20L15 -19L24 -28L23 -7",body,outline,1.4);
      shape(c,"M-22 -25L-18 -14L-12 -18Z",accent);
    }
    oval(c,0,2,27.5,24.5,outline);
    oval(c,0,1,27,24,body);
    shape(c,"M-15 8C-9 -7 3 -6 9 -1Q21 -10 25 3C28 16 11 24 -1 23Q-18 21 -15 8","#fff8dd");
    shape(c,"M-19 14Q-3 24 21 13L18 19Q-4 29 -20 20Z",scarf);
    oval(c,-15,18,5,4,scarf);
    if(id===0||id===1){
      c.save();c.translate(-3,-21);c.rotate(flutter*.12);
      shape(c,"M1 1Q-7 -5 -8 -13L-6 -13Q-5 -6 3 0",accent);
      shape(c,"M-6 -9Q-23 -5 -24 -21Q-9 -24 -6 -9",accent);
      shape(c,"M-6 -10Q-4 -25 13 -23Q9 -9 -6 -10",id===0?"#4baf6b":"#9ac849");
      line(c,[-5,-10,5,-18],"#e0f584",1.4);
      if(id===1){oval(c,-12,-13,4,4,"#fbb34b");oval(c,-5,-17,3.5,3.5,"#ffd45a")}
      c.restore();
    }else if(id===2)star(c,1,-17,5,"#fffcd4");
    else shape(c,"M-12 -17Q-8 -22 -13 -31Q-3 -29 0 -24Q5 -31 15 -31L11 -18","#e46134");
    // Front wing folds on the downstroke.
    c.save(); c.translate(-17,5);
    c.rotate(idle?-.43+flap*.1:.03+flap*.61);
    const wing=gradient(c,0,-18,0,10,[lit,coat,shade]);
    shape(c,"M4 5Q-4 -14 -23 -16Q-30 -16 -28 -9L-24 -4Q-34 -2 -23 6Q-23 14 -12 12Q-4 14 4 5",wing,outline,1);
    shape(c,"M-23 -11Q-14 -5 -5 2Q-17 -1 -23 -11","#ffffffaa");
    c.restore();
    for(const ex of [-2,18]) {
      oval(c,ex-1,7,4.3,2.45,"#f0897299");
      if(smile || (t+id*.61)%5.3<.11){
        c.beginPath(); c.arc(ex,2,3.1,Math.PI*1.08,TAU*.96); c.strokeStyle=ink;c.lineWidth=1.8;c.stroke();
      }else{
        oval(c,ex,0,3.35,4.8,ink);
        oval(c,ex+.7,-1.6,1.16,1.5,"#ffffff");
      }
    }
    shape(c,"M5 4Q9 1 13 4Q10 10 5 4","#ed8b30","#994824",.85);
    c.restore();
  }
  function portrait(canvas,id){
    canvas.width=160;canvas.height=160;
    const c=canvas.getContext("2d");
    pilot(c,id,88,94,53,2+id*.21,-.04,"rest");
  }

  function cloud(c,R,x,y,w,h,tint,opacity){
    c.save(); c.translate(x,y);c.scale(w/150,h/70);c.globalAlpha*=opacity;
    const color=gradient(c,0,-65,0,15,[tint,tint+"d9",tint+"55"]);
    oval(c,0,0,146,14,color);
    for(let i=-5;i<=5;i++){
      const px=i*21+(R()-.5)*13, size=(1-Math.abs(px)/137)*39+5+R()*15;
      const py=-size*(.15+R()*.3);
      oval(c,px,py,size*1.2,size,color);
      for(let k=0;k<6;k++){
        const a=R()*Math.PI;
        oval(c,px+cos(a)*size,py-sin(a)*size,6+10*R(),4+9*R(),color);
      }
    }
    for(let i=0;i<16;i++)oval(c,360*R()-180,25*R()-5,5+49*R(),.8+2.2*R(),color);
    c.restore();
  }
  function ridge(c,R,p,y,h,color,fog){
    let step=0;
    while(step<1130){
      const w=35+R()*107,top=y-h*(.16+.82*R());
      const x=step-86;
      const g=gradient(c,0,top,0,y+12,[color,color+"c8",fog+"00"]);
      c.fillStyle=g;
      c.beginPath(); c.moveTo(x-w,y+50);
      c.bezierCurveTo(x-w*.29,y-27,x-w*.49,top+5,x-w*.09,top);
      c.bezierCurveTo(x+w*.32,top-7,x+w*.36,y-55,x+w,y+50); c.fill();
      c.globalAlpha*=.22;
      poly(c,[x-w*.13,top+3,x-w*.36,top+12,x-w*.46,y-35,x-w*.31,y-24],fog);
      c.globalAlpha/=.22;
      step+=w*.75;
    }
  }
  function farIsland(c,R,x,y,s,col,light,mist) {
    c.save(); c.translate(x,y); c.scale(s,s);
    const g=gradient(c,0,0,0,170,[col,col+"c0",mist+"00"]);
    shape(c,"M-61 2L-46 -12L-32 -8L-15 -23L9 -25L22 -16L37 -21L61 -2L53 45L48 66L39 62L29 128L10 175L-13 130L-21 83L-31 87L-37 62L-49 49Z",g);
    for(let i=0;i<9;i++){
      const xx=R()*85-44;
      poly(c,[xx,-5,xx+6,-10,xx+R()*8,75*R()+16,xx-2,24],light+"33");
      const py=-12-R()*17;
      oval(c,xx,py+7,11+R()*10,8+8*R(),col);
      if(R()>.56){
        line(c,[xx,py,xx,py-44],col,3);
        oval(c,xx,py-39,8+9*R(),13+R()*22,col);
      }
    }
    for(const i of [-30,-22,32]){
      const w=R()*5+3;
      poly(c,[i,0,i+w,-1,i+6+w,135,i,135],gradient(c,0,1,0,135,[light+"d0",light+"00"]));
    }
    c.restore();
  }
  function landscape(c,p,R,index) {
    c.fillStyle=gradient(c,0,0,0,440,p.sky);c.fillRect(0,0,1000,600);
    const sx=[670,290,557,345][index],sy=[104,158,118,117][index];
    haze(c,sx,sy,325,p.shine,index===3?.55:.95);
    haze(c,sx,sy,125,p.shine,.9);
    oval(c,sx,sy,index===3?46:34,index===3?46:34,"#fffde8");
    if(index===3) {
      c.save(); c.translate(sx,sy); c.rotate(-.27);
      c.beginPath();c.ellipse(0,0,89,12,0,0,TAU); c.strokeStyle="#fcece6aa";c.lineWidth=4;c.stroke();
      c.restore();
      for(let i=0;i<100;i++)star(c,R()*1000,R()*240,.5+R()*2.5,"#fff5d6cc");
    }
    for(const [x,y,w,h] of [[38,98,192,65],[937,115,184,74],[445,162,95,36],[190,219,198,42],[748,221,256,58]])
      cloud(c,R,x,y,w,h,p.mist,.74);
    c.save(); c.globalAlpha=.36;
    ridge(c,R,p,465,308,p.far,p.mist);
    c.restore();
    for(const [x,y,s] of [[270,217,.51],[831,180,.36],[581,317,.37],[727,307,.47],[81,190,.73]]){
      c.save(); c.globalAlpha=.56;
      farIsland(c,R,x,y,s,p.far,p.mist,p.mist); c.restore();
    }
    c.save(); c.globalAlpha=.62;
    ridge(c,R,p,545,239,p.mid,p.mist);c.restore();
    c.fillStyle=gradient(c,0,330,0,600,[p.mist+"00",p.mist+"66",p.mist+"55"]);c.fillRect(0,330,1000,270);
    c.save(); c.globalAlpha=.67;
    farIsland(c,R,245,435,1.02,p.mid,p.mist,p.mist);
    farIsland(c,R,757,414,.75,p.mid,p.mist,p.mist);
    farIsland(c,R,610,541,.79,p.mid,p.mist,p.mist);
    c.restore();
    for(const [x,y,w] of [[328,450,167],[853,518,238],[531,574,350],[6,387,194]])
      cloud(c,R,x,y,w,w*.21,p.mist,.74);
    c.save(); c.globalAlpha=.75;
    ridge(c,R,p,760,280,p.near,p.mist);c.restore();
    for(let i=0;i<18;i++){
      const x=R()*1000;
      oval(c,x,410+R()*190,46+R()*82,R()*4+1,p.mist+"66");
    }
    for(let i=0;i<9;i++){
      const dx=(R()-.47)*690;
      poly(c,[sx+dx*.36,-20,sx+dx*.36+10+R()*90,-20,sx+dx+35,610,sx+dx-30,610],
        gradient(c,0,0,0,510,[p.shine+"22",p.shine+"00"]));
    }
  }

  // Clusters of leaves are lit from above. Painting them once keeps replay cheap.
  function leaves(c,R,p,x,y,s,shade=0) {
    const tone=p.leaf;
    oval(c,x,y,s,s*.76,tone[shade]);
    for(let i=0;i<48;i++){
      const a=TAU*R(),d=Math.sqrt(R())*s,u=d*cos(a),v=.72*d*sin(a);
      const size=s*(.095+R()*.18);
      const l=Math.max(0, Math.min(4,shade+Math.floor(1.35-v/s*1.78+u/s*.5+R()*.95)));
      oval(c,x+u,y+v,size,size*(.56+R()*.38),tone[l],a*.4);
    }
    for(let i=0;i<49;i++){
      const a=TAU*R(),d=Math.sqrt(R())*s,u=d*cos(a),v=.8*d*sin(a);
      const l=Math.max(0,Math.min(4, shade+Math.floor(2.1-v/s*2+.5*u/s+R())));
      oval(c,x+u,y+v,1+s*R()*.1,.6+s*.04*R(),tone[l],R()*1.65-.9);
    }
  }
  function tree(c,R,p,x,y,s) {
    c.save();c.translate(x,y); c.scale(s,s);
    shape(c,"M-21 2Q1 -6 -7 -40L-35 -70L-7 -51Q-16 -71 -11 -90L1 -56L20 -74L7 -45Q12 -3 23 0L4 0L-6 -4Z",p.rock[1]);
    shape(c,"M0 -30L1 -51L14 -64L4 -43Q5 -12 13 -4L8 -4Z",p.rock[3]);
    for(const [dx,dy,size] of [[-33,-67,25],[24,-58,31],[-3,-83,40],[-20,-95,23],[28,-91,19],[-4,-110,21]])
      leaves(c,R,p,dx,dy,size,dy<-82?1:0);
    c.restore();
  }
  function vine(c,R,p,x,y,h){
    let px=x,py=y;
    for(let j=6;j<h;j+=6){
      const tx=x+3*sin(j*.1),ty=y+j;
      line(c,[px,py,tx,ty],p.leaf[1],1.5);
      const sign=(j/6)%2===1?1:-1;
      oval(c,tx+sign*2.5,ty,3.5+R()*2,2+R()*1.8,p.leaf[R()>.8?3:2],.72*sign);
      px=tx;py=ty;
    }
  }
  function flower(c,R,x,y,s,color){
    c.save();c.translate(x,y);c.rotate(R()*TAU);
    for(let i=0;i<5;i++){c.rotate(TAU/5);oval(c,0,s,s*.74,s,color)}
    oval(c,0,0,s*.74,s*.74,"#ffb833");c.restore();
  }
  function meadow(c,R,p,curve,l,r,size,thickness){
    const ground=[];
    for(let x=l;x<=r;x+=2)ground.push(x,curve(x)+3*R());
    const bottom=[];
    for(let x=r;x>=l;x-=4)bottom.push(x,curve(x)+thickness*(.4+R()*.6));
    poly(c,ground.concat(bottom),p.leaf[0]);
    poly(c,ground.concat(bottom.map((v,i)=>v-(i%2?thickness*.27:0))),p.leaf[2]);
    for(let i=0;i<(r-l)*1.36;i++){
      const x=l+R()*(r-l),y=curve(x)+R()*5;
      const h=R()*10*size+2;
      line(c,[x,y,x+R()*h-h*.45,y-h],p.leaf[R()>.44?3:4],R()*2+.8);
    }
    for(let i=0;i<(r-l)*.45;i++){
      const x=l+R()*(r-l),y=curve(x)+R()*thickness;
      oval(c,x,y,2+R()*4,1+R()*2,p.leaf[y-curve(x)>thickness*.76?1:3],-.56);
    }
    for(let i=0;i<(r-l)*.16;i++){
      const x=l+R()*(r-l),y=curve(x),h=(6+R()*11)*size;
      line(c,[x,y+1,x+1,y-h],p.leaf[1],1.2*size);
      flower(c,R,x+1,y-h,(1+R()*1.65)*size,["#fff7e6","#fffab5",p.petals,"#fc9776"][i%4]);
    }
  }
  function perch(c,R,p,x,y,direction){
    c.save();c.translate(x,y); c.scale(direction,1);
    const {rock:r}=p;
    const curve=v=>5+.00093*v*v;
    const cliff="M-187 45L-133 17L-43 0L68 10L76 24L66 54L34 80L19 127L-6 134L-29 180L-54 190L-92 246L-114 239L-168 344Z";
    shape(c,cliff,gradient(c,0,0,-70,240,[r[2],r[1],r[0]]));
    c.save();c.clip(new Path2D(cliff));
    for(let j=0;j<55;j++){
      let u=R()*263-175,v=R()*217,s=20+R()*48;
      poly(c,[u,v,u+s*.33,v-s*.16,u+s*.6,v+s*.35,u+s*.26,v+s,u-s*.14,v+s*.86],r[Math.floor(R()*3)]+"bb");
      poly(c,[u,v,u+s*.33,v-s*.16,u+s*.6,v+s*.35,u+s*.12,v+s*.48],r[3]+"66");
    }
    c.restore();
    tree(c,R,p,-100,16,1.29);
    for(let j=0;j<7;j++)leaves(c,R,p,-115+R()*71,6-R()*28,10+R()*25);
    meadow(c,R,p,curve,-175,66,1,21);
    for(let j=0;j<25;j++){
      const u=R()*175-119;
      if(R()>.32)vine(c,R,p,u,curve(u)+12,R()*71+20);
      if(j%3===0)leaves(c,R,p,u,curve(u)+17,6+R()*10);
    }
    // Pale stepping stones beneath the nest.
    for(let j=0;j<6;j++) {
      const u=-25+j*10;
      oval(c,u,curve(u)+4,7,3,p.rock[4]);
      oval(c,u,curve(u)+3,7,2,"#f5d18a");
    }
    if(direction===1){
      oval(c,0,-1,34,9,"#925736");
      for(let i=0;i<26;i++){
        const u=R()*61-31;
        oval(c,u,-.014*u*u-2+R()*6,11,2.2,i%3===0?"#fecc66":"#b47436",R()*.55-u*.016);
      }
    }
    c.restore();
  }
  function stone(c,R,p,{x,y,r}){
    c.save();c.translate(x,y);
    const rock=p.rock,leaf=p.leaf;
    const orb=c.createRadialGradient(.32*r,-.56*r,.04*r,0,0,r);
    orb.addColorStop(0,rock[4]);orb.addColorStop(.65,rock[2]);orb.addColorStop(1,rock[0]);
    oval(c,0,0,r,r,orb);
    c.save(); c.clip();
    for(let i=0;i<8;i++){
      const a=R()*r*1.9-r,b=(R()-.77)*r;
      poly(c,[a,b,a+26,b-7,a+40,b+41,a+10,b+127,a-20,b+86],rock[i%4]+"aa");
      poly(c,[a,b,a+26,b-7,a+40,b+41,a+13,b+37],rock[3]+"84");
    }
    poly(c,[-r,-.48*r,-.7*r,.07*r,-.38*r,.22*r,-.02*r,.7*r,.72*r,.61*r,r,.02*r,r,r,-r,r],rock[0]+"8c");
    for(let i=0;i<72;i++){
      const u=R()*2*r-r,v=R()*2*r-r;
      oval(c,u,v,1+R()*4,1+R()*2,rock[i%5]+"66",R()*2);
    }
    c.restore();
    const curve=u=>-Math.sqrt(Math.max(0,r*r-u*u))*.94;
    for(const a of [-.81,-.58,-.26,.35,.66,.86]){
      const u=r*a;
      vine(c,R,p,u,curve(u)+7,r*(.45+.6*R()));
    }
    for(let j=0;j<13;j++){
      const u=R()*1.7*r-r*.85;
      leaves(c,R,p,u,curve(u)+r*(.16+R()*.19),r*(.13+R()*.12));
    }
    meadow(c,R,p,curve,-r*.86,r*.86,.65,12);
    // A light stone-carved spiral is visible through the moss.
    c.rotate(-.18);
    c.strokeStyle="#f7f2bb88";c.lineWidth=2.4;c.beginPath();
    for(let i=0;i<72;i++){
      const a=i*.15,rad=(i+1)*r*.003;
      c.lineTo(cos(a)*rad,sin(a)*rad+5);
    }
    c.stroke();
    star(c,0,r*.47,3,"#f6e89a88");
    c.restore();
  }
  function bloom(c,x,y,r,t,amount){
    c.save(); c.translate(x,y);
    const pulse=.5+.5*sin(3*t);
    c.scale(r/34,r/34);
    const glow=amount*.5;
    line(c,[0,9,4,28,0,50],"#288057",6);
    oval(c,15,34,17,7,"#49964e",-.57);
    oval(c,-12,37,17,7,"#197657",.44);
    line(c,[1,43,23,31],"#b0cf62",1.6);
    haze(c,0,0,75+10*pulse+44*amount,"#ffe572",.66+glow*.46);
    c.save();c.rotate(.05*sin(t)+amount*.28);
    for(let i=0;i<10;i++){
      c.rotate(TAU/10);
      c.save(); c.scale(1+amount*.47,1+amount*.47);
      oval(c,0,-21,9,14,gradient(c,0,-39,0,-11,["#fffde6","#ffdd4d","#ff9219"]));
      line(c,[0,-16,0,-31],"#e0732144",1.3);
      c.restore();
    }
    c.restore();
    oval(c,0,0,17,17,"#a9542d");
    oval(c,0,-1,15,15,gradient(c,0,-17,0,15,["#ffec67","#ff940f","#ed632b"]));
    for(let i=0;i<12;i++)oval(c,cos(i*TAU/12)*12,sin(i*TAU/12)*12,1.5,1.5,"#fcda40");
    star(c,0,0,9+amount*4,"#fffde8");
    if(amount)haze(c,0,0,77,"#fffab3",amount*.69);
    for(let i=0;i<9;i++){
      const a=t*.49+i*TAU/9, rad=38+(i%3)*6+amount*23;
      star(c,cos(a)*rad,sin(a)*rad,2.2+1.6*sin(i+t*2),"#fffde2",a*.2);
    }
    c.restore();
  }
  function gust(c,g,t,emphasis) {
    const sign=Math.sign(g.power);
    c.save(); c.translate(g.x,g.y);c.scale(g.rx/110,g.ry/140*sign);
    c.globalAlpha=emphasis?.94:.71;
    haze(c,0,0,107,sign>0?"#ffdca1":"#ceffff",.51);
    for(let j=-2;j<=2;j++){
      const x=j*19, span=1-.065*j*j, phase=(.29*t+.541*(j+2))%1;
      const y=span*(phase*220-110);
      c.globalAlpha=(emphasis?.88:.61)*sin(phase*Math.PI);
      c.beginPath();c.moveTo(x-2,y-53);c.quadraticCurveTo(x+8,y-16,x-1,y); c.strokeStyle="#ffffff";c.lineWidth=2;c.stroke();
      oval(c,x-1,y,2,4,"#fffbd6",.5);
    }
    c.globalAlpha=emphasis?1:.75;
    for(let j=-1;j<=1;j++){
      const y=12*j+sin(t*3)*3;
      line(c,[-12,y-4,0,y+3,12,y-4],sign>0?"#ae643599":"#16737da8",5);
      line(c,[-12,y-5,0,y+2,12,y-5],"#fffdf1",3);
    }
    c.restore();
  }

  function scene(canvas,world) {
    const ctx=canvas.getContext("2d",{alpha:false}), p=gardens[world.index];
    const bg=document.createElement("canvas");
    const c=bg.getContext("2d",{alpha:false});
    const R=random(652+world.index*381);
    bg.width=2000; bg.height=1200;
    c.scale(2,2); c.lineCap="round"; c.lineJoin="round";
    landscape(c,p,R,world.index);
    for(const rock of world.rocks){
      if(rock!==world.custom)stone(c,R,p,rock);
    }
    perch(c,R,p,world.from[0],world.from[1]+44,1);
    perch(c,R,p,world.to[0],world.to[1]+43,-1);
    for(let i=0;i<28;i++){
      const x=i%2?R()*265:1000-R()*310;
      leaves(c,R,p,x,623-(1-Math.min(x,1000-x)/310)*R()*90,23+R()*48);
    }
    for(let i=0;i<68;i++){
      const x=i%2?R()*173:1000-R()*173;
      oval(c,x,610-R()*67,20+R()*14,7+R()*4,p.leaf[i%2],R()*3);
    }
    // Fine, stable texture without a bitmap dependency.
    for(let i=0;i<45500;i++){
      c.fillStyle=i%2?"#fffeea20":"#24373311";c.fillRect(R()*1000,R()*600,R()*2+.2,.63);
    }
    function draw(t,charge=0,windDetail=false){
      const dpr=Math.min(2.4,window.devicePixelRatio||1),w=Math.min(2400,Math.round(canvas.clientWidth*dpr));
      if(w && canvas.width!==w) {canvas.width=w;canvas.height=Math.round(w*.6)}
      ctx.setTransform(canvas.width/1000,0,0,canvas.height/600,0,0);
      ctx.lineJoin="round";ctx.lineCap="round";
      ctx.drawImage(bg,0,0,1000,600);
      if(world.custom)stone(ctx,random(371),p,world.custom);
      for(const g of world.gusts)gust(ctx,g,t,windDetail);
      // Wind-blown flecks, including the global weather selected by the player.
      for(let i=0;i<70;i++){
        const u=(i*219.13+t*(9+i%9*1.7))%1050-25;
        const v=((i*73.7+11*sin(i+t*.61)+t*(world.breeze*12-3))%650+650)%650-25;
        const sz=1+i%4*.52;
        if(i%4===0)star(ctx,u,v,sz*1.8,"#fffde4c4");
        else oval(ctx,u,v,sz*1.3,sz*.62,i%5===0?p.petals:"#fffef4bc",i+t);
      }
      bloom(ctx,...world.to,world.radius,t,charge);
      return ctx;
    }
    return {draw, background:bg};
  }
  function extra(c,index,rock){stone(c,random(371),gardens[index],rock)}
  globalThis.GroveArt={gardens,colors,inks,pilot,portrait,scene,star,line,poly,oval,haze,extra};
})();
