// Seeded procedural handwriting. All dimensions are in pixels.
function random(seed){
  return function(){
    seed=(Math.imul(seed,1664525)+1013904223)>>>0;
    return seed/4294967296;
  }
}
function pen(r){
  return {lean:r()*.68-.28, gap:1+r()*5, width:5+r()*5,
          curl:r()*.8+.08, hook:r()*6-2, nib:r()*.98+.25};
}
function render(style,r){
  const w=384,h=256,im=new Uint8Array(w*h);
  const jitter=s=>s*(2*r()-1);
  const scale=1+jitter(.09),lean=style.lean+jitter(.045);
  const pressure=1.45+jitter(.25), phase=r()*8;
  let last;
  const co=Math.cos(style.nib),si=Math.sin(style.nib);
  function dot(x,y){
    for(let a=Math.floor(y-3);a<=y+3;a++)
      for(let b=Math.floor(x-3);b<=x+3;b++){
        if(a<0||b<0||a>=h||b>=w)continue;
        const u=b-x,v=a-y;
        const d=Math.sqrt((u*co+v*si)**2+(1.62*(v*co-u*si))**2);
        im[a*w+b]=Math.max(im[a*w+b],Math.min(255,Math.max(0,255*(pressure+.5-d))));
      }
  }
  for(let row=0;row<7;row++){
    let x=14+r()*10;
    while(x<w-26){
      const y=31+row*34+Math.sin(x/60+phase)*1.2+jitter(.7);
      const height=(16+jitter(1.4))*(r()<.19?1.36:1);
      const width=style.width+jitter(1.25);
      function line(u,v,move=false){
        let X=x+scale*(u+lean*v),Y=y-v*scale;
        if(!move){
          let [a,b]=last,n=Math.ceil(Math.hypot(a-X,b-Y)*1.7);
          for(let i=1;i<=n;i++)dot(a+(X-a)*i/n,b+(Y-b)*i/n);
        }
        last=[X,Y];
      }
      line(-style.hook*.7,height-2,true);
      line(0,height);line(0,2);line(style.hook,0);
      const token=r();
      if(token<.55){
        let hh=height*(token<.25?.56:1);
        for(let i=0;i<=18;i++){
          const t=Math.PI*2*i/18;
          line(width*(1-Math.cos(t))*.5,hh*(.5+Math.sin(t)*.5)+style.curl*width*Math.cos(t)*.32,i===0);
        }
      }else if(token<.9){
        line(0,9,true);line(width*style.curl,15);line(width,13);line(width,2);
        line(width+style.hook,0);
      }else line(width,4);
      x+=scale*(style.gap+width+jitter(1.4)+(r()<.16?10:0));
    }
  }
  return {im,w,h};
}
// Orientation histograms plus relative turns between nearby edge pairs.
function describe({im,w,h}){
  const out=new Float64Array(32),ori=new Int8Array(w*h).fill(-1);
  let ink=0,n=0;
  for(let y=1;y<h-1;y++)for(let x=1;x<w-1;x++){
    let k=y*w+x;
    ink+=im[k]>127;
    const dx=im[k+1]-im[k-1],dy=im[k+w]-im[k-w];
    if(dx*dx+dy*dy<10000)continue;
    const o=Math.round(8*Math.atan2(dy,dx)/Math.PI)&7;
    ori[k]=o;out[o]++;n++;
    for(let j=0;j<3;j++){
      const d=[2,5,10][j];
      for(const q of [x>d?k-d:0,y>d?k-d*w:0]){
        if(ori[q]>=0)out[8+8*j+((o-ori[q])&7)]++;
      }
    }
  }
  if(n<300||ink<w*h*.01||ink>w*h*.6)throw Error("Insufficient writing or excessive shadow");
  for(let i=0;i<32;i++)out[i]=Math.sqrt(out[i]/n);
  return Array.from(out);
}
function corpus(seed,writers,pages){
  const r=random(seed);
  return Array.from({length:writers},()=>{
    const p=pen(r);
    return Array.from({length:pages},()=>describe(render(p,r)));
  });
}
// Pairwise, symmetric, shared descriptor MLP. High scores favor a change.
function score(m,a,b,step=0,target=0){
  const x=a.map((v,i)=>Math.abs(v-b[i])/m.scale[i]-1);
  const h=m.W.map((row,j)=>{
    let z=m.b[j];
    for(let i=0;i<x.length;i++)z+=row[i]*x[i];
    return Math.tanh(z);
  });
  let z=m.c;
  for(let j=0;j<h.length;j++)z+=m.V[j]*h[j];
  const p=1/(1+Math.exp(-z));
  if(step){
    const g=(p-target)*step;
    for(let j=0;j<h.length;j++){
      const d=g*m.V[j]*(1-h[j]**2);
      for(let i=0;i<x.length;i++)m.W[j][i]-=d*x[i];
      m.b[j]-=d;m.V[j]-=g*h[j];
    }
    m.c-=g;
  }
  return p;
}
function examples(X,count,seed){
  const r=random(seed),n=X.length,k=X[0].length;
  return Array.from({length:count},(_,t)=>{
    const i=Math.floor(r()*n),j=Math.floor(r()*k);
    const l=t%2?(i+1+Math.floor(r()*(n-1)))%n:i;
    const q=(j+1+Math.floor(r()*(k-1)))%k;
    return [X[i][j],X[l][q],t%2];
  })
}
function test(m,pairs){
  let right=0,loss=0;
  for(const [a,b,t] of pairs){
    const p=score(m,a,b);
    right+=Number((p>=.5)===!!t);
    loss-=Math.log(Math.max(1e-9,t?p:1-p));
  }
  return {right,total:pairs.length,loss:loss/pairs.length}
}
function fit(train,val){
  const r=random(11),arr=n=>Array.from({length:n},()=>.18*r()-.09);
  const m={W:Array.from({length:12},()=>arr(32)),b:arr(12),V:arr(12),c:0,
           scale:Array(32).fill(.0001)};
  for(const [a,b] of examples(train,2000,14))
    a.forEach((v,i)=>m.scale[i]+=Math.abs(v-b[i])/2000);
  let best=Infinity,out;
  const hold=examples(val,1000,22);
  for(let epoch=0;epoch<15;epoch++){
    for(const [a,b,t] of examples(train,2400,70+epoch))
      score(m,a,b,.017/(1+epoch*.2),t);
    const stats=test(m,hold);
    if(stats.loss<best){
      best=stats.loss;
      out={weights:JSON.parse(JSON.stringify(m)),epoch:epoch+1,validation:stats};
    }
  }
  return out;
}
if(typeof require!=="undefined" && require.main===module){
  const run=fit(corpus(31,56,6),corpus(37,12,6));
  run.syntheticTest=test(run.weights,examples(corpus(41,24,6),3000,101));
  require("fs").writeFileSync("synthetic.json",JSON.stringify(run));
  console.log(run.epoch,run.validation,run.syntheticTest);
}
