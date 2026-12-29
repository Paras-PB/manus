const {readFileSync}=require("node:fs");
const assert=require("node:assert/strict");
const api=Function("require",readFileSync("strokes.js","utf8")+"\nreturn {score,corpus};")(undefined);
const {weights}=JSON.parse(readFileSync("synthetic.json","utf8"));
const data=api.corpus(41,24,6).flat();
let same=0,other=0,ns=0,no=0;
for(let i=0;i<data.length;i++)for(let j=0;j<i;j++){
  const p=api.score(weights,data[i],data[j]);
  assert.equal(p,api.score(weights,data[j],data[i]));
  if(Math.floor(i/6)===Math.floor(j/6)){
    same+=p<.5;ns++;
  }else{
    other+=p>=.5;no++;
  }
}
console.log({same,ns,other,no,balanced:(same/ns+other/no)/2});
assert.equal(ns,360);
assert.equal(no,9936);
assert.ok(same/ns>.9 && other/no>.9);
