// Reproducible CPU-only pretraining and simulation. Run: node train.cjs
const N=24,H=24;
function seeded(seed){return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};}
function reward(a,h){return (a-h+3)%3===0?0:(a-h+3)%3===1?1:-1;}
function features(hist){
 const x=Array(N).fill(0), l=hist.length, last=hist[l-1], prev=hist[l-2];
 if(last){x[last.h]=1;x[3+last.a]=1;x[6+last.r+1]=1;}
 if(prev)x[9+prev.h]=1;
 for(let k=0;k<4;k++){
  const c=[1,1,1];let start=Math.max(0,l-(k===0?12:60));
  for(let i=start;i<l;i++){
   const p=hist[i-1], q=hist[i-2];
   if(k===0||(last&&p&&k===1&&p.h===last.h)||(last&&p&&k===2&&p.r===last.r)||(last&&prev&&p&&q&&k===3&&p.h===last.h&&q.h===prev.h)) c[hist[i].h]++;
  }
  const sum=c[0]+c[1]+c[2];
  for(let j=0;j<3;j++)x[12+k*3+j]=2*(c[j]/sum-1/3);
 }
 return x;
}
class PPO {
 constructor(rng=Math.random, weights=null){
  this.rng=rng;this.w=weights?Float64Array.from(weights):new Float64Array(H*(N+1)+4*(H+1));this.m=new Float64Array(this.w.length);this.v=new Float64Array(this.w.length);this.t=0;this.updates=0;
  if(!weights){for(let j=0;j<H;j++)for(let i=0;i<N;i++)this.w[j*(N+1)+i]=(rng()*2-1)*Math.sqrt(6/(N+H));for(let j=0;j<4;j++)for(let i=0;i<H;i++)this.w[H*(N+1)+j*(H+1)+i]=(rng()*2-1)*.04;}
 }
 forward(x){
  const h=new Float64Array(H),z=new Float64Array(4),w=this.w,base=H*(N+1);
  for(let j=0;j<H;j++){let b=j*(N+1),s=w[b+N];for(let i=0;i<N;i++)s+=w[b+i]*x[i];h[j]=Math.tanh(s);}
  for(let j=0;j<4;j++){let b=base+j*(H+1),s=w[b+H];for(let i=0;i<H;i++)s+=w[b+i]*h[i];z[j]=s;}
  const mx=Math.max(z[0],z[1],z[2]),p=[0,1,2].map(j=>Math.exp(z[j]-mx)),sum=p[0]+p[1]+p[2];for(let j=0;j<3;j++)p[j]/=sum;
  return {h,p,value:z[3]};
 }
 sample(x){const f=this.forward(x),u=this.rng(),a=u<f.p[0]?0:u<f.p[0]+f.p[1]?1:2;return {x,a,logp:Math.log(f.p[a]),value:f.value,p:f.p};}
 train(buf,lr=.003,epochs=4){
  if(!buf.length)return;
  const w=this.w,base=H*(N+1),eps=.2,ent=.012,ids=buf.map((_,i)=>i);
  for(let e=0;e<epochs;e++){
   for(let i=ids.length-1;i>0;i--){const j=Math.floor(this.rng()*(i+1));[ids[i],ids[j]]=[ids[j],ids[i]];}
   for(let start=0;start<ids.length;start+=8){
    const end=Math.min(start+8,ids.length),g=new Float64Array(w.length);
    for(let k=start;k<end;k++){
     const s=buf[ids[k]],f=this.forward(s.x),A=s.r-s.value,ratio=Math.exp(Math.log(Math.max(f.p[s.a],1e-15))-s.logp);
     const clipped=(A>=0&&ratio>1+eps)||(A<0&&ratio<1-eps),coef=clipped?0:-A*ratio;
     const entropy=-f.p.reduce((t,p)=>t+p*Math.log(Math.max(p,1e-15)),0);
     const dz=f.p.map((p,j)=>coef*((j===s.a?1:0)-p)+ent*p*(Math.log(Math.max(p,1e-15))+entropy));
     dz.push(.5*(f.value-s.r));
     const dh=new Float64Array(H);
     for(let j=0;j<4;j++){const b=base+j*(H+1);for(let i=0;i<H;i++){g[b+i]+=dz[j]*f.h[i];dh[i]+=dz[j]*w[b+i];}g[b+H]+=dz[j];}
     for(let j=0;j<H;j++){const d=dh[j]*(1-f.h[j]*f.h[j]),b=j*(N+1);for(let i=0;i<N;i++)g[b+i]+=d*s.x[i];g[b+N]+=d;}
    }
    let norm=0;for(let i=0;i<g.length;i++){g[i]/=end-start;norm+=g[i]*g[i];}const scale=Math.min(1,.5/(Math.sqrt(norm)+1e-12));
    this.t++;const b1=1-Math.pow(.9,this.t),b2=1-Math.pow(.999,this.t);
    for(let i=0;i<w.length;i++){const d=g[i]*scale;this.m[i]=.9*this.m[i]+.1*d;this.v[i]=.999*this.v[i]+.001*d*d;w[i]-=lr*(this.m[i]/b1)/(Math.sqrt(this.v[i]/b2)+1e-8);}
   }
  }
  this.updates++;
 }
}
function opponent(mode, hist, rng, phase){
 const l=hist.length,last=hist[l-1],prev=hist[l-2],rnd=()=>Math.floor(rng()*3);
 if(mode===0||!last)return rnd();
 if(rng()<.12)return rnd();
 if(mode===1)return phase;
 if(mode===2)return (last.h+1)%3;
 if(mode===3)return (last.h+2)%3;
 if(mode===4)return last.r===-1?last.h:(last.h+1+Math.floor(rng()*2))%3;
 if(mode===5)return last.a;
 if(mode===6)return (last.a+1)%3;
 if(mode===7)return prev?prev.h:phase;
 if(mode===8)return (last.h+(l%3===0?1:0))%3;
 if(mode===9)return last.r===1?(last.h+1)%3:last.h;
 return l<48?phase:(phase+1)%3;
}
const rng=seeded(897341), model=new PPO(rng);
for(let e=0;e<440;e++){const hist=[],buf=[],mode=e%11,phase=Math.floor(rng()*3);for(let i=0;i<96;i++){const s=model.sample(features(hist)),h=opponent(mode,hist,rng,phase),r=reward(s.a,h);hist.push({h,a:s.a,r});buf.push({...s,r});if(buf.length===24){model.train(buf,.002,3);buf.length=0;}}}
const weights=Array.from(model.w,x=>+x.toFixed(8));
if(weights.some(x=>!Number.isFinite(x)))throw Error("Nonfinite weights");
console.log(JSON.stringify(weights));
