import {readFileSync, writeFileSync, readdirSync, mkdirSync} from 'node:fs';
import {join} from 'node:path';

function machine(runs) {
  const z = [], o = [];
  let start = 0;
  for (let k=0;k<runs.length;k++) {
    z[start]=start;
    for(let j=0;j<runs[k];j++) o[start+j]=start+j+1;
    start+=runs[k];
    if(k+1<runs.length) z[start]=++start;
  }
  z[start]=start;
  const n=start+1, Z=new Int16Array(n).fill(-1), O=Z.slice();
  z.forEach((x,i)=>Z[i]=x); o.forEach((x,i)=>O[i]=x);
  return {Z,O,n};
}

function solve(w,h,clues,limit) {
  const size=w*h, L=w+h;
  const lines=clues.map((c,l)=>{
    const cells = Int32Array.from({length:l<h?w:h},(_,i)=>l<h?l*w+i:i*w+l-h);
    return {...machine(c),cells};
  });
  const row=Int16Array.from({length:size},(_,i)=>Math.floor(i/w));
  const col=Int16Array.from({length:size},(_,i)=>h+i%w);
  const stride=Math.max(w,h)+2, A=new Float64Array(stride*stride), B=A.slice();
  const mask=new Int8Array(stride), prob=new Float64Array(stride);
  const queues=new Int16Array(L+1), queued=new Uint8Array(L);
  let work=0;
  function analyze(l,g) {
    const {Z,O,n,cells}=lines[l], m=cells.length, end=n*m;
    work+=end;
    A.fill(0,0,end+n); B.fill(0,0,end+n); A[0]=1; B[end+n-1]=1;
    for(let i=0;i<m;i++){
      const base=i*n,next=base+n,v=g[cells[i]];
      for(let s=0;s<n;s++){
        const a=A[base+s]; if(!a)continue;
        if(v!==2&&Z[s]>=0) A[next+Z[s]]+=a;
        if(v!==1&&O[s]>=0) A[next+O[s]]+=a;
      }
    }
    const total=A[end+n-1]; if(!total)return false;
    for(let i=m-1;i>=0;i--){
      const base=i*n,next=base+n,v=g[cells[i]];
      let ones=0,zeros=0;
      for(let s=0;s<n;s++){
        const b0=v!==2&&Z[s]>=0?B[next+Z[s]]:0;
        const b1=v!==1&&O[s]>=0?B[next+O[s]]:0;
        B[base+s]=b0+b1;
        if(v===0){ones+=b1*A[base+s];zeros+=b0*A[base+s];}
      }
      if(v===0){mask[i]=zeros?(ones?0:1):2;prob[i]=ones/total;}
      else mask[i]=v;
    }
    return true;
  }
  function propagate(g,p,seed) {
    let head=0,tail=0;
    queued.fill(0);
    function push(l){if(!queued[l]){queued[l]=1;queues[tail]=l;tail=(tail+1)%(L+1);}}
    if(seed){for(const l of seed)push(l);}else for(let l=0;l<L;l++)push(l);
    let placed=0;
    while(head!==tail){
      const l=queues[head]; head=(head+1)%(L+1);queued[l]=0;
      if(work>limit)return -2;
      if(!analyze(l,g))return -1;
      const cells=lines[l].cells, offset=l<h?0:size;
      for(let j=0;j<cells.length;j++){
        const i=cells[j];
        if(g[i])continue;
        if(mask[j]){g[i]=mask[j];placed++;push(l<h?col[i]:row[i]);}
        else p[offset+i]=prob[j];
      }
    }
    return placed;
  }
  let best=new Uint8Array(size), most=0;
  function search(g,p,known,depth){
    if(known>most){most=known;best=g.slice();}
    if(known===size)return g;
    if(work>limit)return null;
    const list=[];
    for(let i=0;i<size;i++)if(!g[i]){
      const a=p[i],b=p[size+i],f=a*b,e=(1-a)*(1-b);
      const bias=(f-e)/(f+e);
      // Prioritize constrained cells; reserve probes for competing row/column evidence.
      const resistance=Math.abs(a-b);
      const weight=(Math.abs(a-.5)+Math.abs(b-.5))*.55 + Math.abs(bias)*.4 + resistance*.45;
      list.push([i,weight,bias]);
    }
    list.sort((a,b)=>b[1]-a[1]||a[0]-b[0]);
    let pick=null;
    const probes=Math.min(list.length,depth<6?18:depth<24?8:3);
    for(let k=0;k<probes;k++){
      const [i,_,bias]=list[k], hint=bias>=0?2:1;
      const branches=[];
      for(const v of [hint,3-hint]){
        const x=g.slice(),q=p.slice();x[i]=v;
        const delta=propagate(x,q,[row[i],col[i]]);
        if(delta===-2)return null;
        if(delta>=0){
          if(known+delta+1===size)return x;
          branches.push([x,q,delta+1]);
        }
      }
      if(!branches.length)return null;
      if(branches.length===1)return search(branches[0][0],branches[0][1],known+branches[0][2],depth);
      const a=branches[0][2],b=branches[1][2];
      if(a>1&&b>1){
        const x=branches[0][0],y=branches[1][0];
        let common=0;
        const dirty=[];
        for(let j=0;j<size;j++) if(!g[j]&&x[j]&&x[j]===y[j]){
          g[j]=x[j]; common++;dirty.push(row[j],col[j]);
        }
        if(common){
          const delta=propagate(g,p,dirty);
          return delta>=0?search(g,p,known+common+delta,depth):null;
        }
      }
      const merit=Math.min(a,b)*2+Math.max(a,b)*.4+Math.abs(bias)*3;
      if(!pick||merit>pick.merit)pick={merit,branches};
    }
    for(const [x,q,n] of pick.branches){
      const r=search(x,q,known+n,depth+1);
      if(r)return r;
      if(work>limit)break;
    }
    return null;
  }
  const g=new Uint8Array(size), p=new Float64Array(size*2);
  const known=propagate(g,p,null);
  return {grid:(known>=0?search(g,p,known,0):null)??best,work};
}
const I=process.env.MAKEFUN_INPUT_DIR??'/input', O=process.env.MAKEFUN_OUTPUT_DIR??'/output';
for(const id of readdirSync(I).sort()){
  const input=readFileSync(join(I,id,'puzzle.txt'),'utf8').trim().split(/\r?\n/);
  const [w,h]=input[0].trim().split(/\s+/).map(Number);
  const clues=input.slice(1,1+w+h).map(s=>s.trim().split(/\s+/).map(Number).filter(Boolean));
  const {grid}=solve(w,h,clues,w*h>1700?550_000_000:95_000_000);
  let output='';
  for(let y=0;y<h;y++){for(let x=0;x<w;x++)output+=grid[y*w+x]===2?'#':'.';output+='\n';}
  mkdirSync(join(O,id),{recursive:true});
  writeFileSync(join(O,id,'solution.txt'),output);
}
