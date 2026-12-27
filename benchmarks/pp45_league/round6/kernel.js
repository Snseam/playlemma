// Exact set partition of each legal reply's remaining hand. At most one short
// group is permitted: put it last. All standard groups are order-independent.
function trial(row, repetitions) {
  if (repetitions !== 1) throw Error('Exact search only');
  if (process.env.PP45_BATCH_END && Date.now() >= Number(process.env.PP45_BATCH_END)*1000)
    throw Error('Deadline');
  if (fs.existsSync('STOP') || (process.env.PP45_LEAGUE_STOP && fs.existsSync(process.env.PP45_LEAGUE_STOP)))
    throw Error('Stopped');
  const deck=[4,4,4,4,4,4,4,4,4,4,3,1,1];
  const unit=deck.map((_,i)=>8**i);
  function parse(s) {
    if(typeof s!=='string'||s.length>15) throw Error('Invalid hand');
    const a=Array(13).fill(0);
    for(const x of s) {
      const j='3456789TJQKA2'.indexOf(x);
      if(j<0||++a[j]>deck[j]) throw Error('Rank overflow');
    }
    return a;
  }
  function code(a) {return a.reduce((v,n,i)=>v+n*unit[i],0);}
  const avail=parse(row.hand), groups=deck.map(()=>[]), seen=new Set();
  const used=deck.map(()=>0);
  function add(short=false) {
    const u=code(used), key=2*u+Number(short);
    if(seen.has(key))return;
    seen.add(key);
    const ranks=[];
    for(let r=0;r<13;r++) if(used[r])ranks.push(r);
    const g={u,short,ranks,n:used.slice()};
    for(const r of ranks)groups[r].push(g);
  }
  function wings(l,h,need,min,from=0,k=0) {
    if(k>=min)add(k<need);
    if(k===need)return;
    for(let i=from;i<13;i++) if((i<l||i>h)&&used[i]<avail[i]){
      used[i]++;wings(l,h,need,min,i,k+1);used[i]--;
    }
  }
  for(let r=0;r<13;r++){
    for(let c=1;c<=avail[r];c++){
      used[r]=c;
      if(c===3)wings(r,r,2,0);
      else {add(); if(c===4)wings(r,r,3,2);}
    }
    used[r]=0;
    for(let c=1;c<=3;c++){
      for(let j=r;j<12 && avail[j]>=c;j++){
        used[j]=c;
        const len=j-r+1;
        if(len>=(c===1?5:2)){
          if(c===3)wings(r,j,2*len,0);
          else add();
        }
      }
      used.fill(0);
    }
  }
  const memo=new Map();
  function minimum(a,h,canShort){
    if(!h)return 0;
    const key=h*2+Number(canShort);
    if(memo.has(key))return memo.get(key);
    const i=a.findIndex(n=>n>0);
    let best=16;
    outer: for(const g of groups[i]){
      if(g.short && !canShort)continue;
      for(const j of g.ranks)if(a[j]<g.n[j])continue outer;
      for(const j of g.ranks)a[j]-=g.n[j];
      best=Math.min(best,1+minimum(a,h-g.u,canShort&&!g.short));
      for(const j of g.ranks)a[j]+=g.n[j];
      if(best===1)break;
    }
    memo.set(key,best);
    return best;
  }
  if(row.rests.length!==2)throw Error('Two leads required');
  return row.rests.map(sets=>sets.map(s=>{
    const a=parse(s);
    if(a.some((n,r)=>n>avail[r]))throw Error('Not a subhand');
    return minimum(a,code(a),true);
  }));
}
