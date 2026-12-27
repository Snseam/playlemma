function trial(row, repetitions) {
  if (repetitions !== 1) throw Error('Exact counts, no repetitions');
  const {stock, lead, own, routes} = row;
  const choose=[[1],[1,1],[1,2,1],[1,3,3,1],[1,4,6,4,1]];
  // Count no ordinary response to A, optionally also no response to B.
  // Allow bombs only if they cannot be used or cannot be overcalled.
  function count(b, permitted) {
    let dp=new Map([[0,1]]);
    for(let r=0;r<13;r++) {
      const next=new Map();
      for(const [key,mass] of dp) {
        const n=key>>8, x=(key>>4)&15, y=key&15;
        for(let k=0;k<=stock[r] && n+k<=15;k++) {
          if(k===4 && !permitted(r)) continue;
          function step(a,v) {
            if(!a || a[0]===0 || k<a[0] || (r===12 && a[1]>1)) return 0;
            if(v+1>=a[1] && r>a[2]) return -1;
            return Math.min(v+1,a[1]-1);
          }
          const u=step(lead,x), v=step(b,y);
          if(u<0 || v<0) continue;
          const z=((n+k)<<8)|(u<<4)|v;
          next.set(z,(next.get(z)||0)+mass*choose[stock[r]][k]);
        }
      }
      dp=next;
    }
    let n=0;
    for(const [key,m] of dp) if((key>>8)===15) n+=m;
    return n;
  }
  const high=lead[0]===0 ? lead[2] : -1;
  const pass=count(null,r=>r<=high);
  const forced=count(null,r=>r<=high || r>own)-pass;
  let clean=0;
  for(const b of routes) {
    const cap=b===null ? high : Math.min(high,b[0]===0 ? b[2] : -1);
    clean=Math.max(clean,count(b,r=>r<=cap));
  }
  return [pass, forced, clean];
}
