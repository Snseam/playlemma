// Standalone replication for a Windows runner with Node.js and no Python.
// Each worker evaluates fresh PP45 opening queries with equal sample budgets.
'use strict';
const fs = require('node:fs');
const os = require('node:os');
const {execFileSync} = require('node:child_process');
const {Worker, isMainThread, workerData, parentPort} = require('node:worker_threads');
const hash = data => require('node:crypto').createHash('sha256').update(data).digest('hex');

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
function guard() {
  const low = process.platform === 'darwin'
    ? Number(execFileSync('memory_pressure', ['-Q'], {timeout:5000}).toString().match(/(\d+)%/)?.[1] || 0) < 12
    : os.freemem() < 2**32;
  if (process.env.PP45_LEAGUE_STOP && fs.existsSync(process.env.PP45_LEAGUE_STOP))
    throw Error('Stopped');
  if (process.env.PP45_BATCH_END && Date.now() >= 1000*Number(process.env.PP45_BATCH_END))
    throw Error('Deadline');
  if (low || fs.existsSync('STOP')) throw Error('Yield for resources');
  if (process.platform === 'win32') {
    const tasks = execFileSync('tasklist.exe', ['/FO','CSV','/NH'], {timeout:5000,windowsHide:true}).toString();
    if (/Runner\.Worker\.exe/i.test(tasks) || !/Runner\.Listener\.exe/i.test(tasks)) throw Error('Yield for CI');
  }
}

async function run() {
  const [filename, digest, jobs, rounds] = process.argv.slice(2);
  const n = Number(jobs), repetitions = Number(rounds);
  if (!Number.isInteger(n) || n < 1 || n > Math.min(60, os.cpus().length) ||
      !Number.isInteger(repetitions) || repetitions < 1 || repetitions > 1024) throw Error('Bad limits');
  const raw = fs.readFileSync(filename);
  if (hash(raw) !== digest) throw Error('Input checksum');
  const rows = JSON.parse(raw);
  if (rows.length > 50000 || rows.length < n) throw Error('Invalid number of jobs');
  const start = Date.now();
  const ticks = () => os.cpus().reduce(([idle,total], {times}) =>
    [idle + times.idle, total + Object.values(times).reduce((a,b) => a+b, 0)], [0,0]);
  const base = ticks();
  if (os.getPriority(0) < os.constants.priority.PRIORITY_BELOW_NORMAL) os.setPriority(0, os.constants.priority.PRIORITY_BELOW_NORMAL);
  guard();
  const timer = setInterval(() => {
    if (Date.now()-start > 900000) throw Error('Deadline');
    guard();
  }, 1000);
  try {
    const chunks = n === 1 ? [rows.map(row=>trial(row,repetitions))] : await Promise.all(Array.from({length:n}, (_,i) => new Promise((resolve,reject) => {
      const inputs = rows.slice(Math.floor(i*rows.length/n), Math.floor((i+1)*rows.length/n));
      const w = new Worker(__filename, {workerData:{inputs, repetitions}});
      w.once('message', resolve);
      w.once('error', reject);
      w.once('exit', code => { if (code) reject(Error('worker exit '+code)); });
    })));
    guard();
    const data = JSON.stringify(chunks.flat());
    const end = ticks();
    const metadata = {node:process.version, digest, file:hash(fs.readFileSync(__filename)),
                      n, repetitions, count:rows.length, result:hash(data), ms:Date.now()-start,
                      system_busy:1-(end[0]-base[0])/(end[1]-base[1])};
    fs.writeFileSync('sample.json', data, {flag:'wx'});
    fs.writeFileSync('receipt.json', JSON.stringify(metadata), {flag:'wx'});
    console.log(JSON.stringify(metadata));
  } finally { clearInterval(timer); }
}

if (isMainThread) run().catch(error => { console.error(error.message); process.exit(1); });
else parentPort.postMessage(workerData.inputs.map(row => trial(row, workerData.repetitions)));
