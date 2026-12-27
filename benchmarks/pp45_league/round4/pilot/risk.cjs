// Standalone replication for a Windows runner with Node.js and no Python.
// Each worker evaluates fresh PP45 opening queries with equal sample budgets.
'use strict';
const fs = require('node:fs');
const os = require('node:os');
const {execFileSync} = require('node:child_process');
const {Worker, isMainThread, workerData, parentPort} = require('node:worker_threads');
const hash = data => require('node:crypto').createHash('sha256').update(data).digest('hex');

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
