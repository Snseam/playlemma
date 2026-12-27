// Standalone replication for a Windows runner with Node.js and no Python.
// Each worker evaluates fresh PP45 opening queries with equal sample budgets.
'use strict';
const fs = require('node:fs');
const os = require('node:os');
const {execFileSync} = require('node:child_process');
const {Worker, isMainThread, workerData, parentPort} = require('node:worker_threads');
const hash = data => require('node:crypto').createHash('sha256').update(data).digest('hex');

function trial(row, repetitions) {
  let {seed, stock, copies, length, high} = row;
  const deck = new Uint8Array(30);
  const counts = new Uint8Array(13);
  let p = 0;
  for (let r = 0; r < 13; ++r) for (let i = 0; i < stock[r]; ++i) deck[p++] = r;
  if (p !== 30) throw Error('Expected 30 unseen cards');
  // Mulberry32, used for reproducible card draws only.
  function random() {
    seed = seed + 0x6D2B79F5 | 0;
    let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t ^= t + Math.imul(t ^ t >>> 7, 61 | t);
    return (t ^ t >>> 14) >>> 0;
  }
  function responds(other, [copies, length, high]) {
    let run = 0;
    for (let r = 0; r < 13; ++r) {
      const k = other ? stock[r] - counts[r] : counts[r];
      if (k === 4 && (copies !== 4 || r > high)) return 1;
      run = k >= copies && (length === 1 || r < 12) ? run + 1 : 0;
      if (run >= length && r > high) return 1;
    }
    return 0;
  }
  
  function hit(other) { return responds(other, row.a) - responds(other, row.b); }
  let x = 0, xx = 0, y = 0, yy = 0;
  for (let rep = 0; rep < repetitions; ++rep) {
    let iid = 0, paired = 0;
    for (let t = 0; t < 144; ++t) {
      counts.fill(0);
      for (let i = 0; i < 15; ++i) {
        const n = 30 - i;
        const cap = Math.floor(4294967296 / n) * n;
        let k = random();
        while (k >= cap) k = random();
        const j = i + k % n, value = deck[j];
        deck[j] = deck[i];
        deck[i] = value;
        counts[value]++;
      }
      const a = hit(false);
      iid += a;
      if (t < 72) paired += a + hit(true);
    }
    x += iid; xx += iid*iid; y += paired; yy += paired*paired;
  }
  return [x, xx, y, yy];
}

function guard() {
  const low = process.platform === 'darwin'
    ? Number(execFileSync('memory_pressure', ['-Q']).toString().match(/(\d+)%/)?.[1] || 0) < 12
    : os.freemem() < 2**32;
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
  os.setPriority(0, os.constants.priority.PRIORITY_BELOW_NORMAL);
  guard();
  const timer = setInterval(() => {
    if (Date.now()-start > 900000) throw Error('Deadline');
    guard();
  }, 1000);
  try {
    const chunks = await Promise.all(Array.from({length:n}, (_,i) => new Promise((resolve,reject) => {
      const inputs = rows.slice(Math.floor(i*rows.length/n), Math.floor((i+1)*rows.length/n));
      const w = new Worker(__filename, {workerData:{inputs, repetitions}});
      w.once('message', resolve);
      w.once('error', reject);
      w.once('exit', code => { if (code) reject(Error('worker exit '+code)); });
    })));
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
