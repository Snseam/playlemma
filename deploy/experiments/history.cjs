// Public lead + forced pass. No deal seeds, private hands or target rates in jobs.json.
'use strict';
const fs = require('node:fs');
const os = require('node:os');
const {execFileSync} = require('node:child_process');
const {Worker, isMainThread, parentPort, workerData} = require('node:worker_threads');
const hash = data => require('node:crypto').createHash('sha256').update(data).digest('hex');
const B = 72;
const choose = Array.from({length:31}, () => new Uint32Array(31));
for (let n = 0; n <= 30; ++n) {
  choose[n][0] = 1;
  for (let k = 1; k <= n; ++k) choose[n][k] = choose[n-1][k-1] + choose[n-1][k];
}

function makeSampler(stock, caps) {
  // Each branch stores the number of physical hands beneath it. For the
  // proposal, relax the lower ranks' caps except for feasible total capacity.
  let ways = [1, ...Array(15).fill(0)], lower = 0, capacity = 0;
  const levels = stock.map((n, r) => {
    const level = ways.map((_, left) => {
      let total = 0, mass = 0;
      const branches = [];
      for (let k = Math.max(0, left-capacity); k <= Math.min(left, caps[r]); ++k) {
        const mult = choose[n][k];
        const rest = choose[lower][left-k];
        total += ways[left-k] * mult;
        mass += rest * mult;
        branches.push({k, mult, total, mass, rest});
      }
      return {total, mass, branches};
    });
    ways = level.map(slot => slot.total);
    lower += n;
    capacity += caps[r];
    return level;
  });
  if (lower !== 30 || !ways[15]) throw Error('Impossible hand');
  return {
    size:ways[15],
    decode(hand, ticket) {
      let left = 15;
      for (let r = 12; r >= 0; --r) {
        const choices = levels[r][left].branches;
        let i = 0;
        while (ticket >= choices[i].total) ++i;
        const b = choices[i];
        hand[r] = b.k;
        left -= b.k;
        ticket = Math.floor((ticket - (i ? choices[i-1].total : 0)) / b.mult);
      }
      if (left || ticket) throw Error('Bad subset index');
    },
    propose(hand, random) {
      let left = 15, weight = 1;
      for (let r = 12; r >= 0; --r) {
        const {mass, branches} = levels[r][left];
        const ticket = random(mass);
        let i = 0;
        while (ticket >= branches[i].mass) ++i;
        const b = branches[i];
        hand[r] = b.k;
        left -= b.k;
        // C(n,k) / q(k|left), omitting the common normalizer.
        weight *= mass / b.rest;
      }
      if (left || !(weight > 0)) throw Error('Bad proposal');
      return weight;
    }
  };
}

function trial({stream, stock, passCopies, passHigh, copies, high, length}, repetitions) {
  const caps = stock.map((n,r) => Math.min(n, r > passHigh ? passCopies - 1 : 3));
  const prior = makeSampler(stock, stock), exact = makeSampler(stock, caps);
  const hand = new Uint8Array(13);
  function random(n) {
    const limit = Math.floor(4294967296 / n) * n;
    let x;
    do {
      stream = stream + 0x6D2B79F5 | 0;
      let t = Math.imul(stream ^ stream >>> 15, 1 | stream);
      t ^= t + Math.imul(t ^ t >>> 7, 61 | t);
      x = (t ^ t >>> 14) >>> 0;
    } while (x >= limit);
    return x % n;
  }
  function hit() {
    let run = 0;
    for (let r = 0; r < 13; ++r) {
      if (hand[r] === 4) return 1;
      run = hand[r] >= copies && (length === 1 || r < 12) ? run + 1 : 0;
      if (run >= length && r > high) return 1;
    }
    return 0;
  }
  const moments = Array.from({length:5}, () => [0,0]);
  let accepts = 0, empty = 0, ess = 0;
  for (let rep = 0; rep < repetitions; ++rep) {
    let raw = 0, kept = 0, valid = 0, sw = 0, sw2 = 0, weighted = 0, iid = 0, strat = 0;
    for (let i = 0; i < B; ++i) {
      prior.decode(hand, random(prior.size));
      const h = hit();
      raw += h;
      let ok = true;
      for (let r = 0; r < 13; ++r) if (hand[r] > caps[r]) { ok = false; break; }
      if (ok) { ++kept; valid += h; }
      const w = exact.propose(hand, random);
      sw += w; sw2 += w*w; weighted += w*hit();
      exact.decode(hand, random(exact.size));
      iid += hit();
      // B copies of every admissible physical hand. Draw one ticket from
      // each equal-sized stratum even if size is not divisible by B.
      exact.decode(hand, Math.floor((i*exact.size + random(exact.size))/B));
      strat += hit();
    }
    accepts += kept;
    empty += Number(!kept);
    ess += sw*sw/sw2;
    const estimates = [raw/B, kept ? valid/kept : raw/B, weighted/sw, iid/B, strat/B];
    estimates.forEach((x,i) => { moments[i][0] += x; moments[i][1] += x*x; });
  }
  return [exact.size, accepts, empty, ess, moments];
}

function guard() {
  if (fs.existsSync('STOP')) throw Error('Stopped');
  if (process.platform === 'darwin') {
    const mem = execFileSync('memory_pressure', ['-Q'], {timeout:5000}).toString();
    if (Number(mem.match(/(\d+)%/)?.[1] || 0) < 12) throw Error('Memory pressure');
  } else if (os.freemem() < 2**32) throw Error('Memory pressure');
  if (process.platform === 'win32') {
    const tasks = execFileSync('tasklist.exe', ['/FO','CSV','/NH'], {timeout:5000,windowsHide:true}).toString();
    if (/Runner\.Worker\.exe/i.test(tasks) || !/Runner\.Listener\.exe/i.test(tasks)) throw Error('Yield for CI');
  }
}

async function main() {
  const [filename, digest, jobs, rounds] = process.argv.slice(2);
  const n = Number(jobs), repetitions = Number(rounds), raw = fs.readFileSync(filename);
  if (hash(raw) !== digest) throw Error('Input checksum');
  const rows = JSON.parse(raw);
  if (!Number.isInteger(n) || n < 1 || n > Math.min(36, os.cpus().length) ||
      !Number.isInteger(repetitions) || repetitions < 1 || repetitions > 1024 ||
      rows.length > 16384 || rows.length < n) throw Error('Bad limits');
  const ticks = () => os.cpus().reduce(([idle,total], {times}) =>
    [idle + times.idle, total + Object.values(times).reduce((a,b) => a+b, 0)], [0,0]);
  const start = Date.now(), base = ticks();
  // Preserve a lower priority inherited from the calling process.
  os.setPriority(0, Math.max(os.getPriority(0), os.constants.priority.PRIORITY_BELOW_NORMAL));
  guard();
  const timer = setInterval(() => {
    if (Date.now()-start > 330000) throw Error('Deadline');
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

if (!isMainThread) parentPort.postMessage(workerData.inputs.map(row => trial(row, workerData.repetitions)));
else if (require.main === module) main().catch(error => { console.error(error.message); process.exit(1); });
module.exports = {makeSampler, trial};
