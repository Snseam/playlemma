"use strict";
const $ = id => document.getElementById(id);
if (location.protocol === "https:") {
  fetch("/play/healthz", {credentials:"omit"}).then(r => r.ok ? r.json() : null).then(info => {
    if (info?.ok && ["pp45","guandan","doudizhu"].every(id => info.games?.includes(id))) {
      $("tables").hidden = false;
    }
  }).catch(() => {}); // A standalone arena also works without the teaching service.
}
const text = (id, value) => { $(id).textContent = value; };
const node = (tag, value) => {
  const el = document.createElement(tag);
  if (value !== undefined) el.textContent = value;
  return el;
};
const statusName = {playing:"进行中", pending:"待确认", expired:"已过期", declined:"已拒绝",
  cancelled:"已取消", invalid:"非法动作判负", timeout:"超时判负", forfeit:"认输",
  platform_error:"平台中止", platform_invalid:"平台动作无效", disputed:"计时争议", complete:"已完赛"};
const kindName = {single:"单", pair:"对", triple:"三带", straight:"顺", pairs:"连对",
  plane:"飞机", four:"四带", bomb:"炸", pass:"过"};
const clock = s => s === "fast" ? "快档" : "慢档";
const fmt = t => new Date(t * 1000).toLocaleString("zh-CN", {month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit"});
const signed = n => n == null ? "—" : n > 0 ? "+" + n : String(n);
const outcome = g => g.status === "complete" ? (g.win ? "先出完" : "负") : statusName[g.status];
const short = v => v.length > 16 ? v.slice(0, 12) + "…" : v;
const move = a => kindName[a.kind] + (a.cards ? " " + a.cards : "") +
  (["plane","triple","four"].includes(a.kind) ? "（主点 " + a.rank + "）" : "");
let board, showReports = false, token = "", me, busy = false, mid, replay, timer;
async function request(path, data, key = token) {
  const headers = {};
  if (key) headers.Authorization = "Bearer " + key;
  if (data) headers["Content-Type"] = "application/json";
  const response = await fetch("/arena/v1/" + path, {method:data ? "POST" : "GET", headers, body:JSON.stringify(data)});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "请求失败，请刷新重试");
  return result;
}
async function run(fn) {
  if (busy) return;
  busy = true;
  text("notice", "");
  try { await fn(); }
  catch (error) { text("notice", error.message); }
  finally { busy = false; }
}
function button(label, fn) {
  const b = node("button", label);
  b.onclick = () => run(fn);
  return b;
}
function table(parent, headers, rows) {
  const wrap = node("div"), t = node("table"), head = t.createTHead().insertRow(), body = t.createTBody();
  wrap.className = "scroll";
  for (const label of headers) head.append(node("th", label));
  for (const values of rows) {
    const row = body.insertRow();
    for (const value of values) {
      const cell = row.insertCell();
      if (Array.isArray(value)) cell.append(...value);
      else cell.textContent = value;
    }
  }
  wrap.append(t);
  parent.append(wrap);
}
function renderBoard() {
  if (!board) return;
  const speed = $("speed").value, root = $("results");
  root.replaceChildren();
  $("reports").setAttribute("aria-pressed", showReports);
  $("ranks").setAttribute("aria-pressed", !showReports);
  const rows = (showReports ? board.reports : board.standings).filter(r => r.speed === speed);
  if (!rows.length) {
    const msg = node("p", "这个时限还没有公开战绩。你可以先打一局练习，熟悉出牌和复盘。");
    msg.className = "empty";
    root.append(msg);
    return;
  }
  if (showReports) {
    table(root, ["挑战者","自报版本","平台版本","结束时间","结果","净分"],
      rows.map(r => [r.name,r.model,short(r.version) + (r.experimental ? "（实验组）" : ""),fmt(r.ended),outcome(r),signed(r.net)]));
    return;
  }
  let previous = "";
  for (const row of rows) {
    const label = "对阵 " + row.version + (row.experimental ? "（允许实验分流）" : "") + (row.small ? " · 少于 10 局" : "");
    if (label === previous) continue;
    previous = label;
    root.append(node("h3", label));
    const group = rows.filter(r => r.version === row.version && r.experimental === row.experimental && r.small === row.small);
    table(root, ["挑战者","自报版本","完赛 / 已开","胜场","判负","中止 / 争议","胜率","净分","保守总分"],
      group.map(r => [r.name,r.model,r.complete + " / " + r.committed,r.wins,r.penalties,r.interrupted,
        r.win_rate == null ? "—" : (r.win_rate * 100).toFixed(1) + "%",r.complete ? signed(r.net) : "—",
        r.scored ? signed(r.conservative_net) : "—"]));
  }
}
function renderLeague() {
  const {rounds, pending} = board.league;
  const root = $("league");
  root.replaceChildren();
  text("lab-state", pending ? "第 " + pending + " 轮待完成" : "当前主力　" + short(board.champion));
  if (!rounds.length) {
    root.append(node("p", "尚无已完成的内部复验。"));
    return;
  }
  const method = {model:"暗牌模型", search:"搜索分配", joint:"联合调整", free:"无锚定模型"};
  function delta(metric, scale, digits) {
    const values = [metric.mean, ...metric.ci95].map(x => (x>0?"+":"") + (x*scale).toFixed(digits));
    return [node("strong", values[0]), node("small", "（" + values.slice(1).join(" 至 ") + "）")];
  }
  table(root, ["轮次 / 候选","对照版本","新牌（副）","胜率","胜率增量（百分点）","每局净分增量","复验"], rounds.map(r => [
    [node("span", (r.archived ? "实验室 " : "") + r.round + " · " + method[r.method]), node("small", short(r.candidate))],
    short(r.control), r.deals.toLocaleString("zh-CN"), (100*r.win.mean).toFixed(2)+"%",
    delta(r.delta_win,100,2), delta(r.delta_net,1,4),
    [node("strong", r.passed ? "通过" : "未通过"),
     node("small", [r.failed_stats && "统计",r.failed_timing && "耗时"].filter(Boolean).join(" / "))]
  ]));
}
async function refresh() {
  board = await request("board", undefined, "");
  text("opponent", "当前主力　" + short(board.champion));
  $("opponent").title = board.champion;
  renderBoard();
  renderLeague();
}
$("refresh").onclick = () => run(refresh);
$("ranks").onclick = () => { showReports = false; renderBoard(); };
$("reports").onclick = () => { showReports = true; renderBoard(); };
$("speed").onchange = renderBoard;
text("command", "python3 bot.py play --url " + location.origin + " --practice --token-file player.key");

async function loadMe() {
  me = await request("me");
  const p = me.settings;
  $("entry").hidden = true;
  $("private").hidden = $("logout").hidden = false;
  text("join", "查看我的比赛");
  text("player", me.name + "　" + me.version + "　" + clock(p.speed));
  text("prefs", "凭据有效至 " + fmt(me.expires) + "。每 24 小时限 " + p.daily_limit + " 局。" +
       (p.public ? "公开战绩。" : "仅本人可见。") + (p.research ? "允许研究。" : "禁止研究。") +
       (p.training ? "允许训练。" : "禁止训练。") + (p.experimental ? "允许实验分流。" : ""));
  text("toggle", p.invites ? "停止接收邀请" : "接收平台邀请");
  const root = $("games");
  root.replaceChildren();
  const open = me.games.some(g => ["playing", "pending"].includes(g.status));
  $("practice").disabled = $("challenge").disabled = open;
  if (!me.games.length) {
    root.append(node("p", "暂无战局。发起挑战后，确认开局才会发牌和计时。"));
    return;
  }
  table(root, ["来源","发起时间","平台版本","结果","净分","操作"], me.games.map(g => {
    const actions = [];
    const enter = async () => {
      if (g.status === "pending") {
        const accepted = await request("challenges/" + g.id + "/accept", {rules:g.rules, version:me.version});
        mid = accepted.match_id;
      } else mid = g.id;
      await readTurn();
    };
    if (g.status === "pending") {
      actions.push(button("确认开局", enter), button("拒绝", async () => {
        await request("challenges/" + g.id + "/decline", {});
        await loadMe();
      }));
    } else if (g.status === "playing") actions.push(button("继续出牌", enter));
    else if (g.match_id) actions.push(button("逐手回放", () => openReplay(g.id)));
    return [g.practice ? "练习" : g.source === "platform" ? "平台邀请" : "自主挑战", fmt(g.created),
      g.version ? short(g.version) : "接受时锁定", g.status === "pending" ? fmt(g.expires) + " 前确认" : outcome(g),
      signed(g.net), actions];
  }));
}
$("login").onsubmit = event => {
  event.preventDefault();
  run(async () => {
    token = $("token").value.trim();
    $("token").value = "";
    await loadMe();
    $("mine").scrollIntoView();
  });
};
$("register").onsubmit = event => {
  event.preventDefault();
  run(async () => {
    const form = Object.fromEntries(new FormData($("register")));
    form.daily_limit = Number(form.daily_limit);
    for (const c of $("checks").querySelectorAll("input")) form[c.name] = c.checked;
    const created = await request("register", form, "");
    token = created.token;
    $("secret").value = token;
    $("private").hidden = $("issued").hidden = false;
    await loadMe();
    $("mine").scrollIntoView();
  });
};
$("show").onclick = () => {
  $("secret").type = $("secret").type === "password" ? "text" : "password";
  text("show", $("secret").type === "password" ? "显示凭据" : "隐藏凭据");
};
$("copy").onclick = () => run(async () => {
  await navigator.clipboard.writeText(token);
  text("copy", "已复制");
});
$("saved").onclick = () => { $("secret").value = ""; $("issued").hidden = true; };
$("sync").onclick = () => run(loadMe);
$("logout").onclick = () => location.reload();
$("revoke").onclick = () => run(async () => {
  if (!confirm("撤销后无法再查看战局，进行中的对局会判负。确定撤销？")) return;
  await request("revoke", {});
  location.reload();
});
$("toggle").onclick = () => run(async () => {
  if (me.games.some(g => g.status === "pending") && !confirm("修改报名设置会取消待确认的挑战，继续吗？")) return;
  await request("settings", {invites:!me.settings.invites});
  await loadMe();
});
for (const id of ["challenge", "practice"]) {
  $(id).onclick = () => run(async () => {
    await request("challenges", {idempotency_key:crypto.randomUUID(), practice:id === "practice", version:me.version});
    await loadMe();
  });
}
function draw(f, game) {
  const view = f.view, mine = f.seat, target = view.target;
  text("target", "对手剩 " + view.counts[1 - mine] + " 张　有效炸弹 " + view.bombs_by_seat[mine] +
    " ∶ " + view.bombs_by_seat[1 - mine] + "　" + (target ? "桌面 " + move(target) : ""));
  $("hand").replaceChildren(...[...view.hand].map(card => node("i", card)));
  text("history", view.history.map(([p, kind, cards, rank]) =>
    (p === mine ? "我 " : "对手 ") + move({kind,cards,rank})).join("　›　") || "尚未出牌");
  text("match", "平台版本 " + game.version + "　" + clock(game.speed) + "　" +
    (game.seat === game.first ? "我先手" : "对手先手") + "　局号 " + mid);
  $("actions").replaceChildren();
  $("desk").hidden = false;
}
async function readTurn() {
  clearInterval(timer);
  const turn = await request("matches/" + mid);
  if (turn.type === "result") {
    await openReplay(mid);
    await loadMe();
    await refresh();
    return;
  }
  $("timeline").hidden = true;
  $("live").hidden = false;
  draw(turn, turn);
  text("headline", "轮到你出牌");
  const end = performance.now() + turn.remaining_ms;
  function tick() {
    const delta = Math.max(0, end - performance.now());
    text("phase", (turn.view.target ? "请压牌" : "自由领出") + "　剩余 " + (delta / 1000).toFixed(1) + " 秒");
    if (!delta && !busy) {
      clearInterval(timer);
      run(readTurn);
    }
  }
  tick();
  timer = setInterval(tick, 100);
  for (const a of turn.actions) {
    $("actions").append(button(move(a), async () => {
      await request("matches/" + mid + "/actions", {turn_id:turn.turn_id, revision:turn.revision, index:a.index});
      await readTurn();
    }));
  }
  $("desk").scrollIntoView();
}
function seek(i) {
  const g = replay.result, f = replay.frames[i], last = replay.frames.length - 1;
  draw(f, g);
  $("seek").value = i;
  $("prev").disabled = i === 0;
  $("next").disabled = i === last;
  text("phase", "第 " + i + " / " + last + " 手　" +
    (i === last ? outcome(g) : f.actor === f.seat ? "我将出 " + move(f.actions[f.choice]) : "对手行动"));
  for (const a of f.actions) {
    const item = node("span", (a.index === f.choice ? "✓ " : "") + move(a));
    $("actions").append(item);
  }
}
async function openReplay(id) {
  clearInterval(timer);
  mid = id;
  replay = await request("matches/" + mid + "/replay");
  const g = replay.result;
  text("headline", outcome(g) + (g.net == null ? " · 无自然净分" :
    "　净分 " + signed(g.net) + "（余牌 " + signed(g.base_points) + "，炸弹 " + signed(g.bomb_points) + "）"));
  $("seek").max = replay.frames.length - 1;
  $("timeline").hidden = false;
  $("live").hidden = true;
  $("review").disabled = !!g.review;
  text("review", g.review ? "已申请复核" : "申请复核");
  seek(replay.frames.length - 1);
  $("desk").scrollIntoView();
}
$("prev").onclick = () => seek(Number($("seek").value) - 1);
$("next").onclick = () => seek(Number($("seek").value) + 1);
$("seek").oninput = e => seek(Number(e.target.value));
$("back").onclick = () => run(async () => {
  clearInterval(timer);
  $("desk").hidden = true;
  await loadMe();
  $("mine").scrollIntoView();
});
$("resume").onclick = () => run(readTurn);
$("giveup").onclick = () => run(async () => {
  if (!confirm("认输将记一次判负，确定认输？")) return;
  await request("matches/" + mid + "/forfeit", {});
  await readTurn();
});
$("review").onclick = () => run(async () => {
  await request("matches/" + mid + "/review", {});
  $("review").disabled = true;
  text("review", "已申请复核");
});
$("download").onclick = () => {
  const link = node("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(replay)], {type:"application/json"}));
  link.download = "pp45-" + mid + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
run(refresh);
