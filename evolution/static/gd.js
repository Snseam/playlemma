"use strict";

const $ = id => document.getElementById(id);
const statusLabels = {running:"训练中", promoted:"已晋级", hold:"暂不晋级", failed:"失败", cancelled:"已取消"};
const reasons = {scheduled:"定时研究", timing:"决策耗时优化", manual:"主动研究", volume:"对局量达标", absolute_loss:"败率告警", absolute_net:"净级分告警"};
const scopes = {
  solo:"客户端只控制一席，平台负责另外三席。战绩按对阵的主力版本分别统计。",
  team:"同一客户端控制两席，无法验证手牌隔离。整队自报战绩单独列榜，不作正式验收依据。"
};
const short = id => id.length > 12 ? id.slice(0, 12) + "…" : id;
const signed = (n, digits = 0) => (n > 0 ? "+" : "") + n.toFixed(digits);
let snapshot, selected;

function node(tag, label, className) {
  const el = document.createElement(tag);
  if (label !== undefined) el.textContent = label;
  if (className) el.className = className;
  return el;
}

function table(label, headers, rows, empty) {
  if (!rows.length) return node("p", empty, "empty");
  const wrap = node("div", undefined, "scroll"), t = node("table");
  wrap.tabIndex = 0;
  wrap.setAttribute("role", "region");
  wrap.setAttribute("aria-label", label);
  const head = t.createTHead().insertRow(), body = t.createTBody();
  for (const title of headers) {
    const th = node("th", title);
    th.scope = "col";
    if (title === "原因") th.className = "reason";
    head.append(th);
  }
  for (const cells of rows) body.insertRow().append(...cells);
  wrap.append(t);
  return wrap;
}

function metric(value, digits) {
  if (value == null) return node("td", "—");
  return node("td", signed(value, digits), value > 0 ? "positive" : value < 0 ? "negative" : "");
}

function renderBoard() {
  const mode = selected || "solo";
  for (const id of ["solo", "team"]) $(id).setAttribute("aria-pressed", mode === id);
  $("scope").textContent = scopes[mode];
  if (!snapshot) return;
  const rows = snapshot.board.filter(r => r.mode === mode).map(r => {
    const player = node("td", r.name);
    player.append(node("small", r.version));
    const opponent = node("td", short(r.champion));
    opponent.title = r.champion;
    if (r.champion === snapshot.champion) opponent.append(node("small", "当前主力"));
    const rate = r.games ? (100 * r.wins / r.games).toFixed(1) + "%" : "—";
    return [player, opponent, node("td", r.games), node("td", r.wins), node("td", rate), metric(r.net)];
  });
  $("results").replaceChildren(table($(mode).textContent,
    ["挑战者 / 自报版本", "对阵主力", "局数", "胜场", "胜率", "累计净级分"], rows,
    mode === "solo" ? "暂无公开的单座战绩。" : "暂无公开的整队自报战绩。"));
}

function renderRounds(rounds) {
  const rows = [...rounds].sort((a, b) => b.id - a.id).map(r => [
    node("td", "第 " + r.id + " 轮"), node("td", statusLabels[r.status]),
    metric(r.win_delta == null ? null : r.win_delta * 100, 2), metric(r.net_delta, 4),
    node("td", reasons[r.reason] || "—", "reason")
  ]);
  $("rounds").replaceChildren(table("最近训练轮次",
    ["轮次", "状态", "胜率增量（百分点）", "净级分增量", "触发原因"], rows, "暂无训练轮次。"));
}

function validBoard(data) {
  const validRow = r => typeof r.champion === "string" && ["solo", "team"].includes(r.mode) &&
    [r.games, r.wins, r.net].every(Number.isInteger);
  const validRound = r => Number.isInteger(r.id) &&
    [r.win_delta, r.net_delta].every(n => n === null || Number.isFinite(n));
  return data.game === "guandan" && data.rules === "GD108-v1" && typeof data.champion === "string" &&
    Number.isInteger(data.generation) && Number.isInteger(data.daily_limit) &&
    Array.isArray(data.board) && data.board.every(validRow) &&
    Array.isArray(data.rounds) && data.rounds.every(validRound);
}

async function refresh() {
  const controller = new AbortController(), timer = setTimeout(() => controller.abort(), 12000);
  $("notice").textContent = "";
  $("refresh").disabled = true;
  try {
    const response = await fetch("/arena/gd/v1/board", {
      credentials:"omit", mode:"same-origin", redirect:"error", cache:"no-store", signal:controller.signal
    });
    if (!response.ok) throw new Error(String(response.status));
    const data = await response.json();
    if (!validBoard(data)) throw new Error();
    snapshot = data;
    const champion = node("code", short(data.champion));
    champion.title = data.champion;
    $("opponent").replaceChildren("当前主力　第 " + data.generation + " 代 · ", champion);
    $("limit").textContent = "每个凭据每 24 小时最多 " + data.daily_limit + " 局。";
    if (!selected && data.board.length && !data.board.some(r => r.mode === "solo")) selected = "team";
    renderBoard();
    renderRounds(data.rounds);
  } catch (error) {
    const message = error.message === "429" ? "请求过于频繁" : "未能更新擂台数据";
    $("notice").textContent = message + "，请稍后刷新。" + (snapshot ? "仍显示上次读取的结果。" : "");
    if (!snapshot) {
      $("opponent").textContent = "当前主力暂不可用";
      $("results").textContent = "战绩读取失败。";
      $("rounds").textContent = "训练轮次读取失败。";
    }
  } finally {
    clearTimeout(timer);
    $("refresh").disabled = false;
  }
}

for (const mode of ["solo", "team"]) {
  $(mode).onclick = () => { selected = mode; renderBoard(); };
}
renderBoard();
const loopback = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
const safeHost = /^(?:[a-z0-9.-]+|\[[a-f0-9:]+\])$/i.test(location.hostname);
if ((location.protocol === "https:" && safeHost) || (location.protocol === "http:" && loopback)) {
  $("command").textContent = "python3 bot.py play --url " + location.origin + " --token-file ~/.guandan-bot.json";
  $("refresh").onclick = refresh;
  refresh();
} else {
  $("notice").textContent = "请通过 HTTPS 或本机回环地址打开擂台。";
  $("refresh").disabled = true;
  for (const id of ["command", "opponent", "results", "rounds"]) $(id).textContent = "";
}
