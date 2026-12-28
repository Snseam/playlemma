"use strict";

const $ = id => document.getElementById(id);
const statusLabels = {running:"训练中", promoted:"已晋级", hold:"暂不晋级", failed:"失败", cancelled:"已取消"};
const reasons = {scheduled:"定时研究", timing:"决策耗时优化", manual:"主动研究", volume:"对局量达标", absolute_loss:"败率告警", absolute_net:"净分告警"};
const short = id => id.length > 12 ? id.slice(0, 12) + "…" : id;
const signed = (n, digits = 0) => (n > 0 ? "+" : "") + n.toFixed(digits);
let snapshot;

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
    if (title === "触发原因") th.className = "reason";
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
  const rows = snapshot.board.map(r => {
    const player = node("td", r.name);
    player.append(node("small", r.version));
    const opponent = node("td", short(r.champion));
    opponent.title = r.champion;
    if (r.champion === snapshot.champion) opponent.append(node("small", "当前主力"));
    const rate = r.games ? (100 * (r.wins + r.draws / 2) / r.games).toFixed(1) + "%" : "—";
    return [player, opponent, node("td", r.games), node("td", r.wins), node("td", r.draws),
      node("td", r.forfeits), node("td", rate), metric(r.net)];
  });
  $("results").replaceChildren(table("单座战绩",
    ["挑战者 / 自报版本", "对阵主力", "局数", "胜场", "流局", "判负", "胜局积分率", "累计净分"], rows,
    "暂无公开战绩。可按下方指引接入机器人，发起正式挑战。"));
}

function renderRounds(rounds) {
  const headers = ["轮次", "状态", "胜局积分率增量（百分点）", "场均净分增量", "触发原因"];
  const rows = [...rounds].sort((a, b) => b.id - a.id).map(r => [
    node("td", "第 " + r.id + " 轮"), node("td", statusLabels[r.status] || "—"),
    metric(r.win_delta == null ? null : r.win_delta * 100, 2), metric(r.net_delta, 4),
    node("td", reasons[r.reason] || "—", "reason")
  ]);
  for (const row of rows) {
    for (const i of [2, 3]) {
      const label = node("span", headers[i], "metric-label");
      label.setAttribute("aria-hidden", "true");
      row[i].prepend(label);
    }
  }
  $("rounds").replaceChildren(table("最近训练轮次", headers, rows, "暂无训练轮次。"));
}

function validBoard(data) {
  const validRow = r => typeof r.champion === "string" && r.mode === "solo" &&
    [r.games, r.wins, r.draws, r.forfeits, r.net].every(Number.isInteger);
  const validRound = r => Number.isInteger(r.id) &&
    [r.win_delta, r.net_delta].every(n => n === null || Number.isFinite(n));
  return data.game === "doudizhu" && data.rules === "DDZ54-call-v1" && typeof data.champion === "string" &&
    Number.isInteger(data.generation) && Number.isInteger(data.daily_limit) &&
    Array.isArray(data.board) && data.board.every(validRow) &&
    Array.isArray(data.rounds) && data.rounds.every(validRound);
}

async function refresh() {
  const controller = new AbortController(), timer = setTimeout(() => controller.abort(), 12000);
  $("notice").textContent = "";
  $("refresh").disabled = true;
  try {
    const response = await fetch("/arena/ddz/v1/board", {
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

const loopback = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
const safeHost = /^(?:[a-z0-9.-]+|\[[a-f0-9:]+\])$/i.test(location.hostname);
if ((location.protocol === "https:" && safeHost) || (location.protocol === "http:" && loopback)) {
  $("command").textContent = "python3 bot.py play --url " + location.origin + " --token-file ~/.doudizhu-bot.json";
  $("refresh").onclick = refresh;
  refresh();
} else {
  $("notice").textContent = "请通过 HTTPS 或本机回环地址打开擂台。";
  $("refresh").disabled = true;
  for (const id of ["command", "opponent", "results", "rounds"]) $(id).textContent = "";
}
