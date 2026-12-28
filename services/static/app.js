"use strict";
const $ = id => document.getElementById(id);
const esc = x => String(x ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const buttons = (cmd, text, value="", css="", extra="") =>
  `<button type="button" data-action="${cmd}" data-val="${esc(value)}" class="${css}" ${extra}>${text}</button>`;
const local = (k, fallback) => localStorage.getItem("pl." + k) || fallback;
const save = (k, v) => localStorage.setItem("pl." + k, v);
const signed = v => (v > 0 ? "+" : "") + v;
const names = {play:"对弈", learn:"练习", review:"复盘", fast:"快速", standard:"标准",
  win:"先出完率", net:"期望净分", balanced:"综合收益", engine:"引擎服务",
  academy:"教学服务", full:"完整服务", score:"得分", team:"团队得分", default:"默认目标"};
function label(v) {
  if (game?.id !== "pp45" && v === "win") return "团队获胜";
  if (game?.id !== "pp45" && v === "net") return game?.id === "guandan" ? "队伍升级分" : "结算得分";
  return esc(names[v] || v);
}
const app = $("app"), modal = $("dialog");
let catalog, game, page, match, goal, hint, history, replay, lesson, bank, feedback;
let picked = [], chosen = -1, busy = false, noticeTimer;
function notify(message) {
  $("notice").textContent = message;
  $("notice").hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => $("notice").hidden = true, 4000);
}
async function api(route, data) {
  const response = await fetch("./api/" + route, data ? {
    method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify({game:game.id,...data})} : {});
  if (response.status === 429 || response.status === 503) throw new Error("牌桌繁忙，请稍后重试");
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "服务不可用");
  return result;
}
async function run(task) {
  if (busy) return;
  busy = true;
  document.body.setAttribute("aria-busy","true");
  try { await task(); }
  catch (e) {
    if (modal.open) modal.close();
    notify(e.message);
    if (!catalog || !$("board")) app.innerHTML = `<section class="empty"><h2>${esc(e.message)}</h2>${buttons("retry","重新加载","","primary")}</section>`;
  } finally {
    document.body.removeAttribute("aria-busy");
    busy = false;
  }
}
function dialog(title, content) {
  modal.innerHTML = `<div class="dialog-title"><h2 id="dialog-title">${esc(title)}</h2>${buttons("close","×","","close",'aria-label="关闭"')}</div>${content}`;
  modal.showModal();
}
function profile(p) {
  return esc(game.profile_names?.[p] || names[p] || p);
}
function select(id, values, value, fn=label) {
  return `<select id="${id}">${values.map(v => `<option value="${esc(v)}" ${value === v ? "selected":""}>${fn(v)}</option>`).join("")}</select>`;
}
function goals() {
  const values = page === "learn" ? game.lesson_objectives || [] : game.objectives;
  return values.length > 1 ? `<label class="select">目标 ${select("goal",values,goal)}</label>` : "";
}
function actionText(a) {
  return a.cards.length && game.id === "guandan" ? a.label + "  " + a.cards.join(" ") : a.label;
}
function who(m, i) {
  return i === m.seat ? "我" : (m.view.roles[i] || "对手") + (game.id === "doudizhu" ? " " + (i + 1) : "");
}
function card(token, id) {
  const suit = token.match(/[♥♦♠♣]/)?.[0] || "";
  const rank = token.replace(suit,"").replace(/^T$/,"10");
  const red = /[♥♦]|大王/.test(token);
  const css = `card ${red ? "red" : ""} ${rank.includes("王") ? "joker" : ""}`;
  const face = `<span>${esc(rank)}</span><small>${suit}</small><b>${esc(suit || (rank.includes("王") ? "★":rank))}</b>`;
  if (id === undefined) return `<div class="${css}">${face}</div>`;
  if (page === "review") return `<div class="${css}${picked.includes(id) ? " up" : ""}">${face}</div>`;
  return buttons("card",face,id,css + (picked.includes(id) ? " up" : ""),
    `aria-label="${esc(token)}" aria-pressed="${picked.includes(id)}"`);
}
function cards(row, playable=false) {
  const rows = row.length > 16 ? [row.slice(0,Math.ceil(row.length/2)),row.slice(Math.ceil(row.length/2))] : [row];
  return rows.map((group,n) => `<div class="hand" style="--n:${Math.max(1,group.length)}">${group.map((r,i)=>card(r, playable ? i+(n ? rows[0].length : 0) : undefined)).join("")}</div>`).join("");
}
function engineStatus() {
  dialog(catalog.proxy ? "服务信息" : "本机服务",`<p>${label(catalog.mode)}　·　版本 ${esc(catalog.release.slice(0,12))}</p>
    ${catalog.games.map(g=>`<article><strong>${esc(g.name)}　${esc(g.rules)}</strong>
    <p>${esc(g.description)}</p><small>${esc(g.component.slice(0,12))}　${g.lesson_count ? g.lesson_count+" 道练习" : ""}</small></article>`).join("")}
    <p>对局和答题记录保存在当前服务，使用本浏览器的会话继续访问。</p>
    ${catalog.proxy ? "" : buttons("smoke","检测已启用的服务","","primary") + '<p id="check"></p>'}`);
}
function resetSelection() { picked=[]; chosen=-1; hint=null; }
const pos = () => ({id:match.id, revision:match.revision});
function key(name) { return game.id+"."+name; }
async function openPage(target, gameId=game.id, opts={}) {
  game = catalog.games.find(g => g.id === gameId) || catalog.games[0];
  page = target;
  goal = page === "learn" ? (game.lesson_objectives || ["default"])[0] : game.objectives[0];
  const values = page === "learn" ? game.lesson_objectives || [] : game.objectives;
  const saved = local(key(page+".goal"),goal);
  if (values.includes(saved)) goal = saved;
  save("game",game.id);
  save("page",page);
  const url = new URL(window.location.href);
  if (catalog.proxy || url.searchParams.has("game")) {
    if (page === "play") url.searchParams.set("game",game.id);
    else url.searchParams.delete("game");
    window.history.replaceState(null,"",url);
  }
  resetSelection();
  replay = null;
  if (page === "learn") await loadPractice();
  else {
    history = (await api("history",{})).matches;
    if (page === "play") {
      const previous = opts.id || history.find(x=>x.id===local(key("match"),""))?.id || history.find(x=>!x.result)?.id;
      match = previous ? await api("state",{id:previous}) : await api("start",{});
    } else if (history.length) {
      const active = history.find(x=>x.id===local(key("match"),""));
      match = await api("state",{id:opts.id || active?.id || history[0].id});
      if (match.decisions.length) await reviewStep(opts.step ?? 0);
    }
  }
  render();
}
function render() {
  if (page==="play") save(key("match"),match.id);
  const tabs = catalog.mode === "academy" ? ["learn"] : catalog.mode === "engine" ? ["play","review"] : ["play","learn","review"];
  $("nav").innerHTML = tabs.map(t => buttons("page",label(t),t,t===page?"current":"")).join("");
  const games = catalog.games.map(g => buttons("game",esc(g.name),g.id,game.id===g.id?"active":"")).join("");
  let right = goals();
  if (page === "play") right += buttons("new","＋ 新对局","","quiet");
  if (page === "review") right += buttons("matches","选择牌局","","quiet");
  if (page === "learn") right += buttons("lessons","题目目录","","quiet");
  app.innerHTML = `<div class="toolbar"><div class="switch">${games}</div><div class="row">${right}</div></div>
     <div id="board">${page==="learn" ? practice() : page==="review" ? review() : table(match)}</div>`;
}
function players(m) {
  return `<div class="players">${m.view.counts.map((n,i) => i===m.seat ? "" :
    `<div class="opponent"><span>${esc(who(m,i))} <b>${n} 张</b></span>
    <div class="backs" aria-hidden="true">${"<i></i>".repeat(Math.min(n,15))}</div></div>`).join("")}</div>`;
}
function stage(m) {
  if (m.result) return `<div class="summary"><h2>本局结束　${signed(m.result.scores[m.seat])} 分</h2><p>${esc(m.result.summary)}</p></div>`;
  // A player passing does not change the combination the next seat must beat.
  const following = m.actions.some(a=>!a.cards.length);
  const target = following && m.view.history.findLast(a=>a.cards.length);
  const last = target || m.view.history.at(-1);
  return `<div class="center">${last ? `<small>${esc(who(m,last.seat))}　${esc(last.label)}</small>
    <div class="played">${cards(last.cards)}</div>` : '<span class="crest" aria-hidden="true">♠</span>'}
    <strong>${esc(m.view.prompt)}</strong></div>`;
}
function teacher(text) {
  return `<div class="coach"><img src="./prof.svg" alt="" width="58" height="58"><div><h2>G 教授</h2><small>PlayLemma 教练</small></div></div><p>${esc(text)}</p>`;
}
function analysis(data) {
  const r = data.report, m = data.position, my = data.selected;
  const value = n => typeof n !== "number" ? "" : Number(n.toFixed(3));
  const rows = new Map(r.actions.map(a=>[a.index,a]));
  const candidates = [...r.actions].sort((a,b)=>(b.value??-Infinity)-(a.value??-Infinity));
  const ids = new Set([r.choice, my, ...candidates.slice(0,4).map(a=>a.index)]);
  return `<section class="analysis">
    <div class="meta">${r.exact?"精确计算":r.method==="forced"?"强制动作":r.method==="network-fallback"?"网络建议":"策略评估"}　·　${label(data.objective)}</div>
    ${[...ids].filter(i=>m.actions[i]).map(i=>{
      const row=rows.get(i);
      return `<div class="evaluation"><b>${i===r.choice?"建议　":""}${i===my?"你的选择　":""}${esc(actionText(m.actions[i]))}</b>
      <strong>${value(row?.value)}</strong><small>${esc(row?.reason || (row ? "" : "未评估"))}</small></div>`;
    }).join("")}
    <small>${esc(r.note)}</small>
    ${page==="play" ? buttons("use","选中建议动作",r.choice,"quiet"):""}</section>`;
}
function timeline(m) {
  return `<div class="record"><h3>出牌记录 <small>${m.view.history.length} 手</small></h3>
    <ol>${[...m.view.history].reverse().map((a,i)=>`<li><span>${m.view.history.length-i}</span><span>${esc(who(m,a.seat))}</span><b>${esc(actionText(a))}</b></li>`).join("") || "<p>开局后，每一手都会记录在这里。</p>"}</ol></div>`;
}
function controls(m) {
  if (m.result) return (m.can_continue ? buttons("continue","继续下一副",m.id,"gold") :
    buttons("new","再来一局","","gold")) + buttons("replay","逐手复盘",m.id,"ghost");
  const bidding = game.id==="doudizhu" && !m.view.public_cards.length;
  if (bidding) return m.actions.map((a,i)=>buttons("play",esc(a.label),i,chosen===i?"gold":"ghost")).join("");
  const pass = m.actions.findIndex(a=>!a.cards.length);
  return `${pass>=0?buttons("play","过牌",pass,"ghost"):""}
    ${buttons("legal","可选出法","","ghost")}
    ${buttons("play","出牌",chosen,"gold",!m.actions[chosen]?.cards.length?"disabled":"")}`;
}
function table(m, reviewing=false) {
  const {view:v} = m;
  const bottom = v.public_cards?.length ? "　底牌 " + v.public_cards.join(" ") : "";
  const name = v.roles[m.seat];
  const prof = reviewing ? "回到你出牌前的局面，比较当时能看到的几种出法。" :
      m.result ? "牌局已结算。可以逐手复盘，看看换一种出法会怎样。" : game.description;
  return `<div class="layout">
    <section class="felt">
      <div class="table-top"><span>${game.seats} 人局　·　${profile(m.profile)}</span><span>${esc(bottom)}　${reviewing ? "复盘" : m.result ? "已结束":"第 "+(m.revision+1)+" 手"}</span></div>
      ${players(m)}${stage(m)}
      <div class="player"><strong>我　${esc(name)}</strong><span>${v.hand.length} 张</span></div>
      <div id="holding">${cards(v.hand,!m.result)}</div>
      <div id="selection">${selection(m,reviewing)}</div>
      <div class="actions" id="actions">${reviewing ? reviewControls() : controls(m)}</div>
    </section>
    <aside>
      <div class="guide">${teacher(prof)}
      ${!reviewing && !m.result ? buttons("hint","分析这一手","","primary wide") : ""}
      ${hint ? analysis(hint) : ""}</div>
      ${timeline(m)}
    </aside>
  </div>`;
}
function selection(m,reviewing=false) {
  if (reviewing) return "你当时选了 " + esc(actionText(m.actions[replay.selected]));
  if (m.result) return "";
  if (chosen>=0) return "已选 " + esc(m.actions[chosen].label);
  if (!m.actions.some(a=>a.cards.length)) return "";
  const opts = matches(m);
  if (picked.length) return opts.length > 1 ? "有多种牌型，请打开可选出法声明" :
      "还不能这样出，点击可选出法查看组合";
  return "点选手牌，或从 " + m.actions.length + " 种出法中选择";
}
function matches(m,partial=false) {
  const tokens = picked.map(i=>m.view.hand[i]);
  return m.actions.flatMap((a,i)=>{
    if (!partial && tokens.length !== a.cards.length) return [];
    const rest=[...a.cards];
    for (const t of tokens) {
      const idx=rest.indexOf(t);
      if (idx===-1) return [];
      rest.splice(idx,1);
    }
    return [i];
  });
}
function refreshHand() {
  $("holding").innerHTML = cards(match.view.hand,true);
  $("actions").innerHTML = controls(match);
  $("selection").innerHTML = selection(match);
}
function pick(i) {
  picked = picked.includes(i) ? picked.filter(x=>x!==i) : [...picked,i];
  const exact = matches(match);
  chosen = picked.length && exact.length===1 ? exact[0] : -1;
  refreshHand();
  document.querySelector('[data-action="card"][data-val="'+i+'"]')?.focus({preventScroll:true});
}
function use(i, m=match) {
  picked = [];
  for (const token of m.actions[i].cards) {
    const j=m.view.hand.findIndex((t,k)=>token===t && !picked.includes(k));
    if (j>=0) picked.push(j);
  }
  chosen = i;
  if (modal.open) modal.close();
  if (page==="play") refreshHand();
}
function legalActions() {
  const options=matches(match,true);
  const exact=matches(match);
  const ids=[...new Set([...exact,...options])];
  dialog("选择出法",`<div class="row"><input id="filter" placeholder="按牌型或点数筛选" aria-label="筛选出法">${buttons("clear","清空已选","","quiet")}</div>
   <small id="found"></small><div class="choices" id="choices"></div>`);
  function filter(limit=100) {
    const text=$("filter").value.trim().toUpperCase();
    const list=ids.filter(i=>actionText(match.actions[i]).toUpperCase().includes(text));
    $("found").textContent=`符合条件的出法共 ${list.length} 种${list.length>limit?"，已展示前 "+limit+" 种":""}`;
    $("choices").innerHTML=list.slice(0,limit).map(i=>buttons("use",esc(actionText(match.actions[i])),i,"choice")).join("") ||
         "<p>当前没有符合条件的出法，请清空已选手牌。</p>";
    if (list.length>limit) {
      const more=document.createElement("button");
      more.className="quiet";
      more.textContent="显示更多出法";
      more.onclick=()=>filter(limit+100);
      $("choices").append(more);
    }
  }
  $("filter").oninput=()=>filter();
  filter();
}
function reviewControls() {
  const i = match.decisions.findIndex(d=>d.step===replay.position.revision);
  return buttons("step","上一手",i-1,"ghost",i<1?"disabled":"") +
    select("step",match.decisions.map((_,j)=>j),i,j=>"第 "+(match.decisions[j].step+1)+" 手")+
    buttons("step","下一手",i+1,"gold",i===match.decisions.length-1?"disabled":"");
}
async function reviewStep(i) {
  replay=await api("review",{id:match.id,step:match.decisions[i].step,objective:goal});
  hint = replay;
  use(replay.selected,replay.position);
}
function review() {
  if (!history.length || !replay) return `<section class="empty"><h2>还没有出牌记录</h2>
    <p>出过牌后就能回到决策前，比较不同出法。</p>${buttons("page","进入对弈","play","primary")}</section>`;
  const title = match.result ? match.result.summary : "本局尚未结束";
  return `<div class="context">${esc(title)} ${!match.result?buttons("resume","继续这局",match.id,"text"):""}
  ${match.can_continue?buttons("continue","继续下一副",match.id,"text"):""}
  ${catalog.mode==="full"?buttons("page","练一道题","learn","text"):""}
  ${match.component!==replay.analyzed_by?"　使用当前版本重新分析历史牌局":""}</div>${table(replay.position,true)}`;
}
function listMatches() {
  dialog("我的牌局", history.map(x=>`<article><b>${esc(new Date(x.updated/1e6).toLocaleString("zh-CN"))}　${profile(x.profile)}</b>
    <p>${x.result ? esc(x.result.summary) + "　得分 "+ signed(x.result.scores[x.seat]) : "进行中"}</p>
    <div class="row">${!x.result?buttons("resume","继续这局",x.id,"primary"):""}${buttons("replay","复盘",x.id,"quiet")}</div></article>`).join("") || "<p>暂无对局</p>");
}
function newGame() {
  dialog("开始新对局",`<p>${esc(game.description)}</p><label>陪练策略 ${select("profile",game.profiles,match.profile,profile)}</label>
    <label>我的座位 ${select("seat",Array.from({length:game.seats},(_,i)=>i),match.seat,n=>"座位 "+(n+1))}</label>
    <p>当前对局自动保存在复盘记录中。</p>${buttons("start","发牌","","primary wide")}`);
}
function lessonKey() { return key("lesson."+goal); }
async function loadPractice() {
  bank=await api("lessons",{objective:goal});
  const saved=local(lessonKey(),"");
  lesson=bank.lessons.find(q=>q.id===saved) || bank.lessons.find(q=>!bank.progress[q.id]) || bank.lessons[0];
  feedback=null;
}
function practice() {
  const p=bank.progress[lesson.id], progress=Object.values(bank.progress);
  const total=bank.lessons.length, n=bank.lessons.indexOf(lesson);
  const wrong=bank.lessons.filter(q=>bank.progress[q.id]?.correct===false);
  const mine=feedback?.choice;
  const record=Array.isArray(lesson.history) ? lesson.history.map(a=>a.label||a).join(" → ") : lesson.history;
  return `<div class="layout">
    <section class="workbook">
      <div class="meta">${esc(game.name)}　·　第 ${n+1} / ${total} 题</div>
      <h1>${esc(lesson.title)}</h1><p>${esc(lesson.question)}</p>
      ${lesson.hand?.length ? `<div class="tray">${cards(lesson.hand)}</div>` : ""}
      ${record?`<details><summary>查看公开历史</summary><p>${esc(record)}</p></details>`:""}
      <div class="options">${lesson.options.map((a,i)=>buttons("answer",esc(a),i,
         "choice" + (feedback?.best_indices.includes(i)?" correct":mine===i?" incorrect":"") + (chosen===i?" selected":""),
         feedback?"disabled":'aria-pressed="'+(chosen===i)+'"')).join("")}</div>
      ${feedback?`<div class="feedback"><h2>${feedback.correct?"判断正确":"还有更好的选择"}</h2>
        <p>你选了 ${esc(lesson.options[mine])}。${feedback.regret!=null?"本题目标损失 "+Number(feedback.regret.toFixed(4))+"。":""}</p>
        <p>${esc(feedback.explanation)}</p></div><div class="row">${buttons("again","重新作答","","quiet")}
        ${buttons("next",n+1<total?"下一题":"回到第一题","","primary")}</div>`:
        `<textarea id="reason" rows="2" maxlength="500" aria-label="选择的理由" placeholder="你为什么这样出？记录一下判断依据（选填）"></textarea>
        ${buttons("grade","提交并看讲解","","primary","disabled")}`}
    </section>
    <aside><div class="guide">${teacher("先选出法，再对照讲解。试着改变一个条件，看看你的选择是否会变。")}
    <h3>练习进度</h3><progress max="${total}" value="${progress.length}"></progress>
    <p>已练 ${progress.length} / ${total} 题　最近一次答对 ${progress.filter(a=>a.correct).length} 题</p>
    ${wrong.length?buttons("lesson","重练错题 · "+wrong.length,wrong[0].id,"quiet"):""}
    ${p ? `<article>这道题练过 ${p.attempts} 次<p>上次选择了 ${esc(lesson.options[p.choice])}${p.reason?"。"+esc(p.reason):""}</p></article>`:""}
    </div></aside></div>`;
}
function study(id) {
  lesson=bank.lessons.find(q=>q.id===id);
  save(lessonKey(),lesson.id);
  feedback=null;
  chosen=-1;
  render();
  window.scrollTo(0,0);
}
function syllabus() {
  dialog("选择练习",`<div class="choices">${bank.lessons.map(q=>{
    const p=bank.progress[q.id];
    return buttons("lesson",esc(q.title) + (p ? (p.correct?"　✓ 答对":"　待重练"):""),q.id,"choice");
  }).join("")}</div>`);
}
async function init() {
  catalog=await api("catalog");
  $("arena").hidden=!catalog.proxy;
  const requested=new URL(window.location.href).searchParams.get("game");
  const linked=catalog.games.find(g=>g.id===requested);
  const id=linked?.id || local("game",catalog.games[0].id);
  const pref=linked ? "play" : local("page","play");
  const page=catalog.mode==="academy"?"learn":catalog.mode==="engine" && pref==="learn"?"play":pref;
  await openPage(page,id);
}
async function handle(cmd,v) {
  const i=Number(v);
  if (modal.open && !["smoke","start","use"].includes(cmd)) modal.close();
  switch(cmd) {
    case "retry": return init();
    case "status": return engineStatus();
    case "smoke": {
      $("check").textContent="检测中…";
      const result=await api("smoke");
      $("check").textContent=Object.keys(result.games).map(k=>catalog.games.find(g=>g.id===k).name+" ✓").join("　");
      break;
    }
    case "game": return openPage(page,v);
    case "page": return openPage(v);
    case "new": return newGame();
    case "continue":
      return openPage("play",game.id,{id:(await api("start",{previous:v})).id});
    case "start":
      match=await api("start",{profile:$("profile").value,seat:Number($("seat").value)});
      modal.close(); resetSelection(); render(); break;
    case "card": return pick(i);
    case "legal": return legalActions();
    case "clear": picked=[];chosen=-1;refreshHand();legalActions();break;
    case "use": return use(i);
    case "play":
      match=await api("play",{...pos(),index:i});
      resetSelection();render();break;
    case "hint":
      hint=await api("analyze",{...pos(),objective:goal,index:chosen<0?null:chosen});
      render();
      if (window.innerWidth<880) document.querySelector(".analysis").scrollIntoView({block:"nearest"});
      break;
    case "step": await reviewStep(i);render();break;
    case "matches": return listMatches();
    case "resume": return openPage("play",game.id,{id:v});
    case "replay": return openPage("review",game.id,{id:v});
    case "lessons": return syllabus();
    case "lesson": return study(v);
    case "answer":
      chosen=i;
      document.querySelectorAll("[data-action=answer]").forEach(b=>{
        b.classList.toggle("selected",Number(b.dataset.val)===i);
        b.setAttribute("aria-pressed",String(Number(b.dataset.val)===i));
      });
      document.querySelector("[data-action=grade]").disabled=false;
      break;
    case "grade": {
      const reason=$("reason").value.trim();
      const response=await api("grade",{lesson:lesson.id,index:chosen,objective:goal,reason});
      feedback={...response,choice:chosen};
      const old = bank.progress[lesson.id];
      bank.progress[lesson.id]={reason,choice:chosen,correct:feedback.correct,attempts:(old?.attempts||0)+1};
      const next=bank.lessons[bank.lessons.indexOf(lesson)+1];
      if (next) save(lessonKey(),next.id);
      render();
      document.querySelector(".feedback").scrollIntoView({block:"nearest"});
      break;
    }
    case "again":return study(lesson.id);
    case "next":return study(bank.lessons[(bank.lessons.indexOf(lesson)+1)%bank.lessons.length].id);
  }
}
document.addEventListener("click",e=>{
  const btn = e.target.closest("button[data-action]");
  if (btn) run(()=>handle(btn.dataset.action,btn.dataset.val));
});
document.addEventListener("change",e=>run(async()=>{
  if (e.target.id==="step") return handle("step",e.target.value);
  if (e.target.id!=="goal") return;
  goal=e.target.value;
  save(key(page+".goal"),goal);
  if (page==="review" && replay) await reviewStep(match.decisions.findIndex(d=>d.step===replay.position.revision));
  if (page==="learn") {
    save(lessonKey(),lesson.id);
    resetSelection();await loadPractice();
  }
  if (page==="play" && hint) return handle("hint","");
  render();
}));
run(init);
