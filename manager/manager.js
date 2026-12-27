"use strict";
const $ = id => document.getElementById(id);
const secret = location.hash.slice(1) || sessionStorage.getItem("manage");
if (secret) sessionStorage.setItem("manage",secret);
history.replaceState(null,"","/");
const games = {pp45:"跑得快",guandan:"掼蛋",doudizhu:"斗地主"};
const statusText = {empty:"尚未部署",running:"服务运行中",installed:"已安装",stopped:"服务已停止",unhealthy:"自检未通过"};
const modes = {engine:"引擎",academy:"教学",full:"完整服务"};
const checks = [...document.querySelectorAll(".tools [value][type=checkbox]")];
const names = entries => entries.map(k=>games[k]).join("、");
let pending, initial=true, offlineKit=false;
function args(cmd) {
  return {cmd, games:checks.filter(c=>c.checked).map(c=>c.value),
          mode:$("mode").value, backend:$("backend").value,
          port:Number($("port").value), offline:$("offline").checked};
}
async function call(data) {
  const response = await fetch("/manage", {method:"POST",headers:{"Content-Type":"application/json","X-Manager":secret||""},
                               body:JSON.stringify(data)});
  return response.json();
}
function show(data) {
  if (data.offline_kit) {
    offlineKit=true;
    $("offline").checked=true;
    $("origin").textContent="离线安装包 · 仅使用本机已有资源";
  }
  if (!data.status) return;
  const running = data.status==="running";
  $("state").textContent = statusText[data.status] || data.status;
  $("release").textContent = data.games?.length ?
      [names(data.games),modes[data.mode],data.backend==="local"?"本机进程":"Docker Compose",String(data.release).slice(0,12)].join("　·　"):
      "选择要启用的游戏和服务内容";
  $("open").hidden = !running;
  if (running) $("open").href = "http://127.0.0.1:"+Number(data.port)+"/";
  if (initial && data.games?.length) {
    for(const check of checks) check.checked=data.games.includes(check.value);
    for(const key of ["port","mode","backend"]) $(key).value=data[key];
  }
  initial=false;
}
function report(data) {
  const group=$("report");
  group.replaceChildren();
  function line(title,text) {
    const row=document.createElement("div"), name=document.createElement("b"), info=document.createElement("span");
    name.textContent=title;
    info.textContent=text;
    row.append(name,info);
    group.append(row);
  }
  if (data.resources) {
    const r=data.resources;
    line("系统", [r.os,r.arch,r.cpu].filter(Boolean).join("　"));
    if (r.memory_mib) line("内存上限", (r.memory_mib/1024).toFixed(1)+" GiB");
    for (const gpu of r.nvidia||[]) line("检测到显卡",gpu.name+"，当前使用 CPU 推理");
    line("可用磁盘", Math.floor(r.disk_free_mib/1024)+" GiB");
    line("运行包", (data.bytes/1048576).toFixed(2)+" MiB（未含工具链及环境）");
    line("运行依赖", ["Python "+r.python,...data.dependencies].join("、"));
  } else if (data.ok && data.files && data.components) {
    line("当前版本",data.release.slice(0,12));
    line("校验通过",data.files+" 个发布文件");
    for (const [key,value] of Object.entries(data.components)) line(games[key]||"公共服务",value.slice(0,12));
  } else if (data.status==="empty") {
    line("开始使用","勾选游戏后点击一键部署。完成自检后，可从上方进入服务。");
  } else if (data.games) {
    for (const key of data.games) {
      const test=data.status==="running" && data.smoke?.games?.[key], parts=[];
      if (test?.profiles) parts.push(test.profiles.length+" 种陪练策略");
      if (test?.lessons) parts.push(test.lessons+" 道练习");
      if (test?.ok) parts.push("自检通过");
      line(games[key],parts.join("　") || statusText[data.status]);
    }
    if (data.url && data.status==="running") line("访问地址",data.url);
    if (data.backup) line("升级备份","已保留数据库副本");
  }
  for (const [key,why] of Object.entries(data.failed||{})) line(games[key],why);
  $("details").open=!!data.error || "logs" in data;
}
async function run(data) {
  $("confirm").hidden=true;
  const cmd=data.cmd;
  const controls=document.querySelectorAll("button, select, input");
  controls.forEach(c=>c.disabled=true);
  $("notice").textContent=["up","rollback","update"].includes(cmd) ?
    "正在准备版本并检测服务。首次编译可能需要几分钟…" : "正在执行…";
  try {
    const result=await call(data);
    show(result);
    report(result);
    $("notice").textContent = result.failed && Object.keys(result.failed).length ?
       "部分游戏未通过检查，请查看详情。" : result.ok ?
         document.querySelector('[data-cmd="'+cmd+'"]').textContent+"完成" : result.error || "未能完成操作";
    $("output").textContent = result.logs ?? JSON.stringify(result.resources||result,null,2);
    if (cmd!=="status" && !result.status) show(await call({cmd:"status"}));
  } catch(e) {
    $("notice").textContent = "无法连接管理进程，请重新打开本机管理入口。";
  } finally {
    controls.forEach(c=>c.disabled=false);
    if (offlineKit) $("offline").disabled=true;
  }
}
for(const btn of document.querySelectorAll("[data-cmd]")){
  btn.onclick=()=>{
    const next=args(btn.dataset.cmd);
    if(["down","rollback","update"].includes(next.cmd)){
      pending=next;
      $("question").textContent=btn.textContent+"（"+(next.cmd==="down"?"当前服务":names(next.games))+"），会短暂中断连接。";
      $("confirm").hidden=false;
    } else run(next);
  };
}
$("cancel").onclick=()=>{ $("confirm").hidden=true; };
$("yes").onclick=()=>run(pending);
run({cmd:"status"});
