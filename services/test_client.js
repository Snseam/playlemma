// Exercise the shipped script without a browser or external dependencies.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const code = fs.readFileSync(path.join(__dirname, "static/app.js"), "utf8");
const games = ["pp45", "guandan", "doudizhu"].map(id => ({
  id, name:id, objectives:["net"], profiles:["standard"], component:"local"
}));

async function load(href, storage, proxy=true, mode="full") {
  const nodes = {app:{}, nav:{}, arena:{hidden:true}, notice:{}, dialog:{showModal(){}}};
  const calls = [];
  const location = new URL(href);
  const context = vm.createContext({
    URL, clearTimeout, setTimeout:()=>{},
    window:{location, history:{replaceState(_state, _title, url){ location.href=url.href; }}},
    localStorage:{getItem:k=>storage.get(k), setItem:(k,v)=>storage.set(k,v)},
    document:{getElementById:id=>nodes[id], addEventListener(){},
              body:{setAttribute(){}, removeAttribute(){}}},
    async fetch(route, options) {
      const url = new URL(route, location);
      const game = options.body && JSON.parse(options.body).game;
      calls.push([url.pathname,game]);
      const data = {
        catalog:{games, proxy, mode, release:"local"},
        history:{matches:[]},
        start:{id:"match", seat:0, view:{hand:[], roles:[], history:[], counts:[], public_cards:[]}, actions:[]},
        lessons:{lessons:[{id:"q",options:["a","b"]}],progress:{}}
      }[url.pathname.split("/").at(-1)];
      return {ok:true, json:async()=>data};
    }
  });
  await vm.runInContext(code, context);
  assert.equal(nodes.notice.textContent, undefined);
  return {nodes, calls, location, handle:context.handle};
}

test("direct links select a table over saved preferences and stay in /play/", async () => {
  for (const id of ["guandan","doudizhu"]) {
    const storage = new Map([["pl.game","pp45"],["pl.page","learn"]]);
    const {nodes, calls, location, handle} = await load("https://192.0.2.10:8443/play/?game="+id, storage);
    assert.deepEqual(calls, [["/play/api/catalog",undefined],["/play/api/history",id],["/play/api/start",id]]);
    assert.equal(nodes.arena.hidden, false);
    assert.match(nodes.app.innerHTML, /src="\.\/prof\.svg"/);
    await handle("status");
    assert.doesNotMatch(nodes.dialog.innerHTML, /data-action="smoke"/);
    await handle("game","pp45");
    assert.equal(location.searchParams.get("game"), "pp45");
    const restored = await load(location.href, storage);
    assert.deepEqual(restored.calls.at(-1), ["/play/api/start","pp45"]);
    await restored.handle("page","learn");
    assert.equal(restored.location.searchParams.has("game"), false);
    assert.deepEqual((await load(restored.location.href, storage)).calls.at(-1), ["/play/api/lessons","pp45"]);
  }
});

test("local mode restores saved state and keeps the root URL and self-check", async () => {
  const href = "http://127.0.0.1:8765/";
  const storage = new Map([["pl.game","guandan"],["pl.page","learn"]]);
  const {nodes, calls, location, handle} = await load(href, storage, false);
  assert.equal(location.href, href);
  assert.equal(nodes.arena.hidden, true);
  assert.deepEqual(calls.at(-1), ["/api/lessons","guandan"]);
  await handle("status");
  assert.match(nodes.dialog.innerHTML, /data-action="smoke"/);
});

test("academy stays in practice and ignores an unrecognized game", async () => {
  const storage = new Map([["pl.game","doudizhu"]]);
  const href = "https://192.0.2.10:8443/play/?game=";
  for (const id of ["unknown","guandan"]) {
    const {calls} = await load(href+id, storage, true, "academy");
    assert.deepEqual(calls.at(-1), ["/play/api/lessons",id==="unknown"?"doudizhu":id]);
  }
});
