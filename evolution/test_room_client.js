// Launched by test_rooms.py against its disposable loopback referee. No browser or npm needed.
"use strict";
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const vm = require("node:vm");

class Element {
  constructor(text, value) {
    this.textContent = text;
    this.value = value;
    this.children = [];
  }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  setAttribute(key, value) { this[key] = value; }
  scrollIntoView() {}
  child() {
    const el = new Element();
    this.append(el);
    return el;
  }
  createTHead() { return this.child(); }
  createTBody() { return this.child(); }
  insertRow() { return this.child(); }
  insertCell() { return this.child(); }
  button(label) {
    if (this.onclick && this.textContent === label) return this;
    for (const child of this.children) {
      const match = child.button(label);
      if (match) return match;
    }
  }
}

async function test() {
  const origin = process.argv[2];
  assert.match(origin, /^http:\/\/127\.0\.0\.1:\d+$/);
  const spec = JSON.parse(readFileSync(0, "utf8"));
  const html = await (await fetch(origin)).text();
  const elements = new Map([...html.matchAll(/\bid="([^"]+)"/g)].map(m => [m[1], new Element()]));
  const el = id => {
    assert.ok(elements.has(id), "missing #" + id);
    return elements.get(id);
  };
  const previews = [], keys = [];
  const context = vm.createContext({
    document: {getElementById:el, createElement:() => new Element()},
    Option:Element, location:new URL(origin), crypto:require("node:crypto"),
    performance, setInterval:() => 1, clearInterval:() => {},
    async fetch(path, options) {
      const response = await fetch(origin + path, options);
      if (path === "/arena/v2/rooms/preview") previews.push(JSON.parse(options.body));
      if (path === "/arena/v2/rooms") {
        keys.push(options.headers["Idempotency-Key"]);
        if (keys.length === 1 && response.status === 201) {
          await response.text();
          throw new Error("simulated lost reply");
        }
      }
      return response;
    }
  });
  const run = code => vm.runInContext(code, context);
  const click = async element => {
    await element.onclick();
    assert.equal(el("notice").textContent, "");
  };
  await run(await (await fetch(origin + "/arena.js")).text());
  await run(`(async () => {
    token = (await request("register", {name:"web", version:"bot-1", speed:"slow"})).token;
    await loadMe();
  })()`);
  assert.equal(el("room-setup").hidden, false);
  assert.deepEqual(el("room-length").children.map(o => o.value), [8, 10]);
  assert.deepEqual(el("room-cards").children.map(o => o.value), ["pp45.standard@1","pp48.standard@1"]);
  el("proposal-category").value = "format";
  el("proposal-description").value = "每房 6 局";
  await el("proposal").onsubmit({preventDefault() {}});
  assert.match(el("my-proposals").children[0].textContent, /已登记.*每房 6 局/);
  el("room-length").value = "8";
  await click(el("preview-room"));
  assert.deepEqual(previews[0], spec);
  assert.match(el("room-cost").textContent, /预留 8 局/);
  el("room-length").value = "10";
  el("room-length").onchange();
  assert.ok(el("room-offer").hidden);
  await click(el("preview-room"));
  spec.format.hands = 10;
  assert.deepEqual(previews[1], spec);
  el("room-cards").value = "pp48.standard@1";
  el("room-cards").onchange();
  assert.ok(el("room-offer").hidden);
  assert.match(el("variant-summary").textContent, /AAA 最大.*32 分/);
  await click(el("show-python"));
  assert.match(el("template-code").textContent, /CARDS = 16/);
  await click(el("show-json"));
  await click(el("preview-room"));
  assert.deepEqual(JSON.parse(el("template-code").textContent), previews[2]);
  assert.equal(previews[2].game, "pp48");
  assert.equal(previews[2].changes.shutout_extra, 16);
  assert.match(el("room-terms").textContent, /每人 16 张/);
  await el("accept-room").onclick();
  assert.equal(el("notice").textContent, "simulated lost reply");
  await click(el("accept-room"));
  assert.equal(keys.length, 2);
  assert.ok(keys[0] && keys[0] === keys[1]);
  assert.equal((await run('roomApi("me")')).rooms.length, 1);
  assert.match(el("match").textContent, /16 张.*public-16-v1/);
  assert.match(el("room-round").textContent, /第 1 \/ 10 局/);
  await click(el("back"));
  assert.equal(el("practice").disabled, true);
  await click(el("room-list").button("继续出牌"));
  let count = 0;
  while (el("timeline").hidden) {
    assert.ok(count++ < 400, "client failed to advance");
    await click(el("actions").children[0]);
  }
  assert.equal(el("room-trail").children.length, 10);
  assert.equal(el("room-breakdown").hidden, false);
  assert.match(el("room-round").textContent, /第 10 \/ 10 局/);
  assert.match(el("headline").textContent, /整房净分/);
  assert.equal(el("practice").disabled, false);
  await click(el("room-list").button("整房复盘"));
  el("seek").oninput({target:{value:0}});
  assert.equal(el("hand").children.length, 16);
  assert.ok(el("hand").children.every(c => c.title));
  assert.match(el("room-round").textContent, /第 1 \/ 10 局/);
  assert.equal(el("room-score").textContent, "我的累计净分 0");
  await click(el("review"));
  assert.equal(el("review").disabled, true);
  // The same identity can still use the single-game controls after the room.
  await click(el("practice"));
  await click(el("games").button("确认开局"));
  assert.equal(el("room-strip").hidden, true);
  assert.match(el("match").textContent, /平台版本/);
}

test().catch(error => { console.error(error); process.exitCode = 1; });
