"""Read-only research feeds with game-specific archives and fixed local hypotheses."""

import argparse
import hashlib
import json
import re
import sqlite3
import time
import xml.etree.ElementTree as ET
from contextlib import closing
from datetime import datetime
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

if __package__:
    from . import ddz_radar, gd_radar
else:  # Also preserve direct invocation of this script.
    import ddz_radar, gd_radar


_SPECIALISTS = {"guandan": gd_radar, "doudizhu": ddz_radar}
_PAO = "esrrhs/PerfectPaoCPP"
_VRPO = "AtaraxosAI/doudizhu"
_SEEDS = (
    ("PerfectPaoCPP", f"https://github.com/{_PAO}",
     "1154fdd6790be61d50f3c3f8e32443d2faf643eb", "MIT",
     "上游用根节点网络先验引导搜索，以过牌约束筛选暗牌，有限次采样不能保证相容。",
     ("posterior", "search")),
    ("Policy Distillation", "https://arxiv.org/abs/1511.06295", "v1", "unknown",
     "作者用教师策略监督学生，考察策略压缩与多任务迁移。", ("distill",)),
    ("The Predictive–Optimization Gap in GuanDan Self-Play",
     "https://arxiv.org/abs/2610.29411", "v1", "unknown",
     "作者报告一个检查点有优势，五组重新训练均未得到正增益。", ("guard",)),
    ("A Lesson Is a Hypothesis", "https://arxiv.org/abs/2612.36782", "v1", "unknown",
     "作者用反事实重演诊断错误，并与屏蔽诊断的等预算改写比较。PP45 先试历史推断。",
     ("posterior",)),
    ("GAE Falls Short in Imperfect-Information Self-Play Reinforcement Learning",
     "https://arxiv.org/abs/2605.19235", "v2", "unknown",
     "作者报告用 Expected SARSA(λ) 减少斗地主训练中的动作采样噪声。", ("none",)),
    ("VRPO · DouDizhu", f"https://github.com/{_VRPO}",
     "acdcf199cf422e2b683cb22142b8e7cb33b14460", "MIT",
     "可见集中式 Q 评价网络，尚未核对与全部论文配置的一致性。", ("none",)),
)

# Untrusted text can match an existing hypothesis, never define one or supply parameters.
_TRIALS = {
    "posterior": ("对方剩 2–3 张时，按公开历史校准相容暗牌概率，保留部分原抽样分布。",
                  "仅打乱历史特征，固定相容集合、搜索与续打", "校准误差未降低，或整局净分没有改善"),
    "search": ("对方剩 2–3 张时，原候选共用首批样本，余下预算集中给预估得分最高的两个动作。",
               "固定暗牌权重，分别按等样本和等时限比较原分配", "仅延长时限才能提高净分"),
    "distill": ("用内部 Specialist 教师对相容暗牌的软标签监督学生，只用本座可见特征。",
                "等训练量关闭软标签，另保留未补训快照，计入标注成本", "含教师成本后无等预算增量"),
    "guard": ("证据不足时保留原策略的合法动作，验证是否能减少改选损失。",
              "同一批改选机会关闭保护，复查独立训练种子", "最差对阵仍退化或整体净分受损"),
    "none": ("仅供研究，暂不生成候选。", "先建立可比的本地基线", "缺少受支持的单项机制"),
}
_MATCH = {
    "posterior": r"posterior|opponent (model|strategy estimation)|belief (model|state|update)|暗牌|过牌|后验",
    "search": r"\bmcts\b|monte carlo tree|search budget|adaptive search|tree search|搜索分配|蒙特卡洛",
    "distill": r"distillation|distill(ed|ing)? polic|teacher.student|蒸馏",
    "guard": r"forgetting|policy constraint|policy regulari[zs]|regression guard|防退化|策略约束",
}
_GAME = r"\b(game[s]?|poker|pp45|card[s]?)\b|paodekuai|perfectpao|kuapao|guandan|doudizhu|跑得快|掼蛋|斗地主|棋牌"
_TARGET = "PP45（qsai2_pp45_v1）双人 45 张，每人 15 张，另 15 张局外，有效炸弹 10 分。"
# GitHub can return a repository named "-". Still exclude leading dots and path segments.
_REPO = r"([A-Za-z0-9_-]+/[A-Za-z0-9_-][A-Za-z0-9_.-]*)"
_SHA = r"[a-fA-F0-9]{40}"
_ARXIV = r"(\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(v[1-9]\d*)?"
_DOI = r"10\.\d{4,9}/[-_.()A-Za-z0-9/:]+"
_MAX_BYTES = 1_500_000


def _text(value, limit=600):
    if not isinstance(value, str):
        raise ValueError("expected text")
    text = " ".join(value.split())[:limit]
    text.encode("utf-8")  # Reject unpaired surrogates before writing SQLite or CLI output.
    return text


def _record(title, url, version, claim, *, origin, code="unknown", weights="unknown",
            doi="", knobs=()):
    """Canonical family + revision. No supplied identifier, URL or license grants access."""
    title, claim = _text(title, 200), _text(claim)
    url, version, doi = _text(url, 512), _text(version, 100), _text(doi, 256).lower()
    if not title or not claim or (doi and not re.fullmatch(_DOI, doi)):
        raise ValueError("invalid metadata")
    paper = re.fullmatch(r"(?:https?://arxiv\.org/abs/|https://doi\.org/10\.48550/(?i:arxiv)\.)" + _ARXIV, url)
    repo = re.fullmatch(r"https://github\.com/" + _REPO + rf"(?:/commit/({_SHA}))?/?", url)
    if paper:
        number, rev = paper.groups()
        version = version or rev
        if not version or not re.fullmatch(r"v[1-9]\d*", version) or (rev and rev != version):
            raise ValueError("invalid arXiv version")
        family, url = "arxiv:" + number, "https://arxiv.org/abs/" + number + version
    elif repo and not doi:
        name, sha = repo.groups()
        version = version or sha
        url = "https://github.com/" + name
        family = "github:" + name.lower()
        if version and re.fullmatch(_SHA, version):
            if sha and sha.lower() != version.lower():
                raise ValueError("conflicting SHA")
            version = version.lower()
            url += "/commit/" + version
        elif origin not in ("github.search", "github.releases"):
            raise ValueError("a commit is required")
    elif url.startswith("https://doi.org/") and version:
        identifier = url.removeprefix("https://doi.org/").lower()
        if not re.fullmatch(_DOI, identifier) or (doi and doi != identifier):
            raise ValueError("invalid DOI")
        doi = identifier
        family, url = "doi:" + doi, "https://doi.org/" + doi
    else:
        raise ValueError("unknown source")
    return dict(family=family, version=version, title=title, url=url, claim=claim, origin=origin,
                code_license=_text(code, 64) or "unknown", weight_license=_text(weights, 64) or "unknown",
                doi=doi, knobs=knobs)


def _rule_gap(family, text):
    if family == "github:" + _PAO.lower() or re.search(r"48\s*[- ]?(?:张|cards?)|三人.{0,6}16\s*张", text):
        return "三人 48 张、每人 16 张的假设不适用于本地，不能照搬暗牌分布、动作或结算。" + _TARGET
    if "guandan" in text or "掼蛋" in text:
        return "掼蛋涉及搭档与升级，单副收益不能代表整场。" + _TARGET
    if "doudizhu" in text or "斗地主" in text:
        return "斗地主涉及竞叫和三人角色，集中式评价不能进入选手推理。" + _TARGET
    return "须重新核对合法动作、信息集与计分，只用本座可见信息。" + _TARGET


def _experiments(record, game="pp45"):
    record = record.copy()
    knobs = record.pop("knobs")
    text = (record["title"] + " " + record["claim"]).lower()
    specialist = _SPECIALISTS.get(game)
    if specialist:
        knobs = knobs or specialist.match(text)
    elif not knobs and re.search(_GAME, text):
        knobs = [k for k, pattern in _MATCH.items() if re.search(pattern, text)]
    for knob in knobs or ["none"]:
        family, version = record["family"], record["version"]
        reasons = []
        if knob == "none":
            reasons.append("未匹配一期允许的算子，禁止自动扩充搜索空间")
        if family.startswith("github:"):
            if not re.fullmatch(_SHA, version):
                reasons.append("仅有发现或发布记录，未锁定源码提交")
            if record["code_license"] not in {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC"}:
                reasons.append("代码许可未知或未复核")
            elif specialist and record["origin"] != "seed":
                reasons.append("未独立核实该提交的许可条款")
        assets = "权重许可未知，隔离外部资产" if record["weight_license"] == "unknown" else "外部资产及训练来源未经独立复核"
        key = f"{family}@{version}:{knob}"
        if specialist:
            key = f"{specialist.RULES}:{key}"
        card = dict(record, id=hashlib.sha256(key.encode()).hexdigest()[:24], knob=knob,
                    eligible=not reasons, rejection="，".join(reasons), external_assets_allowed=False,
                    asset_rejection=assets,
                    basis="本地文献清单" if record["origin"] == "seed" else "标题及简介关键词，未经复现",
                    evidence="已收录，机制假设待本地验证")
        if specialist:
            card.update(specialist.hypothesis(record, knob, text))
            yield card
            continue
        mechanism, control, falsifier = _TRIALS[knob]
        yield dict(card, rule_gap=_rule_gap(family, text),
                   mechanism=mechanism, controls=["冻结父版", "屏蔽建议的同预算改写", control],
                   falsifier=falsifier, budget="建议先用 32 副开发牌同牌换座，外部费用 0，实际服从调度预算",
                   stop="非法、越权或超预算即停，无有效样本回退父版。分别复核净分、胜率和最差对阵。")


def _imported(row):
    valid = {"title", "url", "version", "claim", "code_license", "weight_license", "doi"}
    if not isinstance(row, dict) or row.keys() - valid:
        raise ValueError("unexpected input fields")
    return _record(row["title"], row["url"], row.get("version", ""), row["claim"], origin="local",
                   code=row.get("code_license", "unknown"), weights=row.get("weight_license", "unknown"),
                   doi=row.get("doi", ""))


_PAPERS = (
    'ti:"imperfect information" OR ti:"GuanDan" OR ti:"DouDizhu" OR ti:"掼蛋" OR ti:"跑得快" '
    'OR ti:"斗地主" OR ti:"counterfactual search" OR ti:"league training" OR ti:"card games" '
    'OR ((ti:"policy distillation" OR ti:"opponent modeling" OR ti:"opponent modelling" '
    'OR ti:"program evolution") AND abs:game)'
)
_SORT = {"arxiv.new": "submittedDate", "arxiv.revised": "lastUpdatedDate"}
_FEEDS = (*_SORT, "github.search", "github.commits", "github.tags", "github.releases")
_SEARCH = "跑得快 OR paodekuai OR perfectpao OR kuapao in:name,description archived:false fork:false"
_PAGE = 25


def _url(feed, page, game="pp45"):
    specialist = _SPECIALISTS.get(game)
    if feed in _SORT:
        return "https://export.arxiv.org/api/query?" + urlencode(dict(
            search_query=specialist.PAPERS if specialist else _PAPERS, sortBy=_SORT[feed], sortOrder="descending",
            start=page * _PAGE, max_results=_PAGE))
    params = dict(page=page + 1, per_page=_PAGE)
    if feed == "github.search":
        path = "search/repositories"
        params.update(q=specialist.SEARCH if specialist else _SEARCH, sort="updated", order="desc")
    else:
        repo = specialist.PROJECTS[feed] if specialist else _PAO
        path = f"repos/{repo}/{feed.split('.')[1]}"
        if feed == "github.commits":
            params["path"] = "src/pdk/pimc_ai.cpp"
    return "https://api.github.com/" + path + "?" + urlencode(params)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _download(url):
    request = Request(url, headers={"User-Agent": "PlayLemma-research-radar/1.0 (read-only metadata)"})
    with build_opener(_NoRedirect()).open(request, timeout=12) as response:
        return _bounded(response), response.headers


def _bounded(stream):
    data = stream.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError("oversize metadata")
    return data


def _date(value):
    date = datetime.fromisoformat(value)
    if date.tzinfo is None:
        raise ValueError("UTC offset required")
    return int(date.timestamp())


def _papers(feed, data):
    # The API also returns a status-200 Atom entry for some invalid queries.
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data or b"\x00" in data:
        raise ValueError("unexpected XML declaration")
    root = ET.fromstring(data)
    if root.tag != "{http://www.w3.org/2005/Atom}feed":
        raise ValueError("expected Atom feed")
    entries = root.findall("{*}entry")
    total = int(root.findtext("{*}totalResults", "-1"))
    if not entries and total != 0:
        raise ValueError("incomplete Atom feed")
    rows, dates = [], []
    for entry in entries:
        stamp = entry.findtext("{*}published" if feed == "arxiv.new" else "{*}updated")
        dates.append(_date(stamp))
        row = _record(entry.findtext("{*}title"), entry.findtext("{*}id"), "",
                      entry.findtext("{*}summary"), origin=feed, doi=entry.findtext("{*}doi", ""))
        if not row["family"].startswith("arxiv:"):
            raise ValueError("unexpected paper identifier")
        row.update(published=entry.findtext("{*}published"), updated=entry.findtext("{*}updated"))
        rows.append(row)
    return rows, dates


def _projects(feed, data, game="pp45"):
    items = json.loads(data)
    specialist = _SPECIALISTS.get(game)
    kind = feed.split(".")[1]
    if feed == "github.search":
        if items.get("incomplete_results"):
            raise ValueError("incomplete repository search")
        items = items["items"]
        topic = specialist.TOPIC if specialist else "跑得快|paodekuai|perfectpao|kuapao"
        model = r"\bai\b|模型|kuapao|douzero|perfectpao|神经|学习|mcts|训练|[._-]ai"
        if game == "doudizhu":
            model += r"|hyperdou|reinforcement|self.play|ppo"
        elif game == "guandan":
            model += r"|danzero|danlm|guanzero|cardks|danks|reinforcement|self.play"
    else:
        repo = specialist.PROJECTS[feed] if specialist else _PAO
        url = "https://github.com/" + repo
    if not isinstance(items, list):
        raise ValueError("expected metadata list")
    rows, dates = [], []
    for item in items:
        if feed == "github.search":
            name, stamp = item["full_name"], item["pushed_at"]
            dates.append(_date(stamp))
            claim = _text(item.get("description") or "仓库未提供简介，模型和训练来源待核。")
            if not re.search(topic, (name + " " + claim).lower()):
                continue
            if not re.fullmatch(_REPO, name):
                raise ValueError("unexpected repository name")
            code = (item.get("license") or {}).get("spdx_id") or "unknown"
            row = _record(name, "https://github.com/" + name, "pushed:" + stamp, claim,
                          origin=feed, code=code)
            row["model_candidate"] = bool(re.search(model, (name + " " + claim).lower()))
        elif kind == "commits":
            stamp = item["commit"]["committer"]["date"]
            dates.append(_date(stamp))
            row = _record(repo if specialist else repo + " · pimc_ai.cpp", url, item["sha"],
                          item["commit"]["message"] or "关键文件变更，未提供提交说明。",
                          origin="github.commits")
        elif kind == "tags":
            row = _record(repo, url, item["commit"]["sha"], "标签 " + _text(item["name"]), origin="github.tags")
        else:
            stamp = item["published_at"] or item["created_at"]
            dates.append(_date(stamp))
            version = f"release:{int(item['id'])}:" + item["updated_at"]
            row = _record(repo + " · " + _text(item["tag_name"]), url, version,
                          item.get("name") or item["tag_name"], origin="github.releases")
            row["url"] = url + "/releases/tag/" + quote(_text(item["tag_name"]), safe="")
        if kind != "tags":
            row["updated"] = stamp
        rows.append(row)
    return rows, dates


def _state(db, name):
    row = db.execute("SELECT payload FROM state WHERE name=?", (name,)).fetchone()
    return json.loads(row[0]) if row else {}


def _save(db, name, state):
    db.execute("INSERT OR REPLACE INTO state VALUES (?,?)", (name, json.dumps(state)))


def _archive(db, rows, game="pp45"):
    count = 0
    for row in rows:
        family, version, doi = row["family"], row["version"], row["doi"]
        if doi and db.execute("SELECT 1 FROM records WHERE doi=? AND version=?", (doi, version)).fetchone():
            continue
        payload = json.dumps(list(_experiments(row, game)), ensure_ascii=False)
        count += db.execute("INSERT OR IGNORE INTO records VALUES (?,?,?,?)",
                            (family, version, doi, payload)).rowcount
    return count


def _retry_at(headers, now):
    after = headers.get("Retry-After", "")
    if after.isdecimal():
        return now + int(after)
    if after:
        try:
            return int(parsedate_to_datetime(after).timestamp())
        except (ValueError, TypeError, OverflowError):
            pass
    reset = headers.get("X-RateLimit-Reset", "")
    if headers.get("X-RateLimit-Remaining") == "0" and reset.isdecimal():
        return int(reset)
    return 0


_INPUT_ERRORS = (ValueError, LookupError, TypeError, AttributeError, OverflowError, RecursionError)


def _poll(db, feed, game="pp45"):
    """One page per feed per invocation. Commit page and continuation together."""
    host = feed.split(".")[0]
    with db:
        db.execute("BEGIN IMMEDIATE")
        state, pace = _state(db, feed), _state(db, host)
        now = int(time.time())
        due = max(state.get("next", 0), pace.get("blocked_until", 0), pace.get("busy_until", 0))
        if due > now:
            return dict(state, status="deferred", next=due, added=0)
        # A short lease also lets an interrupted collector resume after timeout.
        start = max(time.time(), pace.get("slot", 0))
        slot = start + (3.2 if host == "arxiv" else 1.1)
        _save(db, host, {"slot": slot, "busy_until": now + 60})
        _save(db, feed, dict(state, next=now + 60))
    time.sleep(max(0, start - time.time()))
    page = state.get("page", 0)
    retry, error = 0, ""
    try:
        data, headers = _download(_url(feed, page, game))
        retry = _retry_at(headers, int(time.time()))
        rows, dates = _papers(feed, data) if host == "arxiv" else _projects(feed, data, game)
    except HTTPError as exc:
        with exc:
            error = f"HTTP {exc.code}"
            retry = _retry_at(exc.headers or {}, int(time.time()))
            if exc.code in (403, 429):
                retry = max(retry, int(time.time()) + 60)
    except (OSError, HTTPException, ET.ParseError, *_INPUT_ERRORS) as exc:
        error = type(exc).__name__
    now = int(time.time())
    with db:
        _save(db, host, dict(slot=slot, blocked_until=retry))
        if error:
            failures = state.get("failures", 0) + 1
            state.update(status="failed", error=error, failures=failures,
                         next=max(retry, now + min(3600, 60 * 2 ** min(failures - 1, 6))))
            added = 0
        else:
            added = _archive(db, rows, game)
            last = state.get("watermark", 0)
            started = state.get("started", now)
            if last and len(dates) == _PAGE and min(dates) > last - 2 * 86400:
                state = dict(status="pending", page=page + 1, started=started, watermark=last, next=now)
            else:
                state = dict(status="ok", watermark=started, next=started + 23 * 3600)
        _save(db, feed, state)
    return dict(state, added=added)


def _directory(home, game):
    if game == "pp45":
        return home / "radar"
    if game in _SPECIALISTS:
        return home / "radar" / game
    raise ValueError("unsupported radar game")


def cards(home: Path, *, game: str = "pp45") -> list[dict]:
    """Read only this home's archived metadata. No seed insertion, import or network I/O."""
    path = _directory(home, game) / "archive.sqlite3"
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT payload FROM records ORDER BY rowid")
        return [card for (payload,) in rows for card in json.loads(payload)]


def scan(home: Path, *, online: bool = False, game: str = "pp45") -> dict:
    directory = _directory(home, game)
    specialist = _SPECIALISTS.get(game)
    inbox = directory / "inbox"
    inbox.mkdir(exist_ok=True, parents=True)
    feeds, errors = {}, []
    with closing(sqlite3.connect(directory / "archive.sqlite3")) as db:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS records (family, version, doi, payload, PRIMARY KEY(family,version))")
            db.execute("CREATE INDEX IF NOT EXISTS paper_versions ON records(doi,version)")
            db.execute("CREATE TABLE IF NOT EXISTS state (name PRIMARY KEY, payload)")
            seeds = (_record(t, u, v, c, origin="seed", code=license_id, knobs=knobs)
                     for t, u, v, license_id, c, knobs in (specialist.SEEDS if specialist else _SEEDS))
            added = _archive(db, seeds, game)
            for path in sorted(inbox.glob("*.json")):
                try:
                    if path.is_symlink() or not path.is_file():
                        raise ValueError("regular file required")
                    with path.open("rb") as stream:
                        data = json.loads(_bounded(stream))
                except (OSError, *_INPUT_ERRORS) as exc:
                    errors.append(f"{path.name}: {type(exc).__name__}")
                    continue
                for n, entry in enumerate(data if isinstance(data, list) else [data], 1):
                    try:
                        added += _archive(db, [_imported(entry)], game)
                    except _INPUT_ERRORS as exc:
                        errors.append(f"{path.name} #{n}: {type(exc).__name__}")
        if online:
            for feed in ((*_SORT, "github.search", *specialist.PROJECTS) if specialist else _FEEDS):
                result = feeds[feed] = _poll(db, feed, game)
                added += result["added"]
                if result.get("error"):
                    errors.append(feed + ": " + result["error"])
        total = db.execute("SELECT count(*) FROM records").fetchone()[0]
    archive = cards(home, game=game)
    result = dict(online=online, added=added, total=total, eligible=sum(c["eligible"] for c in archive),
                  feeds=feeds, errors=errors, cards=archive)
    if specialist:
        result.update(game=game, rules=specialist.RULES, summary=specialist.summary(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--game", choices=("pp45", *_SPECIALISTS), default="pp45")
    args = parser.parse_args()
    print(json.dumps(scan(args.home, online=args.online, game=args.game), ensure_ascii=False, indent=2))
