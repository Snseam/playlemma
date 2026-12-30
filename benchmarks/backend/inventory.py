"""Read-only policy census. Run python -B -m benchmarks.backend.inventory.

A unit is a named (game, version, decision configuration), not a checkpoint,
an opponent pairing, or a registry spelling. The catalogue declares dependencies
for inference. It neither loads players nor certifies backend compatibility.
"""

import ast
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PP = "projects/pp45/"
GD = "benchmarks/guandan/"
DD = "benchmarks/doudizhu/"
RULES = {"pp45": "qsai2_pp45_v1", "guandan": "GD108-v1", "doudizhu": "DDZ54-call-v1"}

# The paired release came after the 135-policy replay. The DDZ profiles reuse
# names, but their old implementations are now fallbacks when V9 is unavailable.
RELEASE_ROUTES = {
    "pp45": {"p3": "pp45/p3/default", "p8": "pp45/p8/default"},
    "guandan": {"omni": "guandan/v12/omni"},
    "doudizhu": {"standard": "doudizhu/v9/standard", "fast": "doudizhu/v9/fast"},
}

# External caches are deliberately outside the scan. These sources document
# the expected material, not evidence of local availability or usage rights.
EXTERNAL = {
    "Kuapao": PP + "challenge/model.py",
    "RunFast": PP + "runfast/agent.py",
    "AI7 code": GD + "frontier/external.py",
    "DanZero DMC": GD + "frontier/external.py",
    "DanLM": GD + "frontier/external.py",
    "DouZero WP": DD + "douzero_files.json",
    "DouZero ADP": DD + "douzero_files.json",
    "DouZero ResNet": DD + "residual.py",
    "HyperDou-Net v1.0": DD + "open_weights.py",
    "FPDou": DD + "open_weights.py",
    "PerfectDou": DD + "open_weights.py",
    "PerfectDou codec": DD + "perfect.py",
}


def policy(game, version, config, entry, names="", assets=(), external=(), review=None):
    return {
        "id": f"{game}/{version}/{config}",
        "game": game,
        "version": version,
        "config": config,
        "entrypoint": entry,
        "aliases": names.split(),
        "registries": [],
        "assets": list(assets),
        "external": list(external),
        "review": review,
        "backend": "untested",
    }


# Explicit calls in v12/screen.py and v12/dev.py. Reusing fit1/e6 against
# different opponents does not create another model.
DEVELOPMENT = {
    **{f"fit1-e{i}-pure": (f"fit1/e{i}.bin", "pure") for i in (1, 3, 6, 10)},
    **{f"r0-e5-{mode}": ("league/r0/e5.bin", mode) for mode in ("pure", "strict", "time")},
}

# Individual member hashes independently read from the locked release bundle.
V14_BUNDLE = "97a7082db12a9157eada543940b7d5c3537bc49009b2fa8567a57634a587d432"
V14_MEMBERS = {
    "learn/report.json": "153f60a5b33804cd3f6fb27bec58256a4774a143acc7aaec56c03cfa85d52a20",
    "heldtime.json": "35a3d0ba47920113b8272a40e72cd6a5e725e74df41776dad4e17834a275084a",
    "clock6.json": "56e70c8f25af7167d2a6549c1c90c40f1ea7c6d7daf1edfa07fbd959756d43db",
    "packedtime.json": "a651ff36a8a15ce0f83b36d860c87d3e2cb3f3bbf08ea733a3069ab3453bb925",
    "packed-check.json": "c9372d8e6c6ae5705fd5f9978a4d07b95f550b472f2abe3f09b07660cd714356",
}


def pp45():
    def add(version, config, entry, names="", files=(), external=(), review=None):
        return policy(
            "pp45",
            version,
            config,
            entry if entry.startswith(("engines/", "research/")) else PP + entry,
            names,
            [PP + f for f in files],
            external,
            review,
        )

    for name in (
        "style0",
        "style1",
        "v2max",
        "net1",
        "net2",
        "v3",
        "posterior",
        "v3fast",
        "v3uniform",
        "v4",
        "v4plain",
        "v4wide",
        "v4lite",
    ):
        files = []
        if name not in ("style0", "style1", "v2max"):
            files.append(
                "phase2_data/value_1.json" if name == "net1" else "phase2_data/value_2.json"
            )
            if name not in ("net1", "net2", "v3uniform"):
                files.append("phase2_data/opponent_model.json")
        yield add("phase2", name, "phase2/strategy.py:choose", name, files)
    for name in ("K0", "K8", "K48"):
        yield add("Kuapao", name, "challenge/match.py:pick", name, external=["Kuapao"])
    yield add("Kuapao", "pure", "v12/policy.py:make", "Kpure", external=["Kuapao"])
    yield add("Kuapao", "K8fast", "compact/speed.py:optimized", "K8fast", external=["Kuapao"])
    yield add("RunFast", "default", "runfast/agent.py:choose", "RF", external=["RunFast"])
    for version, file in (("v5", "student-8.bin"), ("v6", "v6-4.bin"), ("v7", "v6-4.bin")):
        entry = "challenge/agent.py:Agent" if version == "v7" else "challenge/student.py:Student"
        yield add(version, "default", entry, version.upper(), ["challenge_data/" + file])
    compact = ["compact_data/v8-6.bin", "compact_data/small-5.bin"]
    for n in (0, 8, 16, 20):
        yield add("v8", f"worlds-{n}", "compact/policy.py:decide", files=compact[:1])
    for mode in ("pure", "strict", "time"):
        yield add("v9", mode, "v10/policy.py:make", "V9" if mode == "time" else "", compact)
    for name in ("M-deep", "L-deep"):
        yield add(
            "v10",
            name,
            "v10/player.py:choose",
            name,
            ["v10_data/devspec2.json", f"v10_data/round2/{name}/weights.npz", compact[1]],
        )

    base = compact + ["v11_data/selected/player.json"]
    v11 = base + ["v11_data/selected/filter.npz"]
    yield add("v11", "selected", "v11/player.py:choose", "fast v11 V11", v11)
    yield add("v11", "strict-8", "v11/policy.py:make", files=compact)
    for mode in ("pure", "strict", "time"):
        yield add(
            "v11",
            f"v12-{mode}",
            "v12/policy.py:make",
            "V11" + mode,
            base if mode == "pure" else v11,
        )
        files = (base if mode == "pure" else v11) + [
            "v12_data/imit/e7.bin",
            f"v12_data/formal-{mode}/protocol.json",
        ]
        # search.make loads the protocol roller in both continuation modes.
        if mode != "pure":
            files.append("v12_data/roller/e11.bin")
        yield add(
            "v12",
            mode,
            "v12/player.py:choose",
            mode + " V12" + mode,
            files,
            review="Confirm root and continuation against the restored formal protocol.",
        )
    for name, (file, mode) in DEVELOPMENT.items():
        yield add(
            "v12",
            name,
            "v12/policy.py:make",
            files=(base if mode == "pure" else v11) + ["v12_data/" + file],
            review="Development factory calls only. No historical match result inferred.",
        )
    deep = v11 + [
        "v12_data/imit/e7.bin",
        "v12_data/roller/e11.bin",
        "v12_data/paired-k48/protocol.json",
    ]
    yield add("v12", "deep", "v12/deep.py:choose", "standard deep", deep)
    for goal in ("win", "net", "balanced"):
        yield add("objectives", goal, "engines/pp45/objectives.py:make_player", goal, deep)
    response = deep + ["v13_data/weights.json"]
    specialist = response + ["v13_data/fast/report.json", "v13_data/fast/best.npz"]
    yield add("v13", "response", "v13/player.py:Response", "Response", response)
    yield add("v13", "hybrid", "v13/compact.py:Hybrid", "Hybrid", specialist)
    yield add("v13", "specialist", "v13/compact.py:Specialist", "specialist", specialist)
    league = specialist + ["league13_data/gpu.json"]
    for tag in ("safe", "guard", "pool"):
        yield add(
            "league13", tag, "league13/player.py:League", tag, league + [f"league13_data/{tag}.npz"]
        )
    yield add(
        "league13",
        "adaptive",
        "league13/adaptive.py:Adaptive",
        "adaptive",
        league + ["league13_data/choice.json", "league13_data/safe.npz"],
        review="The frozen choice.json selects safe. Recheck the tag and gpu.json before replay.",
    )
    net = ["v14_data/learn/report.json", "v14_data/learn/net0.npz"]
    for kind, entry, deps in (
        ("agent", "player.py:Agent", deep),
        ("blend", "blend.py:Blend", response),
        ("select", "select.py:Select", specialist),
    ):
        yield add("v14", kind + "-default", "v14/" + entry, files=deps + net)
    for kind, entry in (("dev6", "focused.py:Focus"), ("dev6-packed", "packed.py:Packed")):
        yield add(
            "v14",
            kind,
            "v14/" + entry,
            kind,
            response
            + net
            + ["v14_data/" + file for file in V14_MEMBERS if file != "learn/report.json"],
            review="Check heldtime.cfg against clock6.cfg and the selected net before replay.",
        )
    for name in ("Race", "Paired", "Conditional"):
        module = "opening" if name == "Race" else name.lower()
        yield add("opening", name.lower(), f"research/pp45_league/{module}.py:{name}", name, deep)


def guandan():
    def add(version, config, entry, names="", files=(), external=(), review=None):
        return policy("guandan", version, config, entry, names, files, external, review)

    engine = "engines/guandan/"
    lab = "research/guandan/"
    v3 = [engine + "v3.json"]
    yield add("v0", "greedy", engine + "policy.py:greedy", "V0")
    yield add("reserve", "default", GD + "opponent.py:reserve", "reserve")
    for goal in ("net", "win"):
        suffix = "" if goal == "net" else "-win"
        for version, profile in (("V1", "fast"), ("V2", "standard")):
            names = version + " " + profile if not suffix else version + suffix
            yield add(version.lower(), goal, engine + "policy.py:choose", names)
        yield add("v4", goal, engine + "structure.py:choose", "V4" + suffix, v3)
    yield add("v3", "net", engine + "structure.py:prior", "V3", v3)
    yield add("v5", "tempo", engine + "tempo.py:choose", "V5")
    for name, requirement in (("AI7", "AI7 code"), ("DanZero", "DanZero DMC"), ("DanLM", "DanLM")):
        yield add(
            name, "default", GD + "frontier/external.py:" + name, name, external=[requirement]
        )
        yield add(name, "safe", lab + "guard.py:Guard", name + "safe", external=[requirement])
    for name in ("V2", "V3"):
        yield add(
            name.lower(), "safe", lab + "guard.py:Guard", name + "safe", v3 if name == "V3" else []
        )
    yield add("DanLM", "plus", GD + "frontier/plus.py:Plus", "Plus", external=["DanLM"])
    yield add(
        "v6", "belief", lab + "belief.py:Player", "V6", [GD + "belief/ranker.json"], ["DanLM"]
    )
    v7 = [GD + "initiative/model.json"]
    yield add("v7", "initiative", lab + "initiative.py:Player", "V7", v7)
    for name, entry in (
        ("Take", "takeover/policy.py:Take"),
        ("Lead", "lead/match.py:Candidate"),
        ("Regain", "regain/match.py:Candidate"),
        ("Keep", "continuation/match.py:Actor"),
        ("Once", "firstkeep/arena.py:Once"),
    ):
        yield add("v7", name.lower(), GD + entry, name, v7)

    a1 = GD + "v8/a1/"
    actor = [a1 + "actor-2000.bin"]
    for run, epoch in (("a1", 400), ("a1", 2000), ("a2", 2000)):
        yield add(
            "v8",
            f"{run}-{epoch}-actor",
            lab + "v8/native.py:Actor",
            files=[GD + f"v8/{run}/actor-{epoch}.bin"],
        )
    for n in (18, 64, -48, 48):
        # Negative samples request breadth. Only the frozen +48 uses a critic.
        files = actor + [a1 + "belief.bin"] + ([a1 + "return.bin"] if n == 48 else [])
        mode = {48: "broad-48-critic", -48: "broad-48"}.get(n, f"search-{n}")
        yield add(
            "v8", "a1-2000-" + mode, lab + "v8/search.py:Search", "V8" if n == 48 else "", files
        )
    yield add("v9", "base-0", GD + "v9/dev.py:player", files=actor + [a1 + "return.bin"])
    for run in ("s1", "s2"):
        yield add(
            "v9",
            run + "-7",
            GD + "v9/dev.py:player",
            files=actor
            + [a1 + "return.bin"]
            + [
                GD + "v9/" + run + "/" + f
                for f in ("plan.json", "selected.json", "log.jsonl", "net-11.bin")
            ],
        )
    yield add(
        "v9",
        "mean-7",
        lab + "v9/ensemble.py:Player",
        "V9",
        [GD + "v9/policy.bin", GD + "v9/s2/net-11.bin"],
    )


def doudizhu():
    def add(version, config, entry, names="", files=(), external=(), review=None):
        return policy("doudizhu", version, config, entry, names, files, external, review)

    engine = "engines/doudizhu/"
    for name in ("v0", "v1", "v2", "v2-pass", "guard"):
        yield add(
            name, "native", engine + "player.py:choose", name + (" fast" if name == "v1" else "")
        )
    yield add(
        "v3", "learned-bid-v2-play", engine + "bid_model.py:choose", "v3", [DD + "bid_model.json"]
    )
    for version, module in (("v4", "compact"), ("v4.1", "endplay")):
        yield add(
            version,
            "v2-bid",
            engine + module + ".py:choose",
            version + (" standard" if version == "v4.1" else ""),
            [engine + "compact.json"],
        )
    wp, adp, resnet = "DouZero WP", "DouZero ADP", "DouZero ResNet"
    yield add("v5", "ensemble", engine + "ensemble.py:choose", "v5", external=[wp, adp])
    yield add("v6", "rerank", DD + "rerank.py:choose", "v6", external=[wp, resnet])
    yield add(
        "v6",
        "equilibrium",
        DD + "play.py:game",
        external=[wp, resnet],
        review="Stateful six-card coalition continuation with V6 fallback.",
    )
    yield add("RLCard", "rule-v1", DD + "rlcard_v1.py:choose", "RLCard")
    for group in ("WP", "ADP"):
        yield add("DouZero", group, DD + "douzero.py:choose", group, external=["DouZero " + group])
    yield add("DouZero", "ResNet", DD + "championship.py:rival", "ResNet", external=[resnet])
    yield add(
        "PerfectDou",
        "shared-actions",
        DD + "perfect.py:Codec",
        "PerfectDou",
        external=["PerfectDou", "PerfectDou codec"],
        review="Restrict both players to supported actions.",
    )
    for goal in ("score", "winrate"):
        yield add("FPDou", goal, DD + "fpdou.py:choose", "FPDou-" + goal, external=["FPDou"])

    # Each branch has an explicit factory. Do not infer a Cartesian product.
    hyper = ["HyperDou-Net v1.0"]
    for version, fixed, bid in (
        ("HyperDou", "hyper.py:Actor", "v7_bid.py:BidActor"),
        ("v7", "v7.py:Policy", "v7_bid.py:BidPolicy"),
        ("v8", "v8/policy.py:Policy", None),
        ("v8.1", "v8/guarded.py:Policy", "v8/play.py:AuctionPolicy"),
        ("v8.2", "v8/ceiling.py:Policy", "v8/ceiling.py:AuctionPolicy"),
        ("v8.3", "v8/certified.py:Policy", "v8/certified.py:AuctionPolicy"),
        ("v8.4", "v8/v84/search.py:Policy", "v8/v84/search.py:AuctionPolicy"),
        ("v8.5", None, "v8/v85/policy.py:AuctionPolicy"),
        ("v8.6", None, "v8/v86/policy.py:AuctionPolicy"),
    ):
        for mode, entry in (("fixed", fixed), ("bid123", bid)):
            if entry:
                deps = hyper + (["FPDou"] if version.startswith("v8") else [])
                aliases = version + "-" + mode
                if mode == "bid123" and version in ("v8.3", "v8.5", "v8.6"):
                    aliases += " " + version.replace(".", "")
                yield add(version, mode, DD + entry, aliases, external=deps)


# Registry keys count as evidence of a name, not proof that its implementation
# or an external model is available. Never eval values (some construct agents).
REGISTRIES = {
    "pp45": [
        ("adapters/pp45.py", "profiles"),
        ("arena/pp45_match.py", "PLAYERS"),
        ("evolution/policies.py", "BUILTINS"),
        (PP + "v12/player.py", "HASHES"),
        (PP + "v11/confirm.py", "OPPONENTS"),
        (PP + "side_v13/league/history.py", "NAMES"),
        ("benchmarks/pp45_league/run.py", "OPPONENTS"),
        (PP + "v12/lock.py", "BATCHES"),
        (PP + "league13/arena.py", "MODES"),
        *((PP + "v14/arena" + n + ".py", "MODES") for n in ("", "4", "5", "6")),
    ],
    "guandan": [
        ("adapters/guandan.py", "profiles"),
        (GD + "run.py", "PLAYERS"),
        ("research/guandan/lab.py", "PLAYERS"),
        ("research/guandan/lab.py", "EXTERNAL"),
        (GD + "frontier/match.py", "PLAN"),
        (GD + "takeover/arena.py", "PAIRS"),
        (GD + "firstkeep/arena.py", "PAIRS"),
        (GD + "continuation/match.py", "NAMES"),
        (GD + "v8/match.py", "SCHEDULE"),
        (GD + "v8/match.py", "run.PLAYERS"),
        *(
            (GD + name + "/match.py", "run.PLAYERS")
            for name in ("belief", "initiative", "lead", "continuation", "v9")
        ),
    ],
    "doudizhu": [
        ("adapters/doudizhu.py", "profiles"),
        ("engines/doudizhu/player.py", "PROFILES"),
        (DD + "arena.py", "DESIGN"),
        (DD + "train_bid.py", "TEST"),
        (DD + "paired.py", "SERIES"),
        (DD + "followup.py", "SERIES"),
        (DD + "short_games.py", "OPPONENTS"),
        (DD + "v7_lock.py", "SCHEDULE"),
        (DD + "v8/league.py", "SCHEDULE"),
        (DD + "v8/v85/audit.py", "NAMES"),
        (DD + "v8/v86/audit.py", "NAMES"),
    ],
}


def registry_names(root, path, field):
    tree = ast.parse((root / path).read_text(encoding="utf-8"))
    assignments = {
        target.id: node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }

    def names(node):
        if isinstance(node, ast.Name):
            return names(assignments[node.id])
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return names(node.left) + names(node.right)
        if isinstance(node, ast.Dict):
            return [ast.literal_eval(key) for key in node.keys]
        return list(ast.literal_eval(node))

    if field == "run.PLAYERS":
        registered = []
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and ast.unparse(n.func) == "run.PLAYERS.update":
                registered.extend(k.arg for k in n.keywords)
            if (
                isinstance(n, ast.Subscript)
                and isinstance(n.ctx, ast.Store)
                and ast.unparse(n.value) == "run.PLAYERS"
            ):
                if (
                    isinstance(n.slice, ast.Name)
                    and path == GD + "v8/match.py"
                    and n.slice.id == "name"
                ):
                    # actual(name) also constructs the separately scanned SCHEDULE opponents.
                    continue
                registered.append(ast.literal_eval(n.slice))
        return registered
    if field == "profiles":
        info = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "info")
        result = next(n.value for n in info.body if isinstance(n, ast.Return))
        if isinstance(result, ast.Dict):
            fields = {ast.literal_eval(k): v for k, v in zip(result.keys, result.values)}
        else:
            fields = {kw.arg: kw.value for kw in result.keywords}
        profiles = fields["profiles"]
        if ast.unparse(profiles) == "list(PROFILES)":
            return list(registry_names(root, "engines/doudizhu/player.py", "PROFILES"))
        if path == "adapters/guandan.py" and ast.unparse(profiles) == "profiles":
            # Include the conditional Omni entry even on machines without clang++.
            initial, guard, _ = info.body
            if (
                not isinstance(initial, ast.Assign)
                or [ast.unparse(t) for t in initial.targets] != ["profiles"]
                or not isinstance(guard, ast.If)
                or ast.unparse(guard.test) != "which('clang++')"
                or guard.orelse
                or [ast.unparse(n) for n in guard.body] != ["profiles.insert(1, 'omni')"]
            ):
                raise ValueError("unknown conditional service profiles")
            return names(initial.value) + ["omni"]
        return names(profiles)
    node = assignments[field]
    if field == "PROFILES":
        return ast.literal_eval(node)
    if field == "TEST":
        if ast.unparse(node.func) != "arena.Block":
            raise ValueError("unknown bid test registry")
        return [
            ast.literal_eval(node.args[0]),
            ast.literal_eval(node.args[1]),
            *names(node.args[2]),
        ]
    if field == "DESIGN":
        blocks = [call for call in ast.walk(node) if isinstance(call, ast.Call)]
        return [
            name
            for call in blocks
            for name in [
                ast.literal_eval(call.args[0]),
                ast.literal_eval(call.args[1]),
                *names(call.args[2]),
            ]
        ]
    if field == "SERIES":
        return [name for row in ast.literal_eval(node) for name in row[:2]]
    if field in ("PLAN", "PAIRS"):
        if field == "PLAN":
            node = node.values[names(node).index("deals")]
        pairs = names(node)
        return [name for pair in pairs for name in pair.split("-")]
    return names(node)


def link_registries(root, rows):
    aliases = {}
    for row in rows:
        for name in row["aliases"]:
            key = row["game"], name
            if key in aliases:
                raise ValueError(f"ambiguous alias: {key}")
            aliases[key] = row
    registries, gaps = {}, []
    for game, sources in REGISTRIES.items():
        for path, field in sources:
            source = f"{path}:{field}"
            try:
                declared = registry_names(root, path, field)
                names = sorted(set(declared))
                if field == "profiles" and not RELEASE_ROUTES[game].keys() <= set(names):
                    raise ValueError("missing paired release profile")
                if not names or not all(isinstance(n, str) and n for n in names):
                    raise ValueError("empty or unsupported registry")
            except (
                OSError,
                SyntaxError,
                ValueError,
                TypeError,
                AttributeError,
                KeyError,
                IndexError,
                StopIteration,
                RecursionError,
            ):
                gaps.append({"source": source, "reason": "unreadable_or_dynamic"})
                continue
            registries[source] = {}
            for name in names:
                target = declared[name] if isinstance(declared, dict) else name
                row = aliases.get((game, target))
                if field == "profiles" and name in RELEASE_ROUTES[game] and not row:
                    # Newly added entries have no historical policy or evidence.
                    continue
                registries[source][name] = row["id"] if row else None
                if row:
                    row["registries"].append(source)
                else:
                    gaps.append({"source": source, "name": name, "reason": "unmapped"})
    return registries, gaps


def inspect_asset(root, path, pins):
    """Only hash declared repository files. No archive extraction or cache discovery."""
    file = root / path
    if Path(path).is_absolute() or ".." in Path(path).parts or file.resolve() != file:
        raise ValueError("expected a repository-relative asset without symlinks")
    data = {"pins": pins}
    try:
        h = sha256()
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
    except FileNotFoundError:
        return dict(data, integrity="missing")
    except OSError:
        return dict(data, integrity="unreadable")
    actual = h.hexdigest()
    status = (
        "unpinned" if not pins else "verified" if set(pins.values()) == {actual} else "mismatch"
    )
    return dict(data, sha256=actual, integrity=status)


def asset_inventory(root, rows):
    def read(path):
        return json.loads((root / path).read_text(encoding="utf-8"))

    required = {path for row in rows for path in row["assets"]}
    manifest = "manifests/assets.json"
    archive = PP + "SHA256SUMS.json"
    pins = defaultdict(dict)
    files, bundles = {}, []
    for item in read(manifest)["entries"]:
        if item["kind"] == "file":
            path = item["path"]
            files[path] = item["group"]
            pins[path][manifest] = item["sha256"]
        else:
            # A bundle digest cannot authenticate every extracted member.
            bundles.append(
                {
                    "group": item["group"],
                    "file_count": item["file_count"],
                    "sha256": item["sha256"],
                    "integrity": "not_checked",
                }
            )
            if item["group"] == "pp45-v14" and item["sha256"] == V14_BUNDLE:
                for file, digest in V14_MEMBERS.items():
                    pins[PP + "v14_data/" + file][item["remote_path"]] = digest
            for path, digest in item.get("verify_files", {}).items():
                if path in required:
                    pins[path][manifest] = digest
    for name, digest in read(archive).items():
        path = PP + name
        if path in required or path in files:
            pins[path][archive] = digest
    v9 = GD + "v9/protocol.json"
    for path, digest in read(v9)["definition"]["files"].items():
        if path in required or path in files:
            pins[path][v9] = digest
    gd = GD + "frontier/protocol.json"
    compact = DD + "paired_protocol.json"
    bid = DD + "bid_protocol.json"
    v3 = "engines/guandan/v3.json"
    pins[v3][gd] = read(gd)["definition"]["hashes"][v3]
    pins["engines/doudizhu/compact.json"][compact] = read(compact)["source_sha256"]["compact.json"]
    pins[DD + "bid_model.json"][bid] = read(bid)["sha256"]["bid_model.json"]
    assets = {}
    for path in sorted(required | files.keys()):
        asset = inspect_asset(root, path, pins[path])
        assets[path] = dict(asset, group=files.get(path), required=path in required)
    return assets, bundles


def inventory(root=ROOT):
    root = Path(root).resolve()
    rows = [*pp45(), *guandan(), *doudizhu()]
    registries, gaps = link_registries(root, rows)
    assets, bundles = asset_inventory(root, rows)
    for row in rows:
        row["asset_issues"] = {
            a: assets[a]["integrity"] for a in row["assets"] if assets[a]["integrity"] != "verified"
        }
    return {
        "schema": 1,
        "unit": "One named game/version/config. Aliases and asset files do not add policies.",
        "rules": RULES,
        "denominator": {
            "total": len(rows),
            "by_game": dict(Counter(r["game"] for r in rows)),
            "with_external_requirements": sum(bool(r["external"]) for r in rows),
            "with_asset_issues": sum(bool(r["asset_issues"]) for r in rows),
            "backend_untested": len(rows),
        },
        "policies": rows,
        "registry_scope": "Historical aliases at 1e5f432. See current_service_profiles for the paired release.",
        "registries": registries,
        "current_service_profiles": {
            game: {**registries[f"adapters/{game}.py:profiles"], **changes}
            for game, changes in RELEASE_ROUTES.items()
            if f"adapters/{game}.py:profiles" in registries
        },
        "service_routes_outside_replay": sorted(
            target for changes in RELEASE_ROUTES.values() for target in changes.values()
        ),
        "registry_gaps": gaps,
        "assets": assets,
        "bundles": bundles,
        "external_declarations": EXTERNAL,
        "required_asset_counts": dict(
            Counter(a["integrity"] for a in assets.values() if a["required"])
        ),
        "unassigned_manifest_files": sorted(p for p, a in assets.items() if not a["required"]),
        "asset_counts": dict(Counter(a["integrity"] for a in assets.values())),
        "manual_review": [
            "Scope is provisional. Reconcile unmapped names, dynamic factories and unreferenced files before claiming coverage.",
            "Registry links match spellings only. Recheck dispatch and aliases when implementation changes.",
            "Check PP45 archive-only ablations, V14 dev1-5 configurations, rule variants, opening-only pilots and generated evolution snapshots separately.",
            "Check GD108 replay-only interventions, development configurations and continuation/tribute support separately.",
            "GD108 V3 has a second published copy at benchmarks/guandan/v3/model.json. The local entrypoint uses engines/guandan/v3.json.",
            "Confirm DDZ54 auction, action restrictions, role checkpoints and state resets per comparison.",
            "Verify external code, weights, licenses, native builds and runtime dependencies separately. No model or backend was executed.",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(inventory(), ensure_ascii=False, indent=2, sort_keys=True))
