# PlayLemma · 弈算经

<p align="center">
  <strong>Master the game. Understand every move.</strong>
</p>

<p align="center">
  <a href="README.md">中文</a> ·
  <a href="README_EN.md"><strong>English</strong></a> ·
  <a href="LICENSE">License (NC + No-Claude)</a> ·
  <a href="THIRD_PARTY_NOTICES.md">Third-Party Notices</a> ·
  <a href="CITATION.cff">Cite</a>
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-PlayLemma--NC--NoClaude--1.0-145951">
  <img alt="ModelScope" src="https://img.shields.io/badge/ModelScope-Models%20%26%20Benchmarks-624AFF">
  <img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-Models%20%26%20Benchmarks-FFD21E">
</p>

PlayLemma is a research and teaching engineering suite for imperfect-information card games, covering three major Chinese card games: **Paodekuai (PP45, 2-player 45-card)**, **DouDizhu (DDZ54, 3-player bidding)**, and **GuanDan (GD108, 4-player 2v2 with wild heart level cards)**. Built from mathematical analysis and exact small-endgame equilibrium solvers, it ships reproducible game engines, 132 interactive decision lessons, and a zero-bloat local Web table for play, step-by-step review, and one-command deployment.

> **License & Scope**: This repository is released under the custom source-available **[PlayLemma Non-Commercial + No-Claude License 1.0](LICENSE)** (non-commercial personal learning, academic research, and non-profit education only; explicitly excludes Anthropic/Claude and related scraping/training pipelines). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream boundaries.

---

## Interface Preview

<table>
  <tr>
    <td width="50%">
      <img src="docs/screenshots/play-pp45.png" alt="PP45 live play and real-time move analysis">
      <p align="center"><sub><strong>Paodekuai (PP45)</strong>: V12 deep candidate comparison across expected net score &amp; win probability</sub></p>
    </td>
    <td width="50%">
      <img src="docs/screenshots/play-doudizhu.png" alt="DouDizhu V4.1 play table and structural move breakdown">
      <p align="center"><sub><strong>DouDizhu (DDZ54)</strong>: V4.1 distilled policy + short-endgame solver with hand-structure explanations</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/screenshots/play-guandan.png" alt="GuanDan 4-player table with wild-card and partner relay analysis">
      <p align="center"><sub><strong>GuanDan (GD108)</strong>: V2 residual-hand search reasoning over wild heart level cards &amp; partner relay</sub></p>
    </td>
    <td width="50%">
      <img src="docs/screenshots/academy-pp45.png" alt="Interactive decision problem with exact rational grading">
      <p align="center"><sub><strong>Academy (132 Lessons)</strong>: Decision drills with exact rational math explanations &amp; objective regret</sub></p>
    </td>
  </tr>
</table>

---

## Verified Headline Benchmarks

All results below are backed by frozen protocols and SHA-256-verified game logs in this repository and its paired benchmark archive:

| Game & Rules | Built-in Online Engine | Runtime Weights / Latency | Headline Frozen Evaluations & Proofs | Teaching Bank |
| --- | --- | --- | --- | --- |
| **[Paodekuai · PP45](projects/pp45/)**<br>`qsai2_pp45_v1` | [V12 deep / V11 / 3-objective](engines/pp45/) | 0.71 MiB (7 files)<br>Native C++17 inference | `V12 deep` vs full K48: **52.14%** win rate, **+0.204** mean net (12,288 paired games); `V13 Specialist` vs `deep`: **50.05% / +0.013** (8,192 games); **28** exact equilibrium certificates, **15,360** paired starts, **2,628-file** SHA-256 archive | [101 lessons](academy/pp45/)<br>Net / Win / Balanced |
| **[DouDizhu · DDZ54](projects/doudizhu/)**<br>`DDZ54-call-v1` | [V4.1 distilled + endgame / V1 fast](engines/doudizhu/) | **41.5 KiB** (pure Python stdlib)<br>~0.92 ms/move | `V4.1` paired team-swap vs `V2`: **73.18% / +2.740**, vs RLCard V1: **75.00% / +1.536**; offline `V6` vs DouZero ADP **57.23% / +0.277** &amp; WP **52.47% / +0.344**; offline `V8.1` (16,384 games) vs ResNet / PerfectDou / FPDou(Score/WP): **51.84% / 56.88% / 53.66% / 52.32%** | [18 lessons](academy/doudizhu/)<br>Bidding, planning &amp; endgames |
| **[GuanDan · GD108](projects/guandan/)**<br>`GD108-v1` | [V2 residual search / V1 fast](engines/guandan/) | 0 B (rules + search)<br>~75 µs/move | `V2` independent 520-game team-swap vs `V1`: **63.65%** first-out / **+0.777** level diff, vs independent `reserve`: **76.73% / +1.431**; self-trained `V3` vs `V2`: **+0.135** (~100 µs/move); plus offline V4–V9 &amp; 317 endgame studies | [13 lessons](academy/guandan/)<br>Level/wild cards &amp; tribute |

> Third-party reference checkpoints used in offline comparative research (DouZero, ResNet, PerfectDou, FPDou, HyperDou, DanZero, DanLM, Kuapao) are **never redistributed** in any PlayLemma repository; evaluation scripts fetch them directly from upstream into Git-ignored `cache/`.

---

## One-Command Local Launch

**Requirements**: macOS or Linux (WSL2 on Windows), Python 3.12 (or `uv`); `clang++` and `make` are additionally required for PP45 play mode. The GitHub repo already bundles all **0.75 MiB** of core runtime weights (8 files) and all 132 lessons, so you can launch immediately after cloning:

- **macOS GUI**: Double-click [manage.command](manage.command), select games, and click **一键部署**.
- **CLI**:

```sh
./playlemma doctor pp45 guandan doudizhu --mode full
./playlemma up pp45 guandan doudizhu --mode full
./playlemma status
./playlemma smoke
```

Open `http://127.0.0.1:8765/` to play, review decisions step-by-step, and practice lessons across all three games.

- Single game: `./playlemma up pp45 --mode full`
- Academy only (pure Python stdlib, no compiler needed): `./playlemma up pp45 guandan doudizhu --mode academy`
- Lifecycle management: `./playlemma update` / `./playlemma rollback` / `./playlemma down`
- **Security boundary**: Binds to `127.0.0.1` only with per-browser cookie isolation and no public authentication; do not expose directly to the public internet.

See [services/README.md](services/README.md) and [deploy/README.md](deploy/README.md) for HTTP API, offline bundles, and Docker Compose details.

---

## Three-Tier Repository Layout & Asset Hydration

To keep the GitHub repository compact (~19 MiB), PlayLemma separates source/runtime from research checkpoints and bulk replay archives:

| Repository | Contents | Mirrors |
| --- | --- | --- |
| **GitHub (`Snseam/playlemma`)** | Full source code, 0.75 MiB core runtime weights (8 files), 132 lessons, deployer, tests, docs | GitHub |
| **PlayLemma-Models** | 134 self-trained research/historical checkpoints (34.62 MiB) + 8 runtime weight mirrors under `runtime/` | ModelScope `snseam/PlayLemma-Models` · Hugging Face `snseam/PlayLemma-Models` |
| **PlayLemma-Benchmarks** | 5 deterministic `.tar.gz` replay/archive bundles (122.09 MiB compressed / 392.23 MiB unpacked, 8,192 files) + flat `samples/*.jsonl` preview splits | ModelScope `snseam/PlayLemma-Benchmarks` · Hugging Face `snseam/PlayLemma-Benchmarks` |

Use the built-in stdlib fetcher (verifies SHA-256 on every file and bundle):

```sh
# List asset groups and transfer sizes
python3 scripts/fetch_assets.py list

# Hydrate the full PP45 archive from Hugging Face (or --mirror modelscope in mainland China)
python3 scripts/fetch_assets.py fetch --mirror hf --group pp45-models --group pp45-archive

# Hydrate everything
python3 scripts/fetch_assets.py fetch --mirror hf --group all

# Verify local integrity
python3 scripts/fetch_assets.py status
```

---

## Local Verification

```sh
python3 -B benchmarks/check_archive.py --core
make test-services PYTHON=python3
make test PYTHON=python3
make goals PYTHON=python3
make stage1 PYTHON=python3
```

After hydrating `pp45-models` + `pp45-archive`, run `python3 -B benchmarks/check_archive.py --full` and `make audit PYTHON=python3` to verify all 2,628 PP45 archive files. After hydrating `guandan-benchmarks` + `doudizhu-benchmarks`, run `make check-games PYTHON=python3` to audit frozen GuanDan and DouDizhu logs. Full `evolution` tests (65 tests) additionally require `pp45-v14` and `pp45-league`.

---

## Research Roadmap

- **Continuous Evolution & Arena**: [evolution/README.md](evolution/README.md) · [Architecture](docs/evolution/README.md) · [3-Round Retraining](benchmarks/pp45_evolution/README.md)
- **Fast Adaptation to Regional Rule Variants**: [docs/rule-variants.md](docs/rule-variants.md) (HyperNetwork weight generation → self-play → KL-regularized RL)
- **PP45**: [Stage 1 Report](benchmarks/stage1/) · [Small-Deck Equilibria](research/pp45/) · [V12/V13/V14 Diagnostics](projects/pp45/phase2_reports/)
- **DouDizhu**: [Math & Endgame Proofs](research/doudizhu/) · [V1–V8 Benchmarks](benchmarks/doudizhu/)
- **GuanDan**: [Endgame Proofs](research/guandan/) · [V1–V9 Benchmarks](benchmarks/guandan/)
- **Pedagogy**: [Prof. G Methodology](prof-g/)

---

## Citation

See [CITATION.cff](CITATION.cff) or cite:

```bibtex
@software{playlemma2026,
  title  = {PlayLemma: Imperfect-Information Card Game AI, Auditable Benchmarks, and Local Teaching Suite},
  author = {Snseam},
  year   = {2026},
  url    = {https://github.com/Snseam/playlemma}
}
```
