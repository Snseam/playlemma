# PlayLemma · 弈算经

<p align="center">
  <strong>Master the game. Understand every move.</strong>
</p>

<p align="center">
  <a href="README.md">中文</a> ·
  <a href="README_EN.md"><strong>English</strong></a> ·
  <a href="https://github.com/Snseam/playlemma/releases/tag/v1.0.0">Release v1.0.0</a> ·
  <a href="LICENSE">License (Source-Available NC)</a> ·
  <a href="THIRD_PARTY_NOTICES.md">Third-Party Notices</a> ·
  <a href="CITATION.cff">Cite</a>
</p>

<p align="center">
  <a href="https://github.com/Snseam/playlemma/actions/workflows/ci.yml"><img alt="PlayLemma CI" src="https://github.com/Snseam/playlemma/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Source--Available%20NC-145951"></a>
  <a href="https://www.modelscope.cn/models/snseam/PlayLemma-Models"><img alt="ModelScope" src="https://img.shields.io/badge/ModelScope-Models%20%26%20Benchmarks-624AFF"></a>
  <a href="https://huggingface.co/snseam/PlayLemma-Models"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-Models%20%26%20Benchmarks-FFD21E"></a>
</p>

**PlayLemma** is a local research and teaching engineering suite for three major Chinese imperfect-information card games — **Paodekuai (PP45, 2-player 45-card)**, **DouDizhu (DDZ54, 3-player bidding)**, and **GuanDan (GD108, 4-player 2v2 with wild heart level cards)**:

- **Ultra-lightweight & zero-bloat**: Ships all **0.75 MiB** of core online runtime weights (8 files) directly in this repository — including a **41.5 KiB** pure-stdlib DouDizhu `V4.1` policy and a **~75 µs/move** GuanDan `V2` residual-hand search engine. No GPU or heavyweight ML runtime required.
- **Byte-for-byte offline auditable**: Every headline result links back to frozen protocols, replay logs, and SHA-256 manifests (**28** exact equilibrium certificates, **15,360** paired starts, and a **2,628-file** PP45 archive).
- **Strictly a local research & teaching tool**: Binds to `127.0.0.1` only; never connects to any online card-game platform. *(Note: the current Web UI is in Chinese.)*

---

## Demo & Interface Preview

<p align="center">
  <img src="docs/screenshots/demo.gif" alt="PlayLemma live play, candidate move analysis, and interactive lesson demo" width="920">
  <br><sub>Live workflow: PP45 real-time move analysis → GuanDan wild-card &amp; partner-relay reasoning → Lesson 1 exact rational grading</sub>
</p>

<p align="center">
  <img src="docs/screenshots/play-guandan.png" alt="GuanDan 4-player table with wild-card and partner relay analysis" width="920">
  <br><sub><strong>GuanDan · GD108 (V2 residual-hand search)</strong>: Recommends passing to let the partner keep the lead and relay. Note: right-panel scores are move-ordering heuristics only; negative values flag bombs that override your partner.</sub>
</p>

<details>
  <summary><strong>Expand 3 more full-size screenshots (Academy / Paodekuai / DouDizhu)</strong></summary>
  <br>
  <p align="center">
    <img src="docs/screenshots/academy-pp45.png" alt="Interactive decision problem with exact rational grading" width="920">
    <br><sub><strong>Academy (132 Lessons)</strong>: Decide first, then inspect exact rational expectations (e.g. <code>145/16</code>) over all 16 compatible unseen cards and objective regret.</sub>
  </p>
  <p align="center">
    <img src="docs/screenshots/play-pp45.png" alt="PP45 live play and real-time move analysis" width="920">
    <br><sub><strong>Paodekuai · PP45 (V12 deep)</strong>: Compares candidate expected net score and win probability across shared compatible belief worlds. Note: negative expected net reflects a disadvantaged hand where the engine picks the lowest-loss defense (<code>-3.094</code> vs <code>-4.305</code>).</sub>
  </p>
  <p align="center">
    <img src="docs/screenshots/play-doudizhu.png" alt="DouDizhu V4.1 play table and structural move breakdown" width="920">
    <br><sub><strong>DouDizhu · DDZ54 (V4.1 distilled + short-endgame solver)</strong>: 41.5 KiB pure-stdlib weights with real-time hand-decomposition explanations.</sub>
  </p>
</details>

---

## Verified Benchmarks (Internal vs. External Baselines)

All numbers below are reproducible from frozen protocols and SHA-256-verified logs. **Internal baselines** and **external public baselines** are listed in separate columns:

| Game & Rules | Built-in Online Engine & Footprint | Internal Baselines (Paired Seat/Team Swap) | External Public Baselines (Offline Research Only — Weights Not Bundled) | Proofs & Lessons |
| --- | --- | --- | --- | --- |
| **[Paodekuai · PP45](projects/pp45/)**<br>`qsai2_pp45_v1` | [V12 deep / V11 / 3-objective](engines/pp45/)<br>0.71 MiB (7 files) · C++17 native | `V12 deep` vs frozen search baseline `K48`: **52.14%** win rate / **+0.204** net (12,288 games);<br>`V13 Specialist` vs `deep`: **50.05%** / **+0.013** (8,192 games) | Earlier research referenced Kuapao offline; distributed PP45 runtime weights contain zero Kuapao weights | **28** exact equilibrium certificates, **15,360** paired starts, [101 lessons](academy/pp45/) |
| **[DouDizhu · DDZ54](projects/doudizhu/)**<br>`DDZ54-call-v1` | [V4.1 distilled + endgame / V1 fast](engines/doudizhu/)<br>**41.5 KiB** pure stdlib · ~0.92 ms/move | `V4.1` vs prior internal `V2`: **73.18%** win credit / **+2.740** team net (384 team-swap games) | `V4.1` vs RLCard rule V1 port: **75.00% / +1.536**;<br>Offline `V6` vs DouZero ADP **57.23% / +0.277**, WP **52.47% / +0.344**;<br>Offline `V8.1` (16,384 games) vs ResNet / PerfectDou / FPDou(Score/WP): **51.84% / 56.88% / 53.66% / 52.32%** | 26 cooperative endgame checks, [18 lessons](academy/doudizhu/) |
| **[GuanDan · GD108](projects/guandan/)**<br>`GD108-v1` | [V2 residual search / V1 fast](engines/guandan/)<br>0 B (rules + search) · ~75 µs/move | `V2` vs `V1`: **63.65%** first-out / **+0.777** net level (520 games);<br>`V2` vs independent rule baseline `reserve`: **76.73% / +1.431**;<br>Offline `V3` vs `V2`: **+0.135** level (~100 µs/move) | Offline `V5` beats V4 & AI7 across 5,980 games / 317 common endgames, while trailing DanZero and DanLM (reported separately; web uses `V2`) | 317 endgame optimality checks, [13 lessons](academy/guandan/) |

> **Definitions & Score Units**:
> - **`K48`**: frozen 48-rollout PP45 search reference; **`reserve`**: independently written GuanDan rule baseline (shares no evaluator with V1/V2); **`V2`**: prior internal generation per game.
> - **Units**: PP45 *net* combines remaining-card score, effective bombs (+10), and shutout settlement; DouDizhu *team net* sums landlord or paired-farmer points including bid, bombs, rocket, and spring multipliers; GuanDan *net level* is the single-deal level delta (`±3 / ±2 / ±1`).
> - Third-party checkpoints (DouZero, ResNet, PerfectDou, FPDou, HyperDou, DanZero, DanLM, Kuapao) are **never redistributed** in any PlayLemma repository; offline scripts download them directly from upstream into Git-ignored `cache/`.

---

## One-Command Local Launch

**Requirements**: macOS or Linux (WSL2 on Windows), Python 3.12 (or `uv`); `clang++` and `make` are additionally required for PP45 play mode. All **0.75 MiB** of core online weights and all 132 lessons are bundled in this repo:

- **macOS GUI**: Double-click [manage.command](manage.command), select games, and click **"一键部署" (One-Click Deploy)**.
- **CLI**:

```sh
git clone --depth 1 https://github.com/Snseam/playlemma.git
cd playlemma
./playlemma doctor pp45 guandan doudizhu --mode full
./playlemma up pp45 guandan doudizhu --mode full
./playlemma status
./playlemma smoke
```

Open `http://127.0.0.1:8765/` to play, review moves step-by-step, and practice lessons.

- Single game: `./playlemma up pp45 --mode full`
- Academy only (pure Python stdlib, no C++ compiler needed): `./playlemma up pp45 guandan doudizhu --mode academy`
- Lifecycle management: `./playlemma update` / `./playlemma rollback` / `./playlemma down`
- **Security boundary**: Binds to `127.0.0.1` only with per-browser cookie isolation and no public auth; do not expose directly to the public internet.

See [services/README.md](services/README.md) and [deploy/README.md](deploy/README.md) for HTTP API, offline bundle verification, and Docker Compose details.

---

## Three-Tier Repository Layout & Asset Hydration

To keep the main Git repository compact (~7 MiB shallow clone transfer / ~21 MiB checked out), PlayLemma mirrors research checkpoints and bulk replay archives identically on **Hugging Face** and **ModelScope**:

| Repository | Contents | Links |
| --- | --- | --- |
| **GitHub Main Repo** | Full source, 0.75 MiB core online weights (8 files), 132 lessons, deployer, tests, docs | [Snseam/playlemma](https://github.com/Snseam/playlemma) · [Release v1.0.0](https://github.com/Snseam/playlemma/releases/tag/v1.0.0) |
| **PlayLemma-Models** | 134 self-trained research/historical checkpoints (34.62 MiB) + 8 runtime weight mirrors | [Hugging Face](https://huggingface.co/snseam/PlayLemma-Models) · [ModelScope](https://www.modelscope.cn/models/snseam/PlayLemma-Models) |
| **PlayLemma-Benchmarks** | 5 deterministic `.tar.gz` replay bundles (122.09 MiB compressed / 392.23 MiB unpacked, 8,192 files) + flat `samples/*.jsonl` preview splits | [Hugging Face](https://huggingface.co/datasets/snseam/PlayLemma-Benchmarks) · [ModelScope](https://www.modelscope.cn/datasets/snseam/PlayLemma-Benchmarks) |

Use the built-in Python 3.12 stdlib fetcher (verifies SHA-256 on every file and bundle):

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

After hydrating `pp45-models` + `pp45-archive`, run `python3 -B benchmarks/check_archive.py --full` and `make audit PYTHON=python3` to audit all 2,628 PP45 archive files. After hydrating `guandan-benchmarks` + `doudizhu-benchmarks`, run `make check-games PYTHON=python3` to verify frozen GuanDan and DouDizhu logs. Full `evolution` tests (65 tests) additionally require `pp45-v14` and `pp45-league`.

---

## Research Roadmap

- **Continuous Evolution & Arena**: [evolution/README.md](evolution/README.md) · [Architecture](docs/evolution/README.md) · [3-Round Retraining](benchmarks/pp45_evolution/README.md)
- **Fast Adaptation to Regional Rule Variants**: [docs/rule-variants.md](docs/rule-variants.md) (HyperNetwork weight generation → self-play → KL-regularized RL)
- **PP45**: [Stage 1 Report](benchmarks/stage1/) · [Small-Deck Equilibria](research/pp45/) · [V12/V13/V14 Diagnostics](projects/pp45/phase2_reports/)
- **DouDizhu**: [Math & Endgame Proofs](research/doudizhu/) · [V1–V8 Benchmarks](benchmarks/doudizhu/)
- **GuanDan**: [Endgame Proofs](research/guandan/) · [V1–V9 Benchmarks](benchmarks/guandan/)
- **Pedagogy**: [Prof. G Teaching Methodology](prof-g/)

---

## License & Citation

> **License**: PlayLemma's source code, weights, lessons, and game logs are publicly available under the custom **[PlayLemma Non-Commercial + No-Claude License 1.0](LICENSE)**. It is **source-available, not an OSI-approved open-source license**. Personal learning, academic research, non-profit education, and non-commercial evaluation are free; any commercial use requires prior written permission, and Anthropic and its affiliates are excluded. See [LICENSE](LICENSE) for full terms and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream boundaries.

See [CITATION.cff](CITATION.cff) or cite:

```bibtex
@software{playlemma2026,
  title  = {PlayLemma: Imperfect-Information Card Game AI, Auditable Benchmarks, and Local Teaching Suite},
  author = {Snseam},
  year   = {2026},
  url    = {https://github.com/Snseam/playlemma}
}
```
