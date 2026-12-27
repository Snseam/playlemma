<div align="center">

<img src="docs/screenshots/social-preview.png" alt="PlayLemma · 弈算经" width="880">

<h3>Local AI engines, auditable benchmarks, and 132 decision lessons for 3 Chinese card games</h3>

<p>
  <a href="https://github.com/Snseam/playlemma/actions/workflows/ci.yml"><img alt="PlayLemma CI" src="https://github.com/Snseam/playlemma/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Source--Available%20NC-145951?style=flat"></a>
  <a href="https://www.modelscope.cn/models/snseam/PlayLemma-Models"><img alt="ModelScope" src="https://img.shields.io/badge/ModelScope-Models%20%26%20Data-624AFF?style=flat"></a>
  <a href="https://huggingface.co/snseam/PlayLemma-Models"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-Models%20%26%20Data-FFD21E?style=flat"></a>
</p>

<p>
  <a href="README.md">中文</a> ·
  <strong>English</strong> ·
  <a href="#one-command-local-launch">Quickstart</a> ·
  <a href="#reproducible-benchmarks">Benchmarks</a> ·
  <a href="#three-tier-architecture--mirrors">Mirrors</a> ·
  <a href="https://github.com/Snseam/playlemma/releases/tag/v1.0.0">Release v1.0.0</a> ·
  <a href="#license--citation">License</a>
</p>

</div>

---

<table>
  <tr>
    <td align="center" width="25%"><h3>0.75 MiB</h3><sub>Bundled core online weights</sub></td>
    <td align="center" width="25%"><h3>41.5 KiB</h3><sub>DouDizhu V4.1 pure-stdlib model</sub></td>
    <td align="center" width="25%"><h3>~75 µs / move</h3><sub>GuanDan V2 CPU search latency</sub></td>
    <td align="center" width="25%"><h3>132 Lessons</h3><sub>With 2,628 SHA-256 archived files</sub></td>
  </tr>
</table>

<p align="center">
  <img src="docs/screenshots/demo.gif" alt="PlayLemma live play, candidate analysis, and interactive lesson demo" width="880">
  <br><sub>Live workflow: PP45 move analysis → GuanDan wild-card &amp; partner-relay reasoning → Lesson 1 exact rational grading</sub>
</p>

> [!NOTE]
> **Strictly a local research & teaching tool**: Binds to `127.0.0.1` only and never connects to any online card-game platform. No GPU or heavyweight ML runtime required. *(The current Web UI is in Chinese.)*

---

## Three Games at a Glance

| Game | Rule ID | Built-in Online Engine | Runtime Weights | Latency / Bank |
| --- | --- | --- | ---: | --- |
| **[Paodekuai · PP45](projects/pp45/)** | `qsai2_pp45_v1` | [V12 deep](engines/pp45/) · V11 · 3-objective | `0.71 MiB` | C++17 native · [101 lessons](academy/pp45/) |
| **[DouDizhu · DDZ54](projects/doudizhu/)** | `DDZ54-call-v1` | [V4.1 distilled+endgame](engines/doudizhu/) · V1 | `41.5 KiB` | ~0.92 ms/move · [18 lessons](academy/doudizhu/) |
| **[GuanDan · GD108](projects/guandan/)** | `GD108-v1` | [V2 residual search](engines/guandan/) · V1 | `0 B` (search) | ~75 µs/move · [13 lessons](academy/guandan/) |

---

## Interface Gallery

<p align="center">
  <img src="docs/screenshots/play-guandan.png" alt="GuanDan 4-player table with wild-card and partner relay analysis" width="880">
  <br><sub><strong>GuanDan · GD108 (V2 residual-hand search)</strong>: Recommends passing so your partner keeps the lead and relays. Right-panel scores are move-ordering heuristics only; negative scores flag bombs that override your partner.</sub>
</p>

<details>
  <summary><strong>Expand 3 more full-size screenshots (Academy · Paodekuai · DouDizhu)</strong></summary>
  <br>
  <p align="center">
    <img src="docs/screenshots/academy-pp45.png" alt="Interactive decision problem with exact rational grading" width="880">
    <br><sub><strong>Academy (132 Lessons)</strong>: Decide first, then inspect exact rational expectations (e.g. <code>145/16</code>) over all 16 compatible unseen cards and objective regret.</sub>
  </p>
  <p align="center">
    <img src="docs/screenshots/play-pp45.png" alt="PP45 live play and real-time move analysis" width="880">
    <br><sub><strong>Paodekuai · PP45 (V12 deep)</strong>: Compares candidate expected net score and win probability across shared compatible belief worlds. Negative expected net reflects a disadvantaged hand where the engine picks the lowest-loss defense (<code>-3.094</code> vs <code>-4.305</code>).</sub>
  </p>
  <p align="center">
    <img src="docs/screenshots/play-doudizhu.png" alt="DouDizhu V4.1 play table and structural move breakdown" width="880">
    <br><sub><strong>DouDizhu · DDZ54 (V4.1 distilled + short-endgame solver)</strong>: 41.5 KiB pure-stdlib weights with real-time hand-decomposition explanations.</sub>
  </p>
</details>

---

## One-Command Local Launch

**Requirements**: macOS or Linux (WSL2 on Windows), Python 3.12 (or `uv`); `clang++` and `make` are additionally needed for PP45 play mode.

- **macOS GUI**: Double-click [manage.command](manage.command), select games, and click **"一键部署" (One-Click Deploy)**.
- **CLI**:

```sh
git clone --depth 1 https://github.com/Snseam/playlemma.git
cd playlemma
./playlemma doctor pp45 guandan doudizhu --mode full
./playlemma up pp45 guandan doudizhu --mode full
```

Open **`http://127.0.0.1:8765/`** to play, review decisions step-by-step, and practice lessons.

- **Single game**: `./playlemma up pp45 --mode full`
- **Academy only (zero C++ compiler needed)**: `./playlemma up pp45 guandan doudizhu --mode academy`
- **Lifecycle**: `./playlemma status` · `./playlemma smoke` · `./playlemma update` · `./playlemma rollback` · `./playlemma down`

See [services/README.md](services/README.md) and [deploy/README.md](deploy/README.md) for HTTP API, offline bundle verification, and Docker Compose details.

---

## Reproducible Benchmarks

All figures come from frozen paired seat/team-swap protocols with SHA-256-verified logs. **Self-developed/online baselines** and **external public baselines** are separated cleanly.

### 1. Built-in & Self-Developed Engine Evaluations

| Game | Matchup (Candidate vs. Rival) | Games | Win / 1st-Out | Mean Net / Level | Rival Type |
| --- | --- | ---: | ---: | ---: | --- |
| Paodekuai | `V12 deep` vs `K48` | 12,288 | **52.14%** | **+0.204** | Frozen search baseline |
| Paodekuai | `V13 Specialist` vs `V12 deep` | 8,192 | **50.05%** | **+0.013** | Internal peer |
| DouDizhu | `V4.1` vs `V2` | 384 | **73.18%** | **+2.740** | Prior internal gen |
| DouDizhu | `V4.1` vs `RLCard V1` | 384 | **75.00%** | **+1.536** | External rule port |
| GuanDan | `V2` vs `V1` | 520 | **63.65%** | **+0.777** | Prior internal gen |
| GuanDan | `V2` vs `reserve` | 520 | **76.73%** | **+1.431** | Independent rule baseline |
| GuanDan | `V3` *(offline)* vs `V2` | 520 | **52.31%** | **+0.135** | Current online |
| GuanDan | `V5` *(offline)* vs `AI7` | 1,040 | **53.27%** | **+0.188** | External heuristic |

### 2. Offline Comparative Research vs. External Strong Baselines

> [!NOTE]
> Third-party checkpoints (DouZero, ResNet, PerfectDou, FPDou, HyperDou, DanZero, DanLM, Kuapao) are **never redistributed** in any PlayLemma repository. Offline scripts download them directly from upstream into Git-ignored `cache/`.

| Game | Offline Candidate vs. External Baseline | Games | Win / 1st-Out | Mean Net / Level |
| --- | --- | ---: | ---: | ---: |
| DouDizhu | `V6` vs DouZero ADP | 1,536 | **57.23%** | **+0.277** |
| DouDizhu | `V6` vs DouZero WP | 1,536 | **52.47%** | **+0.344** |
| DouDizhu | `V8.1` vs DouZero ResNet | 8,192 | **51.84%** | **+0.174** |
| DouDizhu | `V8.1` vs PerfectDou | 2,048 | **56.88%** | **+0.440** |
| DouDizhu | `V8.1` vs FPDou (Score) | 2,048 | **53.66%** | **+0.245** |
| DouDizhu | `V8.1` vs FPDou (WP) | 4,096 | **52.32%** | **+0.438** |
| GuanDan | `V5` *(self-contained)* vs DanZero | 520 | 35.38% | −0.910 |
| GuanDan | `V5` *(self-contained)* vs DanLM | 208 | 28.37% | −1.452 |

### 3. Exact Proofs & Endgame Audits

- **Paodekuai**: **28** small-deck exact equilibrium certificates, **15,360** paired starts, and a **2,628-file** SHA-256 archive.
- **DouDizhu**: **26** cooperative endgame equilibrium checks (zero exploitability gap for `V6` and the cooperative solver).
- **GuanDan**: **317** common endgame positions (224 two-player + 93 three-player), with **`0 / 317`** suboptimal moves for `V5`.

<details>
  <summary><strong>Definitions & Score Units (K48 / reserve / V2 / units)</strong></summary>
  <br>
  <ul>
    <li><strong><code>K48</code></strong>: frozen 48-rollout PP45 search reference; <strong><code>reserve</code></strong>: independently coded GuanDan rule baseline (shares no evaluator with V1/V2); <strong><code>V2</code></strong>: prior internal generation per game.</li>
    <li><strong>PP45 net</strong>: remaining cards plus effective bombs (+10) and shutout settlement.</li>
    <li><strong>DouDizhu team net</strong>: landlord or paired-farmer points including bid, bombs, rocket, and spring multipliers.</li>
    <li><strong>GuanDan net level</strong>: single-deal level delta (<code>±3 / ±2 / ±1</code>).</li>
  </ul>
</details>

---

## Three-Tier Architecture & Mirrors

```mermaid
flowchart LR
  GH["GitHub Main Repo<br/>Code · 0.75 MiB Core Weights · 132 Lessons"]
  F["scripts/fetch_assets.py<br/>Python stdlib · SHA-256 Verified"]
  M["PlayLemma-Models<br/>134 Checkpoints · 34.62 MiB"]
  B["PlayLemma-Benchmarks<br/>5 .tar.gz Bundles · Preview Splits"]
  M -->|"HF / ModelScope"| F
  B -->|"HF / ModelScope"| F
  F -->|"Hydrate in-place"| GH
```

| Tier | Contents | Links |
| --- | --- | --- |
| **GitHub Main Repo** | Source code, 0.75 MiB core weights, 132 lessons & deployer | [Repo](https://github.com/Snseam/playlemma) · [v1.0.0](https://github.com/Snseam/playlemma/releases/tag/v1.0.0) |
| **PlayLemma-Models** | 134 research checkpoints (34.62 MiB) + 8 runtime mirrors | [HF](https://huggingface.co/snseam/PlayLemma-Models) · [ModelScope](https://www.modelscope.cn/models/snseam/PlayLemma-Models) |
| **PlayLemma-Benchmarks** | 5 `.tar.gz` bundles (122 MiB / 8,192 files) + preview splits | [HF](https://huggingface.co/datasets/snseam/PlayLemma-Benchmarks) · [ModelScope](https://www.modelscope.cn/datasets/snseam/PlayLemma-Benchmarks) |

```sh
# List asset groups and transfer sizes
python3 scripts/fetch_assets.py list

# Hydrate the full PP45 archive from Hugging Face (or --mirror modelscope in mainland China)
python3 scripts/fetch_assets.py fetch --mirror hf --group pp45-models --group pp45-archive

# Hydrate all checkpoints and benchmark bundles
python3 scripts/fetch_assets.py fetch --mirror hf --group all

# Verify local SHA-256 integrity
python3 scripts/fetch_assets.py status
```

---

## Verification & Research Map

```sh
python3 -B benchmarks/check_archive.py --core
make test-services PYTHON=python3
make test PYTHON=python3
make goals PYTHON=python3
make stage1 PYTHON=python3
```

> Hydrate `pp45-models` + `pp45-archive` for `check_archive.py --full` (2,628 files) & `make audit`; hydrate `guandan-benchmarks` + `doudizhu-benchmarks` for `make check-games`; full 65-test `evolution` suite also requires `pp45-v14` & `pp45-league`.

| Area | Entry Points |
| --- | --- |
| **Continuous Evolution & Arena** | [evolution/README.md](evolution/README.md) · [Architecture](docs/evolution/README.md) · [3-Round Retraining](benchmarks/pp45_evolution/README.md) |
| **Regional Rule Adaptation** | [docs/rule-variants.md](docs/rule-variants.md) (HyperNetwork → self-play → KL-regularized RL) |
| **Paodekuai (PP45)** | [Stage 1 Report](benchmarks/stage1/) · [Small-Deck Equilibria](research/pp45/) · [V12/V13/V14 Diagnostics](projects/pp45/phase2_reports/) |
| **DouDizhu (DDZ54)** | [Math & Endgames](research/doudizhu/) · [V1–V8 Benchmarks](benchmarks/doudizhu/) |
| **GuanDan (GD108)** | [Endgame Proofs](research/guandan/) · [V2–V9 Benchmarks](benchmarks/guandan/) |
| **Pedagogy** | [Prof. G Methodology](prof-g/) · [132 Lessons Index](academy/README.md) |

---

## License & Citation

> [!IMPORTANT]
> PlayLemma's source code, weights, lessons, and game logs are publicly available under the custom **[PlayLemma Non-Commercial + No-Claude License 1.0](LICENSE)**. It is **source-available, not an OSI-approved open-source license**. Personal learning, academic research, non-profit education, and non-commercial evaluation are free; any commercial use requires prior written permission, and Anthropic and its affiliates are excluded. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream boundaries.

See [CITATION.cff](CITATION.cff) or cite:

```bibtex
@software{playlemma2026,
  title  = {PlayLemma: Imperfect-Information Card Game AI, Auditable Benchmarks, and Local Teaching Suite},
  author = {Snseam},
  year   = {2026},
  url    = {https://github.com/Snseam/playlemma}
}
```
