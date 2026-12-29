# PlayLemma · 弈算经

**Master the game. Understand every move.**

[中文](README.md) · [ModelScope](https://www.modelscope.cn/models/snseam/PlayLemma-Models) · [Hugging Face](https://huggingface.co/snseam/PlayLemma-Models) · [Release v1.0.0](https://github.com/Snseam/playlemma/releases/tag/v1.0.0) · [Benchmarks](benchmarks/)

PlayLemma studies decision-making in board and card games. We derive mathematical questions directly from the rules, train and verify game-playing engines, and have **Prof. G (Professor Gambit)** turn pivotal decisions into lessons players can verify, practice, and transfer.

![PlayLemma local play, move-by-move analysis, and academy practice](docs/screenshots/demo.gif)

## Model Performance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-en-dark.png">
  <img alt="PlayLemma benchmark performance versus per-move latency" src="docs/assets/benchmarks-en-light.png" width="100%">
</picture>

[Paired comparison and profile limits](benchmarks/paired-release.md) · PP45 P3, GD108 V12 Omni, DDZ54 V9, V8.1 and D4.

| Game | Engine | Opponent / Metric | Games | Win / 1st-Out | Net / Level | Latency |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| PP45 | **V12 deep** *(online)* | K48 baseline | 12,288 | **52.14%** | **+0.204** | 15.5 ms |
| DDZ54 | **[V9](benchmarks/doudizhu/v9_acceptance.json)** | V4.1 | 1,020 | **75.10%** | **+4.288** | 3.52 ms |
| DDZ54 | **V4.1** *(legacy)* | V2 / RLCard V1 | 384 | **73.2% / 75.0%** | **+2.74 / +1.54** | 0.92 ms |
| DDZ54 | **V8.1** *(offline)* | PerfectDou / FPDou / ResNet | 16,384 | **51.8%–56.9%** | **+0.17–+0.44** | 5.1 ms |
| GD108 | **V2** *(standard)* | V1 / reserve | 520 | **63.7% / 76.7%** | **+0.78 / +1.43** | 75 µs |
| GD108 | **V5** *(offline)* | 317 common endgames | 317 | **100.0%** *(0 errors)* | — | 168 µs |

All evaluations use paired seat-swap or team-swap deals with SHA-256 verification. Full protocols and additional versions (`V11`, `V13`, `V5/V6`, `V3`, etc.) live in [benchmarks/](benchmarks/).

## Quick Start

On macOS, double-click [manage.command](manage.command), select the games you want, click deploy, and open [127.0.0.1:8765](http://127.0.0.1:8765/) for live play, move-by-move review, and interactive drills.

Or start from the repository root via CLI. Requires Python 3.12 (or `uv`); Paodekuai play also needs a C++17 compiler. Use `--mode academy` for drills only, or `--mode engine` for play and review only.

```sh
./playlemma up pp45 guandan doudizhu --mode full
./playlemma status
./playlemma smoke
```

Pass a single game name to launch just one table, or `--offline` when using cached wheels/bundles. Manage upgrades with `./playlemma update`, `./playlemma rollback`, and `./playlemma down`.

| Game & Rules | Engines | Try at the Table |
| --- | --- | --- |
| [Paodekuai · PP45](projects/pp45/) | [V12 deep, P3, V11 & three objectives](engines/pp45/) | Compare win-first vs. net-score play across [101 one-card drills](academy/) |
| [GuanDan · GD108](projects/guandan/) | [V12 Omni, V2 remaining-card search & V1](engines/guandan/) | Wildcard combos, passing lead to partner, and [13 drills](academy/guandan/) |
| [DouDizhu · DDZ54](projects/doudizhu/) | [V9 belief search and fast play](engines/doudizhu/) | From bidding to peasant coordination across [18 drills](academy/doudizhu/) |

[Web UI & HTTP API](services/) · [Deployment & Offline Bundles](deploy/) · [Reproducible Benchmarks](benchmarks/)

## 001　[Paodekuai · PP45](projects/pp45/)

Two players, 45 cards — 15 each plus 15 hidden out-of-play cards. You hold `3457777` and your opponent is down to a single card: you can go out immediately with four-plus-three, or lead the bomb first. **If your goal is net score rather than just winning first, which line do you take?**

[Lesson 1](academy/pp45-01.md) · [Paired Arena](arena/) · [Small-Deck Equilibria](research/pp45/) · [Full-Rule Study](research/pp45_full/) · [Three-Objective Engines](engines/pp45/) · [100 Drills](academy/pp45/) · [Rules](projects/pp45/reports/rules.txt)

```sh
make lesson
make goals
make practice ARGS="--count 5 --objective net"
```

`win` maximizes finishing first, `net` maximizes net score, and `balanced` rewards both. The commands above require only the Python 3.12 standard library; full stage reports live in [benchmarks/stage1/](benchmarks/stage1/) and [benchmarks/v14/](benchmarks/v14/).

## 002　[GuanDan · GD108](projects/guandan/)

Four players, two decks, partners across the table. Levels advance from `2` to `A` with heart level-cards as wildcards, and each round's finish order sets the next round's tribute and lead. **Why break a bomb to complete a straight in one position, yet surrender tempo to your partner in another?**

[Lessons & Drills](academy/guandan/) · [Endgame Proofs](research/guandan/) · [Team-Swap Benchmarks & V3](benchmarks/guandan/)

## 003　[DouDizhu · DDZ54](projects/doudizhu/)

Three players, one deck, no wildcards, ascending bidding with cooperative peasants. **Does win probability as landlord alone tell you whether to bid higher?** Train a bidding model and test it on independent deals.

[Lessons & Drills](academy/doudizhu/) · [Bidding & Endgame Proofs](research/doudizhu/) · [Seat-Rotation Benchmarks & V3](benchmarks/doudizhu/) · [V4.1 Follow-up](benchmarks/doudizhu/followup.json)

## From Questions to Practice

- [Regional Rule-Variant Adaptation](docs/rule-variants.md) — When a single rule changes, what computation transfers, how should a policy adapt, and how do you prove it improved?
- [PP45 Parameter Transfer](benchmarks/pp45_transfer/) — Change the bomb bonus from 1 to 2: how does the optimal play shift on the same hand?
- [Post-Transfer Self-Play](benchmarks/pp45_adapt/) — Does 128, 512, or 1,024 games of adaptation beat zero-shot transfer?
- [KL-Regularized Reinforcement Learning](benchmarks/pp45_kl/) — Does constraining policy drift prevent regression?
- [State-Dependent Regularization](benchmarks/pp45_dynamic/) — When new rules shift action preferences, where should the policy explore vs. stay anchored?
- [Continuous Evolution & Gating](evolution/) — Automated match sampling, gating, and rollback loop.

| Entry | Example in Paodekuai |
| --- | --- |
| [Prof. G](prof-g/) | How to separate rule facts, exact calculation, and assumptions when explaining a move. |
| [Research](research/) | What is first-mover advantage worth, and how do opening cards and passes shift value? |
| [Engines](engines/) | `V11` for low latency, `V12 deep` as reference, and `V13` / `League13` challengers. |
| [Academy](academy/) | Two worked lectures plus 100 one-card drills scored by objective. |
| [Arena](arena/) | Play both seats of the same deal and inspect the turn-10 Q vs. K choice. |
| [Benchmarks](benchmarks/) | Frozen protocols, paired results, compute budgets, and conclusion boundaries. |

## Weights & Full Archives

This repository includes the `0.75 MiB` core runtime weights and all 132 public lessons so you can run immediately after cloning. Historical checkpoints, rule-adaptation models, and full replay archives are mirrored identically on ModelScope and Hugging Face:

| Asset | Mirrors | Contents |
| --- | --- | --- |
| **PlayLemma-Models** | [ModelScope](https://www.modelscope.cn/models/snseam/PlayLemma-Models) · [Hugging Face](https://huggingface.co/snseam/PlayLemma-Models) | 142 files · `34.6 MiB` (V8–V14, rule adapters, DDZ/GD models) |
| **PlayLemma-Benchmarks** | [ModelScope](https://www.modelscope.cn/datasets/snseam/PlayLemma-Benchmarks) · [Hugging Face](https://huggingface.co/datasets/snseam/PlayLemma-Benchmarks) | 132 interactive lessons + 8,192 archived files (`122 MiB`) |

```sh
# Fetch on demand with SHA-256 verification (--mirror hf or --mirror modelscope)
python3 scripts/fetch_assets.py list
python3 scripts/fetch_assets.py fetch --mirror hf --group pp45-models --group pp45-archive
python3 -B benchmarks/check_archive.py --full
```

## License & Citation

PlayLemma is released under the custom **[PlayLemma Non-Commercial + No-Claude License 1.0](LICENSE)** (source-available, non-commercial; not an OSI-approved open-source license). Personal learning, academic research, non-profit teaching, and non-commercial evaluation are permitted without fee; commercial use requires prior written permission, and Anthropic and its affiliates are excluded. Third-party attributions are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

<details>
<summary>BibTeX</summary>

```bibtex
@software{playlemma2026,
  title   = {PlayLemma: Research, Engines, Benchmarks, and Pedagogy for Imperfect-Information Card Games},
  author  = {Snseam},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/Snseam/playlemma}
}
```

</details>
