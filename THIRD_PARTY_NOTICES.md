# Third-Party Notices & Upstream Boundaries

PlayLemma's original source code, self-trained weights, teaching banks, and
benchmark archives are licensed under the [PlayLemma Non-Commercial + No-Claude License 1.0](LICENSE).

Third-party model checkpoints, binaries, and external codebases are **NOT**
bundled or redistributed in PlayLemma repositories, Hugging Face repos,
ModelScope repos, or offline release packages. Where evaluation scripts
reference external baselines, users must fetch them directly from the original
upstream sources and comply with each upstream project's license.

## 1. Runtime Dependency

- **NumPy** (`numpy==2.3.5`) — BSD-3-Clause License  
  https://github.com/numpy/numpy

## 2. Adapted Third-Party Code Included in Repository

- **RLCard (`benchmarks/doudizhu/rlcard_v1.py`)** — MIT License  
  Adapted from `datamllab/rlcard@d7d0a957baf4cc7225a50522adb0164bf130a9d0`
  (`rlcard/models/doudizhu_rule_models.py`). The original copyright and MIT
  permission notice are preserved verbatim in `benchmarks/doudizhu/rlcard_v1.py`.

## 3. Referenced External Baselines & Research Sources (Not Bundled)

The following external repositories/checkpoints are referenced only for offline
benchmarking, feature-parity checks, or research comparison. All downloaded
files stay inside Git-ignored `cache/` directories:

| Project | Game | Upstream Source | License / Usage Note |
| --- | --- | --- | --- |
| **Kuapao** | PP45 | `xukuih-tech/Kuapao` | External baseline & partial imitation signal during PP45 research; distributed PP45 runtime models do not bundle Kuapao weights. |
| **DouZero** | DouDizhu | `kwai/DouZero` | Apache-2.0. Used as offline baseline and teacher rollouts for compact student V4/V4.1 (`engines/doudizhu/compact.json`). |
| **AlphaDou (DouZero ResNet baseline)** | DouDizhu | `RuBP17/AlphaDou` | GPL-3.0. Referenced only as an external checkpoint downloaded at evaluation time into `cache/`; no GPL source code is redistributed here. |
| **PerfectDou** | DouDizhu | `Netease-Games-AI-Lab-Guangzhou/PerfectDou` | External ONNX & codec evaluated offline in `cache/`; not bundled. |
| **FPDou** | DouDizhu | arXiv:2612.39450 / public weights | External checkpoint evaluated offline in `cache/`; not bundled. |
| **HyperDou** | DouDizhu | `ysyms/HyperDou` | External BF16 weights evaluated offline in `cache/`; not bundled. |
| **DanZero / DanZero+ / AI7** | GuanDan | `submit-paper/Danzero_plus` | External weights/heuristics evaluated offline in `cache/`; not bundled. |
| **DanLM** | GuanDan | `dashidhy/DanLM` | Apache-2.0 with Section 10 Non-Commercial Restriction. Used strictly for local non-commercial research (`benchmarks/guandan/belief/` and `benchmarks/guandan/proposals/`). DanLM weights are not bundled; derived ranker (`ranker.json`) remains strictly non-commercial. |
| **OpenSpiel / FilterPy** | General | `google-deepmind/open_spiel`, `rlabbe/filterpy` | Referenced for architecture/resampling methodology only (Apache-2.0 / MIT). |
