# PP45 二期 · 从这里开始

- [V10 三轮训练、T4 调度与正式对战](V10.md)
- [二期结论和主要对战](phase2_reports/RESULTS.md)
- [V9 逐手教学复盘](phase2_reports/replay9.html)　[批次数据表](phase2_reports/benchmarks.csv)
- [本地选牌接口](compact/PLAYER.md)　[复核和重训](phase2_reports/REPRODUCE.md)
- [策略与训练](phase2_reports/TRAINING.md)　[用时](phase2_reports/TIMING.md)　[跨规则对手](phase2_reports/RUNFAST.md)
- [一期原始说明](PHASE1.md)　[规则快照](reports/rules.txt)

```sh
python3 -B -m compact.standalone --build --play
python3 -B -m compact.review v9-A 131173008 --seat 0 --ply 1
```

第一条只编译本地 V9 并自对弈。第二条从已保存的真实比赛逐手重算。完整统计复核无需联网。只有主动运行带下载的对手构建、重新请求 Codex 的实战，才需要访问网络。
