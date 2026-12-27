"""Offline V8.2. Pass --fixed for the one-point contract or use shared bid123."""
from unittest.mock import patch

from benchmarks.doudizhu import v7_play
from benchmarks.doudizhu.v8.ceiling import AuctionPolicy, Policy

if __name__ == "__main__":
    with patch.dict(v7_play.REASONS, {"handoff":"公开信息能确定队友整手翻倍走完",
                                     "defer":"仍可能翻倍，保留原网络选择",
                                     "win_advisor":"普通动作经胜率复核后改选"}):
        v7_play.main(Policy,AuctionPolicy,__doc__)
