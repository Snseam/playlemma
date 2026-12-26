"""Add the pre-registered single-opponent cost comparison as a distinct appendix."""
from .audit import D,ROOT,read,digest,require,save
from .deep import HASH
from challenge.stats import _summary
import json
def main():
    folder=D/'paired-k48'
    audit=read(folder/'audit.json')
    result=read(folder/'summary.json')
    require(audit['verified'] and result['protocol_sha256']==HASH,'secondary audit')
    ylim=read(D/'sensitivity28.json')
    report=ROOT/'phase2_reports/V12.md'
    s=report.read_text().split('\n## 单独匹配 K48 耗时')[0].rstrip()
    lines=['','## 单独匹配 K48 耗时','',
        '这是根据独立开发结果新增的次要检验，使用全新牌，未改变主赛门槛。V12 使用同一套主网和续打网，允许用到完整 K48 的平均 CPU 和墙钟上限。按阶段抽 544 或 576 份相容暗牌，保留至多 6 个候选。此档超出 V11 的时限和 48×5 的预算。只与完整 K48 比较。','',
        '| 策略 | 平均 CPU ms | 平均墙钟 ms | 墙钟 P50 | P95 | 超过 20 ms |','|---|---:|---:|---:|---:|---:|']
    for k,y in audit['timing'].items():
        w=y['wall_ms']
        lines.append(f"| {k} | {y['thread_cpu_ms']['mean_ms']:.3f} | {w['mean_ms']:.3f} | {w['p50_ms']:.3f} | {w['p95_ms']:.3f} | {w['over_limit']}/{w['n']} |")
    lines+=['','| 批次 | 局数 | 胜率及 95% 区间 % | 净分及 95% 区间 | V12 续打 | K48 续打 | 28 项校正后双过线 |','|---|---:|---|---|---:|---:|---|']
    games=[]
    for name,x in result['matches'].items():
        def fmt(k,b):
            a=x[k];lo,hi=a['ci95']
            return f"{a['mean']*b:.3f} [{lo*b:.3f}, {hi*b:.3f}]"
        adj=ylim['paired-k48-'+name]['passed']
        lines.append(f"| {name[-1]} | {x['games']} | {fmt('win_rate',100)} | {fmt('net',1)} | {x['counts'][0]['rollouts']:,} | {x['counts'][1]['rollouts']:,} | {'是' if adj else '否'} |")
        games.extend(json.loads(row)['games'] for row in (folder/name/'games.jsonl').open())
    both=_summary(games,draws=20000,seed=3124);save(folder/'combined.json',both)
    passed='通过' if audit['passed'] else '未通过'
    lines+=['',f"两批合计 {len(games)*2:,} 局，胜率 {100*both['win_rate']['mean']:.3f}%，场均净分 {both['net']['mean']:+.3f}。按每批两个 95% 下界判定，{passed}。全部 28 项的校正区间见 v12_data/sensitivity28.json。",'',
    f'协议 SHA-256 `{HASH}`。复核运行 `python3 -B -m v12.verify_extra`。独立出牌入口见 v12/DEEP.md。']
    trace=read(D/'trace.json')
    replay=trace['replay']
    prefix='附加检验共 '
    short=f"{prefix}{both['games']:,} 局。单独按完整 K48 的平均耗时配给搜索，V12 胜率 {both['win_rate']['mean']:.2%}、场均净分 {both['net']['mean']:+.3f}，两批验收{passed}。这档未按 V11 的时限测试。详见文末。"
    s='\n'.join(row for row in s.splitlines() if not row.startswith(prefix))
    s=s.replace('## 各档合并表现',short+'\n\n## 各档合并表现')
    lines+=['','### 结果的适用范围','']
    for group,title in [('formal-pure-','纯网对两位纯网对手的四组'),('paired-k48-','单独匹配 K48 耗时的两组')]:
        ys=[v for k,v in ylim.items() if k.startswith(group)]
        require(len(ys)==(4 if group=='formal-pure-' else 2),'endpoint count')
        lines.append(f"{title}比较，纳入全部 28 项指标的 Bonferroni 校正后，最小胜率下界为 {min(y['win'][0] for y in ys):.3%}，最小场均净分下界为 {min(y['net'][0] for y in ys):+.4f}。")
    n=sum(x['counts'][0]['rollouts'] for x in result['matches'].values())
    k=sum(x['counts'][1]['rollouts'] for x in result['matches'].values())
    lines+=['',f'大预算档实际续打总数约为 K48 的 {n/k:.2f} 倍。原生小网络使更多续打能够在均值预算内完成。墙钟 P95 高于 K48，若有硬时限需重新验证。两档还存在候选数、后验和分值权重的差别，不能把提升全部归因于样本数。','',
        '国1 另用两批开发牌锁定复测，共 16,384 局，胜率 52.283%，场均净分 +0.189。未并入本机结果。详见[独立复测和清理记录](../fleet_v12_data/REPORT.md)。','',
        f"主赛与附加检验合计 {replay['games']:,} 局，裁判复核 {replay['actions']:,} 步。共 {trace['formal_unique_deals']:,} 副不同发牌，主赛按设计在两个对手间共用。对照本次训练与验证、开发赛和正式计时局面，按种子以及忽略座次的两手牌均未发现交叉。见 v12_data/trace.json。"]
    report.write_text(s+'\n'+'\n'.join(lines)+'\n')
    print(short)
if __name__=='__main__':main()
