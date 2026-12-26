"""Render results from verified match records. No match decisions are made here."""
from .audit import read,D,ROOT,require,save
from .player import HASHES,load_spec
from .contest import digest
import json
from pathlib import Path
from challenge.stats import _summary
def render():
    lines=[]
    def add(*args):lines.extend(args)
    flags={};data={};rows=[];n=0
    for mode,title in [('pure','纯网络'),('strict','相同搜索量'),('time','共同时间上限')]:
        folder=D/('formal-'+mode)
        result=read(folder/'audit.json')
        require(result['verified'] and len(result['matches'])==4,mode)
        flags[mode]=result['passed'];data[mode]={}
        for op in ['V11','K48']:
            games=[]
            for batch in 'AB':
                name=op+'-'+batch
                x=result['matches'][name]
                n+=x['games']
                def interval(k,b):
                    m=x[k];return f"{m['mean']*b:.3f} [{m['ci95'][0]*b:.3f}, {m['ci95'][1]*b:.3f}]"
                rows.append('| '+' | '.join([title,op if mode!='pure' or op=='V11' else 'Kuapao 纯网',batch,str(x['games']//2),interval('win',100),interval('net',1),'通过' if x['passed'] else '未过','通过' if x['adjusted_pass'] else '未过'])+' |')
                games.extend(json.loads(row)['games'] for row in (folder/name/'games.jsonl').open())
            data[mode][op]=_summary(games,draws=20000,seed=932651)
    save(D/'combined.json',dict(passed=flags,games=n,descriptive=data))
    add('# PP45 V12 实验报告','',f'三档主赛共 {n:,} 局。纯网在两批牌上均胜过两个纯网对手。相同搜索量和共同时间上限两档未能稳定战胜两个基线，低延迟实战保留 V11。','',
        '## 正式赛','',
        '每行单位为同一副牌换座两局，固定牌和先手，场均净分从 V12 视角计算。方括号内为按整副重采样 20,000 次的双侧 95% 区间。每批胜率下界须超过 50%，净分下界须超过 0。最后一列另以 24 项 Bonferroni 校正、100,000 次重采样检验，置信水平约 99.792%。开发牌不参与正式统计。','',
        '| 模式 | 对手 | 批 | 副数 | 胜率 % | 场均净分 | 双指标 | 校正后 |','|---|---|---|---:|---|---|---|---|',*rows,'',
        '两个批次合并只用于描述。每个模式对两位对手复用同一批发牌，不能把两位对手的结果当成独立重复。三种模式分别冻结，纯网先行，搜索用了不同的新种子。','',
        '## 资源与对照','',
        '同机单线程，预热后随机交错执行 1,200 个非强制局面。每次调用前清理共享 Python 缓存。计入采样、推断、网络、续打与残局。计时集按六个阶段分层等量，均值不等于实战自然频率。20 ms 只记录超时，不截断。','',
        '| 策略 | CPU 均值 ms | 墙钟均值 ms | 墙钟 P50 | P95 | 超过 20 ms |','|---|---:|---:|---:|---:|---:|')
    for k,y in read(D/'formal-time/audit.json')['timing'].items():
        w=y['wall_ms']
        add(f"| {k} | {y['thread_cpu_ms']['mean_ms']:.3f} | {w['mean_ms']:.3f} | {w['p50_ms']:.3f} | {w['p95_ms']:.3f} | {w['over_limit']}/{w['n']} |")
    add('','共同时间上限按两个基线中较快者计算，V12 的线程 CPU 及墙钟均值均须不超标。这项测试没有按对手分别用满各自预算。完整 K48 使用原始 Kuapao 推理与 48 份假设，不用 K8 代替。','',
        '纯网仅比较各自动作得分，禁用终局快捷判断。严格搜索将 V11 原本的严格 8 份扩到 48 份，各取本方前五个候选，不按分差截断，不用额外残局求解。能直接走完时提前结束，单张精确枚举，合法假设不足时保留实际数量。V12 用行为后验对相同分布采出的假设加权。局面路径和候选数量不同，实际续打总数有差异。','',
        '| 模式 | 对手 | 批 | V12 续打 | 对手续打 |','|---|---|---|---:|---:|')
    for mode in ('strict','time'):
        for name,x in read(D/('formal-'+mode)/'audit.json')['matches'].items():
            a,b=x['counts']
            add(f"| {mode} | {name[:-2]} | {name[-1]} | {a['rollouts']:,} | {b['rollouts']:,} |")
    add('','## 从胜率到得分','',
        '以同牌换座两局第一个动作分歧划分。该分组能定位净分集中在哪些牌局，不能推断换掉该手后的因果收益。普通分不含全关。','',
        '| 预算 | 对手 | 总净分 | 普通分 | 全关分 | 炸弹分 | 首手分歧副数 | 该组净分 |','|---|---|---:|---:|---:|---:|---:|---:|')
    for mode in ['strict','time']:
        for op in ['K48','V11']:
            a=read(D/('formal-'+mode)/('attribution-'+op+'.json'))
            x=a['total'];o=a['open']
            require(x['score']==data[mode][op]['total_net'],'attribution')
            add(f"| {mode} | {op} | {x['score']} | {x['ordinary']} | {x['shutout']} | {x['bombs']} | {o['deals']} | {o['score']} |")
    add('',(ROOT/'v12/NOTES.md').read_text(),'','## 冻结文件','')
    for m,h in HASHES.items():add(f'- `v12_data/formal-{m}/protocol.json`  SHA-256 `{h}`')
    overview=['## 各档合并表现','',
                 '以下为 A、B 合并后的描述值，验收按下表各批独立判定。纯网列的 Kuapao 关闭搜索，其余两档使用完整 K48。','',
                 '| 模式 | 对 V11 胜率 | 净分 | 对 Kuapao 胜率 | 净分 |','|---|---:|---:|---:|---:|']
    for m,title in [('pure','纯网'),('strict','48 × 5'),('time','共同时间上限')]:
        a,b=data[m]['V11'],data[m]['K48']
        overview.append(f"| {title} | {a['win_rate']['mean']:.2%} | {a['net']['mean']:+.3f} | {b['win_rate']['mean']:.2%} | {b['net']['mean']:+.3f} |")
    lines[4:4]=overview+['']
    (ROOT/'phase2_reports/V12.md').write_text('\n'.join(lines)+'\n')
    print(n,flags)
if __name__=='__main__':render()
