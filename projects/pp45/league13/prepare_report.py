"""Assemble exact test additions without changing any policy or evaluation."""
from .trees import D
from v13.evidence import read
def main():
    path=D.parent/'phase2_reports/League13.md'
    s=path.read_text()
    a=read(D/'new-local.json');m=a['means'];d=a['delta']['specialist'][0]
    block=f"""### 追加版独立复验

在另取的 32 个前缀上，净分可利用度分别为 deep {m['deep'][0]:.5f}、Specialist {m['specialist'][0]:.5f}、League {m['safe'][0]:.5f}、Adaptive {m['adaptive'][0]:.5f}。Adaptive 相对 Specialist 的配对变化为 {d['mean']:+.5f}，95% 区间 [{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}]。四者的胜率可利用度依次为 {m['deep'][1]:.3f}、{m['specialist'][1]:.3f}、{m['safe'][1]:.3f}、{m['adaptive'][1]:.3f} 个百分点。该组与首轮使用的前缀不同，跨组绝对数值不能直接比较。[32 个新残局](../league13_data/new-local.json)

"""
    assert '### 追加版独立复验' not in s
    s=s.replace('## 3　',block+'## 3　')
    s=s.replace('[主训练曲线]', '''对 144 个残局另用 CPU 独立实现复算。第 1 轮纯自弈的两项均值与 GPU 差异超过预设 0.000002 分，最大差异为 0.00000910 分，尚未确认具体原因。第 8、32、256 轮的净分可利用度差值均小于 0.00000011 分。第 256 轮的表格平均策略在 CPU 上为 0.00000587 分，在 T4 上为 0.00000577 分。两者均不代表蒸馏后的实战网络精度。随机取样之外还检查了前 6 个测试残局的 1,736 个信息集，网络批量与单手选择一致。[数值核验](../league13_data/solver-check.json)

[主训练曲线]''')
    s=s.replace('侧线未能通过香1的 SSH 握手，本轮国1、国2未接收任务，CI 未改动。','以下侧线验证是在 SSH 跳板握手超时期间完成的，不计作国1、国2的实测。')
    path.write_text(s)
if __name__=='__main__':main()
