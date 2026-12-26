"""Render the measured T4 scaling curve on the original Mac. Only depends on Pillow."""
from PIL import Image,ImageFont,ImageDraw
from .verify import read,DATA,ROOT
from pathlib import Path
from functools import lru_cache

@lru_cache(None)
def font(size,face):
    path={'cn':'STHeiti Medium.ttc','number':'Supplemental/Arial Bold.ttf','regular':'Supplemental/Arial.ttf'}[face]
    return ImageFont.truetype('/System/Library/Fonts/'+path,size*2,index=int(face=='cn'))

def render():
    r=read(DATA/'usage.json')
    w,h=1180,705
    bg='#f5f7fa';ink='#122e40';muted='#486274';accent='#00745f'
    im=Image.new('RGB',(w*2,h*2),bg);d=ImageDraw.Draw(im)
    def text(x,y,s,n=19,c=ink,face='cn',anchor='lm'):
        d.text((x*2,y*2),str(s),font=font(n,face),fill=c,anchor=anchor)
    def rect(x,y,width,height,fill,rounding=0):
        d.rounded_rectangle((x*2,y*2,(x+width)*2,(y+height)*2),radius=rounding*2,fill=fill)
    rect(0,0,1180,9,accent)
    text(48,48,'PP45    /    V11      ·      TESLA T4',17,accent,'number')
    text(1132,48,'2026-12-26     GPU BENCHMARK',15,muted,'number','rm')
    text(48,104,'4 个进程的对弈吞吐接近单进程的两倍',37)
    text(48,151,'每档重跑同一批 4,096 局，按两轮耗时的中位数计算吞吐。8 次测试的逐手记录完全一致。',19,muted)
    rect(44,192,1092,323,'#ffffff',17)
    for x,s,a in [(76,'并发进程','lm'),(223,'吞吐量（局/秒）','lm'),(772,'平均 GPU 利用率','rm'),(933,'峰值显存','rm'),(1103,'完成用时','rm')]:
        text(x,226,s,18,muted,'cn',a)
    rect(72,252,1036,1,'#dce5ea')
    for i,(k,m) in enumerate(r['game_trials'].items()):
        y=284+61*i
        if k=='4':rect(57,y-27,1066,54,'#e2f6f1',10)
        color=accent if k=='4' else ink
        text(89,y,k,24,color,'number')
        if k=='4':text(121,y,'默认',16,accent)
        length=310*m['rate']/210
        rect(221,y-10,length,20,accent if k=='4' else '#7297af',3)
        text(232+length,y,f"{m['rate']:.1f}",21,color,'number')
        text(772,y,f"{m['gpu']['mean']:.1f}%",22,color,'number','rm')
        text(933,y,f"{m['gpu']['peak_mib']:,.0f} MiB",20,color,'regular','rm')
        text(1103,y,f"{m['median_s']:.2f} s",20,color,'regular','rm')
    text(49,561,'4 进程独立复测',21,accent)
    text(270,561,'8,192 局新牌，209.0 局/秒，GPU 平均利用率 88.4%，峰值显存 2,097 MiB。',20)
    text(49,607,'训练标签并行生成',21,accent)
    text(270,607,'每秒续打从 93,762 次提高到 108,242 次，等量任务吞吐增加 15.4%。',20)
    rect(47,644,1086,1,'#cddbe4')
    text(48,673,'计时包含进程启动、加载和对弈，另行复盘。GPU 每 0.5 秒采样一次。正式棋力比较使用同机单线程。',16,muted)
    im.resize((w,h),Image.Resampling.LANCZOS).save(ROOT/'phase2_reports/V11-T4.png')
if __name__=='__main__':render()
