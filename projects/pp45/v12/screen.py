from .dev import *
def student(tag,mode,**extra):
    fn='v12_data/'+tag+'.bin'
    return dict(model='V12',mode=mode,root=fn,sha256=digest(ROOT/fn),**extra)
def main():
    for epoch in [1,3,6,10]:
        play(f'fit1-e{epoch}',student('fit1/e'+str(epoch),'pure'),'V11',707100001,4096)
    for op in ['V11','K48']:
        play(f'strong-{op}',student('fit1/e6','pure'),op,707300001,8192)
if __name__=='__main__':main()
