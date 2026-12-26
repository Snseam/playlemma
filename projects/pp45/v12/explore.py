from .search import *
install()
def choices():
    for e in (11,3):
        yield 'new'+str(e),config('time',e,worlds=32,late_n=92,threshold=8,power=0,prior=6.,bonus=1.)
    yield 'posterior',config('strict',11,power=.5,prior=6.,bonus=1.8,likelihood=dict(last=12,w={'1':.95},mix=.1))
    yield 'newstrict',config('strict',11,power=.78,prior=6.,bonus=1.8)
if __name__=='__main__':
    for tag,c in choices():
        if c['mode']=='time':calibrate(c,tag)
    for tag,c in choices():dev.play(tag,c,'V11',708200001,3072)
