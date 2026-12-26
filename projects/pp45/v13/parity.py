from .player import *
from pp45.engine import deal
import gzip
def check():
    f=Response()
    archive=np.load(D/'label/labels00.npz')
    q,z=archive['q'],archive['z']
    n=paths=delta=0;err=0.
    for row in gzip.open(D/'traces.gz'):
        for g in json.loads(row):
            s=deal(g['seed'])
            for a in g['steps']:
                v=View.from_state(s)
                if v.seat!=g['seat'] and len(v.actions)>1 and v.opp_n>=2 and finish(v,True) is None:
                    h=sample_hands(v.hand,v.opp_n,v.history,v.seat,128)
                    if len(h)==128:
                        obs=q[n];k=int(obs[5]);ids=obs[6:6+k].astype(int).tolist()
                        y=f.root.infer(v,(),0)[0]
                        assert obs[0]==g['seed'] and ids==sorted(range(len(y)),key=lambda i:-y[i])[:6]
                        err=max(err,float(abs(obs[6+k:6+2*k]-np.asarray(y)[ids]).max()))
                        f.roller.lib.fast11_init(f.light.ctypes.data_as(C.POINTER(C.c_float)),len(f.light))
                        values=f.roller.evaluate(v,ids,h+(s.hands[g['seat']],))
                        delta+=int(np.any(z[n,:k]!=np.asarray(values).transpose(0,2,1),axis=2).sum())
                        paths+=k*129;n+=1
                s=s.play(v.actions[a])
        if n>=256:break
    out=dict(positions=n,rollouts=paths,max_root_error=err,changed_rollouts=delta)
    print(out);write(D/'parity.json',out)
    assert err<1e-5 and delta==0
if __name__=='__main__':check()
