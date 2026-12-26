"""Synthetic smoke test and startup probe, never used as a training result."""
import time,torch,json
from .models import make,parameter_count
from pathlib import Path
def probe():
    torch.set_num_threads(1)
    outputs=[]
    for name in 'MLT':
        model=make(name).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.0001,fused=True)
        n=512
        data=[torch.randn(*s,device='cuda') for s in ((n,13,16),(n,8,64),(n,32),(n,16,128))]
        data.insert(2,torch.arange(n,device='cuda')%9)
        torch.cuda.reset_peak_memory_stats()
        for j in range(26):
            if j==6:torch.cuda.synchronize();t=time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):v=model(*data)
            loss=v.float().square().mean()
            loss.backward();opt.step()
        torch.cuda.synchronize()
        r=dict(model=name,params=parameter_count(model),seconds=time.perf_counter()-t,batch=n,repeats=20,peak=torch.cuda.max_memory_allocated(),loss=float(loss.detach().cpu()))
        print(r,flush=True);outputs.append(r)
    Path('v10_data/probe.json').write_text(json.dumps(outputs,indent=2))
if __name__=='__main__':probe()
