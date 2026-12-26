"""Read the pinned tensor-only checkpoint with an allowlisted pickle reader."""
from collections import OrderedDict
from hashlib import sha256
import io,json,pickle,struct,zipfile
from pathlib import Path
from urllib.request import urlopen
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'cache'
REV='69ea9c37079b0fed1e1aeb9bc81a171a3dce4eea'
SHA='b6a37d604eca06c7b79b77b6d98881181ac17c5ea514f6b1c0fc5b4789194f9e'
URL=f'https://media.githubusercontent.com/media/quincey-z-zhy/run_fast_2p_16/{REV}/checkpoints/best.pt'
class FloatStorage: pass
class Tensor:
 def __init__(self,storage,offset,size,stride,*unused):self.storage,self.offset,self.size,self.stride=storage,offset,size,stride
class Reader(pickle.Unpickler):
 def find_class(self,module,name):
  allowed={('collections','OrderedDict'):OrderedDict,('torch','FloatStorage'):FloatStorage,('torch._utils','_rebuild_tensor_v2'):Tensor}
  if (module,name) not in allowed:raise ValueError(('unapproved pickle global',module,name))
  return allowed[module,name]
 def persistent_load(self,record):
  if not (isinstance(record,tuple) and len(record)==5 and record[0]=='storage' and record[1] is FloatStorage):raise ValueError('unapproved storage')
  return record[2],record[4]
def read(download=False):
 p=CACHE/'best.pt'
 if not p.exists() and download:p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(urlopen(URL,timeout=45).read())
 blob=p.read_bytes()
 if len(blob)!=2000026 or sha256(blob).hexdigest()!=SHA:raise ValueError('checkpoint digest mismatch')
 z=zipfile.ZipFile(io.BytesIO(blob))
 if z.read('best/byteorder')!=b'little':raise ValueError('endianness')
 data=Reader(io.BytesIO(z.read('best/data.pkl'))).load()
 return data,z

def tensors():
 import numpy as np
 data,z=read()
 out={}
 for name,t in data['model_state_dict'].items():
  key,n=t.storage
  buf=z.read('best/data/'+key)
  if len(buf)!=n*4:raise ValueError('storage size')
  base=np.frombuffer(buf,dtype='<f4')
  # All inspected checkpoint layers are contiguous, explicit stride checked.
  stride=[];v=1
  for dim in reversed(t.size):stride.insert(0,v);v*=dim
  if tuple(stride)!=tuple(t.stride):raise ValueError('noncontiguous tensor')
  out[name]=base[t.offset:t.offset+v].reshape(t.size).copy()
 return data,out

def export():
 import numpy as np
 data,weights=tensors()
 names=['shared.0.weight','shared.0.bias','shared.2.weight','shared.2.bias','actor_head.weight','actor_head.bias','critic_head.weight','critic_head.bias','kicker_head.weight','kicker_head.bias']
 expected=[(256,80),(256,),(256,256),(256,),(294,256),(294,),(1,256),(1,),(13,256),(13,)]
 for name,shape in zip(names,expected):
  if weights[name].shape!=shape:raise ValueError((name,weights[name].shape))
 raw=b''.join(weights[k].astype('<f4').tobytes() for k in names)
 (CACHE/'weights.bin').write_bytes(raw)
 meta=dict(revision=REV,checkpoint_sha256=SHA,checkpoint_size=2000026,step=data.get('step'),keys=list(data),tensor_shapes={k:list(weights[k].shape) for k in names},weights_sha256=sha256(raw).hexdigest(),parameter_count=len(raw)//4)
 (ROOT.parent/'runfast_data'/'checkpoint.json').write_text(json.dumps(meta,indent=2)+'\n')
 print(meta)
if __name__=='__main__':read(True);export()
