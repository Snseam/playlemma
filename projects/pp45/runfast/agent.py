"""Frozen run_fast_2p_16 policy adapted to the authoritative PP45 action set."""
from collections import Counter,defaultdict
import ctypes as C
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from pp45.engine import DECK,PASS,RANKS,remove
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'cache'
SCALE=(4,)*11+(3,1)
FORM={'pass':0,'single':1,'pair':2,'pairs':3,'triple':4,'plane':5,'four':6,'straight':7,'bomb':8}
PAIRS={(n,s):j for j,(n,s) in enumerate(((n,s) for n in range(2,8) for s in range(3,16-n)),26)}
PLANES={(n,k,s):j for j,(n,k,s) in enumerate(((n,k,s) for n in range(2,5) for k in range(3) for s in range(3,16-n)),113)}
STRAIGHTS={(n,s):j for j,(n,s) in enumerate(((n,s) for n in range(5,13) for s in range(3,16-n)),247)}

def face(r):return 15 if r==16 else r

@lru_cache(maxsize=30000)
def semantics(m):
 """Return representable (head index, main ranks, wing cards) decompositions."""
 if m==PASS:return ((0,(),()),)
 f=face(m.rank);n=len(m.cards)
 if m.kind=='single':return ((1+f-3,(m.rank,),()),)
 if m.kind=='pair':return ((14+f-3,(m.rank,),()),)
 if m.kind=='bomb':return ((283+f-3,(m.rank,),()),)
 if m.kind=='straight':return ((STRAIGHTS[n,f-n+1],m.cards,()),)
 if m.kind=='pairs':return ((PAIRS[n//2,f-n//2+1],tuple(set(m.cards)),()),)
 if m.kind=='triple':return ((77+(n-3)*12+f-3,(m.rank,),tuple(r for r in m.cards if r!=m.rank)),)
 if m.kind=='four':return ((203+(f-3)*4+n-4,(m.rank,),tuple(r for r in m.cards if r!=m.rank)),)
 if m.kind=='plane':
  c=Counter(m.cards);out=[]
  for length in range(2,5):
   main=tuple(range(m.rank-length+1,m.rank+1))
   if not all(c[r]==3 for r in main):continue
   wings=tuple(r for r in m.cards if r not in main)
   if len(wings) not in (0,length,2*length):continue
   key=length,len(wings)//length,f-length+1
   if key in PLANES:out.append((PLANES[key],main,wings))
  return tuple(out)
 raise ValueError(m)


def context(m):
 n=len(m.cards);f=face(m.rank)
 if m.kind=='straight':return f-n+1,f,0
 if m.kind=='pairs':return f-n//2+1,f,0
 if m.kind=='plane':
  # The upstream encoder clips total wing count to three in the observation.
  # Valid live PP45 planes have exactly five cards per group.
  length=max(2,n//5)
  return f-length+1,f,n-3*length
 if m.kind=='triple':return f,None,n-3
 if m.kind=='four':return f,None,n-4
 return f,None,0


def encode(v):
 x=[0.]*80
 h=Counter(v.hand)
 remaining=Counter(DECK)
 for _,m in v.history:remaining.subtract(m.cards)
 for i,r in enumerate(RANKS):
  x[i]=h[r]/SCALE[i];x[13+i]=remaining[r]/SCALE[i]
 x[65]=float(v.target is None);x[66]=float(v.seat)
 if v.target:
  s,e,k=context(v.target)
  x[26+FORM[v.target.kind]]=1.
  x[35+s-3]=1.
  if e is not None:x[48+e-3]=1.
  x[61+min(k,3)]=1.
 ub=[1.]*13
 for j,(actor,m) in enumerate(v.history):
  if m!=PASS or actor==v.seat or not j:continue
  prev=v.history[j-1][1]
  if prev==PASS:continue
  s,_,_=context(prev)
  bound=0 if prev.kind=='single' else 1 if prev.kind=='pair' else 2 if prev.kind=='triple' else 3 if prev.kind in ('four','bomb') else None
  if bound is None:continue
  upper=16 if bound==0 else 15 if bound<=2 else 14
  for f in range(s+1,upper):ub[f-3]=min(ub[f-3],bound/SCALE[f-3])
 x[67:]=ub
 return x


class Agent:
 def __init__(self):
  meta=json.loads((ROOT.parent/'runfast_data'/'checkpoint.json').read_text())
  raw=(CACHE/'weights.bin').read_bytes()
  if sha256(raw).hexdigest()!=meta['weights_sha256']:raise ValueError('weights mismatch')
  self.weights=(C.c_float*(len(raw)//4)).from_buffer_copy(raw)
  self.lib=C.CDLL(str(CACHE/'infer.so'))
  self.lib.forward.argtypes=[C.POINTER(C.c_float)]*5
  self.lib.forward.restype=None
 def forward(self,x):
  a=(C.c_float*294)();k=(C.c_float*13)();v=C.c_float()
  self.lib.forward((C.c_float*80)(*x),self.weights,a,k,C.byref(v))
  return list(a),list(k),v.value
 def decide(self,v,heuristics=True):
  maps=defaultdict(list);unmapped=0
  for i,m in enumerate(v.actions):
   choices=semantics(m)
   if not choices:unmapped+=1
   for head,main,wings in choices:maps[head].append((i,main,wings))
  info=dict(actions=len(v.actions),mapped=len(v.actions)-unmapped,unmapped=unmapped,
            masked=294-len(maps),skeletons=len(maps),fallback=False,kicker_projection=False,override=False)
  if len(v.actions)==1:return 0,info|dict(mode='forced')
  logits,kicks,_=self.forward(encode(v))
  if not maps:
   # Reserved for a legal PP45 action family with no 16-card output slot.
   idx=max(range(len(v.actions)),key=lambda i:(len(v.actions[i].cards),-v.actions[i].rank))
   return idx,info|dict(mode='fallback',fallback=True)
  head=max(sorted(maps),key=logits.__getitem__)
  if heuristics and v.opp_n==1:
   # Port the upstream enabled last-card override over the PP45 legal mask.
   head=max(sorted(maps),key=lambda j:(len(v.actions[maps[j][0][0]].cards),min(map(face,maps[j][0][1])) if maps[j][0][1] else -1))
   info['override']=True
  alternatives=maps[head]
  main=alternatives[0][1];wing_count=len(alternatives[0][2])
  available=Counter(r for r in v.hand if r not in main)
  wanted=[]
  for _ in range(wing_count):
   r=max((r for r in RANKS if available[r]>0),key=lambda r:(kicks[RANKS.index(r)],-r))
   wanted.append(r);available[r]-=1
  wanted=tuple(sorted(wanted))
  exact=[i for i,_,w in alternatives if w==wanted]
  if exact:idx=exact[0]
  else:
   # Constrain the kicker head to legal completions of the selected skeleton.
   priority=sorted(RANKS,key=lambda r:(-kicks[RANKS.index(r)],r))
   idx=max(alternatives,key=lambda p:tuple(p[2].count(r) for r in priority))[0]
   info['kicker_projection']=True
  return idx,info|dict(mode='network',head=head)
 def choose(self,v):return self.decide(v)[0]

@lru_cache(maxsize=1)
def default():return Agent()
def choose(v):return default().choose(v)
