"""V10 forward-only single deal policy. Only own cards and public play events."""
import ctypes as ct
import json
import math
import struct

from research.guandan.v9.policy import encode, decode
from .build import BENCH, INT, PTR, build, prior

CONFIG = BENCH/'settings.json'

class Player:
    def __init__(self,settings=None,*,members=('one','two')):
        if settings is None:
            settings=json.loads(CONFIG.read_text())['parameters']
        if len(settings)!=4 or not all(map(math.isfinite,settings)):
            raise ValueError('invalid operating point')
        self.settings=(ct.c_float*4)(*settings)
        self.prior=prior()
        self.weights=b''.join((BENCH/part/'network.bin').read_bytes() for part in members)
        if len(self.weights)!=701104 or not all(map(math.isfinite,memoryview(self.weights).cast('f'))):
            raise ValueError('invalid V10 parameters')
        self.lib=build('player')
        self.lib.choose10.argtypes=[PTR,PTR,PTR,INT,INT,PTR,INT,PTR,INT,INT,PTR,PTR,PTR]

    def rank(self,obs,features=None):
        if obs.resisted or obs.tribute:
            raise ValueError('V10 supports single deals only')
        raw=b''.join(encode(move) for _,move in obs.history)
        start=obs.history[0][0] if obs.history else obs.seat
        out=ct.create_string_buffer(8*176)
        count=INT()
        index=self.lib.choose10(self.prior,self.weights,self.settings,obs.level,start,raw,
                                len(obs.history),bytes(obs.hand),len(obs.hand),obs.seat,
                                out,ct.byref(count),features)
        if not 0<=index<count.value<=8:
            raise ValueError(('invalid observation',index,count.value))
        return index,out.raw,count.value

    def __call__(self,obs):
        if obs.resisted or obs.tribute:
            raise ValueError('V10 supports single deals only')
        if len(obs.moves)==1:
            return 0
        j,buf,_=self.rank(obs)
        return obs.moves.index(decode(buf[176*j:176*j+14]))

    def inspect(self,obs):
        """Relative seat order is self, downstream, partner, upstream."""
        best,buf,n=self.rank(obs)
        rows=[]
        for i in range(n):
            offset=176*i
            action=decode(buf[offset:offset+14])
            margin,base,*p=struct.unpack_from('<40f',buf,offset+16)
            forecast=None
            if n>1:
                forecast=dict(regular=p[:8],bomb=p[8:16],finish=p[16:24],
                              initiative=p[24:28],first=p[28:32],levels=p[32:])
            rows.append(dict(index=obs.moves.index(action),label=action.label(),margin=margin,
                             baseline=base,forecast=forecast))
        return dict(choice=rows[best]['index'],candidates=rows)
