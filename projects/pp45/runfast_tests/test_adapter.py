from collections import Counter
import io,pickle,sys,unittest
from pathlib import Path
from types import SimpleNamespace
from random import Random
from pp45.engine import State,deal,PASS,RANKS,parse,remove,legal
from pp45.player import View
from runfast.agent import Agent,ROOT,encode,semantics,context,FORM,face
from runfast.checkpoint import Reader

class AdapterTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.model=Agent()
 def test_unapproved_pickle_global_rejected(self):
  with self.assertRaises(ValueError):Reader(io.BytesIO(pickle.dumps(eval))).load()
 def test_pp45_special_finishing_plane_has_no_silent_alias(self):
  h=parse('3334445');acts=legal(h,6)
  planes=[m for m in acts if m.kind=='plane' and m.cards==h]
  self.assertTrue(planes)
  self.assertEqual(semantics(planes[0]),())
 def test_all_action_indices_are_in_bounds(self):
  rng=Random(61522);unmapped=0;checked=0
  for seed in range(110300001,110300041):
   s=deal(seed)
   while s.winner is None:
    v=View.from_state(s)
    for m in v.actions:
     choices=semantics(m);unmapped+=not choices
     for head,main,wings in choices:
      self.assertTrue(0<=head<294)
      self.assertEqual(tuple(sorted([r for r in m.cards if r not in main])),wings)
     checked+=1
    i,info=self.model.decide(v)
    self.assertTrue(0<=i<len(v.actions))
    self.assertEqual(info['mapped']+info['unmapped'],len(v.actions))
    s=s.play(rng.choice(v.actions))
  self.assertGreater(checked,1000)
 def test_hidden_hand_change_does_not_change_observation_or_move(self):
  from pp45.belief import sample_hands
  for seed in range(110400001,110400008):
   s=deal(seed);v=View.from_state(s);chosen=self.model.choose(v)
   for h in sample_hands(v.hand,v.opp_n,v.history,v.seat,4):
    hands=list(s.hands);hands[1-v.seat]=h
    other=View.from_state(State(tuple(hands),s.turn,s.target,s.bombs,s.history))
    self.assertEqual(encode(other),encode(v));self.assertEqual(self.model.choose(other),chosen)
 def test_legal_report_single(self):
  v=View(parse('345667'),1,0,None,(0,0),(),legal(parse('345667'),1))
  m=v.actions[self.model.choose(v)]
  if m.kind=='single':self.assertEqual(m.rank,7)

class NumpyReference(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  try:import numpy as np
  except ImportError:raise unittest.SkipTest('NumPy reference requires training Python')
  cls.np=np;cls.model=Agent()
  sys.path.insert(0,str(ROOT/'cache'/'upstream'))
  from game.action import Action
  from game.config import FORMATIONS
  from src.engine.obs_encoder import encode_obs,encode_action
  cls.Action=Action;cls.formations=FORMATIONS;cls.encode_obs=staticmethod(encode_obs);cls.encode_action=staticmethod(encode_action)
  from runfast.checkpoint import tensors
  cls.data,cls.tensors=tensors()
 def action(self,m):
  if m==PASS:return self.Action(self.formations['none'])
  name={'pair':'pocket','pairs':'s_pocket','triple':'trips','plane':'s_trips','four':'quads'}.get(m.kind,m.kind)
  start,end,_=context(m)
  choices=semantics(m)
  main=choices[0][1] if choices else ()
  wings=[face(r) for r in m.cards if r not in main] if m.kind in ('triple','plane','four') else []
  return self.Action(self.formations[name],start_card=start,end_card=end,tail_cards=wings)
 def game(self,v):
  from runfast.agent import SCALE
  from pp45.engine import DECK
  remaining=Counter(DECK)
  for _,m in v.history:remaining.subtract(m.cards)
  players=[SimpleNamespace(cards=[]) for _ in range(2)]
  players[v.seat]=SimpleNamespace(cards=[face(r) for r in v.hand])
  return SimpleNamespace(current_player_index=v.seat,players=players,is_new_round=v.target is None,previous_action=self.action(v.target) if v.target else None,
   remain_cards={face(r):remaining[r] for r in RANKS},actions=[self.action(m) for _,m in v.history])
 def test_encoder_and_action_indices_match_pinned_source(self):
  rng=Random(63312);checked=0
  for seed in range(110500001,110500031):
   s=deal(seed)
   while s.winner is None:
    v=View.from_state(s)
    game=self.game(v)
    self.np.testing.assert_allclose(encode(v),self.encode_obs(game),rtol=1e-6,atol=1e-7)
    for m in v.actions:
     choices=semantics(m)
     if not choices:continue
     up=self.encode_action(self.action(m),game)
     self.assertIn(up,[j for j,_,_ in choices],(m,choices,up))
     checked+=1
    s=s.play(rng.choice(v.actions))
  self.assertGreater(checked,1000)
 def test_numpy_forward_matches_cpp(self):
  w=self.tensors;np=self.np
  for seed in range(110600001,110600101):
   x=np.array(encode(View.from_state(deal(seed))),dtype='f')
   h=np.maximum(x@w['shared.0.weight'].T+w['shared.0.bias'],0)
   h=np.maximum(h@w['shared.2.weight'].T+w['shared.2.bias'],0)
   a=h@w['actor_head.weight'].T+w['actor_head.bias'];k=h@w['kicker_head.weight'].T+w['kicker_head.bias'];z=h@w['critic_head.weight'].T+w['critic_head.bias']
   aa,kk,zz=self.model.forward(x)
   np.testing.assert_allclose(aa,a,rtol=3e-4,atol=.00035)
   np.testing.assert_allclose(kk,k,rtol=3e-4,atol=.00035)
   self.assertAlmostEqual(zz,float(z[0]),places=4)
 def test_two_stage_selection_matches_reference(self):
  from src.engine.action_generator import get_kicker_info,get_hand_counts
  from src.eval.heuristic_overrides import _last_card_rule
  np=self.np;w=self.tensors;rng=Random(72495);checked=0
  for seed in range(110700001,110700021):
   s=deal(seed)
   while s.winner is None:
    v=View.from_state(s)
    if len(v.actions)>1:
     g=self.game(v);x=self.encode_obs(g)
     h=np.maximum(w['shared.0.weight']@x+w['shared.0.bias'],0)
     h=np.maximum(w['shared.2.weight']@h+w['shared.2.bias'],0)
     logits=w['actor_head.weight']@h+w['actor_head.bias'];kicks=w['kicker_head.weight']@h+w['kicker_head.bias']
     mask=np.zeros(294,dtype=bool)
     for m in v.actions:
      for j,_,_ in semantics(m):mask[j]=True
     if mask.any():
      head=int(np.argmax(np.where(mask,logits,-np.inf)))
      if v.opp_n==1:head=_last_card_rule(mask)
      count,_,available=get_kicker_info(head,get_hand_counts([face(r) for r in v.hand]))
      selected=[]
      for _ in range(count):
       j=int(np.argmax(np.where(available>0,kicks,-np.inf)));available[j]-=1;selected.append(j+3)
      idx,info=self.model.decide(v)
      self.assertEqual(info['head'],head)
      selected=tuple(sorted(selected))
      self.assertTrue(any(j==head and tuple(face(r) for r in wing)==selected for j,_,wing in semantics(v.actions[idx])))
      checked+=1
    s=s.play(rng.choice(v.actions))
  self.assertGreater(checked,70)
