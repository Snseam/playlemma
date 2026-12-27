"""Independent tuple reference and full physical stock checks."""
import json
from unittest import TestCase
from experiment import Paired, View, deal, deep, np, locked, end_at, check, HERE
from research.pp45_league.paired import samples
from pp45.engine import DECK, RANKS, State, remove
from challenge.student import pack
from gpu.sample_fast import sample_hands
from compact.nine import finish


def physical():
    deadline = end_at(100)
    offset = 3*np.arange(13, dtype=np.uint64)
    total = checked = 0
    for name in ("pilot", "clock", "a", "b"):
        start, n = locked(name)
        for seed in range(start, start+n):
            check(deadline)
            v = View.from_state(deal(seed))
            h = samples(v)
            unseen = remove(DECK, v.hand)
            stock = [unseen.count(r) for r in RANKS]
            ranks = (h[:, None] >> offset) & 7
            if (h.shape != (576,) or np.any(h >> 39) or not np.all(ranks.sum(axis=1) == 15)
                    or not np.all(ranks[:288] + ranks[288:] == stock)):
                raise ValueError(f"Incorrect complement {seed}")
            if (seed-start) % 32 == 0:
                # Independently remove copies of each card from the 30-card physical pool.
                prefix = sample_hands(v.hand, 15, (), v.seat, 576)[:288]
                if list(map(pack, prefix)) != h[:288].tolist():
                    raise ValueError("IID prefix changed")
                for a, b in zip(prefix, h[288:], strict=True):
                    if pack(remove(unseen, a)) != int(b):
                        raise ValueError("Physical complement changed")
                    checked += 1
            total += 1
    return dict(views=total, generated_pairs=total*288, generated_hands=total*576,
                tuple_pairs=checked, cards_each=15, missing_or_extra_cards=0)


class PairedTest(TestCase):
    def setUp(self):
        self.actor = Paired()

    def test_no_hidden_hand_or_seed(self):
        s = deal(971000001)
        v = View.from_state(s)
        with self.assertRaises(ValueError):
            self.actor(s)
        alternative = list(s.hands)
        alternative[1-s.turn] = remove(DECK, v.hand)[:15]
        other = View.from_state(State(tuple(alternative), s.turn))
        self.assertNotEqual(s.hands[1-s.turn], alternative[1-s.turn])
        self.assertEqual(v, other)
        self.assertEqual(self.actor.opening(other), self.actor.opening(v))

    def test_no_complement_after_opening(self):
        s = deal(971000002)
        v = View.from_state(s.play(s.actions()[0]))
        with self.assertRaises(ValueError):
            samples(v)
        with self.assertRaises(ValueError):
            self.actor.opening(v)
        self.assertEqual(self.actor(v), deep.choose(v))

    def test_tuple_reference(self):
        for seed in range(971000001, 971000009):
            v = View.from_state(deal(seed))
            meta = self.actor.opening(v)
            self.assertIsNone(finish(v, True))
            q = self.actor.root.infer(v, (), 0)[0]
            ids = [i for i in sorted(range(len(q)), key=lambda i:-q[i]) if q[i] >= max(q)-.205][:6]
            self.assertEqual(meta["ids"], ids)
            original = sample_hands(v.hand, 15, (), v.seat, 576)
            complement = tuple(remove(remove(DECK, v.hand), h) for h in original[:288])
            for h, expected in ((original, deep.choose(v)), (original[:288]+complement, meta["action"])):
                rows = self.actor.roller.evaluate(v, ids, h)
                def score(j):
                    net, sign = rows[j]
                    return (sum(net)+1.8*sum(sign))/576 + 6*q[ids[j]], q[ids[j]]
                self.assertEqual(ids[max(range(len(ids)), key=score)], expected)
                if h != original:
                    self.assertEqual([sum(p) for p, _ in rows], meta["net"])
                    self.assertEqual([sum(w) for _, w in rows], meta["signs"])

    def test_generation_of_all_windows(self):
        self.assertEqual(physical()["views"], 3356)


if __name__ == "__main__":
    print(json.dumps(physical(), indent=2))
