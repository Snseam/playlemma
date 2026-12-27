"""Python 3.7 worker for the original PerfectDou observation and action codec."""
import base64
import json
import sys
from types import SimpleNamespace
import zlib

import numpy as np
from encode import encode_obs_landlord, encode_obs_peasant, _decode_action

print("ready", flush=True)
for line in sys.stdin:
    v = SimpleNamespace(**json.loads(line))
    obs = encode_obs_landlord(v) if v.player_position == "landlord" else encode_obs_peasant(v)
    x = np.concatenate([obs['x_no_action'].flatten(), obs['legal_actions_arr'].flatten()])
    print(base64.b64encode(zlib.compress(x.astype("<f4").tobytes(), 1)).decode(), flush=True)
    move = _decode_action(int(input()), obs['current_hand'], obs['actions'])
    print(move, flush=True)
