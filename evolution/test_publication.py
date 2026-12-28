"""PP45 journal-to-teaching bridge. Only the champion follows a release."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import policies, pp_publish, runtime, store


class Publication(TestCase):
    def test_canary_is_private_then_follow_release_rollback_and_repair(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "site"
            target = root / "champion.json"
            self.enterContext(patch.dict(os.environ, PLAYLEMMA_PP_CHAMPION=str(target)))
            self.assertEqual(pp_publish.publish(home), "deep")
            self.assertEqual(target.stat().st_mode & 0o777, 0o640)
            key = policies.register(home, dict(policies.BASE, guard=.2))
            with runtime._transaction(home) as db:
                runtime._change(db, runtime._current(db), "stage", canary=key, percent=5, restore=1)
            self.assertEqual(store.read(target)["version"], "deep")
            with runtime._transaction(home) as db:
                runtime._change(db, runtime._current(db), "promote", champion=key, canary=None)
            self.assertEqual(store.read(target), pp_publish.snapshot(home, key))
            runtime.rollback(home)
            self.assertEqual(store.read(target)["version"], "deep")
            target.write_text("missing")
            pp_publish.publish(home)
            self.assertEqual(store.read(target), pp_publish.snapshot(home, "deep"))
