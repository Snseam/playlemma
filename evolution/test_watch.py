"""Check timer exit semantics and separation of published laboratory data."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import __main__ as cli, status, store


class WatchTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.args = cli.parser().parse_args(["watch", "--once", "--seconds", "10"])

    def test_budget_is_a_checkpoint_for_watch_only(self):
        with (patch.object(cli.cycle, "run", side_effect=InterruptedError),
              patch.object(cli, "monotonic", side_effect=[0, 0, 1, 12]),
              patch.object(cli, "show") as show):
            cli.schedule(self.args, self.home)
            show.assert_called_once_with({"paused": "budget"})
        self.args.command = "run"
        with (patch.object(cli.cycle, "run", side_effect=InterruptedError),
              self.assertRaises(InterruptedError)):
            cli.schedule(self.args, self.home)

    def test_stop_file_and_unexpected_errors(self):
        def pause(*args, **kwargs):
            (self.home / "STOP").touch()
            raise InterruptedError
        with patch.object(cli.cycle, "run", side_effect=pause), patch.object(cli, "show") as show:
            cli.schedule(self.args, self.home)
            show.assert_called_once_with({"paused": "STOP"})
        (self.home / "STOP").unlink()
        for error in (InterruptedError(), InterruptedError(4, "I/O"), TimeoutError("decision")):
            with patch.object(cli.cycle, "run", side_effect=error), self.assertRaises(type(error)):
                cli.schedule(self.args, self.home)

    def test_lab_summaries_do_not_advance_live_rounds(self):
        store.save(self.home / "lab.json", [{"round": 3}, {"round": 2}])
        store.save(self.home / "rounds/000001/plan.json", {"private": True})
        self.assertEqual(status.public(self.home, limit=1),
                         {"pending": 1, "rounds": [{"round": 3, "archived": True}]})
