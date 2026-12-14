"""Regression checks for SMAC controller failures during parallel rollout."""

import unittest

from scripts.smac_feudal.parallel_env import (
    _is_ended_controller_error,
    _serialize_sc2_launch,
)


class ControllerRecoveryTests(unittest.TestCase):
    def test_initial_launch_and_internal_restart_share_lock(self):
        class TrackingLock:
            entered = False
            acquisitions = 0

            def __enter__(self):
                self.entered = True
                self.acquisitions += 1

            def __exit__(self, *args):
                self.entered = False

        lock = TrackingLock()

        class FakeSC2Env:
            def _launch(self):
                self.assert_launch_locked()

            def assert_launch_locked(self):
                if not lock.entered:
                    raise AssertionError("SC2 launch was not locked")

            def reset(self):
                self._launch()

            def full_restart(self):
                self._launch()

        env = _serialize_sc2_launch(FakeSC2Env, lock)()
        env.reset()
        env.full_restart()
        self.assertEqual(lock.acquisitions, 2)

    def test_failed_full_restart_keeps_ended_controller_recoverable(self):
        try:
            raise RuntimeError("`actions` called while in state: Status.ended")
        except RuntimeError:
            try:
                raise ConnectionError("Failed to connect to the SC2 websocket. Is it up?")
            except ConnectionError as error:
                self.assertTrue(_is_ended_controller_error(error))

    def test_unrelated_connection_failure_is_not_silently_recovered(self):
        self.assertFalse(
            _is_ended_controller_error(ConnectionError("Failed to connect to the SC2 websocket"))
        )


if __name__ == "__main__":
    unittest.main()
