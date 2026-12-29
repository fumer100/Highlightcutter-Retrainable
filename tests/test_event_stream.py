import unittest

from app.webui.server import Core


class EventFanOutTest(unittest.TestCase):
    def test_every_subscriber_gets_every_event(self):
        core = Core()
        first, second = core.subscribe(), core.subscribe()

        core._push("done", {"message": "ok"})

        self.assertEqual(first.get_nowait(), {"event": "done", "data": {"message": "ok"}})
        self.assertEqual(second.get_nowait(), {"event": "done", "data": {"message": "ok"}})

    def test_unsubscribed_connection_no_longer_receives_events(self):
        core = Core()
        dead, alive = core.subscribe(), core.subscribe()
        core.unsubscribe(dead)

        core._push("busy", False)

        self.assertTrue(dead.empty())
        self.assertEqual(alive.get_nowait()["event"], "busy")


if __name__ == "__main__":
    unittest.main()
