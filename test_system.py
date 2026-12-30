"""اختبارات النظام بدون نموذج ولا كاميرا ولا إرسال: python -m unittest -v"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

import whatsapp
from detector import Confirmer, FireClassifier, RiskRule
from monitor import Monitor

FRAME = np.full((120, 160, 3), 90, np.uint8)
SETTINGS = {"confirmations": 3, "seconds_between_checks": 2, "cooldown_seconds": 300, "threshold": None}


def probs(**given):
    """احتمالات الفئات: المذكور كما هو والباقي لفئة Normal."""
    p = dict.fromkeys(["Fire", "Smoke", "Dust", "Steam", "ControlledFire", "HotWork", "Normal"], 0.0) | given
    p["Normal"] += 1 - sum(p.values())
    return p


def flame(share):
    """لقطة مظلمة فيها لهب برتقالي بنسبة معينة من المساحة."""
    f = np.zeros((100, 100, 3), np.uint8)
    f[:round(share * 100)] = (255, 150, 30)
    return f


class FakeCamera:
    environment, location = "مستودع", "الجهة الشمالية"
    allow_controlled_fire = True
    allow_hot_work = False

    def __init__(self, name="كاميرا 1"):
        self.camera_name = name

    def take(self):
        return FRAME


class FakeClassifier:
    threshold = 0.5

    def __init__(self):
        self.value, self.result = 0.9, None

    def predict(self, frames):
        return [self.result or probs(Fire=self.value)] * len(frames)


class FakeSender:
    def __init__(self):
        self.sent = []

    def submit(self, path, fields):
        self.sent.append((path, fields))


class ConfirmerTest(unittest.TestCase):
    def run_scores(self, pairs):
        c = Confirmer(threshold=0.5)
        return [bool(c.update(s, FRAME, t)) for t, s in pairs]

    def test_needs_three_checks(self):
        self.assertEqual(self.run_scores([(0, .9), (2, .9), (4, .9)]), [False, False, True])

    def test_negative_resets(self):
        self.assertEqual(self.run_scores([(0, .9), (2, .9), (4, .1), (6, .9), (8, .9)]), [False] * 5)

    def test_fast_frames_count_once(self):
        self.assertFalse(any(self.run_scores([(i * 0.1, .9) for i in range(30)])))

    def test_long_gap_restarts(self):
        self.assertEqual(self.run_scores([(0, .9), (2, .9), (60, .9)]), [False] * 3)


class RiskRuleTest(unittest.TestCase):
    def test_fire_and_smoke_are_danger(self):
        r = RiskRule(0.5)
        self.assertEqual(r.assess(probs(Smoke=.8), FRAME, 0), (.8, "دخان"))
        self.assertEqual(r.assess(probs(Fire=.8), FRAME, 0), (.8, "حريق"))

    def test_dust_and_steam_are_safe(self):
        for name in ("Dust", "Steam"):
            self.assertLess(RiskRule(0.5).assess(probs(**{name: .9}), FRAME, 0)[0], 0.5)

    def test_steady_stove_is_safe_but_growth_is_danger(self):
        r = RiskRule(0.5)
        for t in range(50):
            self.assertLess(r.assess(probs(ControlledFire=.9), flame(.03), t)[0], .5)
        self.assertGreaterEqual(r.assess(probs(ControlledFire=.9), flame(.30), 50)[0], .5)

    def test_growth_stays_dangerous_across_checks(self):
        r = RiskRule(0.5)
        r.assess(probs(ControlledFire=.9), flame(.03), 0)
        self.assertTrue(all(r.assess(probs(ControlledFire=.9), flame(.30), t)[0] >= .5 for t in range(1, 20)))

    def test_no_fire_zone(self):
        r = RiskRule(0.5, allow_controlled=False)
        self.assertGreaterEqual(r.assess(probs(ControlledFire=.9), flame(.03), 0)[0], .5)


class MonitorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.sender, self.clf = FakeSender(), FakeClassifier()
        self.m = Monitor(self.clf, self.sender, "الموقع", SETTINGS, self.tmp.name)

    def test_one_alert_then_cooldown(self):
        cams = [FakeCamera()]
        hits = [t for t in range(0, 400, 2) if self.m.step(cams, now=1e9 + t)]
        self.assertEqual(hits[0], 4)
        self.assertEqual(len(hits), 2)                 # الأول ثم واحد بعد 5 دقائق
        self.assertGreaterEqual(hits[1] - hits[0], 300)
        path, fields = self.sender.sent[0]
        with Image.open(path) as img:
            self.assertEqual(img.size, (480 * 3, 394))   # ثلاث لقطات في صورة
        self.assertEqual(fields[:3], ["حريق", "الموقع", "كاميرا 1"])

    def test_cameras_are_independent(self):
        cams = [FakeCamera("a"), FakeCamera("b")]
        for t in (0, 2):
            self.assertEqual(self.m.step(cams, now=1e9 + t), [])
        self.assertEqual(self.m.step(cams, now=1e9 + 4), ["a", "b"])

    def test_safe_scene_never_alerts(self):
        self.clf.value = 0.1
        for t in range(0, 100, 2):
            self.m.step([FakeCamera()], now=1e9 + t)
        self.assertEqual(self.sender.sent, [])


    def test_hot_work_is_logged_only(self):
        cam = FakeCamera()
        cam.allow_hot_work = True                    # كاميرا ورشة
        self.clf.result = probs(HotWork=.9)
        for t in range(0, 100, 2):
            self.assertEqual(self.m.step([cam], now=1e9 + t), [])
        self.assertEqual(self.sender.sent, [])
        lines = (Path(self.tmp.name) / "hot_work_log.csv").read_text(encoding="utf-8-sig").splitlines()
        self.assertEqual(len(lines), 2)              # العنوان وسطر واحد

    def test_hot_work_outside_workshop_alerts(self):
        self.clf.result = probs(HotWork=.9)
        hits = [self.m.step([FakeCamera("مطبخ")], now=1e9 + t) for t in (0, 2, 4)]
        self.assertEqual(hits, [[], [], ["مطبخ"]])
        self.clf.result = probs(HotWork=.45)         # رأي غير مؤكد
        self.assertEqual([self.m.step([FakeCamera("بهو")], now=1e9 + t) for t in (0, 2, 4, 6)], [[]] * 4)

    def test_fire_during_hot_work_alerts(self):
        for name in ("Fire", "Smoke"):
            self.clf.result = probs(HotWork=.9)
            cam = FakeCamera(name)
            cam.allow_hot_work = True
            self.m.step([cam], now=1e9)
            self.clf.result = probs(HotWork=.1, **{name: .85})
            hits = [self.m.step([cam], now=1e9 + t) for t in (2, 4, 6)]
            self.assertEqual(hits, [[], [], [name]])


class TwoModelsTest(unittest.TestCase):
    def setUp(self):
        self.c = FireClassifier.__new__(FireClassifier)
        self.c.classes, self.c.threshold = ["Fire", "Smoke", "Normal", "HotWork"], 0.8

    def test_either_model_can_raise_alarm(self):
        a, b = np.array([[.1, 0, .9, 0], [.5, .4, .1, 0]]), np.array([[.9, 0, 0, .1], [.0, .0, 1, 0]])
        out = self.c.combine([a, b])
        self.assertTrue(np.allclose(out, [b[0], a[1]]))

    def test_average_when_no_danger(self):
        out = self.c.combine([np.array([[.7, 0, .3, 0]]), np.array([[.1, 0, .1, .8]])])
        self.assertTrue(np.allclose(out, [[.4, 0, .2, .4]]))
        self.assertLess(out[0, :2].sum(), self.c.threshold)

    def test_one_model_unchanged(self):
        a = np.array([[.2, .1, .7, 0]])
        self.assertTrue(np.allclose(self.c.combine([a]), a))


class WhatsAppTest(unittest.TestCase):
    def test_request_shape(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.jpg"
            Image.fromarray(FRAME).save(path)
            reply = mock.Mock(ok=True)
            reply.json.side_effect = [{"id": "MEDIA"}, {"messages": [{"id": "x"}]}]
            with mock.patch.object(whatsapp.requests, "post", return_value=reply) as post:
                whatsapp.WhatsAppClient("T", "123", "fire_alert").send_alert("966500000000", path, ["a", "b"])
        upload, message = post.call_args_list
        self.assertTrue(upload.args[0].endswith("/123/media"))
        self.assertTrue(message.args[0].endswith("/123/messages"))
        header, body = message.kwargs["json"]["template"]["components"]
        self.assertEqual(header["parameters"][0]["image"]["id"], "MEDIA")
        self.assertEqual([p["text"] for p in body["parameters"]], ["a", "b"])

    def test_retry_only_failed_recipient(self):
        calls = []

        class Flaky:
            def send_alert(self, to, *_):
                calls.append(to)
                if to == "2" and calls.count("2") < 3:
                    raise RuntimeError("انقطاع الشبكة")

        s = whatsapp.AlertSender(Flaky(), {"أمن": "1", "موقع": "2"}, retry_delay=0.1)
        s.submit("x.jpg", [])
        s.start()
        s.jobs.join()
        self.assertEqual((calls.count("1"), calls.count("2")), (1, 3))


if __name__ == "__main__":
    unittest.main()
