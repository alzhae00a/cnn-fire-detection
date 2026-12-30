"""مراقبة الكاميرات: python monitor.py            (تجربة بدون إرسال)
                    python monitor.py --send     (إرسال واتساب فعلي)"""
import argparse
import csv
import os
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import yaml

from detector import Confirmer, FireClassifier, RiskRule
from whatsapp import AlertSender, DryRunClient, WhatsAppClient, make_collage

HERE = Path(__file__).parent


def load_env(path=HERE / ".env"):
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


class Camera(threading.Thread):
    """يقرأ الكاميرا باستمرار ويحتفظ بأحدث لقطة فقط، ويعيد الاتصال إذا انقطعت."""

    def __init__(self, name, source, environment="", location="", allow_controlled_fire=True,
                 allow_hot_work=False):
        super().__init__(daemon=True)
        self.camera_name, self.source = name, source
        self.environment, self.location = environment, location
        self.allow_controlled_fire, self.allow_hot_work = allow_controlled_fire, allow_hot_work
        self.is_file = isinstance(source, str) and Path(source).is_file()
        self.frame, self.lock, self.finished = None, threading.Lock(), False

    def run(self):
        import cv2
        while not self.finished:
            cap = cv2.VideoCapture(self.source)
            delay = 1 / (cap.get(cv2.CAP_PROP_FPS) or 25) if self.is_file else 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                with self.lock:
                    self.frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                time.sleep(delay)
            cap.release()
            if self.is_file:            # انتهى ملف الفيديو
                self.finished = True
            else:
                print(f"انقطعت الكاميرا {self.camera_name}، إعادة الاتصال بعد 5 ثوانٍ")
                time.sleep(5)

    def take(self):
        """يسلّم أحدث لقطة مرة واحدة، حتى لا تُفحص لقطة قديمة من كاميرا متوقفة."""
        with self.lock:
            frame, self.frame = self.frame, None
        return frame


class Monitor:
    def __init__(self, classifier, sender, site, settings, out_dir):
        self.classifier, self.sender, self.site = classifier, sender, site
        self.settings, self.out_dir = settings, Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.confirmers, self.rules, self.last_alert = {}, {}, {}
        self.hot_confirmers, self.last_hot = {}, {}

    def step(self, cameras, now=None):
        """فحص واحد لكل الكاميرات. يرجع أسماء الكاميرات التي تأكد فيها حريق."""
        now = time.time() if now is None else now
        ready = [(c, f) for c in cameras if (f := c.take()) is not None]
        if not ready:
            return []
        alerts = []
        threshold = self.settings.get("threshold") or self.classifier.threshold
        for (cam, frame), probs in zip(ready, self.classifier.predict([f for _, f in ready])):
            rule = self.rules.setdefault(cam.camera_name, RiskRule(
                threshold, cam.allow_controlled_fire, cam.allow_hot_work))
            score, kind = rule.assess(probs, frame, now)
            conf = self.confirmers.setdefault(cam.camera_name, Confirmer(
                threshold=threshold, needed=self.settings["confirmations"], gap=self.settings["seconds_between_checks"]))
            before = len(conf.checks)
            confirmed = conf.update(score, frame, now)
            if confirmed or len(conf.checks) > before:
                n = conf.needed if confirmed else len(conf.checks)
                print(f"{cam.camera_name}: اشتباه ({kind})، تحقق {n}/{conf.needed} (الدرجة {score:.0%})")
            if confirmed and now - self.last_alert.get(cam.camera_name, -1e12) >= self.settings["cooldown_seconds"]:
                self.last_alert[cam.camera_name] = now
                self.alert(cam, confirmed, kind)
                alerts.append(cam.camera_name)
            if score < threshold:
                self.watch_hot_work(cam, probs.get("HotWork", 0.0), frame, now)
        return alerts

    def watch_hot_work(self, cam, prob, frame, now):
        """لحام أو قطع أو شرار في كاميرا ورشة: تنبيه يُسجَّل فقط، بلا إنذار حريق ولا واتساب."""
        conf = self.hot_confirmers.setdefault(cam.camera_name, Confirmer(
            threshold=0.5, needed=self.settings["confirmations"], gap=self.settings["seconds_between_checks"]))
        repeat = self.settings.get("hot_work_repeat_seconds", 600)
        if not conf.update(prob, frame, now) or now - self.last_hot.get(cam.camera_name, -1e12) < repeat:
            return
        self.last_hot[cam.camera_name] = now
        when = f"{datetime.fromtimestamp(now):%Y-%m-%d %H:%M:%S}"
        log = self.out_dir / "hot_work_log.csv"
        new = not log.exists()
        with open(log, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["الوقت", "الكاميرا", "المكان", "الاحتمال"])
            w.writerow([when, cam.camera_name, cam.location, f"{prob:.0%}"])
        print(f"تنبيه: أعمال ساخنة (لحام أو قطع) في {cam.camera_name}، سُجّلت بلا إنذار")

    def alert(self, cam, checks, kind):
        when = datetime.fromtimestamp(checks[-1].time)
        safe = re.sub(r"[^\w-]+", "_", cam.camera_name)
        path = self.out_dir / f"{when:%Y%m%d_%H%M%S}_{safe}.jpg"
        make_collage(checks, "FIRE ALERT", path)
        print(f"*** تأكد الإنذار ({kind}): {cam.camera_name} — حُفظت اللقطات في {path}")
        place = " - ".join(p for p in (cam.environment, cam.location) if p) or "غير محدد"
        self.sender.submit(path, [kind, self.site, cam.camera_name, place,
                                  f"{when:%Y-%m-%d %H:%M:%S}", f"{max(c.score for c in checks):.0%}"])


def main():
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=HERE / "config.yaml")
    p.add_argument("--send", action="store_true", help="إرسال رسائل واتساب فعلية")
    args = p.parse_args()

    load_env()
    if not Path(args.config).exists():
        raise SystemExit("انسخ config.example.yaml إلى config.yaml وعدّل الكاميرات أولًا.")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    recipients = {"مدير الأمن": os.getenv("SECURITY_MANAGER_PHONE", ""),
                  "مدير الموقع": os.getenv("SITE_MANAGER_PHONE", "")}
    if args.send:
        needed = ["WHATSAPP_TOKEN", "WHATSAPP_PHONE_NUMBER_ID", "SECURITY_MANAGER_PHONE", "SITE_MANAGER_PHONE"]
        missing = [k for k in needed if not os.getenv(k)]
        if missing:
            raise SystemExit("قيم ناقصة في ملف .env: " + ", ".join(missing))
        client = WhatsAppClient(os.environ["WHATSAPP_TOKEN"], os.environ["WHATSAPP_PHONE_NUMBER_ID"],
                                cfg["whatsapp"]["template"], cfg["whatsapp"]["language"],
                                cfg["whatsapp"]["api_version"])
    else:
        client = DryRunClient()

    sender = AlertSender(client, recipients)
    sender.start()
    monitor = Monitor(FireClassifier(HERE / "model"), sender, cfg["site_name"], cfg["detection"], HERE / "alerts")
    cameras = [Camera(**c) for c in cfg["cameras"]]
    for c in cameras:
        c.start()
    print(f"بدأت مراقبة {len(cameras)} كاميرا. للإيقاف اضغط Ctrl+C")
    try:
        while not all(c.finished for c in cameras):
            monitor.step(cameras)
            time.sleep(cfg["detection"]["scan_every_seconds"])
        sender.jobs.join()
    except KeyboardInterrupt:
        print("توقفت المراقبة.")


if __name__ == "__main__":
    main()
