"""إرسال الإنذار عبر واجهة WhatsApp Cloud API الرسمية من Meta."""
import queue
import threading
import time
from datetime import datetime

import requests
from PIL import Image, ImageDraw, ImageFont


def make_collage(checks, title, path, height=360):
    """يجمع لقطات التحقق في صورة واحدة، وعلى كل لقطة وقتها ودرجتها."""
    font = ImageFont.load_default(size=20)
    tiles = []
    for i, c in enumerate(checks, 1):
        img = Image.fromarray(c.frame)
        img = img.resize((max(1, round(img.width * height / img.height)), height))
        draw = ImageDraw.Draw(img)
        stamp = datetime.fromtimestamp(c.time).strftime("%Y-%m-%d %H:%M:%S")
        draw.rectangle([0, height - 30, img.width, height], fill="black")
        draw.text((8, height - 27), f"{i}/{len(checks)}  {stamp}  {c.score:.0%}", fill="white", font=font)
        tiles.append(img)
    out = Image.new("RGB", (sum(t.width for t in tiles), height + 34), "darkred")
    ImageDraw.Draw(out).text((8, 5), title, fill="white", font=font)
    x = 0
    for t in tiles:
        out.paste(t, (x, 34))
        x += t.width
    out.save(path, quality=85)
    return path


class WhatsAppClient:
    def __init__(self, token, phone_number_id, template, language="ar", api_version="v26.0"):
        self.base = f"https://graph.facebook.com/{api_version}/{phone_number_id}"
        self.headers = {"Authorization": f"Bearer {token}"}
        self.template, self.language = template, language

    def _post(self, path, **kw):
        r = requests.post(f"{self.base}/{path}", headers=self.headers, timeout=20, **kw)
        if not r.ok:
            raise RuntimeError(f"WhatsApp {r.status_code}: {r.text[:300]}")
        return r.json()

    def send_alert(self, to, image_path, fields):
        """يرفع الصورة ثم يرسل القالب. القالب ضروري لأن واتساب يمنع
        الرسائل الحرة إذا لم يراسلك المستلم خلال آخر 24 ساعة."""
        with open(image_path, "rb") as f:
            media = self._post("media", data={"messaging_product": "whatsapp", "type": "image/jpeg"},
                               files={"file": ("alert.jpg", f, "image/jpeg")})
        return self._post("messages", json={
            "messaging_product": "whatsapp", "to": to, "type": "template",
            "template": {
                "name": self.template, "language": {"code": self.language},
                "components": [
                    {"type": "header", "parameters": [{"type": "image", "image": {"id": media["id"]}}]},
                    {"type": "body", "parameters": [{"type": "text", "text": str(v)} for v in fields]},
                ],
            },
        })


class DryRunClient:
    """للتجربة: يطبع الإنذار ولا يرسل شيئًا."""

    def send_alert(self, to, image_path, fields):
        print(f"[تجربة - لم يُرسل] إلى {to}: {' | '.join(map(str, fields))} | {image_path}")


class AlertSender(threading.Thread):
    """يرسل في خيط مستقل حتى لا تتوقف المراقبة، ويعيد المحاولة لكل مستلم على حدة."""

    def __init__(self, client, recipients, attempts=10, retry_delay=15):
        super().__init__(daemon=True)
        self.client, self.recipients = client, recipients
        self.attempts, self.retry_delay = attempts, retry_delay
        self.jobs = queue.Queue()

    def submit(self, image_path, fields):
        for role, number in self.recipients.items():
            self.jobs.put((role, number, image_path, fields, 1, 0.0))

    def run(self):
        while True:
            job = self.jobs.get()
            role, number, image_path, fields, attempt, due = job
            if time.monotonic() < due:          # لم يحن وقت إعادة المحاولة
                self.jobs.put(job)
                self.jobs.task_done()
                time.sleep(0.05)
                continue
            try:
                self.client.send_alert(number, image_path, fields)
                if not isinstance(self.client, DryRunClient):
                    print(f"أُرسل الإنذار إلى {role}")
            except Exception as e:
                print(f"فشل الإرسال إلى {role} (محاولة {attempt}/{self.attempts}): {e}")
                if attempt < self.attempts:
                    self.jobs.put((role, number, image_path, fields, attempt + 1,
                                   time.monotonic() + self.retry_delay))
            self.jobs.task_done()
