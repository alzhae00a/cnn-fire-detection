"""نموذج كشف الحريق + قاعدة التحقق ثلاث مرات."""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Check:
    """نتيجة تحقق واحد: الوقت ودرجة الخطر واللقطة (RGB)."""
    time: float
    score: float
    frame: np.ndarray


class FireClassifier:
    """يحمّل النموذج (أو النموذجين) ويرجع احتمال كل فئة لكل لقطة.

    إذا كان هناك نموذجان يكفي أن يكتشف أحدهما الخطر: الأول أقوى في الحرائق الخارجية
    والليلية، والثاني تدرّب على حرائق داخل المباني.
    """

    def __init__(self, model_dir="model"):
        from tensorflow import keras  # استيراد متأخر لأن TensorFlow بطيء التحميل
        model_dir = Path(model_dir)
        info = json.loads((model_dir / "model_info.json").read_text(encoding="utf-8"))
        self.models = [keras.models.load_model(model_dir / name) for name in info.get("models", ["fire_model.keras"])]
        self.size = info["image_size"]
        self.threshold = info["threshold"]
        self.classes = info["classes"]

    def predict(self, frames):
        batch = np.stack([
            np.asarray(Image.fromarray(f).resize((self.size, self.size), Image.BILINEAR))
            for f in frames
        ]).astype("float32")
        if len(batch) == 1:      # صورة واحدة أبطأ بنحو 7 مرات من صورتين في TensorFlow على المعالج
            batch = np.repeat(batch, 2, axis=0)
        rows = self.combine([np.asarray(m(batch, training=False))[:len(frames)] for m in self.models])
        return [dict(zip(self.classes, map(float, row))) for row in rows]

    def combine(self, outputs):
        """إذا وصل أعلى خطر إلى الحد نأخذ رأي النموذج الذي اكتشفه، وإلا متوسط الرأيين."""
        outputs = np.stack(outputs)                                  # (نموذج، لقطة، فئة)
        danger = outputs[..., [self.classes.index("Fire"), self.classes.index("Smoke")]].sum(-1)
        strongest = outputs[danger.argmax(0), np.arange(outputs.shape[1])]
        return np.where((danger.max(0) >= self.threshold)[:, None], strongest, outputs.mean(0))


def flame_area(frame):
    """نسبة البكسلات التي لونها لون لهب (برتقالي أو أصفر ساطع)."""
    r, g, b = (frame[..., i].astype(np.int16) for i in range(3))
    return float(((r > 180) & (r >= g) & (g > b) & (r - b > 90)).mean())


@dataclass
class RiskRule:
    """يحوّل احتمالات النموذج إلى درجة خطر واحدة لكل كاميرا.

    الخطر = احتمال النار + احتمال الدخان. الغبار والبخار لا يُحسبان.
    النار تحت السيطرة (موقد، فرن، ولاعة، مدفأة) لا تُنذر، إلا إذا كبر لهبها
    `growth` أضعاف حجمه المعتاد في الكاميرا نفسها، فتُعامل كحريق.
    الأعمال الساخنة (لحام، قطع، شرار) تُسجَّل فقط في كاميرات الورش (`allow_hot_work`).
    في غيرها تُنذر، لأن لهب الحريق داخل المباني يشبه وهج اللحام.
    """
    threshold: float
    allow_controlled: bool = True
    allow_hot_work: bool = False
    hot_threshold: float = 0.6
    growth: float = 3.0
    min_area: float = 0.05
    memory: float = 60.0             # ينسى الحجم المعتاد إذا غابت النار هذه المدة
    usual: float | None = None
    last_seen: float = 0.0

    def assess(self, probs, frame, now):
        """يرجع (درجة الخطر، النوع)."""
        danger = probs["Fire"] + probs["Smoke"]
        kind = "حريق" if probs["Fire"] >= probs["Smoke"] else "دخان"
        controlled = probs.get("ControlledFire", 0.0)
        hot = danger + probs.get("HotWork", 0.0)
        if not self.allow_hot_work and max(probs, key=probs.get) == "HotWork" and hot >= self.hot_threshold:
            return max(hot, self.threshold), "لهب أو شرار غير متوقع"
        if not self.allow_controlled:
            return danger + controlled, "نار ممنوعة في هذا المكان" if controlled > danger else kind
        if danger >= self.threshold:
            return danger, kind
        if max(probs, key=probs.get) == "ControlledFire":
            area = flame_area(frame)
            if self.usual is None or now - self.last_seen > self.memory:
                self.usual = area
            self.last_seen = now
            if area >= max(self.min_area, self.growth * self.usual):
                return max(controlled, self.threshold), "نار خرجت عن السيطرة"
            self.usual = 0.95 * self.usual + 0.05 * min(area, 1.5 * self.usual + 0.002)
        return danger, kind


@dataclass
class Confirmer:
    """لا يؤكد الحريق إلا بعد `needed` تحققات إيجابية متتالية.

    - الفاصل بين كل تحققين `gap` ثانية على الأقل، حتى لا تُحسب لحظة واحدة ثلاث مرات.
    - أي نتيجة سلبية بينها تعيد العدّ من الصفر.
    - إذا انقطعت الكاميرا أكثر من `max_gap` ثانية يبدأ العدّ من جديد.
    """
    threshold: float
    needed: int = 3
    gap: float = 2.0
    max_gap: float = 15.0
    checks: list = field(default_factory=list)

    def update(self, score, frame, now):
        """يرجع قائمة التحققات عند تأكد الحريق، وإلا None."""
        if score < self.threshold:
            self.checks = []
            return None
        if self.checks:
            waited = now - self.checks[-1].time
            if waited < self.gap:
                return None
            if waited > self.max_gap:
                self.checks = []
        self.checks.append(Check(now, float(score), frame.copy()))
        if len(self.checks) < self.needed:
            return None
        confirmed, self.checks = self.checks, []
        return confirmed
