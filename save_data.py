"""يحفظ كل صور التدريب مرتبة في مجلد لكل فئة، مع فهرس index.csv.

python save_data.py [المجلد]      الافتراضي: مجلد fire_detection_data داخل مجلد المستخدم
"""
import csv
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from fire_data import ALL_CLASSES, load_all

SOURCES = ["D-Fire", "fire_final", "Wikimedia"]


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "fire_detection_data"
    x, y, h, source = load_all(224)
    for c in ALL_CLASSES:
        (out / c).mkdir(parents=True, exist_ok=True)
    # الاسم من بصمة الصورة، فإعادة التشغيل تضيف الجديد فقط
    names, seen = [], Counter()
    for c, s, b in zip(y, source, h):
        name = f"{ALL_CLASSES[c]}/{SOURCES[s]}_{bytes(b).hex()}"
        seen[name] += 1
        names.append(f"{name}_{seen[name]}.jpg")

    def save(i):
        path = out / names[i]
        if not path.exists():
            Image.fromarray(x[i]).save(path, quality=95)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(save, range(len(x))))
    with open(out / "index.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "label", "source"])
        w.writerows([n, ALL_CLASSES[c], SOURCES[s]] for n, c, s in zip(names, y, source))
    print(f"حُفظت {len(x)} صورة في {out}")


if __name__ == "__main__":
    main()
