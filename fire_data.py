"""تنزيل صور الحرائق وتجهيزها. تُحفظ خارج مجلد المشروع حتى لا تُرفع إلى GitHub أو OneDrive."""
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import requests
from PIL import Image

CLASSES = ["Fire", "Smoke", "Normal"]
FOLDER = Path.home() / ".cache" / "fire_detection_dataset"
HF = "https://huggingface.co/datasets/"
FILES = {f"dfire_{i}.parquet": HF + f"badsaarow/d-fire/resolve/main/data/test-0000{i}-of-00003.parquet" for i in range(3)}
FILES |= {f"{s}.parquet": HF + f"Shravanig/fire_detection_final/resolve/refs%2Fconvert%2Fparquet/default/{s}/0000.parquet"
          for s in ("train", "validation", "test")}


def _download(name):
    path = FOLDER / name
    if not path.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        print("تنزيل", name, "...")
        with requests.get(FILES[name], stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(part, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        part.replace(path)
    return path


def _label(name, value):
    """يوحّد التصنيفات. None = صورة لا نستخدمها."""
    if name.startswith("dfire"):                 # تصنيف YOLO: السطر يبدأ بـ 1 للنار و 0 للدخان
        kinds = {line.split()[0] for line in (value or "").splitlines() if line.strip()}
        return "Fire" if "1" in kinds else "Smoke" if "0" in kinds else "Normal"
    # دخان المجموعة الثانية كله من كاميرات جبلية متشابهة عليها نص، فنستبعده
    return {0: "Fire", 1: "Normal", 2: None}[value]


def _decode(raw, size):
    img = Image.open(io.BytesIO(raw))
    img.draft("RGB", (size * 2, size * 2))       # فك ضغط أسرع لصور JPEG
    img = img.convert("RGB")
    g = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR)).astype(int)
    bits = (g[:, 1:] > g[:, :-1]).ravel()        # بصمة الصورة (dHash) لكشف المكرر
    return np.asarray(img.resize((size, size), Image.BILINEAR)), np.packbits(bits)


def _load_file(name, size):
    images, labels, hashes = [], [], []
    with ThreadPoolExecutor(4) as pool:
        for batch in pq.ParquetFile(_download(name)).iter_batches(128, columns=["image", "label"]):
            kept = [(im["bytes"], _label(name, lb)) for im, lb in
                    zip(batch.column("image").to_pylist(), batch.column("label").to_pylist())]
            kept = [k for k in kept if k[1]]
            for (im, h), (_, lb) in zip(pool.map(lambda k: _decode(k[0], size), kept), kept):
                images.append(im)
                hashes.append(h)
                labels.append(CLASSES.index(lb))
    source = 0 if name.startswith("dfire") else 1
    return np.stack(images), np.array(labels), np.stack(hashes), np.full(len(labels), source)


def load_images(size=224):
    """يرجع: الصور، التصنيفات، بصمة كل صورة، المصدر (0 = D-Fire، 1 = المجموعة الثانية)."""
    cache = FOLDER / f"images_{size}.npz"
    if not cache.exists():
        with ThreadPoolExecutor(3) as pool:
            parts = list(pool.map(lambda n: _load_file(n, size), FILES))
        x, y, h, s = (np.concatenate(p) for p in zip(*parts))
        # نحذف الصور المتطابقة تمامًا في البصمة والتصنيف
        _, keep = np.unique(np.column_stack([h, y]), axis=0, return_index=True)
        keep.sort()
        np.savez(cache, x=x[keep], y=y[keep], h=h[keep], s=s[keep])
    d = np.load(cache)
    return d["x"], d["y"], d["h"], d["s"]


def similar_groups(h, max_bits=6):
    """يعطي الصور المتشابهة (مثل لقطات الكاميرا نفسها) رقم مجموعة واحدًا."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    bits = np.unpackbits(h, axis=1).astype(np.float32)
    ones = bits.sum(1)
    rows, cols = [], []
    for i in range(0, len(h), 1000):
        dist = ones[i:i + 1000, None] + ones[None] - 2 * bits[i:i + 1000] @ bits.T
        r, c = np.nonzero(dist <= max_bits)
        rows.append(r + i)
        cols.append(c)
    r, c = np.concatenate(rows), np.concatenate(cols)
    return connected_components(coo_matrix((np.ones(len(r)), (r, c)), (len(h), len(h))), directed=False)[1]


ALL_CLASSES = CLASSES + ["Dust", "Steam", "ControlledFire", "HotWork"]


def load_all(size=224):
    """كل الصور بفئاتها السبع، مع بصمة كل صورة ومصدرها (2 = ويكيميديا)."""
    import csv
    x, y, h, s = load_images(size)
    with open(Path(__file__).parent / "wikimedia_images.csv", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if (FOLDER / "wikimedia" / f"{r['id']}.jpg").exists()]
    with ThreadPoolExecutor(8) as pool:
        wx, wh = zip(*pool.map(lambda r: _decode((FOLDER / "wikimedia" / f"{r['id']}.jpg").read_bytes(), size), rows))
    wy = np.array([ALL_CLASSES.index(r["label"]) for r in rows])
    return (np.concatenate([x, np.stack(wx)]), np.concatenate([y, wy]),
            np.concatenate([h, np.stack(wh)]), np.concatenate([s, np.full(len(rows), 2)]))


def repeated_frames(groups, y, source, limit=10, seed=42):
    """يحدد اللقطات الزائدة: أكثر من `limit` لقطة شبه متطابقة للمشهد نفسه والفئة نفسها.

    كاميرا ثابتة واحدة قد تعطي عشرات اللقطات، فتطغى على التدريب وعلى نتيجة الاختبار.
    المجموعات التي تخلط مصادر مختلفة ليست كاميرا واحدة، فلا نحذف منها.
    """
    extra = np.zeros(len(y), bool)
    order = np.random.default_rng(seed).permutation(len(y))
    seen = {}
    single = {g: len(set(source[groups == g])) == 1 for g in np.where(np.bincount(groups) > limit)[0]}
    for i in order:
        if single.get(groups[i]):
            key = (groups[i], y[i])
            seen[key] = seen.get(key, 0) + 1
            extra[i] = seen[key] > limit
    return extra
