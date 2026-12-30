"""جمع صور الغبار والبخار والنار تحت السيطرة واللحام والقطع، ومعها نار ودخان، من ويكيميديا كومنز.

python collect_wikimedia.py search      يبحث ويكتب wikimedia_candidates.csv
python collect_wikimedia.py download    ينزّل الصور المذكورة في الملف
"""
import csv
import html
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path

import requests

HERE = Path(__file__).parent
FOLDER = Path.home() / ".cache" / "fire_detection_dataset" / "wikimedia"
CSV = HERE / "wikimedia_candidates.csv"
API = "https://commons.wikimedia.org/w/api.php"
SKIP = re.compile(r"mars|martian|satellit|modis|iberulite|symbol|video|art$|planets|by continent|nasa|esa_|map|diagram|logo|icon|drawing|painting|chart|stamp|"
                  r"poster|engraving|patent|locomotive|train|railway|galaxy|nebula|hubble|microscop|sandstone|"
                  r"PIA\d|plan |section|advert|coin|book|page", re.I)
# لكل فئة: تصنيفات ويكيميديا وأقصى عدد صور من كل تصنيف. علامة + تعني: مع التصنيفات الفرعية المباشرة
CATEGORIES = {
    "Dust": {"+Dust storms by country": 450, "Haboobs": 50, "2009 Australian dust storm": 50, "Dust devils": 30,
             "Dust stirred up by vehicles": 150, "Aircraft with dust": 60, "Animals stirring dust": 50,
             "Dust storms in Phoenix, Arizona": 50, "Dust": 100},
    "Steam": {"Strokkur": 150, "Geysers": 90, "Fumaroles": 90, "+Fumaroles": 250, "Boiling water": 70, "Boiling": 35,
              "Water vapor": 20, "+Water vapor": 100, "+Boiling water": 60, "Steam vents": 50},
    "ControlledFire": {"Gas flames": 80, "Fireplaces with fire": 110, "Campfires": 150, "Cooking fires": 150,
                       "Fire pits": 80, "Wood-fired ovens": 100, "Pizza ovens": 80, "Tandoor": 80, "Gas burners": 90,
                       "Gas stoves": 100, "Burning candles": 100, "Forges": 50, "Flambé": 40, "Bunsen burners": 50,
                       "Wood-burning stoves": 80, "Oil lamps": 50, "Lighters": 50},
    "HotWork": {"Arc welding": 100, "Oxy-fuel cutting": 80, "Oxy-fuel welding and cutting": 45, "Cutting torches": 60,
                "Plasma cutting": 20, "Gas metal arc welding": 30, "Gas tungsten arc welding": 60, "Welders": 200,
                "Welding": 250, "Sparks": 90, "+Sparks": 120, "+Angle grinders": 120, "Thermite welding": 14},
    # نار ودخان من المصدر نفسه، حتى لا يميّز النموذج الفئات بأسلوب المصدر بدل محتوى الصورة
    "Fire": {"Building fires": 60, "Burning buildings": 100, "House fires": 60, "Vehicle fires": 60,
             "Burning automobiles": 60, "+Building fires": 160},
    "Smoke": {"Smoke": 100, "Smoke plumes": 60, "+Smoke": 200},
    # مشاهد ليلية سليمة: أضواء السيارات والشوارع المبللة كانت تُحسب حريقًا
    "Normal": {"Automobiles at night": 100, "Light trails": 100, "Rain at night": 150, "Streets at night": 100,
               "Buses at night": 80, "Petrol stations at night": 40, "+Streets at night": 100},
}
# حد التنزيل لكل فئة: (عدد الصور، الحجم بالميجابايت). الفئات غير المذكورة اكتمل تنزيلها
LIMITS = {"HotWork": (700, 45), "Fire": (300, 18), "Smoke": (200, 12), "Normal": (400, 28)}
INTERVAL = 6                         # ثوانٍ بين كل طلبين، لأن ويكيميديا تحد عدد الطلبات

session = requests.Session()
session.headers["User-Agent"] = "fire-detection-student-project/1.0 (python-requests)"
pause_until, lock = 0.0, threading.Lock()


def get(url, **kw):
    """طلب يحترم حد ويكيميديا: إذا طلب الخادم الانتظار ننتظر المدة التي يحددها."""
    global pause_until
    for _ in range(8):
        time.sleep(max(0, pause_until - time.time()))
        r = session.get(url, timeout=30, **kw)
        if r.status_code not in (429, 503):
            r.raise_for_status()
            return r
        with lock:
            wait = int(r.headers.get("Retry-After") or 5) + 1
            pause_until = max(pause_until, time.time() + wait)
            print("انتظار", wait, "ثانية", flush=True)
    raise RuntimeError(f"الخادم مشغول: {url}")


def api(**params):
    """واجهة ويكيميديا قد ترجع 200 ومعه خطأ «مشغول»، فنعيد المحاولة."""
    for wait in (2, 5, 10, 20):
        data = get(API, params={"action": "query", "format": "json", **params}).json()
        if "error" not in data:
            return data
        time.sleep(wait)
    print("تعذر الطلب:", params, data["error"]["code"])
    return {}


def files_in(category, limit):
    found, more = [], {}
    while len(found) < limit:
        time.sleep(INTERVAL)
        data = api(generator="categorymembers", gcmtitle="Category:" + category, gcmtype="file", gcmlimit=50,
                   prop="imageinfo", iiprop="url|mime|size|extmetadata", iiurlwidth=500,
                   iiextmetadatafilter="LicenseShortName|Artist", **more)
        for p in data.get("query", {}).get("pages", {}).values():
            info = (p.get("imageinfo") or [{}])[0]
            if (info.get("mime") == "image/jpeg" and min(info["width"], info["height"]) >= 300
                    and not SKIP.search(p["title"])):
                meta = info.get("extmetadata", {})
                artist = html.unescape(re.sub("<[^>]+>", "", meta.get("Artist", {}).get("value", "")))
                found.append([category, p["pageid"], p["title"][5:], info["thumburl"], info["descriptionurl"],
                              meta.get("LicenseShortName", {}).get("value", ""), " ".join(artist.split())[:80]])
        more = data.get("continue", {})
        if not more:
            break
    return found[:limit]


def search():
    """يحفظ نتيجة كل تصنيف فورًا، فإذا توقف يكمل من حيث وصل."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    cache_file = FOLDER / "categories.json"
    cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    for label, categories in CATEGORIES.items():
        for name, limit in categories.items():
            if name in cache:
                continue
            if name.startswith("+"):
                time.sleep(INTERVAL)
                subs = api(list="categorymembers", cmtitle="Category:" + name[1:], cmtype="subcat", cmlimit=100)
                subs = [c["title"][9:] for c in subs.get("query", {}).get("categorymembers", [])]
                found = []
                for sub in [c for c in subs if not SKIP.search(c)]:
                    if len(found) >= limit:
                        break
                    found += files_in(sub, 40)
            else:
                found = files_in(name, limit)
            cache[name] = found[:limit]
            cache_file.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            print(label, "|", name, "|", len(cache[name]), flush=True)
    seen, rows = set(), []
    for label, categories in CATEGORIES.items():
        for name in categories:
            for r in cache[name]:
                if r[1] not in seen:
                    seen.add(r[1])
                    rows.append([label, *r])
    with open(CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["label", "category", "id", "title", "thumb", "page", "license", "author"])
        w.writerows(rows)
    print("المجموع:", len(rows))


def read_rows():
    with open(CSV, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def balanced(rows, count):
    """يأخذ من كل تصنيف صورة بالتناوب حتى لا يطغى تصنيف واحد."""
    groups = {}
    for r in rows:
        groups.setdefault(r["category"], []).append(r)
    order = [r for turn in zip_longest(*groups.values()) for r in turn if r]
    return order[:count]


def download():
    FOLDER.mkdir(parents=True, exist_ok=True)
    rows = read_rows()
    for label, (count, max_mb) in LIMITS.items():
        chosen = balanced([r for r in rows if r["label"] == label], count)
        paths = [FOLDER / f"{r['id']}.jpg" for r in chosen]
        used = sum(p.stat().st_size for p in paths if p.exists())

        def one(row, path):
            nonlocal used
            if path.exists() or used > max_mb * 1e6 - 1e6:      # هامش 1MB للطلبات الجارية
                return
            try:
                data = get(row["thumb"]).content
                path.write_bytes(data)
                with lock:
                    used += len(data)
                time.sleep(0.5)
            except Exception as e:
                print("تعذر:", row["title"][:50], str(e)[:80])

        with ThreadPoolExecutor(2) as pool:
            list(pool.map(one, chosen, paths))
        print(f"{label}: {sum(p.exists() for p in paths)} صورة، {used / 1e6:.0f}MB", flush=True)


if __name__ == "__main__":
    {"search": search, "download": download}[sys.argv[1]]()
