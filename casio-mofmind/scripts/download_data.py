"""Download the two public datasets (CoST, CREMA-D) into data/raw/ (git-ignored).

Resumable: files already present with non-zero size are skipped.
CoST is CC BY-NC-SA 4.0; CREMA-D is under the Open Database License.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
COST_META = "https://data.4tu.nl/v2/articles/bc4e5c6a-cfa4-4844-83e4-74a71cae3df6"
CREMA_API = "https://api.github.com/repos/CheyneyComputerScience/CREMA-D"
CREMA_MEDIA = "https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master"


def _fetch(url: str, dest: Path, retries: int = 200) -> bool:
    """Resumable fetch: continues a ``.part`` file with an HTTP Range request."""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(retries):
        have = tmp.stat().st_size if tmp.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                mode = "ab" if have and resp.status == 206 else "wb"
                expected = resp.headers.get("Content-Length")
                got = 0
                with tmp.open(mode) as out:
                    while chunk := resp.read(1 << 16):
                        out.write(chunk)
                        got += len(chunk)
            if expected is not None and got < int(expected):
                raise OSError("short read")
            tmp.replace(dest)
            return True
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                tmp.replace(dest)
                return True
            if exc.code == 404:
                return False
            time.sleep(min(30, 2 * (attempt + 1)))
        except OSError as exc:
            if attempt % 10 == 0:
                print(f"retry {attempt + 1} {dest.name}: {exc}", flush=True)
            time.sleep(min(30, 2 * (attempt + 1)))
    return False


def _json(url: str, retries: int = 60) -> dict:
    for attempt in range(retries - 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                return json.load(resp)
        except OSError:
            time.sleep(min(30, 2 * (attempt + 1)))
    with urllib.request.urlopen(url, timeout=60) as resp:
        return json.load(resp)


def download_cost() -> None:
    for item in _json(COST_META)["files"]:
        ok = _fetch(item["download_url"], RAW / item["name"])
        print(f"CoST {item['name']}: {'ok' if ok else 'FAILED'}", flush=True)


def download_crema() -> None:
    wav_dir = RAW / "AudioWAV"
    wav_dir.mkdir(parents=True, exist_ok=True)
    _fetch(
        "https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/master/VideoDemographics.csv",
        RAW / "VideoDemographics.csv",
    )
    tree = _json(f"{CREMA_API}/git/trees/master")
    wav_sha = next(t["sha"] for t in tree["tree"] if t["path"] == "AudioWAV")
    names = [t["path"] for t in _json(f"{CREMA_API}/git/trees/{wav_sha}")["tree"]]
    print(f"CREMA-D: {len(names)} clips listed", flush=True)
    done = failed = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        for ok in pool.map(lambda n: _fetch(f"{CREMA_MEDIA}/AudioWAV/{n}", wav_dir / n), names):
            done += ok
            failed += not ok
            if (done + failed) % 500 == 0:
                print(f"CREMA-D progress {done + failed}/{len(names)} failed={failed}", flush=True)
    print(f"CREMA-D done ok={done} failed={failed}", flush=True)


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or ["cost", "crema"]
    if "cost" in which:
        download_cost()
    if "crema" in which:
        download_crema()
