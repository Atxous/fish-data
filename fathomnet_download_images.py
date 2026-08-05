# pulls the fathomnet images down in parallel from the coco file fathomnet-generate
# spits out. doing it ourselves bc `fathomnet-generate --img-download` has no timeout
# and no error handling, so one unreachable host kills the entire job hours in
# usage: python fathomnet_download_images.py --coco data/raw/fathomnet_new/dataset.json --images-dir data/raw/fathomnet_new/images --workers 16
# then add --retry-failures data/raw/fathomnet_new/failed_downloads.txt to pick up the stragglers

import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

URL_FIELDS = ("coco_url", "url", "flickr_url") # in order of preference
_thread_local = threading.local()


# one session per worker thread, they aren't safe to share. retries and the backoff
# between them are urllib3 doing the work, we just hand it the policy
def _session(retries: int) -> requests.Session:
    s = getattr(_thread_local, "session", None)
    if s is not None:
        return s
    s = requests.Session()
    retry = Retry(
        total=retries, connect=retries, read=retries, status=retries,
        backoff_factor=0.6, # sleeps 0.6s, 1.2s, 2.4s between tries
        status_forcelist=(429, 500, 502, 503, 504), # rate limited or the host is having a moment
        allowed_methods=("GET",),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    _thread_local.session = s
    return s


def _image_url(img: dict):
    for f in URL_FIELDS:
        if img.get(f):
            return img[f]
    return None


# gives back ('ok'|'skip'|'fail', file_name, url, error)
def _download_one(img: dict, images_dir: Path, timeout, retries: int):
    file_name = img.get("file_name")
    url = _image_url(img)
    if not file_name or not url:
        return ("fail", file_name, url, "missing file_name or url")

    # already on disk, so a second run just resumes where the last one died
    dst = images_dir / file_name
    if dst.exists() and dst.stat().st_size > 0:
        return ("skip", file_name, url, None)

    # download to a .part and move it into place at the end
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        resp = _session(retries).get(url, stream=True, timeout=timeout)
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 16):
                if chunk:
                    fh.write(chunk)
        if tmp.stat().st_size == 0:
            tmp.unlink(missing_ok=True)
            return ("fail", file_name, url, "empty response")
        os.replace(tmp, dst)  # atomic, so a half finished file never looks done
        return ("ok", file_name, url, None)
    except Exception as e:  # noqa: BLE001 one bad image shouldn't take down the run
        Path(tmp).unlink(missing_ok=True)
        return ("fail", file_name, url, repr(e))


def load_images(coco_path: Path, only_urls=None):
    with open(coco_path) as f:
        coco = json.load(f)
    images = coco.get("images", [])
    if only_urls is not None:
        keep = set(only_urls)
        images = [im for im in images if _image_url(im) in keep]
    return images


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", required=True, type=Path,
                    help="the dataset.json fathomnet-generate wrote")
    ap.add_argument("--images-dir", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--connect-timeout", type=float, default=15.0)
    ap.add_argument("--read-timeout", type=float, default=30.0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--failures", type=Path, default=None,
                    help="where to dump the urls that failed, defaults to <coco dir>/failed_downloads.txt")
    ap.add_argument("--retry-failures", type=Path, default=None,
                    help="a failures file from an earlier run, only those urls get tried")
    args = ap.parse_args()

    args.images_dir.mkdir(parents=True, exist_ok=True)
    failures_path = args.failures or (args.coco.parent / "failed_downloads.txt")
    timeout = (args.connect_timeout, args.read_timeout)

    only_urls = None
    if args.retry_failures and args.retry_failures.exists():
        only_urls = [ln.strip() for ln in args.retry_failures.read_text().splitlines() if ln.strip()]
        print(f"retrying {len(only_urls)} urls that failed last time")

    images = load_images(args.coco, only_urls=only_urls)
    print(f"{len(images)} image records to get -> {args.images_dir}")

    counts = {"ok": 0, "skip": 0, "fail": 0}
    failed = []
    bad_hosts = {}

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_download_one, im, args.images_dir, timeout, args.retries)
                for im in images]
        it = as_completed(futs)
        if tqdm is not None:
            it = tqdm(it, total=len(futs), unit="img")
        for fut in it:
            status, file_name, url, err = fut.result()
            counts[status] += 1
            if status == "fail":
                failed.append(url or file_name or "<unknown>")
                if url:
                    # count failures per host, it's usually one dead server not 900 dead images
                    host = url.split("/")[2] if "://" in url else url
                    bad_hosts[host] = bad_hosts.get(host, 0) + 1

    if failed:
        failures_path.write_text("\n".join(failed) + "\n")

    print(f"\nDone. downloaded={counts['ok']}  skipped={counts['skip']}  failed={counts['fail']}")
    if failed:
        print(f"wrote {len(failed)} failed urls to {failures_path}")
        top = sorted(bad_hosts.items(), key=lambda kv: -kv[1])[:5]
        print("worst hosts: " + ", ".join(f"{h} ({n})" for h, n in top))
        print("run it again with --retry-failures once those hosts are back up")


if __name__ == "__main__":
    main()
