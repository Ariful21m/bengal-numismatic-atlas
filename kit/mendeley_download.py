"""Download a public Mendeley Data dataset, keeping its folder structure.

Uses Mendeley Data's public API (no account or key needed):
  GET /public-api/datasets/<id>/folders/<version>                  -> every folder: id, name, parent_id
  GET /public-api/datasets/<id>/files?folder_id=<id|root>&version=  -> the files in one folder, each with a download URL

build_notebook.py copies this file into the notebook, so keep it self-contained.
"""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

MENDELEY_API = "https://data.mendeley.com/public-api/datasets"
DATA_FOLDER_NAMES = {"data files", "data_files", "datafiles", "data"}


def _get(session, url, stream=False, tries=5):
    for attempt in range(tries):
        try:
            r = session.get(url, timeout=120, stream=stream)
            if r.status_code == 200:
                return r
            if r.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {r.status_code} for {url}")
        except RuntimeError:
            raise
        except Exception as err:          # network hiccup: retry
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: {err}") from err
        time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"gave up on {url}")


def _safe(name):
    return name.strip().replace("/", "-").replace("\\", "-").replace("\x00", "") or "_"


def mendeley_listing(session, dataset_id, version, data_only=True):
    """Every file of the dataset as dicts {path, url, size}. data_only keeps the 'Data Files' folder only, when there is one."""
    folders = _get(session, f"{MENDELEY_API}/{dataset_id}/folders/{version}").json()
    by_id = {f["id"]: f for f in folders}

    def parts_of(fid):
        parts = []
        while fid:
            f = by_id[fid]
            parts.append(_safe(f["name"]))
            fid = f.get("parent_id")
        return parts[::-1]

    wanted = list(by_id)
    if data_only:
        tops = [i for i, f in by_id.items() if not f.get("parent_id") and f["name"].strip().lower() in DATA_FOLDER_NAMES]
        if tops:
            wanted = [i for i in by_id if parts_of(i)[0] == _safe(by_id[tops[0]]["name"])]
    out = []
    for fid in ([] if data_only and len(wanted) < len(by_id) else [None]) + wanted:
        url = f"{MENDELEY_API}/{dataset_id}/files?folder_id={fid or 'root'}&version={version}"
        prefix = "/".join(parts_of(fid)) if fid else ""
        while url:
            r = _get(session, url)
            for item in r.json():
                cd = item.get("content_details") or {}
                link = cd.get("download_url") or item.get("download_url")
                if link:
                    out.append({"path": f"{prefix}/{_safe(item['filename'])}".lstrip("/"), "url": link,
                                "size": cd.get("size", item.get("size"))})
            url = ((getattr(r, "links", None) or {}).get("next") or {}).get("url")
    return out


def mendeley_download(dataset_id, version, dest, session=None, workers=16, data_only=True, log=print):
    """Download into dest/<folders>/<file>. Files already there with the right size are skipped. Returns the data folder."""
    if session is None:
        import requests
        session = requests.Session()
    dest = Path(dest)
    files = mendeley_listing(session, dataset_id, version, data_only=data_only)
    if not files:
        raise RuntimeError(f"Mendeley dataset {dataset_id} version {version} lists no files")
    total = sum(f["size"] or 0 for f in files)
    log(f"Mendeley {dataset_id} v{version}: {len(files)} files, {total / 1e9:.2f} GB -> {dest}")

    def fetch(f):
        target = dest / f["path"]
        if target.is_file() and (f["size"] is None or target.stat().st_size == f["size"]):
            return 0
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".part")
        for attempt in range(3):
            r = _get(session, f["url"], stream=True)
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
            if f["size"] is None or tmp.stat().st_size == f["size"]:
                tmp.replace(target)
                return target.stat().st_size
        raise RuntimeError(f"size mismatch for {f['path']}")

    t0, done, got = time.time(), 0, 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(fetch, f) for f in files]):
            got += fut.result()
            done += 1
            if done % 500 == 0 or done == len(files):
                log(f"  {done}/{len(files)} files, {got / 1e6:.0f} MB new, {time.time() - t0:.0f} s")
    tops = sorted({f["path"].split("/")[0] for f in files if "/" in f["path"]})
    root = dest / tops[0] if len(tops) == 1 and tops[0].lower() in DATA_FOLDER_NAMES else dest
    return root
