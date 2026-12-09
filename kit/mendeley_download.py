"""Download a public Mendeley Data dataset, keeping its folder structure.

Routes, tried in order:
  0. A "Download All" link copied from the browser's downloads page, if one is given (it carries a signature and expires).
  1. The dataset's "Download All" zip, which Mendeley keeps on Amazon S3:
     https://prod-dcd-datasets-cache-zipfiles.s3.eu-west-1.amazonaws.com/<id>-<version>.zip
  2. File by file through Mendeley Data's public API (no account or key needed):
     GET /public-api/datasets/<id>/folders/<version>                  -> every folder: id, name, parent_id
     GET /public-api/datasets/<id>/files?folder_id=<id|root>&version=  -> the files in one folder, each with a download URL

build_notebook.py copies this file into the notebook, so keep it self-contained.
"""
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

MENDELEY_API = "https://data.mendeley.com/public-api/datasets"
MENDELEY_ZIP = "https://prod-dcd-datasets-cache-zipfiles.s3.eu-west-1.amazonaws.com/{id}-{version}.zip"
DATA_FOLDER_NAMES = {"data files", "data_files", "datafiles", "data"}
BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept": "*/*",
}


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


def _data_root(dest):
    """The 'Data Files' folder inside dest (at most three levels down), else dest."""
    dest = Path(dest)
    for d in sorted(p for p in dest.rglob("*") if p.is_dir() and len(p.relative_to(dest).parts) <= 3):
        if d.name.strip().lower() in DATA_FOLDER_NAMES:
            return d
    return dest


def _member_name(m):
    """A zip member's name. Names stored as UTF-8 without the UTF-8 flag (e.g. 'Qirān') are decoded properly."""
    if m.flag_bits & 0x800:
        return m.filename
    try:
        return m.filename.encode("cp437").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return m.filename


def unzip_safely(path, dest):
    """Unpack a zip into dest, skipping any member whose path would leave dest."""
    import shutil
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(path) as z:
        for m in z.infolist():
            name = _member_name(m)
            target = (dest / name).resolve()
            if root != target and root not in target.parents:
                continue
            if name.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)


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


def _download_zip(session, url, dest, log):
    """Routes 0 and 1: one zip of the whole dataset. Raises RuntimeError if it is not available."""
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f"{dest.name}.zip.part"
    r = _get(session, url, stream=True, tries=3)
    t0, got, step = time.time(), 0, 500 * 2 ** 20
    with open(tmp, "wb") as fh:
        for chunk in r.iter_content(1 << 20):
            fh.write(chunk)
            got += len(chunk)
            if got // step != (got - len(chunk)) // step:
                log(f"  {got / 1e9:.1f} GB, {time.time() - t0:.0f} s")
    if not zipfile.is_zipfile(tmp):
        tmp.unlink()
        raise RuntimeError(f"{url} did not return a zip file")
    unzip_safely(tmp, dest)
    tmp.unlink()
    log(f"  unpacked {got / 1e9:.2f} GB in {time.time() - t0:.0f} s")


def _download_files(session, dataset_id, version, dest, workers, data_only, log):
    """Route 2: file by file through the public API. Raises RuntimeError if Mendeley refuses the downloads."""
    files = mendeley_listing(session, dataset_id, version, data_only=data_only)
    if not files:
        raise RuntimeError(f"Mendeley dataset {dataset_id} version {version} lists no files")
    total = sum(f["size"] or 0 for f in files)
    log(f"  {len(files)} files, {total / 1e9:.2f} GB")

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

    t0, got = time.time(), fetch(files[0])        # one file first: if Mendeley refuses, stop at once
    done = 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(fetch, f) for f in files[1:]]):
            got += fut.result()
            done += 1
            if done % 500 == 0 or done == len(files):
                log(f"  {done}/{len(files)} files, {got / 1e6:.0f} MB new, {time.time() - t0:.0f} s")


def mendeley_download(dataset_id, version, dest, session=None, workers=16, data_only=True, log=print, zip_url=None):
    """Download into dest, keeping Mendeley's folders, and return the 'Data Files' folder.
    Tries a pasted 'Download All' link, then the public 'Download All' zip, then file by file. A finished download is reused."""
    if session is None:
        import requests
        session = requests.Session()
    if hasattr(session, "headers"):
        session.headers.update(BROWSER_HEADERS)
        session.headers["Referer"] = f"https://data.mendeley.com/datasets/{dataset_id}/{version}"
    dest = Path(dest)
    done_flag = dest / ".download_complete"
    if done_flag.is_file():
        log(f"Mendeley {dataset_id} v{version}: already downloaded in {dest}")
        return _data_root(dest)
    errors = []
    log(f"Mendeley {dataset_id} v{version} -> {dest}")
    routes = [("'Download All' zip", lambda: _download_zip(session, MENDELEY_ZIP.format(id=dataset_id, version=version), dest, log)),
              ("file by file", lambda: _download_files(session, dataset_id, version, dest, workers, data_only, log))]
    if zip_url:
        routes.insert(0, ("link you pasted (ZIP_URL)", lambda: _download_zip(session, zip_url, dest, log)))
    for name, route in routes:
        log(f" trying the {name}")
        try:
            route()
            done_flag.parent.mkdir(parents=True, exist_ok=True)
            done_flag.write_text(name)
            return _data_root(dest)
        except RuntimeError as err:
            errors.append(f"{name}: {err}")
            log(f"  not available ({err})")
    raise RuntimeError("; ".join(errors))
