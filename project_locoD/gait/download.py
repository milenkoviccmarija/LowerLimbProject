"""Extract selected Camargo modalities from the public Dropbox share."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile, is_zipfile


def get(url, target):
    if urlsplit(url).hostname != "www.dropbox.com" or not url.startswith("https://"):
        raise ValueError("Expected an HTTPS Dropbox shared folder")
    # Dropbox serves a ZIP instead of a directory listing to CLI clients.
    listing = ["-A", "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Version/18.0 Safari/605.1.15"]
    subprocess.run([
        "curl", "-fsSL", *(listing if target.suffix == ".html" else []), "--retry", "2", "--connect-timeout", "20",
        "--max-time", "400", "--max-filesize", "150000000" if target.suffix == ".zip" else "2000000",
        "--proto", "=https", url, "-o", str(target),
    ], check=True)


def folders(url):
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "index.html"
        get(url, page)
        html = page.read_text()
    # Public folder listings embed their links in a base64-encoded payload.
    result = {}
    for key, value in re.findall(r'registerStreamedPrefetch\("([^"]+)",\s*"([^"]+)"', html):
        if b"FolderEntries" not in base64.b64decode(key):
            continue
        for href in re.findall(rb'https://www.dropbox.com/scl/fo/[a-zA-Z0-9_%/?.=&-]+?&dl=0', base64.b64decode(value)):
            link = href.decode()
            name = unquote(urlsplit(link).path.split("/")[-1])
            if name not in {"", ".", ".."} and "/" not in name:
                result[name] = link
    if not result:
        raise ValueError("No public folder listing. Unpack the subject directories manually.")
    return result


def download(url, dest):
    if (dest / ".complete").exists() and (dest / ".complete").read_text() == f"{len(list(dest.glob('*.mat')))} files\n":
        return
    print("Downloading", dest, flush=True)
    with tempfile.TemporaryDirectory(dir=dest.parents[3]) as tmp:
        archive = Path(tmp) / "files.zip"
        get(url.replace("dl=0", "dl=1"), archive)
        if not is_zipfile(archive):
            raise ValueError(f"No ZIP for {dest} ({archive.stat().st_size} bytes)")
        dest.mkdir(parents=True, exist_ok=True)
        with ZipFile(archive) as z:
            files = [f for f in z.infolist() if f.filename.endswith(".mat")]
            if not files or sum(f.file_size for f in files) > 200_000_000:
                raise ValueError(f"Unexpected ZIP contents for {dest}")
            for item in files:
                name = PurePosixPath(item.filename).name
                if not name.lower().startswith(dest.parent.name + "_"):
                    raise ValueError(f"Unexpected file {name}")
                target = dest / name
                data = z.read(item)
                if target.exists() and target.read_bytes() != data:
                    raise FileExistsError(target)
                target.write_bytes(data)
        (dest / ".complete").write_text(f"{len(files)} files\n")
        print(dest, len(files), "files", flush=True)


def subject_data(sub, url, root, kinds=("conditions", "imu")):
    if not re.fullmatch(r"AB[0-9]+", sub):
        raise ValueError(sub)
    dates = folders(url)
    for date, link in sorted(dates.items()):
        if not re.fullmatch(r"\d+_\d+_\d+", date):
            continue
        activities = folders(link)
        for mode in ("ramp", "stair", "levelground"):
            if mode not in activities:
                continue
            modalities = folders(activities[mode])
            for kind in kinds:
                download(modalities[kind], root / sub / date / mode / kind)
    for kind in kinds:
        if not any((root / sub).glob(f"*/*/{kind}/*.mat")):
            raise ValueError(f"No {kind} data found for {sub}: {list(dates)}")
    if {"imu", "conditions"} <= set(kinds):
        (root / sub / ".complete").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Public Camargo folder link (dl=0)")
    parser.add_argument("subjects", nargs="+", help="Subject codes to download, e.g. AB18 AB19")
    parser.add_argument("--output", type=Path, default=Path("Ispitanici/Dodatni"))
    parser.add_argument("--modalities", nargs="+", choices=["imu", "conditions", "fp", "gcLeft", "gcRight"],
                        default=["conditions", "imu"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    links = folders(args.url)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(subject_data, s, links[s], args.output, args.modalities) for s in args.subjects]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
