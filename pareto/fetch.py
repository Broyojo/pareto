"""Download Epoch AI's benchmark export (CC-BY) into data/epoch-YYYY-MM-DD/."""
import datetime, io, pathlib, urllib.request, zipfile

URL = "https://epoch.ai/data/benchmark_data.zip"
DATA = pathlib.Path(__file__).resolve().parent.parent / "data"


def latest():
    snaps = sorted(DATA.glob("epoch-*"))
    if not snaps:
        raise SystemExit("no data yet: run `uv run python -m pareto.fetch`")
    return snaps[-1]


def main():
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(req, timeout=120).read()))
    out = DATA / f"epoch-{datetime.date.today()}"
    out.mkdir(parents=True, exist_ok=True)
    z.extractall(out, [n for n in z.namelist() if "/aa_" not in "/" + n])   # not the copies of Artificial Analysis data
    print(out, len(z.namelist()), "files")


if __name__ == "__main__":
    main()
