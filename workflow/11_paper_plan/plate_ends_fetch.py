"""Plate ends scoping (D-B119 study 1): download the public catalogs for the two plate ends.

Each source goes into its own new directory under /wd1/mdenolle_data/external_geo/ (plates_*). Every file is logged in
<dir>/fetch_log.tsv and appended to external_geo/PROVENANCE.csv (flock on PROVENANCE.lock, as ngeo_gorda_mt.py does).
Only public FDSN/web endpoints are queried with geographic and time parameters; no personal or project information is
sent. Downloads are untrusted data: run readers with python -I.

Sources (licence as found on 2026-11-30):
  NRCan / Earthquakes Canada FDSN event service (north box only). Bulletin search page: "use of this data is subject
    to the END-USER AGREEMENT FOR DIGITAL DATA of the GSC"; open.canada.ca copies under the Open Government Licence -
    Canada. Cite Earthquakes Canada, GSC, Earthquake Search (On-line Bulletin), Nat. Res. Can.
  ISC Bulletin FDSN event service (both boxes). Citation required (International Seismological Centre (2026), On-line
    Bulletin, https://doi.org/10.31905/D808B830); no licence stated on the citing page.
  USGS ComCat FDSN event service (both boxes). US public domain.
  Global CMT web search, psmeca output (both boxes). Cite Dziewonski et al. (1981) and Ekstrom et al. (2012); no
    licence stated.
  Krauss et al. (2023) Endeavour catalog (MGDS 30498, CC BY-NC-SA 3.0 US) was fetched by hand with the MGDS form
    (purpose 'Research'); its log is written by log_krauss().

Usage: python -I plate_ends_fetch.py [nrcan|isc|comcat|gcmt|krauss|ehb|all]
"""
from __future__ import annotations

import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plate_ends_common as C   # noqa: E402

UA = {"User-Agent": "python-urllib (catalog download for research)"}
PROV_COLS = "dataset,version,doi,url,licence,download_date,file,md5,citation"


def get(url, dest, tries=3, timeout=600):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                b = r.read()
            dest.write_bytes(b)
            return len(b)
        except urllib.error.HTTPError as e:
            if e.code == 204:                       # FDSN: no data
                dest.write_bytes(b"")
                return 0
            C.log(f"HTTP {e.code} {url} (try {k + 1})")
        except Exception as e:  # noqa: BLE001
            C.log(f"{type(e).__name__}: {e} {url} (try {k + 1})")
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"failed: {url}")


def log_rows(d: Path, dataset, version, doi, licence, citation, rows):
    """rows: (url, file path). Writes <dir>/fetch_log.tsv and appends to PROVENANCE.csv under flock."""
    stamp = C.now()
    lines, prov = [], []
    for url, f in rows:
        m = C.md5(f)
        n = f.stat().st_size
        lines.append("\t".join([dataset, f.name, url, stamp, m, str(n)]))
        q = lambda s: '"' + str(s).replace('"', "'") + '"'   # noqa: E731
        prov.append(",".join([dataset, q(version), q(doi), q(url), q(licence), q(stamp + " (plate-ends session)"),
                              q(str(f)), m, q(citation)]))
    with open(d / "fetch_log.tsv", "a") as fh:
        fh.write("\n".join(lines) + "\n")
    payload = "\n".join(prov) + "\n"
    subprocess.run(["/usr/bin/bash", "-c", f"( flock 9; cat >> {C.EXT}/PROVENANCE.csv ) 9>{C.EXT}/PROVENANCE.lock"],
                   input=payload, text=True, check=True)


def years(y0, y1):
    return [(f"{y}-01-01", f"{y + 1}-01-01") for y in range(y0, y1 + 1)]


def fdsn_query(base, box, t0, t1, extra=None):
    lo0, lo1, la0, la1 = C.BOX[box]
    q = dict(starttime=t0, endtime=t1, minlatitude=la0, maxlatitude=la1, minlongitude=lo0, maxlongitude=lo1)
    q.update(extra or {})
    return base + "?" + urllib.parse.urlencode(q)


def fetch_nrcan():
    d = C.D_NRCAN
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    base = "https://www.earthquakescanada.nrcan.gc.ca/fdsnws/event/1/query"
    for t0, t1 in years(1985, 2026):
        url = fdsn_query(base, "north", t0, min(t1, "2026-11-30"), dict(format="text"))
        f = d / f"nrcan_north_{t0[:4]}.txt"
        n = get(url, f)
        C.log(f"NRCan {t0[:4]}: {n} bytes")
        rows.append((url, f))
        time.sleep(1)
    log_rows(d, "plates_nrcan_north", "Earthquakes Canada FDSN event service, queried 2026-11-30", "none",
             "GSC End-User Agreement for Digital Data (bulletin search page); Open Government Licence - Canada "
             "(open.canada.ca copies)",
             "Earthquakes Canada, GSC, Earthquake Search (On-line Bulletin), https://earthquakescanada.nrcan.gc.ca/"
             "stndon/NEDB-BNDS/bulletin-en.php, Nat. Res. Can., 2026", rows)


def fetch_isc():
    d = C.D_ISC
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    base = "http://www.isc.ac.uk/fdsnws/event/1/query"
    for box in ("north", "south"):
        for t0, t1 in years(2000, 2026):
            url = fdsn_query(base, box, t0, min(t1, "2026-11-30"), dict(format="text"))
            f = d / f"isc_{box}_{t0[:4]}.txt"
            n = get(url, f, timeout=900)
            C.log(f"ISC {box} {t0[:4]}: {n} bytes")
            rows.append((url, f))
            time.sleep(2)
    log_rows(d, "plates_isc_bulletin", "ISC Bulletin via FDSN event service, queried 2026-11-30 (reviewed to the "
             "ISC review cut-off; later years are not reviewed)", "10.31905/D808B830",
             "citation required (isc.ac.uk/iscbulletin/citing.php); no licence stated",
             "International Seismological Centre (2026), On-line Bulletin, https://doi.org/10.31905/D808B830", rows)


def fetch_comcat():
    d = C.D_COMCAT
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    base = "https://earthquake.usgs.gov/fdsnws/event/1/query"
    for box in ("north", "south"):
        for t0, t1 in years(2000, 2026):
            for h, (a, b) in enumerate([("01-01", "07-01"), ("07-01", "01-01")]):
                s0 = f"{t0[:4]}-{a}"
                s1 = f"{t0[:4]}-{b}" if h == 0 else t1
                url = fdsn_query(base, box, s0, min(s1, "2026-11-30"), dict(format="csv", orderby="time-asc"))
                f = d / f"comcat_{box}_{t0[:4]}_{h}.csv"
                n = get(url, f)
                C.log(f"ComCat {box} {s0}: {n} bytes")
                rows.append((url, f))
                time.sleep(1)
    log_rows(d, "plates_comcat_events", "USGS ComCat FDSN event service, queried 2026-11-30", "none",
             "US public domain (USGS)", "U.S. Geological Survey, Earthquake Hazards Program (2017), Advanced National "
             "Seismic System (ANSS) Comprehensive Catalog of Earthquake Events and Products, doi:10.5066/F7MS3QZH",
             rows)


def fetch_gcmt():
    d = C.D_GCMT
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    base = "https://www.globalcmt.org/cgi-bin/globalcmt-cgi-bin/CMT5/form"
    for box in ("north", "south"):
        lo0, lo1, la0, la1 = C.BOX[box]
        for y0, y1 in [(1976, 1990), (1991, 2005), (2006, 2026)]:
            q = dict(itype="ymd", yr=y0, mo=1, day=1, otype="ymd", oyr=y1, omo=12, oday=31, jyr=1976, jday=1,
                     ojyr=1976, ojday=1, nday=1, lmw=0, umw=10, lms=0, ums=10, lmb=0, umb=10, llat=la0, ulat=la1,
                     llon=lo0, ulon=lo1, lhd=0, uhd=1000, lts=-9999, uts=9999, lpe1=0, upe1=90, lpe2=0, upe2=90,
                     list=6)
            url = base + "?" + urllib.parse.urlencode(q)
            f = d / f"gcmt_{box}_{y0}_{y1}.txt"
            n = get(url, f)
            C.log(f"GCMT {box} {y0}-{y1}: {n} bytes")
            rows.append((url, f))
            time.sleep(2)
    log_rows(d, "plates_gcmt", "Global CMT web search (CMT5 form, psmeca output), queried 2026-11-30", "none",
             "no licence stated; cite the GCMT project",
             "Dziewonski, Chou & Woodhouse (1981) JGR 86, 2825-2852, doi:10.1029/JB086iB04p02825; Ekstrom, Nettles & "
             "Dziewonski (2012) PEPI 200-201, 1-9, doi:10.1016/j.pepi.2012.04.002", rows)


def log_krauss():
    d = C.D_KRAUSS
    landing = "https://www.marine-geo.org/tools/files/30498"
    post = "https://api.marine-geo.org/services/download/download_accept.php (POST data_uids={}; purpose=Research)"
    rows = [(post.format(2504733), d / "MGDS_Download_2504733.tar"),
            (post.format(3055357), d / "MGDS_Download_3055357.tar"),
            ("extracted from MGDS_Download_2504733.tar", C.KRAUSS_V1),
            ("extracted from MGDS_Download_3055357.tar", C.KRAUSS_V2),
            ("https://api.marine-geo.org/services/download/Document_Accept.php?client=DataLink&doc_uid=5013",
             d / "README_JdF_Endeavour_earthquake_catalog_ver2.pdf"),
            ("extracted (MGDS terms, licence, citation)", d / "extract/MGDS_Download/README.txt")]
    log_rows(d, "plates_krauss2023_endeavour", "MGDS data set 30498 (v1 file released 2022-08-25, v2 file 2024-02-20; "
             "landing " + landing + "); md5 of both .txt.gz identical to ridge_krauss2023_endeavour",
             "10.26022/IEDA/330498 (data); 10.1029/2022JB025662 (paper)", "CC BY-NC-SA 3.0 US",
             "Krauss, Z. and W. Wilcock (2021). Microseismicity earthquake catalog, Endeavour Segment, Juan de Fuca "
             "ridge, 1995-2023. MGDS. doi:10.26022/IEDA/330498; Krauss et al. (2023) JGR 128, e2022JB025662", rows)


def fetch_ehb():
    """ISC-EHB Bulletin (depth-phase groomed teleseismic hypocentres, DEPFIX and DEPQUAL flags), both boxes,
    1964-2022, through the ISC web-db-run catalogue search (CATCSV)."""
    d = C.D_EHB
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for box in ("north", "south"):
        lo0, lo1, la0, la1 = C.BOX[box]
        q = dict(request="COLLECTED", req_agcy="ISC-EHB", out_format="CATCSV", searchshape="RECT", bot_lat=la0,
                 top_lat=la1, left_lon=lo0, right_lon=lo1, start_year=1964, start_month=1, start_day=1,
                 start_time="00:00:00", end_year=2022, end_month=12, end_day=31, end_time="23:59:59", null_dep="on",
                 null_mag="on", table_owner="iscehb")
        url = "http://www.isc.ac.uk/cgi-bin/web-db-run?" + urllib.parse.urlencode(q)
        f = d / f"ehb_{box}_1964_2022.html"
        n = get(url, f, timeout=900)
        C.log(f"ISC-EHB {box}: {n} bytes")
        rows.append((url, f))
        time.sleep(2)
    log_rows(d, "plates_isc_ehb", "ISC-EHB Bulletin via ISC catalogue search (CATCSV), queried 2026-11-30",
             "10.31905/PY08W6S3", "citation required (ISC); no licence stated",
             "International Seismological Centre (2026), ISC-EHB dataset, https://doi.org/10.31905/PY08W6S3; Engdahl "
             "et al. (2020) Earth Space Sci. 7, e2019EA000897; Weston et al. (2018) GJI 214, 474-484", rows)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for k, fn in [("krauss", log_krauss), ("nrcan", fetch_nrcan), ("comcat", fetch_comcat), ("gcmt", fetch_gcmt),
                  ("isc", fetch_isc), ("ehb", fetch_ehb)]:
        if what in (k, "all"):
            C.log(f"== {k} {C.now()}")
            fn()
