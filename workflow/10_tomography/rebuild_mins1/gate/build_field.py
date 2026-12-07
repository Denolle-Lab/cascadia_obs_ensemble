"""Build the 1 km NonLinLoc field of a model product exactly as the chain does (b4_v62_model.py --nll and the v6 chain's
grids stage: MODEL_STORE = the product's store, b4_time_grids.open_model, build_field at 1 km), into WORK.
Usage: <python of the environment to test> build_field.py CODE_DIR STORE VERSION WORK
Writes WORK/field_1.<P|S>.buf, WORK/field_1.<P|S>.rock.buf (merged mask), mask json, and WORK/build_field.json."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
code, store, version, work = sys.argv[1:5]
os.environ["MODEL_STORE"] = str(store)
sys.path.insert(0, code)
import numpy  # noqa: E402
import xarray  # noqa: E402
import b4_time_grids as TG  # noqa: E402

TG.STORE = Path(store)
work = Path(work)
work.mkdir(parents=True, exist_ok=True)
t0 = time.time()
ds, used = TG.open_model(version)
fields, shape = TG.build_field(ds, 1.0, work)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


rec = dict(code=code, store=store, version=version, model_vars=used, shape=list(shape), seconds=round(time.time() - t0),
           python=sys.executable, numpy=numpy.__version__, xarray=xarray.__version__,
           files={k: str(v) for k, v in fields.items()}, md5={k: md5(v) for k, v in fields.items()},
           utc=time.strftime("%FT%T%z"))
(work / "build_field.json").write_text(json.dumps(rec, indent=1))
print(json.dumps(rec["md5"]))
