"""Reference 1-D priors by tectonic-unit type, and imputation of unresolved model nodes.

Every number comes from priors_registry.yaml, which names a source (with a DOI) for each value and
says how it was checked. Depth is km below sea level, positive down.

    python -m seismo_agents.priors list
    python -m seismo_agents.priors profile <unit_type> [--age A --water W --crust C --variant V --set key=json ...]
    python -m seismo_agents.priors impute-model <config> <model.nc> <out.nc> [--resolution-threshold T --ledger L]

impute-model fills nodes that are unresolved (resolution test) or equal to the start model, using the
prior of the tectonic unit of each column, writes the filled model with an `imputed` flag variable
(bit 1 Vp, bit 2 Vs) and the imputation ledger of DESIGN.md 3.6. Resolved nodes are never changed.
"""
from __future__ import annotations

import argparse
import copy
import functools
import json
import math
import tarfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml
from scipy.special import erf, erfc

from . import __version__
from ._common import CheckResult, emit, now_iso, sha256

REGISTRY_PATH = Path(__file__).with_name("priors_registry.yaml")
UNIT_TYPES = ("oceanic_plate", "ridge_axis", "transform", "slab", "continental_crust", "forearc",
              "plateau", "volcanic_arc", "other")
PROFILE_COLUMNS = ["depth_km", "vp", "vs", "layer", "sigma_vp"]
LEDGER_COLUMNS = ["quantity", "location", "method", "prior_id", "prior_source", "value", "prior_sigma",
                  "reason", "created_at", "run_dir"]
MYR_S = 3.15576e13
G_GPA_PER_GCC_KM = 9.81e-3          # rho [g/cc] * g * h [km] in GPa
DOC_KEYS = {"source", "sources", "notes", "decision_id", "reason", "values_check"}
ALLOWED_OVERRIDES = {
    "registry", "sediment_km", "thermal_model", "max_depth_km", "dz_km", "layers", "variant",
    "age_other_side_myr", "two_sided", "slab_top_km", "upper_unit_type", "upper_overrides",
    "upper_crust_thickness_km", "crust1_path", "lat", "lon", "mantle_vpvs", "mantle_sigma",
    "mantle_T_c", "as_type", "shallow_vpvs_min", "slab_crust_thickness_km",
}
DEFAULT_VMAP = {"Vp": "Vp", "Vs": "Vs", "resolution_p": "resolution_p", "resolution_s": "resolution_s",
                "Vp_start": "Vp_start", "Vs_start": "Vs_start", "surface_elevation": "surface_elevation",
                "depth": "depth", "latitude": "latitude", "longitude": "longitude"}
SLAB_UPPER_TYPES = ("forearc", "volcanic_arc", "continental_crust", "other")


# ------------------------------------------------------------------------------ registry
@functools.lru_cache(maxsize=8)
def _registry_cached(path: str) -> dict[str, Any]:
    with open(path) as f:
        reg = yaml.safe_load(f)
    if reg.get("schema") != "seismo-agents/priors/1":
        raise ValueError(f"{path}: not a seismo-agents prior registry")
    return reg


def load_registry(path: str | Path | None = None) -> dict[str, Any]:
    """The prior registry (a deep copy; edits do not leak into the cache)."""
    return copy.deepcopy(_registry_cached(str(Path(path or REGISTRY_PATH).resolve())))


def _sources(reg: dict[str, Any], keys: list[str]) -> list[dict[str, Any]]:
    out = []
    for k in keys:
        s = reg["sources"].get(k)
        if s is None:
            raise KeyError(f"registry source {k!r} not defined")
        out.append({"key": k, "doi": s.get("doi"), "verified": bool(s.get("verified")), "citation": s.get("citation")})
    return out


# ------------------------------------------------------------------------------ physics helpers
def _theta(z_km: np.ndarray, a_km: float, plate_km: float | None) -> np.ndarray:
    """Normalised temperature T/Tm at depth z below the plate top; a = 2 sqrt(kappa t).
    Half-space: erf(z / a). Plate (T = 0 at the top, Tm at plate_km, initially Tm): image series,
    as the project's Q2 code (4 image pairs, exact for a < 2 L)."""
    z = np.maximum(np.asarray(z_km, float), 0.0)
    if a_km <= 1e-9:
        return np.where(z > 0, 1.0, 0.0)
    if plate_km is None:
        return erf(z / a_km)
    zz = np.minimum(z, plate_km)
    u = np.zeros_like(zz)
    for n in range(4):
        u = u + erfc((2 * n * plate_km + zz) / a_km) - erfc((2 * (n + 1) * plate_km - zz) / a_km)
    return np.where(z >= plate_km, 1.0, 1.0 - u)


def plate_temperature(z_bsf_km: Any, age_myr: float, model: dict[str, Any]) -> np.ndarray:
    """Temperature (deg C) at depth below the plate top for a plate-cooling model of the registry."""
    a = 2.0 * math.sqrt(model["kappa_m2_s"] * max(float(age_myr), 0.0) * MYR_S) / 1000.0
    return model["Tm_c"] * _theta(np.asarray(z_bsf_km, float), a, model.get("plate_km"))


def seafloor_depth_km(age_myr: float, reg: dict[str, Any]) -> float:
    """GDH1 depth-age relation (Stein & Stein 1992), km below sea level."""
    d = reg["depth_age_gdh1"]
    t = max(float(age_myr), 0.0)
    if t < d["young"]["max_age_myr"]:
        return (d["young"]["a_m"] + d["young"]["b_m_per_sqrt_myr"] * math.sqrt(t)) / 1000.0
    return (d["old"]["a_m"] - d["old"]["b_m"] * math.exp(-d["old"]["c_per_myr"] * t)) / 1000.0


def mantle_vp(T_c: Any, P_gpa: Any, reg: dict[str, Any]) -> np.ndarray:
    m = reg["mantle_conversion"]
    return (m["vp0_kms"] + m["dvp_dt_kms_per_k"] * (np.asarray(T_c, float) - m["t0_c"])
            + m["dvp_dp_kms_per_gpa"] * np.asarray(P_gpa, float))


# ------------------------------------------------------------------------------ layer stack
@dataclass
class Layer:
    name: str
    top: float
    bot: float
    vp_top: float = float("nan")
    vp_bot: float = float("nan")
    vpvs: float | None = None          # None: fluid (Vs NaN)
    sigma: float = 0.0
    rho: float = 2.9
    vp_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None   # vp(z, P) for non-linear layers
    dvp: float = 0.0                   # constant shift (e.g. axial low-velocity volume)

    def vp(self, z: np.ndarray, P: np.ndarray) -> np.ndarray:
        if self.vp_fn is not None:
            v = self.vp_fn(z, P)
        elif self.bot > self.top:
            v = self.vp_top + (self.vp_bot - self.vp_top) * (z - self.top) / (self.bot - self.top)
        else:
            v = np.full_like(z, self.vp_top)
        return np.asarray(v, float) + self.dvp


def _split(layers: list[Layer], depth: float) -> list[Layer]:
    out = []
    for L in layers:
        if L.top < depth < L.bot:
            if L.vp_fn is None:
                vmid = L.vp_top + (L.vp_bot - L.vp_top) * (depth - L.top) / (L.bot - L.top)
                out += [replace(L, bot=depth, vp_bot=vmid), replace(L, top=depth, vp_top=vmid)]
            else:
                out += [replace(L, bot=depth), replace(L, top=depth)]
        else:
            out.append(L)
    return out


def _pressure_fn(layers: list[Layer]) -> Callable[[np.ndarray], np.ndarray]:
    tops = np.array([L.top for L in layers])
    bots = np.array([L.bot for L in layers])
    rhos = np.array([L.rho for L in layers])
    start = min(0.0, float(tops.min())) if len(tops) else 0.0

    def P(z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, float)[..., None]
        overlap = np.clip(np.minimum(z, bots) - np.maximum(tops, start), 0.0, None)
        return np.maximum((overlap * rhos).sum(axis=-1), 0.0) * G_GPA_PER_GCC_KM
    return P


def _render(layers: list[Layer], dz: float) -> pd.DataFrame:
    P = _pressure_fn(layers)
    rows = []
    for L in layers:
        if L.bot <= L.top:
            continue
        if L.vp_fn is None:
            zs = np.array([L.top, L.bot])
        else:
            fine = np.arange(math.floor(L.top / dz + 1) * dz, min(L.bot, 60.0), dz)
            coarse = np.arange(max(60.0, math.floor(L.top / 5.0 + 1) * 5.0), L.bot, 5.0)
            zs = np.unique(np.r_[L.top, fine, coarse, L.bot])
            zs = zs[(zs >= L.top) & (zs <= L.bot)]
        vp = L.vp(zs, P(zs))
        vs = vp / L.vpvs if L.vpvs else np.full_like(vp, np.nan)
        for z, a, b in zip(zs, vp, vs):
            rows.append((float(z), float(a), float(b), L.name, float(L.sigma)))
    return pd.DataFrame(rows, columns=PROFILE_COLUMNS)


def _segments(df: pd.DataFrame) -> list[tuple[int, int]]:
    z = df["depth_km"].values
    lab = df["layer"].values
    cuts = [0] + [i for i in range(1, len(z)) if z[i] == z[i - 1] or lab[i] != lab[i - 1]] + [len(z)]
    return [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]


def sample_profile(df: pd.DataFrame, depths: Any) -> dict[str, np.ndarray]:
    """Profile values at depths (km bsl). At an interface the lower layer wins; above the profile
    top (air over land) values are NaN; below its bottom the last values hold."""
    depths = np.asarray(depths, float)
    out = {k: np.full(depths.shape, np.nan) for k in ("vp", "vs", "sigma_vp")}
    out["layer"] = np.full(depths.shape, None, dtype=object)
    segs = _segments(df)
    z = df["depth_km"].values
    for j, (a, b) in enumerate(segs):
        top, bot = z[a], z[b - 1]
        last = j == len(segs) - 1
        m = (depths >= top) & ((depths < bot) | (last & (depths >= bot)))
        if not m.any():
            continue
        zz = np.minimum(depths[m], bot)
        for k in ("vp", "vs", "sigma_vp"):
            out[k][m] = np.interp(zz, z[a:b], df[k].values[a:b])
        out["layer"][m] = df["layer"].values[a]
    return out


# ------------------------------------------------------------------------------ builders
def _interp_age(table: list[list[float]], age: float) -> float:
    t = np.asarray(table, float)
    return float(np.interp(age, t[:, 0], t[:, 1]))


def _water(reg, surface: float) -> list[Layer]:
    if surface <= 0:
        return []
    w = reg["water"]
    return [Layer("water", 0.0, surface, w["vp"], w["vp"], None, w["sigma_vp"], reg["densities_g_cc"]["water"])]


def _oceanic_layers(reg, pr, age, surface, H, sed, thermal, age2=None, two_sided="mean_geotherm",
                    water=True, top=None, max_depth=150.0, mantle_vpvs=None, mantle_sigma=None,
                    mantle_T_fixed=None) -> list[Layer]:
    rho = reg["densities_g_cc"]
    vr = pr["vpvs"]
    sg = pr["sigma_vp"]
    layers = _water(reg, surface) if water else []
    z0 = surface if top is None else top
    if sed > 0:
        sv = pr["sediment_vp"]
        layers.append(Layer("sediment", z0, z0 + sed, sv[0], sv[1], vr["sediment"], sg["sediment"], 2.0))
    ct = z0 + sed
    scale = min(1.0, H / pr["defaults"]["crust_thickness_km"])
    h2 = pr["layer2_thickness_km"] * scale
    h2a = pr["layer2a_thickness_km"] * scale
    eff_age = age if age2 is None else 0.5 * (age + age2)
    v2 = _interp_age(pr["layer2_top_vp_by_age"], eff_age)
    v3 = _interp_age(pr["layer3_top_vp_by_age"], eff_age)
    v2a = v2 + pr["layer2a_fraction_of_increase"] * (v3 - v2)
    v3b = max(pr["layer3_bottom_vp"], v3)
    layers += [Layer("2A", ct, ct + h2a, v2, v2a, vr["crust"], sg["2A"], rho["crust"]),
               Layer("2B", ct + h2a, ct + h2, v2a, v3, vr["crust"], sg["2B"], rho["crust"]),
               Layer("3", ct + h2, ct + H, v3, v3b, vr["crust"], sg["3"], rho["crust"])]
    plate_top = z0

    def vp_fn(z, P):
        zb = z - plate_top
        if mantle_T_fixed is not None:
            T = np.full_like(z, mantle_T_fixed)
        elif age2 is not None and two_sided == "mean_geotherm":
            T = 0.5 * (plate_temperature(zb, age, thermal) + plate_temperature(zb, age2, thermal))
        else:
            T = plate_temperature(zb, eff_age, thermal)
        return mantle_vp(T, P, reg)
    layers.append(Layer("mantle", ct + H, max(max_depth, ct + H + 1.0), vpvs=mantle_vpvs or vr["mantle"],
                        sigma=mantle_sigma if mantle_sigma is not None else sg["mantle"], rho=rho["mantle"], vp_fn=vp_fn))
    return layers


def _stack_layers(reg, layer_defs, surface, H, max_depth, mantle) -> list[Layer]:
    """Crustal layers given as fractions of H from the solid surface, then a mantle layer."""
    rho = reg["densities_g_cc"]
    layers = _water(reg, surface)
    fr = np.array([d["frac"] for d in layer_defs], float)
    fr = fr / fr.sum()
    z = surface
    for d, f in zip(layer_defs, fr):
        layers.append(Layer(d["name"], z, z + f * H, d["vp_top"], d["vp_bot"], d["vpvs"], d["sigma"], rho["crust"]))
        z += f * H
    vpvs, sigma, fixed, T = mantle["vpvs"], mantle["sigma"], mantle.get("vp_fixed"), mantle.get("T_c")
    thermal, age, plate_top = mantle.get("thermal"), mantle.get("age"), surface
    if fixed is not None:
        fn = lambda zz, P: np.full_like(zz, float(fixed))  # noqa: E731
    elif T is not None:
        fn = lambda zz, P: mantle_vp(np.full_like(zz, float(T)), P, reg)  # noqa: E731
    else:
        fn = lambda zz, P: mantle_vp(plate_temperature(zz - plate_top, age, thermal), P, reg)  # noqa: E731
    layers.append(Layer("mantle", z, max(max_depth, z + 1.0), vpvs=vpvs, sigma=sigma, rho=rho["mantle"], vp_fn=fn))
    return layers


@functools.lru_cache(maxsize=4)
def _crust1_arrays(path: str) -> dict[str, np.ndarray]:
    """CRUST1.0 (Laske et al. 2013) crust1.vp / crust1.vs / crust1.bnds from a folder or a tar(.gz),
    read in memory: 64800 rows (lat 89.5 to -89.5, lon -179.5 to 179.5), 9 layers each."""
    want = {"crust1.vp": "vp", "crust1.vs": "vs", "crust1.bnds": "bnds"}
    out = {}
    p = Path(path)
    if p.is_dir():
        for fn, k in want.items():
            out[k] = np.loadtxt(p / fn)
    else:
        with tarfile.open(p) as tf:
            for m in tf.getmembers():
                k = want.get(Path(m.name).name)
                if k:
                    out[k] = np.loadtxt(tf.extractfile(m))
    if set(out) != {"vp", "vs", "bnds"} or any(a.shape != (64800, 9) for a in out.values()):
        raise ValueError(f"{path}: CRUST1.0 files crust1.vp, crust1.vs, crust1.bnds (64800 x 9) not found")
    return out


def _crust1_layers(reg, pr, path, lat, lon, max_depth) -> list[Layer]:
    arr = _crust1_arrays(str(path))
    i = int(min(max(math.floor(90.0 - lat), 0), 179))
    j = int(min(max(math.floor(((lon + 180.0) % 360.0)), 0), 359))
    k = i * 360 + j
    names = ["water", "ice", "sediment_upper", "sediment_middle", "sediment_lower", "upper", "middle", "lower", "mantle"]
    bnds = -arr["bnds"][k]           # tops, km below sea level
    vp, vs = arr["vp"][k], arr["vs"][k]
    s = pr["crust1_sigma"]
    rho = reg["densities_g_cc"]
    layers = []
    for n in range(8):
        top, bot = bnds[n], bnds[n + 1]
        if bot - top <= 1e-6:
            continue
        fluid = vs[n] <= 0
        sig = reg["water"]["sigma_vp"] if n == 0 else (s["sediment"] if "sediment" in names[n] or n == 1 else s["crust"])
        layers.append(Layer(names[n], top, bot, vp[n], vp[n], None if fluid else vp[n] / vs[n], sig,
                            rho["water"] if n == 0 else rho["crust"]))
    mv = float(vp[8])
    layers.append(Layer("mantle", bnds[8], max(max_depth, bnds[8] + 1.0), mv, mv, mv / vs[8], s["mantle"], rho["mantle"]))
    return layers


def _apply_layer_overrides(layers: list[Layer], ov: dict[str, Any]) -> list[Layer]:
    for name, kv in (ov or {}).items():
        hit = False
        for i, L in enumerate(layers):
            if L.name == name:
                hit = True
                upd = {k: float(v) for k, v in kv.items() if k in ("vp_top", "vp_bot", "vpvs", "sigma") and k not in DOC_KEYS}
                layers[i] = replace(L, **upd)
        if not hit:
            raise ValueError(f"layer override {name!r}: no such layer ({sorted({L.name for L in layers})})")
    return layers


def _apply_shallow_vpvs(layers: list[Layer], rule: dict[str, Any]) -> list[Layer]:
    """Vs = min(Vs, Vp / vpvs) within thickness_km below the solid surface, offshore only
    (e.g. Cascadia D-B073: vpvs 2.1, thickness 2.5 km)."""
    solid = next((L for L in layers if L.name != "water"), None)
    if solid is None or not any(L.name == "water" for L in layers):
        return layers
    lim = solid.top + float(rule["thickness_km"])
    layers = _split(layers, lim)
    return [replace(L, vpvs=max(L.vpvs, float(rule["vpvs"]))) if (L.vpvs and L.name != "water" and L.bot <= lim + 1e-9) else L
            for L in layers]


def _build(unit_type, reg, age, surface, H, ov) -> tuple[list[Layer], dict[str, Any]]:
    """Layer stack and metadata for one unit type (overrides already validated)."""
    max_depth = float(ov.get("max_depth_km", 150.0))
    meta: dict[str, Any] = {"unit_type": unit_type, "variant": ov.get("variant")}
    if unit_type == "other":
        if not ov.get("as_type"):
            raise ValueError("unit type 'other' has no generic prior: give overrides as_type=<unit type>")
        inner = {k: v for k, v in ov.items() if k != "as_type"}
        layers, m = _build(ov["as_type"], reg, age, surface, H, inner)
        m["as_type"] = ov["as_type"]
        return layers, m
    if unit_type not in reg["priors"]:
        raise ValueError(f"unknown unit type {unit_type!r}; known: {sorted(reg['priors'])}")
    pr = reg["priors"][unit_type]
    d = pr.get("defaults", {})
    meta["prior_id"] = pr["id"]
    srcs = list(pr["sources"])

    if unit_type in ("oceanic_plate", "transform", "ridge_axis"):
        age = float(d.get("age_myr", 0.0) if age is None else age)
        thermal = reg["thermal_models"][ov.get("thermal_model", d.get("thermal_model", "GDH1"))]
        if surface is None:
            surface = seafloor_depth_km(age, reg)
        H = float(H if H is not None else d["crust_thickness_km"])
        base = reg["priors"]["oceanic_plate"]
        age2, mode = None, None
        if unit_type == "transform":
            age2 = ov.get("age_other_side_myr", age)
            age2 = float(age if age2 is None else age2)
            mode = ov.get("two_sided", d.get("two_sided", "mean_geotherm"))
            if mode not in ("mean_geotherm", "mean_age"):
                raise ValueError(f"two_sided must be mean_geotherm or mean_age, got {mode!r}")
        msig = ov.get("mantle_sigma")
        if unit_type == "transform" and msig is None:
            msig = base["sigma_vp"]["mantle"] + pr.get("extra_sigma_mantle", 0.0)
        layers = _oceanic_layers(reg, base, age, surface, H, float(ov.get("sediment_km", d.get("sediment_km", 0.0)) or 0.0),
                                 thermal, age2=age2, two_sided=mode or "mean_geotherm", max_depth=max_depth,
                                 mantle_vpvs=ov.get("mantle_vpvs"), mantle_sigma=msig,
                                 mantle_T_fixed=thermal["Tm_c"] if unit_type == "ridge_axis" else None)
        if unit_type == "ridge_axis":
            lvv_top = surface + float(pr["axial_lvv_top_bsf_km"])
            layers = _split(layers, lvv_top)
            layers = [replace(L, dvp=pr["axial_lvv_dvp_kms"]) if L.name in ("2A", "2B", "3") and L.top >= lvv_top - 1e-9 else L
                      for L in layers]
            layers = [replace(L, sigma=pr["sigma_vp"].get(L.name, L.sigma)) if L.name != "water" else L for L in layers]
            if ov.get("mantle_sigma") is not None:
                layers = [replace(L, sigma=float(ov["mantle_sigma"])) if L.name == "mantle" else L for L in layers]
        meta.update(age_myr=age, age_other_side_myr=age2, two_sided=mode, surface_depth_km=surface,
                    crust_thickness_km=H, thermal_model=ov.get("thermal_model", d.get("thermal_model", "GDH1")))
        if unit_type != "oceanic_plate":
            srcs = list(dict.fromkeys(srcs + base["sources"]))

    elif unit_type == "plateau":
        var = pr.get("variants", {}).get(ov["variant"]) if ov.get("variant") else {}
        if ov.get("variant") and not var:
            raise ValueError(f"plateau variant {ov['variant']!r} not in the registry")
        age = float(d["age_myr"] if age is None else age)
        surface = float(seafloor_depth_km(age, reg) if surface is None else surface)
        H = float(H if H is not None else var.get("crust_thickness_km", d["crust_thickness_km"]))
        defs = copy.deepcopy(pr["layers"])
        if "lower_bottom_vp" in var:
            defs[-1]["vp_bot"] = var["lower_bottom_vp"]
        thermal = reg["thermal_models"][ov.get("thermal_model", d.get("thermal_model", "GDH1"))]
        layers = _stack_layers(reg, defs, surface, H, max_depth,
                               {"vpvs": ov.get("mantle_vpvs", pr["mantle_vpvs"]),
                                "sigma": ov.get("mantle_sigma", var.get("mantle_sigma", pr["mantle_sigma"])),
                                "vp_fixed": var.get("mantle_vp_fixed"), "thermal": thermal, "age": age})
        srcs = list(dict.fromkeys(srcs + var.get("sources", [])))
        meta.update(age_myr=age, surface_depth_km=surface, crust_thickness_km=H)

    elif unit_type == "continental_crust":
        surface = float(0.0 if surface is None else surface)
        if ov.get("crust1_path"):
            if ov.get("lat") is None or ov.get("lon") is None:
                raise ValueError("CRUST1.0 profile needs overrides lat and lon")
            from .site import need_path
            layers = _crust1_layers(reg, pr, need_path(ov["crust1_path"], "prior_overrides.crust1_path"),
                                    float(ov["lat"]), float(ov["lon"]), max_depth)
            meta.update(crust1=str(ov["crust1_path"]), lat=float(ov["lat"]), lon=float(ov["lon"]),
                        crust_thickness_km=None, surface_depth_km=layers[0].top)
            srcs = ["laske2013"]
        else:
            H = float(H if H is not None else d["crust_thickness_km"])
            layers = _stack_layers(reg, pr["layers"], surface, H, max_depth,
                                   {"vpvs": ov.get("mantle_vpvs", pr["mantle_vpvs"]),
                                    "sigma": ov.get("mantle_sigma", pr["mantle_sigma"]), "vp_fixed": pr["mantle_vp_fixed"]})
            meta.update(surface_depth_km=surface, crust_thickness_km=H)

    elif unit_type == "forearc":
        surface = float(0.0 if surface is None else surface)
        H = float(H if H is not None else d["crust_thickness_km"])
        layers = _stack_layers(reg, pr["layers"], surface, H, max_depth,
                               {"vpvs": ov.get("mantle_vpvs", pr["mantle_vpvs"]),
                                "sigma": ov.get("mantle_sigma", pr["mantle_sigma"]), "vp_fixed": pr["mantle_vp_fixed"]})
        meta.update(surface_depth_km=surface, crust_thickness_km=H)

    elif unit_type == "volcanic_arc":
        surface = float(0.0 if surface is None else surface)
        var = pr.get("variants", {}).get(ov["variant"]) if ov.get("variant") else {}
        if ov.get("variant") and not var:
            raise ValueError(f"volcanic_arc variant {ov['variant']!r} not in the registry")
        defs = reg["priors"][var["layers_from"]]["layers"] if var.get("layers_from") else pr["layers"]
        H = float(H if H is not None else var.get("crust_thickness_km", d["crust_thickness_km"]))
        T = float(ov.get("mantle_T_c", d["mantle_T_c"]))
        layers = _stack_layers(reg, defs, surface, H, max_depth,
                               {"vpvs": ov.get("mantle_vpvs", pr["mantle_vpvs"]),
                                "sigma": ov.get("mantle_sigma", pr["mantle_sigma"]), "T_c": T})
        srcs = list(dict.fromkeys(srcs + var.get("sources", [])))
        meta.update(surface_depth_km=surface, crust_thickness_km=H, mantle_T_c=T)

    elif unit_type == "slab":
        if ov.get("slab_top_km") is None:
            raise ValueError("slab prior needs overrides slab_top_km (slab-top depth, km below sea level)")
        st = float(ov["slab_top_km"])
        age = float(d["age_myr"] if age is None else age)
        up_type = ov.get("upper_unit_type", d["upper_unit_type"])
        if up_type == "slab":
            raise ValueError("upper_unit_type cannot be slab")
        up_ov = dict(ov.get("upper_overrides") or {})
        up_ov.setdefault("max_depth_km", max_depth)
        up_layers, up_meta = _build(up_type, reg, None, surface, ov.get("upper_crust_thickness_km"), _check_overrides(up_ov))
        upper = []
        for L in up_layers:
            if L.top >= st:
                break
            if L.name == "mantle":
                L = replace(L, name="mantle_wedge")
            upper.append(replace(L, bot=min(L.bot, st)))
        base = reg["priors"]["oceanic_plate"]
        thermal = reg["thermal_models"][ov.get("thermal_model", base["defaults"]["thermal_model"])]
        Hs = float(ov.get("slab_crust_thickness_km", base["defaults"]["crust_thickness_km"]))
        slab = _oceanic_layers(reg, base, age, st, Hs, 0.0, thermal, water=False, top=st, max_depth=max_depth,
                               mantle_vpvs=ov.get("mantle_vpvs"), mantle_sigma=ov.get("mantle_sigma"))
        rule = {k: v for k, v in (pr.get("subducted_crust") or {}).items() if k not in DOC_KEYS}
        if rule.get("model", "oceanic_layers") == "layer3_velocities":
            L3 = next(L for L in slab if L.name == "3")
            slab = [Layer("crust", st, st + Hs, L3.vp_top, L3.vp_bot, L3.vpvs,
                          float(rule.get("sigma_vp", L3.sigma)), L3.rho)] + [L for L in slab if L.name == "mantle"]
        elif rule.get("model", "oceanic_layers") != "oceanic_layers":
            raise ValueError(f"slab subducted_crust.model {rule.get('model')!r}: use layer3_velocities or oceanic_layers")
        slab = [replace(L, name=f"slab_{L.name}") for L in slab]
        layers = upper + slab
        srcs = list(dict.fromkeys(srcs + base["sources"] + reg["priors"][up_meta.get("as_type", up_type)]["sources"]))
        meta.update(age_myr=age, slab_top_km=st, upper_unit_type=up_type, upper_prior_id=up_meta.get("prior_id"),
                    surface_depth_km=up_meta.get("surface_depth_km"), crust_thickness_km=Hs)
        meta["prior_id"] = f"{pr['id']}+{up_meta.get('prior_id')}"
    else:  # pragma: no cover - guarded above
        raise ValueError(unit_type)

    if ov.get("layers"):
        layers = _apply_layer_overrides(layers, ov["layers"])
    if unit_type in ("oceanic_plate", "transform", "ridge_axis", "plateau", "continental_crust", "forearc", "volcanic_arc"):
        for k in ("mantle_vpvs", "mantle_sigma"):
            if ov.get(k) is not None:
                attr = "vpvs" if k == "mantle_vpvs" else "sigma"
                layers = [replace(L, **{attr: float(ov[k])}) if L.name == "mantle" else L for L in layers]
    if ov.get("shallow_vpvs_min"):
        layers = _apply_shallow_vpvs(layers, ov["shallow_vpvs_min"])
    meta["source_keys"] = srcs
    return layers, meta


def _check_overrides(ov: dict[str, Any] | None) -> dict[str, Any]:
    ov = dict(ov or {})
    bad = [k for k in ov if k not in ALLOWED_OVERRIDES and k not in DOC_KEYS]
    if bad:
        raise ValueError(f"unknown prior overrides {bad}; allowed: {sorted(ALLOWED_OVERRIDES)}")
    return {k: v for k, v in ov.items() if k not in DOC_KEYS}


def reference_profile(unit_type: str, age_myr: float | None = None, water_depth_km: float | None = None,
                      crust_thickness_km: float | None = None, overrides: dict | None = None) -> pd.DataFrame:
    """Reference 1-D profile for a tectonic-unit type.

    Returns a DataFrame with columns depth_km (below sea level, positive down), vp, vs (km/s; NaN in
    water), layer, sigma_vp. Each layer is given by its top and bottom rows (two rows share the
    depth of an interface; use sample_profile to read values at depths); mantle layers are sampled
    every dz_km to 60 km and every 5 km below. df.attrs holds prior_id, params, sources and dois.

    water_depth_km is the depth of the solid surface below sea level (negative on land). If None:
    oceanic types use the GDH1 depth for the age; land types start at sea level.
    """
    ov = _check_overrides(overrides)
    reg = load_registry(ov.pop("registry", None))
    if unit_type not in UNIT_TYPES:
        raise ValueError(f"unknown unit type {unit_type!r}; known: {UNIT_TYPES}")
    surface = None if water_depth_km is None else float(water_depth_km)
    layers, meta = _build(unit_type, reg, age_myr, surface, crust_thickness_km, ov)
    df = _render(layers, float(ov.get("dz_km", 1.0)))
    srcs = _sources(reg, meta.pop("source_keys"))
    df.attrs.update({
        "prior_id": meta.get("prior_id"), "unit_type": unit_type, "registry_version": reg["version"],
        "params": {k: v for k, v in meta.items() if k != "prior_id"},
        "sources": srcs, "dois": sorted({s["doi"] for s in srcs if s["doi"]}),
        "unverified_sources": [s["key"] for s in srcs if not s["verified"]],
    })
    return df


def moho_depth(df: pd.DataFrame) -> float:
    """Depth (km bsl) of the top of the first mantle or mantle_wedge layer (for a slab profile: the upper plate Moho)."""
    m = df[df["layer"].isin(["mantle", "mantle_wedge"])]
    return float(m["depth_km"].iloc[0]) if len(m) else float("nan")


# ------------------------------------------------------------------------------ imputation
def _runs(idx: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous runs [a, b] of sorted integer indices."""
    if idx.size == 0:
        return []
    br = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[br + 1]]
    ends = np.r_[idx[br], idx[-1]]
    return list(zip(starts.tolist(), ends.tolist()))


def _unresolved(ds, name_res, name_start, vals, vel, thr, dims, start_ds=None, start_name=None):
    """(unresolved mask, list of tests used)."""
    shape = vals.shape
    m = np.zeros(shape, dtype=bool)
    tests = []
    if name_res and name_res in ds:
        r = ds[name_res].transpose(*dims).values.astype(float)
        sense = vel.get("resolution_sense", "higher_is_better")
        if sense == "cell_size":
            uv = vel.get("unresolved_value", 0)
            mr = ~np.isfinite(r)
            if uv is not None:
                mr |= r == float(uv)
            if thr is not None:
                mr |= r > float(thr)
            tests.append(f"{name_res}: cell size == {uv}" + (f" or > {thr}" if thr is not None else "") + " -> unresolved")
        else:
            if thr is None:
                raise ValueError("resolution_sense higher_is_better needs a resolution threshold (config or --resolution-threshold)")
            mr = ~np.isfinite(r) | (r < float(thr))
            tests.append(f"{name_res} < {thr} -> unresolved")
        m |= mr
    start = None
    if name_start and name_start in ds:
        start = ds[name_start].transpose(*dims).values.astype(float)
        src = f"{name_start} (in the model file)"
    elif start_ds is not None and start_name and start_name in start_ds:
        start = start_ds[start_name].transpose(*dims).values.astype(float)
        src = f"{start_name} (start-model file)"
    if start is not None:
        tol = float(vel.get("equals_start_tol", 1e-4))
        with np.errstate(invalid="ignore"):
            m |= np.isfinite(vals) & np.isfinite(start) & (np.abs(vals.astype(float) - start) <= tol)
        tests.append(f"|value - {src}| <= {tol} km/s -> unresolved (equals start)")
    if not tests:
        raise ValueError("cannot tell unresolved nodes: no resolution variable and no start model")
    return m, tests


def impute_model(config, model_path, out_path, resolution_threshold=None, ledger_path=None,
                 run_dir: str | None = None) -> dict[str, Any]:
    """Fill unresolved (or equal-to-start, or missing) rock nodes of a velocity model from the prior
    of each column's tectonic unit. Writes out_path (NetCDF) with the filled Vp/Vs, `imputed`
    (int8: bit 1 Vp, bit 2 Vs), `imputed_sigma_vp`, `imputation_unit`, attributes naming the prior
    ids and DOIs, and the imputation ledger (DESIGN.md 3.6). Resolved nodes are never changed."""
    import xarray as xr
    from . import region as R

    cfg = config if isinstance(config, dict) else R.load_config(config)
    vel = cfg.get("velocity") or {}
    vmap = {**DEFAULT_VMAP, **(vel.get("variable_map") or {})}
    model_path, out_path = Path(model_path), Path(out_path)
    ledger_path = Path(ledger_path) if ledger_path else out_path.parent / "imputation_ledger.csv"
    run_dir = run_dir or str(out_path.resolve().parent)
    thr = resolution_threshold if resolution_threshold is not None else vel.get("resolution_threshold")
    created = now_iso()

    with xr.open_dataset(model_path) as src:
        ds = src.load()
    dname, latn, lonn = vmap["depth"], vmap["latitude"], vmap["longitude"]
    dims = (dname, latn, lonn)
    vpn = vmap["Vp"]
    vsn = vmap["Vs"] if vmap.get("Vs") in ds else None
    if vpn not in ds:
        raise KeyError(f"{model_path}: no Vp variable {vpn!r}")
    depth = ds[dname].values.astype(float)
    lat = ds[latn].values.astype(float)
    lon = ds[lonn].values.astype(float)
    nz, ny, nx = depth.size, lat.size, lon.size

    start_ds = None
    sm = vel.get("start_model") or {}
    smap = {**vmap, **(sm.get("variable_map") or {})}
    from .site import need_path
    if sm.get("path"):   # an unset site variable or a placeholder stops here, never a silent skip
        need_path(sm["path"], "velocity.start_model.path")
    if sm.get("path") and Path(sm["path"]).exists() and Path(sm["path"]).resolve() != model_path.resolve():
        with xr.open_dataset(sm["path"]) as s2:
            start_ds = s2.load()
        for c in dims:
            if c not in start_ds or not np.allclose(start_ds[c].values, ds[c].values):
                raise ValueError(f"start model {sm['path']} is not on the model grid ({c}); regrid it first")

    quantities = [("Vp", vpn, vmap.get("resolution_p"), vmap.get("Vp_start"), smap.get("Vp") if start_ds is not None else None, 1)]
    if vsn:
        res_s = vmap.get("resolution_s") if vmap.get("resolution_s") in ds else vmap.get("resolution_p")
        quantities.append(("Vs", vsn, res_s, vmap.get("Vs_start"), smap.get("Vs") if start_ds is not None else None, 2))

    # solid surface per column (km below sea level)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    surf_src = None
    surface = None
    sname = vmap.get("surface_elevation")
    if sname and sname in ds:
        elev = ds[sname].transpose(latn, lonn).values.astype(float)
        if str(ds[sname].attrs.get("units", "km")).lower() in ("m", "meter", "meters", "metre", "metres"):
            elev = elev / 1000.0
        surface, surf_src = -elev, f"model variable {sname}"
    else:
        elev = R.surface_elevation_km(cfg, LAT, LON)
        if elev is not None:
            surface, surf_src = -elev.reshape(ny, nx), f"surfaces.topography {cfg['surfaces']['topography']['path']}"

    ages = None
    ag = cfg.get("age_grid") or {}
    if ag.get("path"):
        need_path(ag["path"], "age_grid.path")
    if ag.get("path") and Path(ag["path"]).exists():
        ages = R.sample_grid(ag, LAT, LON).reshape(ny, nx)

    units = R.compile_units(cfg)
    unit_by_id = {u.id: u for u in units}
    ids, types, uinfo = R.assign_units(cfg, LAT.ravel(), LON.ravel(), units=units)
    ids = ids.reshape(ny, nx)
    slab_units = [u for u in units if u.kind == "slab_model"]
    slab_top = R.slab_top_depth(cfg, LAT, LON) if slab_units else None
    slab_top = None if slab_top is None else slab_top.reshape(ny, nx)

    profiles: dict[tuple, pd.DataFrame] = {}

    def column_prior(j: int, i: int) -> tuple[pd.DataFrame | None, str]:
        uid = ids[j, i]
        u = unit_by_id.get(uid)
        if u is None:
            return None, "unassigned"
        ucfg = u.cfg
        utype = u.type
        ov = R.unit_overrides(cfg, ucfg)
        w = None if surface is None or not np.isfinite(surface[j, i]) else round(float(surface[j, i]), 2)
        age = ucfg.get("age_myr")
        if utype in ("oceanic_plate", "ridge_axis", "plateau") and ages is not None and np.isfinite(ages[j, i]):
            age = float(ages[j, i])
        if utype == "transform" and ucfg.get("age_other_side_myr") is not None:
            ov.setdefault("age_other_side_myr", ucfg["age_other_side_myr"])
        eff_type, st = utype, None
        if slab_top is not None and utype in SLAB_UPPER_TYPES and np.isfinite(slab_top[j, i]):
            su = slab_units[0]
            if slab_top[j, i] >= su.min_slab_depth_km:
                st = round(float(slab_top[j, i]), 1)
                upper_ov = ov
                ov = R.unit_overrides(cfg, su.cfg)
                ov.update(slab_top_km=st, upper_unit_type=utype if utype != "other" else upper_ov.get("as_type", "forearc"),
                          upper_overrides=upper_ov, upper_crust_thickness_km=ucfg.get("crust_thickness_km"))
                age, eff_type = su.cfg.get("age_myr"), "slab"
        key = (uid, eff_type, None if age is None else round(float(age), 1), w, st)
        if key not in profiles:
            profiles[key] = reference_profile(eff_type, age_myr=None if age is None else round(float(age), 1),
                                              water_depth_km=w,
                                              crust_thickness_km=None if eff_type == "slab" else ucfg.get("crust_thickness_km"),
                                              overrides=ov)
        return profiles[key], uid

    flags = np.zeros((nz, ny, nx), dtype=np.int8)
    sig_out = np.full((nz, ny, nx), np.nan, dtype=np.float32)
    new_vals, orig_vals, filled_masks = {}, {}, {}
    ledger: list[dict[str, Any]] = []
    counts: dict[str, Any] = {"nodes": int(nz * ny * nx)}
    rules: dict[str, list[str]] = {}
    prior_ids, dois = set(), set()
    unverified = set()
    below = np.ones((nz, ny, nx), dtype=bool) if surface is None else (depth[:, None, None] >= surface[None, :, :])

    for qname, var, res_name, start_name, start_file_name, bit in quantities:
        perm = [ds[var].dims.index(d) for d in dims]
        orig = np.transpose(ds[var].values, perm)
        vals = orig.copy()
        unres, tests = _unresolved(ds, res_name, start_name, orig, vel, thr, dims, start_ds, start_file_name)
        missing = ~np.isfinite(orig.astype(float))
        cand = (unres | missing) & below
        filled = np.zeros_like(cand)
        no_prior = 0
        for j, i in zip(*np.nonzero(cand.any(axis=0))):
            prof, uid = column_prior(int(j), int(i))
            kz = np.flatnonzero(cand[:, j, i])
            if prof is None:
                no_prior += kz.size
                continue
            s = sample_profile(prof, depth[kz])
            if qname == "Vs":   # sigma of Vs from sigma_vp at the layer's Vp/Vs
                v = s["vs"]
                with np.errstate(invalid="ignore", divide="ignore"):
                    sgq = s["sigma_vp"] * s["vs"] / s["vp"]
            else:
                v, sgq = s["vp"], s["sigma_vp"]
            ok = np.isfinite(v)
            no_prior += int((~ok).sum())
            kz, v, sgq = kz[ok], v[ok], sgq[ok]
            if kz.size == 0:
                continue
            vals[kz, j, i] = v.astype(orig.dtype)
            filled[kz, j, i] = True
            if qname == "Vp":
                sig_out[kz, j, i] = sgq
            pid = prof.attrs["prior_id"]
            prior_ids.add(pid)
            dois.update(prof.attrs["dois"])
            unverified.update(prof.attrs["unverified_sources"])
            src = "; ".join(prof.attrs["dois"])
            reasons = np.where(missing[kz, j, i], "missing", "unresolved")
            for reason in ("unresolved", "missing"):
                sel = kz[reasons == reason]
                ssel = sgq[reasons == reason]
                for a, b in _runs(sel):
                    blk = (sel >= a) & (sel <= b)
                    vv = vals[sel[blk], j, i].astype(float)
                    ss = ssel[blk].astype(float)
                    ledger.append({
                        "quantity": qname,
                        "location": f"lat={lat[j]:.4f};lon={lon[i]:.4f};depth_km={depth[a]:g}..{depth[b]:g};n_nodes={int(blk.sum())};unit={uid}",
                        "method": f"reference_profile({prof.attrs['unit_type']}) sampled at node depths; value = block mean (seismo_agents.priors {__version__})",
                        "prior_id": pid, "prior_source": src, "value": round(float(np.mean(vv)), 4),
                        "prior_sigma": round(float(np.nanmean(ss)), 4),
                        "reason": reason, "created_at": created, "run_dir": run_dir})
        keep = ~filled
        assert vals[keep].tobytes() == orig[keep].tobytes(), "resolved nodes changed"   # never change resolved nodes
        flags[filled] |= np.int8(bit)
        new_vals[var], orig_vals[var], filled_masks[var] = (vals, perm), orig, filled
        rules[qname] = tests
        counts[qname] = {"candidates": int(cand.sum()), "imputed": int(filled.sum()), "unresolved_or_start": int(unres.sum()),
                         "missing": int(missing.sum()), "skipped_above_surface": int(((unres | missing) & ~below).sum()),
                         "no_prior_value": int(no_prior)}

    out = ds.copy(deep=True)
    for var, (vals, perm) in new_vals.items():
        out[var].values = np.transpose(vals, np.argsort(perm))
    out["imputed"] = (dims, flags, {"long_name": "imputed node flag", "flag_masks": np.array([1, 2], dtype=np.int8),
                                    "flag_meanings": "vp_imputed vs_imputed",
                                    "source": "seismo_agents.priors.impute_model: prior of the column's tectonic unit"})
    out["imputed_sigma_vp"] = (dims, sig_out, {"long_name": "prior Vp standard deviation at imputed nodes", "units": "km/s"})
    uidx = {u.id: k for k, u in enumerate(units)}
    out["imputation_unit"] = ((latn, lonn), np.vectorize(lambda s: uidx.get(s, -1))(ids).astype(np.int16),
                              {"long_name": "tectonic unit index of the column", "unit_ids": json.dumps([u.id for u in units]),
                               "missing": "-1 unassigned"})
    out.attrs.update({
        "imputation_tool": f"seismo_agents.priors.impute_model {__version__}",
        "imputation_created_at": created,
        "imputation_region_id": str(cfg.get("region_id")),
        "imputation_config_sha256": str((cfg.get("_meta") or {}).get("sha256")),
        "imputation_source_model": str(model_path), "imputation_source_model_sha256": sha256(model_path),
        "imputation_rule": json.dumps(rules),
        "imputation_surface": str(surf_src), "imputation_age_grid": str(ag.get("path")) if ages is not None else "unit nominal ages",
        "imputation_prior_ids": ", ".join(sorted(prior_ids)),
        "imputation_prior_dois": "; ".join(sorted(dois)),
        "imputation_registry_version": load_registry()["version"],
        "imputation_counts": json.dumps(counts),
        "imputation_ledger": str(ledger_path),
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(out_path)
    # read back: resolved nodes byte-identical to the input
    with xr.open_dataset(out_path) as chk:
        for var, (vals, perm) in new_vals.items():
            back = np.transpose(chk[var].values, perm)
            keep = ~filled_masks[var]
            assert back[keep].tobytes() == orig_vals[var][keep].tobytes(), f"{var}: resolved nodes changed on write"
    pd.DataFrame(ledger, columns=LEDGER_COLUMNS).to_csv(ledger_path, index=False)
    return {"command": "impute-model", "status": "pass", "model": str(model_path), "out": str(out_path),
            "out_sha256": sha256(out_path), "ledger": str(ledger_path), "ledger_rows": len(ledger),
            "counts": counts, "rules": rules, "surface": surf_src, "prior_ids": sorted(prior_ids),
            "prior_dois": sorted(dois), "unverified_sources": sorted(unverified),
            "units": {k: v for k, v in uinfo["counts"].items()},
            "warnings": ([R.NOT_SIGNED] if not cfg.get("signed_off") else []), "generated_at": created}


# ------------------------------------------------------------------------------ CLI
def _list() -> dict[str, Any]:
    reg = load_registry()
    return {"registry": str(REGISTRY_PATH), "version": reg["version"],
            "priors": [{"unit_type": k, "id": v["id"], "description": v.get("description"),
                        "defaults": v.get("defaults"), "variants": sorted(v.get("variants", {})),
                        "values_check": v.get("values_check"),
                        "dois": [reg["sources"][s].get("doi") for s in v["sources"]]} for k, v in reg["priors"].items()],
            "sources": {k: {"doi": s.get("doi"), "verified": s.get("verified")} for k, s in reg["sources"].items()}}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m seismo_agents.priors", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="priors and sources in the registry")
    p = sub.add_parser("profile", help="reference 1-D profile of a unit type")
    p.add_argument("unit_type", choices=UNIT_TYPES)
    p.add_argument("--age", type=float)
    p.add_argument("--water", type=float, help="solid-surface depth below sea level (km; negative on land)")
    p.add_argument("--crust", type=float)
    p.add_argument("--variant")
    p.add_argument("--set", action="append", default=[], metavar="KEY=JSON", help="extra override, e.g. slab_top_km=40")
    p.add_argument("--csv", help="also write the profile to this CSV")
    p = sub.add_parser("impute-model", help="fill unresolved model nodes from unit priors")
    p.add_argument("config")
    p.add_argument("model")
    p.add_argument("out")
    p.add_argument("--resolution-threshold", type=float)
    p.add_argument("--ledger")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "list":
            emit(_list(), 0)
        elif a.cmd == "profile":
            ov = {}
            for kv in a.set:
                k, v = kv.split("=", 1)
                try:
                    ov[k] = json.loads(v)
                except json.JSONDecodeError:
                    ov[k] = v
            if a.variant:
                ov["variant"] = a.variant
            df = reference_profile(a.unit_type, a.age, a.water, a.crust, ov)
            if a.csv:
                df.to_csv(a.csv, index=False)
            emit({"command": "profile", "prior_id": df.attrs["prior_id"], "params": df.attrs["params"],
                  "moho_km": moho_depth(df), "dois": df.attrs["dois"], "unverified_sources": df.attrs["unverified_sources"],
                  "csv": a.csv, "profile": df.replace({np.nan: None}).to_dict(orient="records")}, 0)
        else:
            emit(impute_model(a.config, a.model, a.out, a.resolution_threshold, a.ledger), 0)
    except Exception as e:
        emit(CheckResult(f"PRIORS_{a.cmd.upper().replace('-', '_')}", "error", ["L046", "L066"], "major",
                         message=f"{type(e).__name__}: {e}"))


if __name__ == "__main__":
    main()
