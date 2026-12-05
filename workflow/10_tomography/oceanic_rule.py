"""Catalog v6.2 (D-B122; proposed D-B130-D-B133): oceanic crust and uppermost mantle where model v0.4.2 is unresolved
offshore. One rule, used by the model builder (b4_v62_model.py: node values of the v0.4.3 product) and by the
travel-time builder (b4_time_grids.build_field: the 1 km and 0.5 km cells of the NonLinLoc fields), so the product and
the grids carry the same structure.

Why (ridge-styles diagnosis, reports/scoping_ridge_styles.html; D-B122): offshore, v0.4.2 is its starting model
(CRESCENT Gen0 Vs converted to Vp with the crustal relation of Brocher 2005), which has no oceanic Moho: Gorda plate
Vp 7.1-7.3 km/s at 12-18 km below sea level. Events seen by one near OBS and far stations trade depth for that slow
mantle and sit 9-20 km too deep.

Rule. A product that carries the attribute `oceanic_rule` (JSON) and the plate file it names (sha256 checked) gets,
in every rock cell,
    v = (1 - w) v_model + w v_plate,   w = w_dom(x, y) * w_layer(x, y, z) * (1 - R(x, y, z))
* v_model: the product's own rock velocity (Vp_tomography / Vs_tomography, as before).
* v_plate: the oceanic column of the plate file at that column:
  - oceanic domain (code 1, west of the deformation front): seafloor (the D-B068 merged surface of the cell, or the
    product's surface_elevation at a node) -> sediment of thickness sed_km (Vp = vp_top + grad d, capped; Vs = Vp / gamma(d),
    the Cascadia Basin compaction curve of Zhu et al. 2020, floored) -> igneous crust from plate_top = seafloor + sed_km;
    with sediment.velocity = model (D-B155, 2026-12-05; v0.4.3 from then on) the sediment keeps the model's own values
    (w_layer 0 above plate_top, as the forearc wedge) and sed_km only sets the depth of the crust and Moho: v6.1's
    seafloor S station terms are ~0 whatever the sediment thickness, so v0.4.2 already carries the S delay the picks
    show and the curve would count ~1.9 s of it twice under thick sediment;
  - forearc domain (code 2, offshore east of the deformation front): plate_top = the slab top of McCrory et al. 2012;
    above it the model is kept (w_layer 0: the overriding wedge), below it the same igneous crust and mantle;
  - igneous crust of thickness crust_km below plate_top: Vp piecewise linear in depth below plate_top (layer 2A,
    layer 2B-C, layer 3; layer 3 takes up the crust_km left below layer 2), Vs = Vp / (Vp/Vs of the layer); in the
    forearc the subducted crust starts crust.forearc_skip_km down the layers (2.0 = layer 3 throughout: no porous
    layer 2 velocities at 10-40 km depth; the hydrated low-velocity layer at the slab top is not modelled), times the
    plate file's forearc_skip_w (0 at the front, 1 at forearc_skip_ramp_km east of it: no crust step at the front);
  - crust.top_blend (D-B155): the top h2a km below plate_top blend linearly from the model value above to the plate
    column (w_layer d / h2a), with full strength under >= h2a km of sediment or wedge and none on a bare seafloor,
    so a 0.5 km layer 2A (3.5-4.8 km/s) is not left as a slow sliver under v0.4.2's 5-6 km/s sediment-zone values;
  - mantle below plate_top + crust_km: Vp = vp + grad (d - crust_km), Vs = Vp / vpvs.
* w_layer: 1 down to lid_km below the Moho, then linear to 0 over taper_km (back to the model below the oceanic lid);
  in the forearc 0 above the slab top.
* w_dom: 1 in both domains, linear to 0 over coast_taper_km towards the coast (onshore columns 0), and south of the
  Mendocino transform only where the seafloor is deep (the Pacific plate, not the northern California margin):
  linear from 0 at south_sf_km[0] to 1 at south_sf_km[1] of seafloor depth.
* R: resolution weight, the trilinear interpolation over the product nodes of (resolution_<p|s> > 0) (v0.4.2's
  checkerboard mask, D-B018): 1 at a resolved node, 0 one node away from any, so the rule fades into resolved cells.
A point above the solid surface (water, air; station source patches) takes the plate value just below the seafloor
(the sediment top where sed_km > 0, the top of layer 2A where there is no sediment), i.e. the rock-continued
convention of the fields; the fluid mask of build_field then applies unchanged, and the D-B073 shallow-crust S rule
(Vs = min(Vs, Vp / 2.1) within 2.5 km of the seafloor offshore) acts after this rule.

Cells of the travel-time fields (blend_cell; proposed D-B135 amendment, 2026-12-05): the slowness of the blend averaged over the
part of the cell below the seafloor (sub-samples every b4.oceanic_cell_sub_km), and for a cell wholly above the
seafloor over the top cell height below it. Why: the sediment Vs of Zhu et al. 2020 rises from 0.18 km/s at the
seafloor to 0.43 km/s 0.2 km down. Sampled at the cell centre, a 1 km cell at a seafloor station held 0.18 km/s over
its whole height and the 0.5 km cell 0.49 km/s, so the two fields of the Richardson combination were different models:
T1 - T0.5 reached 2 s at 5 km from G05D.7D (negative S times after the combination) and T0.5 - T 1.95 s at G05B.7D,
against 0.03 / -0.005 s in v0.4.2. The cell average keeps the vertical time through the sediment the same at both
cell sizes. The product nodes (b4_v62_model.py) stay point values of the same rule.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

RULE_ATTR = "oceanic_rule"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


class Rule:
    """The rule of one product: parameters (JSON attribute) and the plate file's lattice fields."""

    def __init__(self, prm, plate_path, check=True):
        import xarray as xr
        self.prm = prm
        self.path = Path(plate_path)
        if check and sha256(self.path) != prm["plate_sha256"]:
            raise SystemExit(f"{self.path}: sha256 differs from the product's oceanic_rule.plate_sha256")
        p = xr.open_dataset(self.path)
        self.x = p.x.values.astype("f8")              # Lambert km, cell centres of the 1 km D-B005 lattice columns
        self.y = p.y.values.astype("f8")
        self.f = {k: p[k].values.astype("f8") for k in ("domain", "w_dom", "sed_km", "plate_top_slab_km", "crust_km")}
        if "forearc_skip_w" in p:                     # front transition of the forearc skip (plate files from D-B155 on)
            self.f["forearc_skip_w"] = p["forearc_skip_w"].values.astype("f8")
        p.close()

    @classmethod
    def from_dataset(cls, ds, store=None, check=True):
        """The product's rule, or None (every product up to v0.4.2)."""
        if RULE_ATTR not in ds.attrs:
            return None
        prm = json.loads(ds.attrs[RULE_ATTR])
        path = Path(prm["plate_file"])
        if not path.is_absolute():
            path = Path(store) / path if store else path
        return cls(prm, path, check)

    # ------------------------------------------------------------------ 2-D fields at columns
    # fields that belong to one domain: interpolated over the corners of that domain only (D-B155 front fix)
    DOMAIN_FIELDS = {"sed_km": 1, "plate_top_slab_km": 2}

    def columns(self, xk, yk):
        """bilinear plate fields at Lambert km points (domain: nearest; outside the lattice: no rule).

        sed_km (oceanic) and plate_top_slab_km (forearc, NaN on oceanic columns) are interpolated over the corners of
        their own domain only, with the bilinear weights renormalised. Plain bilinear weights mixed the forearc slab
        with NaN oceanic corners (the plate top then fell back to the seafloor in a strip one lattice column wide along
        the deformation front) and mixed the oceanic sediment with the forearc's zero. A point's own domain always has
        its nearest corner, so its own field is always defined."""
        fx = (np.asarray(xk, "f8") - self.x[0]) / (self.x[1] - self.x[0])
        fy = (np.asarray(yk, "f8") - self.y[0]) / (self.y[1] - self.y[0])
        out_ = (fx < 0) | (fy < 0) | (fx > len(self.x) - 1) | (fy > len(self.y) - 1)
        i = np.clip(np.floor(fx).astype(int), 0, len(self.x) - 2)
        j = np.clip(np.floor(fy).astype(int), 0, len(self.y) - 2)
        wx, wy = np.clip(fx - i, 0, 1), np.clip(fy - j, 0, 1)
        corners = [(di, dj, ax * ay) for di, ax in ((0, 1 - wx), (1, wx)) for dj, ay in ((0, 1 - wy), (1, wy))]
        dom_lat = self.f["domain"]
        res = {}
        for k, a in self.f.items():
            if k == "domain":
                ii = np.where(wx < 0.5, i, i + 1)
                jj = np.where(wy < 0.5, j, j + 1)
                res[k] = a[ii, jj]
                continue
            if k in self.DOMAIN_FIELDS:
                num, den = 0.0, 0.0
                for di, dj, w in corners:
                    c = a[i + di, j + dj]
                    ok = (dom_lat[i + di, j + dj] == self.DOMAIN_FIELDS[k]) & np.isfinite(c)
                    num = num + np.where(ok, w * np.where(ok, c, 0.0), 0.0)
                    den = den + np.where(ok, w, 0.0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    res[k] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
                continue
            v = 0.0
            for di, dj, w in corners:
                v = v + w * a[i + di, j + dj]
            res[k] = v
        res["w_dom"] = np.where(out_, 0.0, res["w_dom"])
        res["domain"] = np.where(out_, 0, res["domain"])
        return res

    # ------------------------------------------------------------------ 1-D column
    def crust_vp(self, d, crust_km):
        """Vp of the igneous crust at depth d (km) below plate_top for crust thickness crust_km (arrays)."""
        c = self.prm["crust"]
        h2a, h2 = c["h2a_km"], c["h2_km"]
        vp = np.where(d < h2a, c["vp2a"][0] + (c["vp2a"][1] - c["vp2a"][0]) * d / h2a,
                      c["vp2b"][0] + (c["vp2b"][1] - c["vp2b"][0]) * (d - h2a) / (h2 - h2a))
        h3 = np.maximum(crust_km - h2, 0.1)
        vp3 = c["vp3"][0] + (c["vp3"][1] - c["vp3"][0]) * np.clip((d - h2) / h3, 0, 1)
        return np.where(d < h2, vp, vp3)

    def crust_vpvs(self, d):
        c = self.prm["crust"]
        return np.where(d < c["h2a_km"], c["vpvs2a"], np.where(d < c["h2_km"], c["vpvs2b"], c["vpvs3"]))

    def sediment(self, d):
        """Vp, Vs of the sediment at depth d (km) below the seafloor: Vp linear in d (capped); Vs = Vp / gamma(d) with
        gamma = a exp(-b d) + c exp(-e d) (sediment.vpvs_exp = [a, b, c, e]; Zhu et al. 2020, eq. 3, Cascadia Basin) or,
        without vpvs_exp, the mudrock line Vs = (Vp - mudrock_c) / mudrock_a; floored at vs_min."""
        s = self.prm["sediment"]
        vp = np.minimum(s["vp_top"] + s["vp_grad"] * d, s["vp_max"])
        if "vpvs_exp" in s:
            a, b, c, e = s["vpvs_exp"]
            vs = vp / (a * np.exp(-b * d) + c * np.exp(-e * d))
        else:
            vs = (vp - s["mudrock_c"]) / s["mudrock_a"]
        return vp, np.maximum(vs, s["vs_min"])

    def plate_top(self, seafloor_km, col):
        """top of the igneous crust (km bsl): seafloor + sediment (oceanic domain), slab top (forearc)."""
        dom = col["domain"]
        sed = np.where(dom == 1, np.maximum(col["sed_km"], 0.0), 0.0)
        top = np.where(dom == 2, col["plate_top_slab_km"], seafloor_km + sed)
        return np.where(np.isfinite(top), top, seafloor_km + sed)

    def plate_velocity(self, zt, seafloor_km, col):
        """(Vp, Vs, w_layer) of the plate column at true depth zt (km bsl; scalar or array) for columns `col`
        (columns()) with seafloor depth seafloor_km (km bsl, positive down)."""
        m = self.prm["mantle"]
        dom = col["domain"]
        top = self.plate_top(seafloor_km, col)
        hc = col["crust_km"]
        zc = np.maximum(zt, seafloor_km)                   # rock-continued above the seafloor: the value just below it
        d_sf = zc - seafloor_km
        d = zc - top                                       # below the plate top (no sediment: 0 at the seafloor = 2A top)
        vp_s, vs_s = self.sediment(d_sf)
        dc = np.maximum(d, 0.0)
        c = self.prm["crust"]
        skip = c.get("forearc_skip_km", c["h2a_km"] if c.get("forearc_skip_2a") else 0.0)
        if skip:                                        # subducted crust: the column starts `skip` km down the layers
            sh = np.where(dom == 2, skip * col.get("forearc_skip_w", 1.0), 0.0)   # 0 at the front -> skip (plate file)
            dc, hcv = dc + sh, hc + sh
        else:
            hcv = hc
        vp_c = self.crust_vp(dc, hcv)
        vs_c = vp_c / self.crust_vpvs(dc)
        vp_m = m["vp"] + m.get("grad", 0.0) * np.maximum(d - hc, 0.0)
        vs_m = vp_m / m["vpvs"]
        in_sed = (dom == 1) & (d < 0)
        in_mantle = d >= hc
        vp = np.where(in_sed, vp_s, np.where(in_mantle, vp_m, vp_c))
        vs = np.where(in_sed, vs_s, np.where(in_mantle, vs_m, vs_c))
        below = d - hc - m["lid_km"]
        wl = np.clip(1.0 - below / m["taper_km"], 0.0, 1.0)
        wl = np.where(dom == 2, np.where(d >= 0, wl, 0.0), wl)   # forearc: the wedge above the slab top is kept
        if self.prm["sediment"].get("velocity", "plate") == "model":   # D-B155: the sediment keeps the model's values
            wl = np.where((dom == 1) & (d < 0), 0.0, wl)
        if c.get("top_blend"):                          # D-B155: the top h2a km of the crust blends from the overlying
            h = c["h2a_km"]                             # model value to the plate column (strength 1 under >= h2a km of
            sed = np.where(dom == 1, np.maximum(col["sed_km"], 0.0), 0.0)   # sediment or wedge, 0 on bare seafloor)
            st = np.where(dom == 1, np.clip(sed / h, 0.0, 1.0), np.where(dom == 2, 1.0, 0.0))
            wl = wl * np.where(d >= 0, 1.0 - st * (1.0 - np.clip(d / h, 0.0, 1.0)), 1.0)
        wl = np.where(dom == 0, 0.0, wl)
        return vp, vs, wl

    def blend(self, v_model, phase, zt, seafloor_km, col, resolved):
        """v_model blended with the plate column: returns (v, w)."""
        vp, vs, wl = self.plate_velocity(zt, seafloor_km, col)
        w = col["w_dom"] * wl * (1.0 - np.clip(resolved, 0.0, 1.0))
        vpl = vp if phase == "P" else vs
        return (1.0 - w) * v_model + w * vpl, w

    def blend_cell(self, v_model, phase, zt_top, zt_bot, seafloor_km, col, resolved, n_sub, chunk=4_000_000):
        """Cell value of the blend for the travel-time fields (module docstring): 1 / mean(1 / v) over n_sub midpoints
        of the part of the cell [zt_top, zt_bot] (true depths, km bsl) below the seafloor; a cell wholly above the
        seafloor takes [seafloor, seafloor + (zt_bot - zt_top)]. v_model (the model's rock value at the cell centre),
        seafloor_km, resolved and the col fields are per column, as in blend. Returns (v, w), w the mean weight."""
        v_model = np.asarray(v_model, "f8")
        n = v_model.shape[0]
        sf = np.broadcast_to(np.asarray(seafloor_km, "f8"), (n,))
        r = 1.0 - np.clip(np.broadcast_to(np.asarray(resolved, "f8"), (n,)), 0.0, 1.0)
        h = zt_bot - zt_top
        wet = zt_bot <= sf                                 # wholly at or above the seafloor
        a = np.where(wet, sf, np.maximum(zt_top, sf))
        b = np.where(wet, sf + h, zt_bot)
        u = (np.arange(n_sub) + 0.5) / n_sub
        out_v, out_w = np.empty(n), np.empty(n)
        step = max(1, chunk // n_sub)
        for i0 in range(0, n, step):
            s = slice(i0, min(n, i0 + step))
            z = a[s, None] + (b[s] - a[s])[:, None] * u[None, :]
            c = {k: np.asarray(v)[s, None] for k, v in col.items()}
            vp, vs, wl = self.plate_velocity(z, sf[s, None], c)
            w = c["w_dom"] * wl * r[s, None]
            v = (1.0 - w) * v_model[s, None] + w * (vp if phase == "P" else vs)
            out_v[s] = 1.0 / np.mean(1.0 / v, axis=1)
            out_w[s] = w.mean(axis=1)
        return out_v, out_w


def resolved_axes(ds):
    """trilinear-ready indicator arrays (lon, lat, depth order, as b2_fwd_common.mod_velocity) of resolved nodes."""
    out = {}
    for ph, var in (("P", "resolution_p"), ("S", "resolution_s")):
        out[ph] = (ds[var].values > 0).astype("f8").transpose(2, 1, 0)
    return out
