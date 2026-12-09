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
    start model v0.5.2 (D-B165, column A only): measured from the oceanic columns that face the trench front
    (Rule.forearc_front_w), not from any oceanic column, which counted the Mendocino transform and the 50 N
    slab-grid end as a front;
  - crust.top_blend (D-B155): the top of the crust blends from the model value above to the plate column, with full
    strength under >= h2a km of sediment or wedge and none on a bare seafloor. With crust.top_blend_km (PI 2026-12-05
    16:05, D-B155 amendment) the top top_blend_km below plate_top is a ramp: the plate value there is the crust law at
    top_blend_km (Vp 6.6, Vs 6.6 / 1.85 for the nominal crust) and w_layer = d / top_blend_km, so the velocity starts
    at the model's own value at the plate top and reaches the law at top_blend_km. There is no slow layer 2A/2B under
    v0.4.2's faster sediment-zone values: with the 0.5 km blend of the first D-B155 build, Vp fell by about 1.1 km/s
    across the plate top, which showed as a line in the 5 km slice where the plate top crosses 5 km. Without
    top_blend_km the top h2a km blend linearly to the layer column (the first D-B155 build). The ramp's strength
    still follows the sediment (sed / h2a), so under thin sediment the slow layer 2A came back under v0.4.2's faster
    seafloor values; crust.top_blend_strength = full (D-B157 arm B, 2026-12-05) gives the ramp full strength in both
    domains, as the amendment describes;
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
# start model v0.5.3 candidates (D-B172): plate fields of the wedge (b5_start_model.py wedge-plate)
WEDGE_FIELDS = ("wedge_w", "wedge_w_nw", "wedge_w_shelf", "wedge_w_sj", "wedge_hole_w", "wedge_hole_top_km",
                "wedge_hole_bot_km", "wedge_hole_vp", "wedge_hole_vs")
WEDGE_COMPONENTS = ("nw_shelf", "nw_trench", "or_shelf", "or_trench", "seajade")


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
        if (prm.get("column") or {}).get("mode") == "smooth" and "front_dist_km" in p:   # column A: crust-top trend
            self.f["front_dist_km"] = p["front_dist_km"].values.astype("f8")
        C = prm.get("column") or {}
        if ("forearc_ramp" in C or "wedge_law_bsf_km" in C) and C.get("mode") != "smooth":
            raise SystemExit("column.forearc_ramp and column.wedge_law_bsf_km (D-B165) act in column A only (column.mode smooth)")
        if C.get("forearc_ramp", "any_ocean") not in ("any_ocean", "front_ocean"):
            raise SystemExit(f"column.forearc_ramp {C['forearc_ramp']!r}: any_ocean (plate forearc_skip_w) or front_ocean")
        if C.get("forearc_ramp") == "front_ocean":    # start model v0.5.2 (D-B165, F2)
            if "front_dist_km" not in p or "forearc_skip_w" not in p:
                raise SystemExit(f"{self.path}: column.forearc_ramp = front_ocean needs the plate fields front_dist_km "
                                 "and forearc_skip_w (b4_v62_model.py plate, D-B155 on)")
            self.f["forearc_front_w"] = self.forearc_front_w(p, float(C["forearc_ramp_km"]))
        if "wedge_law_bsf_km" in C:                   # start model v0.5.2 (D-B165, F1)
            h0, h1 = (float(v) for v in C["wedge_law_bsf_km"])
            if not 0.0 <= h0 < h1:
                raise SystemExit(f"column.wedge_law_bsf_km {C['wedge_law_bsf_km']}: need 0 <= start < end")
        if (prm.get("domain") or {}).get("explorer") == "exclude":   # D-B157 arm B: Explorer plate left out of the rule
            if "explorer_w" not in p:
                raise SystemExit(f"{self.path}: domain.explorer = exclude needs the plate field explorer_w (params explorer_line)")
            self.f["explorer_w"] = p["explorer_w"].values.astype("f8")
        if (prm.get("mantle") or {}).get("vp_field"):    # start model v0.5.0 (D-B159): mantle Vp per column (Gorda 7.7)
            if "mantle_vp" not in p:
                raise SystemExit(f"{self.path}: mantle.vp_field needs the plate field mantle_vp (b5_start_model.py plate)")
            self.f["mantle_vp"] = p["mantle_vp"].values.astype("f8")
        for r in (prm.get("regional") or {}).get("regions", []):   # D-B159: published local columns
            k = f"reg_w_{r['name']}"
            if k not in p:
                raise SystemExit(f"{self.path}: regional column {r['name']} needs the plate field {k} (b5_start_model.py plate)")
            self.f[k] = p[k].values.astype("f8")
        self.wedge = prm.get("wedge") or None             # start model v0.5.3 candidates (D-B172): published wedge columns
        if self.wedge:
            miss = [k for k in WEDGE_FIELDS if k not in p]
            if miss:
                raise SystemExit(f"{self.path}: rule key wedge needs the plate fields {miss} (b5_start_model.py wedge-plate)")
            if self.wedge["vs"] not in ("fast", "central") or self.wedge["vi_column"] not in ("stone", "seajade"):
                raise SystemExit(f"wedge.vs {self.wedge['vs']!r} (fast|central), wedge.vi_column "
                                 f"{self.wedge['vi_column']!r} (stone|seajade)")
            for k in WEDGE_FIELDS:
                self.f[k] = p[k].values.astype("f8")
            self.wedge_keys = WEDGE_FIELDS + ("plate_top_slab_km", "domain")
            if self.wedge_limited():                     # VW1-B (EL-105): depth limit and the deep (Nootka) region
                if "wedge_w_deep" not in p:
                    raise SystemExit(f"{self.path}: wedge.limit_bsf_km / deep_* need the plate field wedge_w_deep "
                                     "(b5_start_model.py wedge-plate with start_model_v053.deep_lat)")
                if self.wedge.get("deep_vs", self.wedge["vs"]) not in ("fast", "central"):
                    raise SystemExit(f"wedge.deep_vs {self.wedge.get('deep_vs')!r} (fast|central)")
                self.f["wedge_w_deep"] = p["wedge_w_deep"].values.astype("f8")
                self.wedge_keys = self.wedge_keys + ("wedge_w_deep",)
        p.close()

    def wedge_limited(self):
        """v0.5.3-A/B (VW1-B, EL-105): the wedge has a depth limit or a deep region (variant keys wedge.limit_bsf_km,
        wedge.deep_vs, wedge.deep_limit_bsf_km)."""
        W = self.wedge or {}
        return any(k in W for k in ("limit_bsf_km", "deep_vs", "deep_limit_bsf_km"))

    @staticmethod
    def forearc_front_w(p, ramp_km):
        """Start model v0.5.2 (D-B165, F2): the forearc transition measured from the trench front. Distance from the
        oceanic columns that face the trench front, / ramp_km, clipped to [0, 1]; forearc columns (domain 2) only, 0
        elsewhere. A trench-front column is a forearc column next to the oceanic domain with the slab top 0 to
        front_sed_max_km + front_edge_tol_km below the seafloor (b4_v62_model.py cmd_plate `edge`); the plate file marks
        it exactly, front_dist_km == 0 there and only there. A front-facing oceanic column is an oceanic column
        (domain 1) 4-adjacent to a trench-front column.
        Why: D-B155 asks for a transition "0 at the front", but the plate builder's forearc_skip_w is measured from the
        nearest oceanic column of any kind (cmd_plate dist_oc). At the lateral ends of the slab grid (the Mendocino
        transform near 40.3 N, the slab-grid end near 50 N) the nearest oceanic column lies across the plate boundary,
        so a 9-19 km thick wedge got the frontal sediment law with weight 0.3-1.0 (v0.5.0 and v0.5.1: 47 NonLinLoc
        cells with Vp/Vs < 1.414 off Cape Mendocino; paper_plan/cascade_driven/rebuild_mins1/v052/fix_design.md).
        Where the nearest oceanic column faces the front the distance is the plate builder's own, and after the
        float32 rounding the plate builder applies to forearc_skip_w the value is forearc_skip_w bit for bit
        (112,879 of the 115,732 forearc columns of plate_v0.5.0)."""
        from scipy.ndimage import distance_transform_edt
        x, y = p.x.values.astype("f8"), p.y.values.astype("f8")
        if not (np.allclose(np.diff(x), 1.0) and np.allclose(np.diff(y), 1.0)):
            raise SystemExit("forearc_front_w: the plate lattice must have 1 km spacing (distance in lattice units)")
        dom = p["domain"].values
        edge = (dom == 2) & (p["front_dist_km"].values == 0)
        bord = np.zeros(dom.shape, bool)               # np.roll wraps around the lattice border (review R7)
        bord[0, :] = bord[-1, :] = bord[:, 0] = bord[:, -1] = True
        if (bord & (dom == 2)).any():
            raise SystemExit("forearc_front_w: a forearc column lies on the lattice border (np.roll would wrap)")
        nb = np.zeros(dom.shape, bool)
        for sh in ((1, 0), (-1, 0), (0, 1), (0, -1)):  # as cmd_plate's nb_oc
            nb |= np.roll(edge, sh, axis=(0, 1))
        front_oc = (dom == 1) & nb
        if not front_oc.any():
            raise SystemExit("forearc_front_w: no oceanic column faces the trench front")
        w = np.where(dom == 2, np.clip(distance_transform_edt(~front_oc) / ramp_km, 0.0, 1.0), 0.0)
        return w.astype("f4").astype("f8")             # float32, as cmd_plate stores forearc_skip_w

    def forearc_t(self, col):
        """The forearc transition of column A at columns `col`: forearc_front_w (column.forearc_ramp = front_ocean,
        D-B165 F2) or the plate's forearc_skip_w (every product before v0.5.2). Used for the subducted-crust skip and
        the wedge weight of the sediment law."""
        if (self.prm.get("column") or {}).get("forearc_ramp") == "front_ocean":
            return col["forearc_front_w"]
        return col.get("forearc_skip_w", 1.0)

    def wedge_law_weight(self, d_sf, col):
        """Weight of column A's sediment law in the forearc wedge (above the slab top) at depth d_sf below the
        seafloor: (1 - smoothstep(t)) x F1, t = the forearc transition (forearc_front_w with column.forearc_ramp =
        front_ocean, D-B165 F2; the plate's forearc_skip_w otherwise), F1 = 1 - smoothstep((d_sf - h0) / (h1 - h0)) with
        [h0, h1] = column.wedge_law_bsf_km (D-B165; F1 = 1 without the key).
        F1 (D-B165): the law (Horning+ 2016 Vp, Zhu+ 2020 eq. 3 Vp/Vs) was fitted in 1.8-3.1 km of Cascadia Basin
        sediment, "up to 3.5 km at the CDF over the ~5-6.5 Myr-old Gorda plate" (Zhu+ 2020 citing Gulick+ 1998; Han+
        2016: ~3490 m at the deformation front), so it keeps full weight to h0 = 3.5 km bsf. h1 = 5.0 km is where the
        law's own value reaches 1.74, the lowest interval Vp/Vs Zhu+ 2020 measured at the basement (OBS 23, under 2-3 km
        of sediment): a value match, not a depth constraint; the law has no data between 3.5 and 5.0 km bsf. Deeper
        the wedge is the base model. Without F1 the law ran to the slab top (up to 19.5 km bsf), with Vp capped at
        4.0 km/s and Vs not: Vp/Vs < 1.414 below 7.3 km bsf and Vs > Vp below 11.2 km bsf."""
        C = self.prm["column"]
        tw = np.clip(self.forearc_t(col), 0.0, 1.0)
        w = 1.0 - tw * tw * (3.0 - 2.0 * tw)           # 1 at the front -> 0 at the ramp's end
        if "wedge_law_bsf_km" in C:
            h0, h1 = (float(v) for v in C["wedge_law_bsf_km"])
            t = np.clip((d_sf - h0) / (h1 - h0), 0.0, 1.0)
            w = w * (1.0 - t * t * (3.0 - 2.0 * t))
        return w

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
        if "explorer_w" in res:                         # D-B157 arm B: w_dom fades to 0 on the Explorer side of the Nootka line
            res["w_dom"] = res["w_dom"] * (1.0 - np.clip(res["explorer_w"], 0.0, 1.0))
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
        if (self.prm.get("column") or {}).get("mode") == "smooth":
            return self.smooth_column(zt, seafloor_km, col)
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
            # the layered rule keeps the plate's forearc_skip_w (column.forearc_ramp, D-B165, acts in column A only)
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
        if c.get("top_blend"):                          # D-B155: the top of the crust blends from the overlying model
            ha = c["h2a_km"]                            # value (strength 1 under >= h2a km of sediment or wedge, 0 on a
            sed = np.where(dom == 1, np.maximum(col["sed_km"], 0.0), 0.0)   # bare seafloor)
            st = np.where(dom == 1, np.clip(sed / ha, 0.0, 1.0), np.where(dom == 2, 1.0, 0.0))
            if c.get("top_blend_strength") == "full":    # D-B157 arm B fix (2026-12-05 16:5x): the ramp starts at the
                st = np.where(dom == 0, 0.0, 1.0)       # model's value at the plate top whatever the sediment; scaled by
                                                        # sed / h2a, thin sediment brought back the slow layer 2A under
                                                        # v0.4.2's faster seafloor values (25 rock-cell falls, worst 1.28)
            h = c.get("top_blend_km", ha)
            if "top_blend_km" in c:                     # D-B155 amendment (PI 16:05): ramp to the law at h, no slow layer
                dl = np.broadcast_to(np.asarray(h + (sh if skip else 0.0), "f8"), np.shape(dc))   # law depth (skip incl.)
                vp_h = self.crust_vp(dl, hcv)
                vs_h = vp_h / self.crust_vpvs(dl)
                ramp = (d >= 0) & (d < h) & ~in_mantle
                vp = np.where(ramp, st * vp_h + (1.0 - st) * vp, vp)
                vs = np.where(ramp, st * vs_h + (1.0 - st) * vs, vs)
            wl = wl * np.where(d >= 0, 1.0 - st * (1.0 - np.clip(d / h, 0.0, 1.0)), 1.0)
        wl = np.where(dom == 0, 0.0, wl)
        return vp, vs, wl

    def smooth_column(self, zt, seafloor_km, col):
        """Column A (PI 2026-12-05 16:03, option for the PI to choose; params column.mode = smooth): one continuous
        Vp(z), Vs(z) from the seafloor to the mantle, piecewise linear between control values, no layer interface.
        Control values (column.*, crust.*, mantle.*):
          above the plate top: the sediment law Vp = min(sed_vp_top + sed_vp_grad d_sf, sed_vp_max) (Horning+ 2016),
            Vs = Vp / gamma(d_sf) (Zhu+ 2020); in the forearc the same law in the wedge, with weight 1 at the front
            fading to 0 (v0.4.2) by forearc_skip_ramp_km east of it (smoothstep of forearc_skip_w); start model v0.5.2
            (D-B165; wedge_law_weight): the transition measured from the oceanic columns that face the trench front
            (column.forearc_ramp = front_ocean, forearc_ramp_km; also for the crust skip) and the law only in the top
            of the wedge (column.wedge_law_bsf_km: full to 3.5 km below the seafloor, 0 from 5.0 km);
          plate top (dc = 0): the sediment law's value at the plate top (so no step);
          dc = top_tz_km: crust-top value max(law, top_vp_front - (top_vp_front - top_vp_far) min(1, d_front / top_far_km))
            (Horning+ 2016: 4.3 km/s beneath the trench, 3.1 km/s 360 km west), Vp/Vs vpvs2a;
          dc = h2_km: vp2b[1], Vp/Vs vpvs2b; dc = Moho: vp3[1], vpvs3; Moho + moho_grad_km: mantle vp, mantle vpvs;
          below: mantle vp + grad. dc = depth below the plate top plus the forearc skip (subducted crust starts lower
          in the column, as in the layered rule). Returns (Vp, Vs, w_layer)."""
        C, cr, m = self.prm["column"], self.prm["crust"], self.prm["mantle"]
        dom = col["domain"]
        top = self.plate_top(seafloor_km, col)
        hc = col["crust_km"]
        zc = np.maximum(zt, seafloor_km)
        d_sf = zc - seafloor_km
        d = zc - top
        th = np.maximum(top - seafloor_km, 0.0)            # sediment (oceanic) or wedge (forearc) thickness
        skip = cr.get("forearc_skip_km", 0.0)
        sh = np.where(dom == 2, skip * self.forearc_t(col), 0.0) if skip else 0.0   # D-B165 F2: from the front
        dc = np.maximum(d, 0.0) + sh
        hcv = hc + sh
        law = lambda x: np.minimum(C["sed_vp_top"] + C["sed_vp_grad"] * x, C["sed_vp_max"])   # noqa: E731
        a, b, c_, e = self.prm["sediment"]["vpvs_exp"]
        zhu = lambda x: a * np.exp(-b * x) + c_ * np.exp(-e * x)                              # noqa: E731
        v_sb, g_sb = law(th), zhu(th)
        fd = col.get("front_dist_km", 0.0)
        v_ct = np.maximum(C["top_vp_front"] - (C["top_vp_front"] - C["top_vp_far"]) * np.clip(fd / C["top_far_km"], 0.0, 1.0), v_sb)
        mg = C["moho_grad_km"]
        mv = col["mantle_vp"] if "mantle_vp" in col else m["vp"]   # D-B159: per-column mantle Vp when the plate has it
        z0 = np.zeros(np.shape(dc))
        kx = [z0, z0 + C["top_tz_km"], z0 + cr["h2_km"], z0 + hcv, z0 + hcv + mg]
        kv = [v_sb, v_ct, cr["vp2b"][1], cr["vp3"][1], mv + m.get("grad", 0.0) * mg]
        kg = [g_sb, cr["vpvs2a"], cr["vpvs2b"], cr["vpvs3"], m["vpvs"]]

        def pl(x, xs, ys):
            out = np.broadcast_to(np.asarray(ys[0], "f8"), np.shape(x)).copy()
            for i in range(len(xs) - 1):
                x0, x1 = np.broadcast_to(xs[i], np.shape(x)), np.broadcast_to(xs[i + 1], np.shape(x))
                y0, y1 = (np.broadcast_to(np.asarray(v, "f8"), np.shape(x)) for v in (ys[i], ys[i + 1]))
                seg = (x > x0) & (x <= x1)
                t = np.where(x1 > x0, (x - x0) / np.where(x1 > x0, x1 - x0, 1.0), 1.0)
                out = np.where(seg, y0 + (y1 - y0) * t, out)
            last = x > np.broadcast_to(xs[-1], np.shape(x))
            return np.where(last, np.broadcast_to(np.asarray(ys[-1], "f8"), np.shape(x)), out)

        vp_c = pl(dc, kx, kv)
        g_c = pl(dc, kx, kg)
        vp_c = np.where(d > hc + mg, mv + m.get("grad", 0.0) * np.maximum(d - hc, 0.0), vp_c)
        g_c = np.where(d > hc + mg, m["vpvs"], g_c)
        vp_s = law(d_sf)
        vs_s = np.maximum(vp_s / zhu(d_sf), self.prm["sediment"]["vs_min"])
        above = d < 0
        vp = np.where(above, vp_s, vp_c)
        vs = np.where(above, vs_s, vp_c / g_c)
        below = d - hc - m["lid_km"]
        wl = np.clip(1.0 - below / m["taper_km"], 0.0, 1.0)
        wedge = self.wedge_law_weight(d_sf, col)       # 1 at the front -> 0 at the ramp's end (x F1 window, D-B165)
        wl = np.where((dom == 2) & above, wl * wedge, wl)
        wl = np.where(dom == 0, 0.0, wl)
        return self.regional(vp, vs, wl, d_sf, col)

    def regional(self, vp, vs, wl, d_sf, col):
        """Start model v0.5.0 (D-B159): published local 1-D location models, measured from the seafloor, replace the
        column inside their footprint. regional.regions (embedded by regional_columns): name, z_top_bsf (layer tops,
        km below the seafloor), vp, vs (layer values, constant within a layer, as in the Hypoinverse models the
        papers located with), moho_bsf (top of the first layer with Vp >= regional.moho_vp). The plate field
        reg_w_<name> (0-1, b5_start_model.py plate) is the footprint weight; oceanic domain only:
            v = (1 - w_r) v_column + w_r v_region,   w_layer = (1 - w_r) w_layer + w_r w_layer_region,
        w_layer_region = 1 down to lid_km below the region's Moho, then linear to 0 over taper_km (as the column).
        d_sf: depth below the seafloor (rock-continued above it, >= 0)."""
        regs = (self.prm.get("regional") or {}).get("regions") or []
        if not regs:
            return vp, vs, wl
        m = self.prm["mantle"]
        shp = np.broadcast_shapes(np.shape(vp), np.shape(d_sf))
        d_sf = np.broadcast_to(d_sf, shp)
        dom1 = np.broadcast_to(np.asarray(col["domain"]) == 1, shp)
        for r in regs:
            w = np.where(dom1, np.clip(np.broadcast_to(np.asarray(col[f"reg_w_{r['name']}"], "f8"), shp), 0.0, 1.0), 0.0)
            if not np.any(w > 0):
                continue
            zt = np.asarray(r["z_top_bsf"], "f8")
            k = np.clip(np.searchsorted(zt, d_sf, side="right") - 1, 0, len(zt) - 1)
            vpr, vsr = np.asarray(r["vp"], "f8")[k], np.asarray(r["vs"], "f8")[k]
            wlr = np.clip(1.0 - (d_sf - r["moho_bsf"] - m["lid_km"]) / m["taper_km"], 0.0, 1.0)
            vp = (1.0 - w) * vp + w * vpr
            vs = (1.0 - w) * vs + w * vsr
            wl = (1.0 - w) * wl + w * wlr
        return vp, vs, wl

    # ------------------------------------------------------------------ v0.5.3 candidates: published wedge (D-B172)
    @staticmethod
    def wedge_component_vp(comp, d_sf, seafloor_km):
        """Vp of one published wedge column (rule key wedge.components[name]) at depth d_sf below the seafloor.
        ref bsf: layer tops below the seafloor; ref bsl: depths below sea level (z = d_sf + seafloor). interp step:
        constant within a layer (the Hypoinverse layer models as published); linear: linear between nodes (a node
        model), constant beyond its first and last node."""
        z = np.asarray(d_sf, "f8") + (np.asarray(seafloor_km, "f8") if comp["ref"] == "bsl" else 0.0)
        zt, vp = np.asarray(comp["z_top"], "f8"), np.asarray(comp["vp"], "f8")
        if comp["interp"] == "linear":
            return np.interp(z, zt, vp)
        return vp[np.clip(np.searchsorted(zt, z, side="right") - 1, 0, len(vp) - 1)]

    @staticmethod
    def wedge_component_base(comp, seafloor_km, vb):
        """Depth below the seafloor where the component column first reaches the backstop Vp vb (wedge.backstop_vp;
        the 5.5 km/s iso-velocity that Ashraf+ 2025 take as the backstop): the top of the first layer with Vp >= vb
        (step) or the first crossing (linear). inf when the column never reaches it."""
        zt, vp = np.asarray(comp["z_top"], "f8"), np.asarray(comp["vp"], "f8")
        k = np.nonzero(vp >= vb)[0]
        if not k.size:
            zb = np.inf
        elif comp["interp"] == "linear" and k[0] > 0:
            i = k[0]
            zb = zt[i - 1] + (vb - vp[i - 1]) * (zt[i] - zt[i - 1]) / (vp[i] - vp[i - 1])
        else:
            zb = zt[k[0]]
        sf = np.asarray(seafloor_km, "f8")
        return zb - sf if comp["ref"] == "bsl" else np.full(np.shape(sf), zb)

    def wedge_vpvs(self, d_sf, law=None):
        """Vp/Vs of the wedge below the top part: law (default wedge.vs) fast = wedge.vpvs (1.9, Chen & McGuire 2016)
        at every depth; central = the Zhu+ 2020 eq. 3 sediment law down to wedge.zhu_to_km (3.5 km bsf), wedge.vpvs
        below."""
        W = self.wedge
        if (law or W["vs"]) == "fast":
            return np.full(np.shape(d_sf), float(W["vpvs"]))
        a, b, c, e = W["top"]["vpvs_exp"]
        return np.where(d_sf <= W["zhu_to_km"], a * np.exp(-b * d_sf) + c * np.exp(-e * d_sf), float(W["vpvs"]))

    def wedge_column(self, zt, seafloor_km, col, parts=False):
        """(Vp, Vs, weight) of the published wedge at true depth zt (km bsl) in columns col, start model v0.5.3
        candidates (D-B172; design in start_model/README.md, numbers in start_model/literature/wedge_v053_columns.csv).
        Column (depth d below the seafloor; rock-continued above it, d >= 0):
          top part: Vp = top.vp_top + top.vp_grad d (Horning+ 2016), Vs = Vp / gamma_Zhu(d) (Zhu+ 2020 eq. 3) to
            top.end_km (0.3 km); within a drill-hole footprint (plate wedge_hole_w, nearest hole) the harmonic log Vp
            and Vs over the logged interval [wedge_hole_top_km, wedge_hole_bot_km], Horning / Zhu above it;
          below: Vp of the published component columns (Stone+ 2018 zone models NWashington and Oregon, Shelf and
            Trench; in the SeaJade arm the Hutchinson+ 2023 start model north of the plate's wedge_w_sj band), Vs = Vp /
            wedge_vpvs(d);
          each component ends where its own Vp first reaches wedge.backstop_vp (wedge_component_base), tapering to
            weight 0 over wedge.base_taper_km below that depth, and every component ends at the slab top (McCrory+ 2012,
            the plate's plate_top_slab_km): the wedge base.
        Component weights (plate fields, sum 1): NWashington family wedge_w_nw, Shelf wedge_w_shelf, SeaJade wedge_w_sj
        (vi_column seajade only). The wedge velocity is the weight-average of the components active at the depth; the
        weight returned = wedge_w (horizontal: forearc domain, ramps at the trench front / lateral ends and at the
        coast) x the active components' weight x 1[above the slab top]. 0 outside the forearc domain.
        parts: also {source: share of the returned weight}, sources top_law (Horning / Zhu), hole_log, and one per
        component (its zone or node values below the top part, Vs from wedge_vpvs); shares sum to 1 where weight > 0."""
        W = self.wedge
        sf = np.asarray(seafloor_km, "f8")
        zc = np.maximum(zt, sf)
        d = zc - sf
        shp = np.broadcast_shapes(np.shape(d), np.shape(col["wedge_w"]))
        d = np.broadcast_to(d, shp)
        sfb = np.broadcast_to(sf, shp)
        T = W["top"]
        a, b, c, e = T["vpvs_exp"]
        g_top = a * np.exp(-b * d) + c * np.exp(-e * d)
        vp_top = T["vp_top"] + T["vp_grad"] * d
        vs_top = vp_top / g_top
        hw = np.clip(np.broadcast_to(col["wedge_hole_w"], shp), 0.0, 1.0)
        h0 = np.broadcast_to(col["wedge_hole_top_km"], shp)
        h1 = np.broadcast_to(col["wedge_hole_bot_km"], shp)
        hvp = np.broadcast_to(col["wedge_hole_vp"], shp)
        hvs = np.broadcast_to(col["wedge_hole_vs"], shp)
        g = self.wedge_vpvs(d)
        wnw = np.clip(np.broadcast_to(col["wedge_w_nw"], shp), 0.0, 1.0)
        wsh = np.clip(np.broadcast_to(col["wedge_w_shelf"], shp), 0.0, 1.0)
        wsj = (np.clip(np.broadcast_to(col["wedge_w_sj"], shp), 0.0, 1.0) if W["vi_column"] == "seajade"
               else np.zeros(shp))
        cw = {"nw_shelf": wnw * wsh * (1 - wsj), "nw_trench": wnw * (1 - wsh) * (1 - wsj),
              "or_shelf": (1 - wnw) * wsh * (1 - wsj), "or_trench": (1 - wnw) * (1 - wsh) * (1 - wsj), "seajade": wsj}
        tz = float(W["base_taper_km"])
        # VW1-B (EL-105), v0.5.3-A/B: depth limit outside the deep region (wedge.limit_bsf_km, centred linear taper of
        # wedge.limit_taper_km), and in the deep region (plate wedge_w_deep, Nootka-Explorer margin) its own Vs law
        # (wedge.deep_vs) and limit (wedge.deep_limit_bsf_km; absent = to the backstop / wedge base)
        wd = (np.clip(np.broadcast_to(col["wedge_w_deep"], shp), 0.0, 1.0) if "wedge_w_deep" in col and
              self.wedge_limited() else np.zeros(shp))
        g_deep = self.wedge_vpvs(d, W.get("deep_vs", W["vs"]))

        def _lim(L):
            if L is None:
                return np.ones(shp)
            t = float(W.get("limit_taper_km", 0.5))
            return np.clip((float(L) + t / 2.0 - d) / t, 0.0, 1.0)
        lim = (1.0 - wd) * _lim(W.get("limit_bsf_km")) + wd * _lim(W.get("deep_limit_bsf_km"))
        num_p, num_s, den = np.zeros(shp), np.zeros(shp), np.zeros(shp)
        sh = {k: np.zeros(shp) for k in ("top_law", "hole_log") + WEDGE_COMPONENTS} if parts else None
        for name in WEDGE_COMPONENTS:
            if not np.any(cw[name] > 0):
                continue
            comp = W["components"][name]
            vz = self.wedge_component_vp(comp, d, sfb)
            vsz = (1.0 - wd) * vz / g + wd * vz / g_deep
            vp_nh = np.where(d < T["end_km"], vp_top, vz)
            vs_nh = np.where(d < T["end_km"], vs_top, vsz)
            vp_h = np.where(d < h0, vp_top, np.where(d < h1, hvp, vz))
            vs_h = np.where(d < h0, vs_top, np.where(d < h1, hvs, vsz))
            vp_c = hw * vp_h + (1 - hw) * vp_nh
            vs_c = hw * vs_h + (1 - hw) * vs_nh
            zb = self.wedge_component_base(comp, sfb, float(W["backstop_vp"]))
            win = np.clip(1.0 - (d - zb) / tz, 0.0, 1.0) * cw[name]
            num_p, num_s, den = num_p + win * vp_c, num_s + win * vs_c, den + win
            if parts:                                   # source of the value at d: top law, hole log or the component
                s_top = hw * (d < h0) + (1 - hw) * (d < T["end_km"])
                s_hole = hw * ((d >= h0) & (d < h1))
                sh["top_law"] += win * s_top
                sh["hole_log"] += win * s_hole
                sh[name] += win * (1.0 - s_top - s_hole)
        ok = den > 0
        vp = np.where(ok, num_p / np.where(ok, den, 1.0), np.nan)
        vs = np.where(ok, num_s / np.where(ok, den, 1.0), np.nan)
        slab = np.broadcast_to(col["plate_top_slab_km"], shp)
        above = (np.broadcast_to(col["domain"], shp) == 2) & np.isfinite(slab) & (np.broadcast_to(zc, shp) < slab)
        ww = np.where(above & ok, np.clip(np.broadcast_to(col["wedge_w"], shp), 0.0, 1.0) * den * lim, 0.0)
        if parts:
            sh = {k: np.where(ww > 0, v / np.where(ok, den, 1.0), 0.0) for k, v in sh.items()}
            return np.where(ww > 0, vp, 1.0), np.where(ww > 0, vs, 1.0), ww, sh
        return np.where(ww > 0, vp, 1.0), np.where(ww > 0, vs, 1.0), ww

    def touches(self, col):
        """columns the rule can change: w_dom > 0, or the v0.5.3 wedge weight > 0 (the wedge reaches the coast, where
        w_dom is 0)."""
        t = np.asarray(col["w_dom"]) > 0
        if self.wedge:
            t = t | (np.asarray(col["wedge_w"]) > 0)
        return t

    def moho_depth(self, seafloor_km, col):
        """Moho depth of the plate column (km bsl): plate_top + crust_km, blended with seafloor + moho_bsf of the
        regional columns (D-B159)."""
        mo = self.plate_top(seafloor_km, col) + col["crust_km"]
        for r in (self.prm.get("regional") or {}).get("regions") or []:
            w = np.where(np.asarray(col["domain"]) == 1, np.clip(col[f"reg_w_{r['name']}"], 0.0, 1.0), 0.0)
            mo = (1.0 - w) * mo + w * (seafloor_km + r["moho_bsf"])
        return mo

    def crust_guard(self, zt, seafloor_km, col):
        """Mask of points where crust.top_guard applies (proposed fix for option B, 2026-12-05 16:2x): oceanic domain,
        between the plate top and the Moho. There the plate value is max(plate law, model at the same point), so the
        rule never makes the oceanic crust slower than the model. Without it, option B fell by 0.257 km/s beyond the
        model at one S node (50.0 N, 128.5 W), where unresolved v0.4.2 at the plate top is faster than the law at 2 km.
        The forearc is left out on purpose: the subducted crust there is a real low-velocity layer."""
        if not self.prm["crust"].get("top_guard"):
            return None
        d = np.maximum(zt, seafloor_km) - self.plate_top(seafloor_km, col)
        g = (col["domain"] == 1) & (d >= 0) & (d < col["crust_km"])
        if self.prm["crust"].get("top_guard") == "sediment":   # only where B ramps from the model (sediment >= h2a)
            g = g & (np.asarray(col["sed_km"]) >= self.prm["crust"]["h2a_km"])
        return g

    def blend(self, v_model, phase, zt, seafloor_km, col, resolved):
        """v_model blended with the plate column: returns (v, w)."""
        vp, vs, wl = self.plate_velocity(zt, seafloor_km, col)
        w = col["w_dom"] * wl * (1.0 - np.clip(resolved, 0.0, 1.0))
        vpl = vp if phase == "P" else vs
        g = self.crust_guard(zt, seafloor_km, col)
        if g is not None:
            vpl = np.where(g, np.maximum(vpl, v_model), vpl)
        v = (1.0 - w) * v_model + w * vpl
        if self.wedge:                                  # v0.5.3 candidates (D-B172): the published wedge over the result
            v, w = self.wedge_blend(v, w, phase, zt, seafloor_km, col, resolved)
        return v, w

    def wedge_blend(self, v, w, phase, zt, seafloor_km, col, resolved):
        """v0.5.3 candidates (D-B172): the published wedge (wedge_column) laid over the blended value v with weight
        ww (1 - R): v' = (1 - ww) v + ww v_wedge; the weight returned is the total weight of the rule,
        w' = w (1 - ww) + ww, so the D-B073 shallow S cap (weighted, column A) acts on the base model's share only."""
        shp = np.broadcast_shapes(np.shape(v), np.shape(w), np.shape(zt), np.shape(col["wedge_w"]))
        m = np.broadcast_to(np.asarray(col["wedge_w"], "f8"), shp) > 0     # only where the wedge can act (speed)
        v = np.array(np.broadcast_to(np.asarray(v, "f8"), shp))
        w = np.array(np.broadcast_to(np.asarray(w, "f8"), shp))
        if not m.any():
            return v, w
        cm = {k: np.broadcast_to(np.asarray(col[k]), shp)[m] for k in self.wedge_keys}
        wvp, wvs, ww = self.wedge_column(np.broadcast_to(np.asarray(zt, "f8"), shp)[m],
                                         np.broadcast_to(np.asarray(seafloor_km, "f8"), shp)[m], cm)
        ww = ww * (1.0 - np.clip(np.broadcast_to(np.asarray(resolved, "f8"), shp)[m], 0.0, 1.0))
        vw = wvp if phase == "P" else wvs
        v[m] = (1.0 - ww) * v[m] + ww * vw
        w[m] = w[m] * (1.0 - ww) + ww
        return v, w

    def blend_cell(self, v_model, phase, zt_top, zt_bot, seafloor_km, col, resolved, n_sub, chunk=4_000_000):
        """Cell value of the blend for the travel-time fields (module docstring): 1 / mean(1 / v) over n_sub midpoints
        of the part of the cell [zt_top, zt_bot] (true depths, km bsl) below the seafloor; a cell wholly above the
        seafloor takes the value at the seafloor (rock-continued, as blend and plate_velocity at a point). Until
        2026-12-05 17:4x it took the mean over [seafloor, seafloor + cell height], deeper than the part-wet cell below
        it: in a station column (wet cells made rock) a steep column then fell with depth (D-B157 arm A, 0.5 km field,
        4 cells, worst 0.34 km/s). v_model (the model's rock value at the cell centre),
        seafloor_km, resolved and the col fields are per column, as in blend. Returns (v, w), w the mean weight."""
        v_model = np.asarray(v_model, "f8")
        n = v_model.shape[0]
        sf = np.broadcast_to(np.asarray(seafloor_km, "f8"), (n,))
        r = 1.0 - np.clip(np.broadcast_to(np.asarray(resolved, "f8"), (n,)), 0.0, 1.0)
        wet = zt_bot <= sf                                 # wholly at or above the seafloor
        a = np.where(wet, sf, np.maximum(zt_top, sf))
        b = np.where(wet, sf, zt_bot)                     # wholly wet: every midpoint at the seafloor
        u = (np.arange(n_sub) + 0.5) / n_sub
        out_v, out_w = np.empty(n), np.empty(n)
        step = max(1, chunk // n_sub)
        for i0 in range(0, n, step):
            s = slice(i0, min(n, i0 + step))
            z = a[s, None] + (b[s] - a[s])[:, None] * u[None, :]
            c = {k: np.asarray(v)[s, None] for k, v in col.items()}
            vp, vs, wl = self.plate_velocity(z, sf[s, None], c)
            w = c["w_dom"] * wl * r[s, None]
            vpl = vp if phase == "P" else vs
            g = self.crust_guard(z, sf[s, None], c)
            if g is not None:
                vpl = np.where(g, np.maximum(vpl, v_model[s, None]), vpl)
            v = (1.0 - w) * v_model[s, None] + w * vpl
            if self.wedge:                              # v0.5.3 candidates (D-B172), per sub-sample
                v, w = self.wedge_blend(v, w, phase, z, sf[s, None], c, 1.0 - r[s, None])   # r = 1 - R here
            out_v[s] = 1.0 / np.mean(1.0 / v, axis=1)
            out_w[s] = w.mean(axis=1)
        return out_v, out_w


def regional_columns(csv_paths, regions, moho_vp):
    """D-B159: the published layer tables of the regional columns, embedded in the rule JSON (so the product and its
    travel-time fields carry the numbers, not a path). csv_paths: the literature model tables (columns paper_key, doi,
    layer_top_km, vp_kms, vs_kms, vpvs, datum, source_location, verified); regions: {name: {paper_key: ...}}. A
    region's rows must be one block, datum bsf, verified yes, layer tops strictly increasing from 0, every layer with
    Vp and Vs (or Vp/Vs). moho_bsf = top of the first layer with Vp >= moho_vp."""
    import csv
    rows = []
    for p in csv_paths:
        with open(p, newline="") as f:
            rows += [dict(r, _file=Path(p).name) for r in csv.DictReader(f)]
    out = []
    for name, cfg in regions.items():
        key = cfg["paper_key"]
        rr = [r for r in rows if r["paper_key"] == key]
        if not rr:
            raise SystemExit(f"regional column {name}: paper_key {key} not in {csv_paths}")
        bad = {r["datum"] for r in rr} - {"bsf"} or {r["verified"] for r in rr} - {"yes"}
        if bad:
            raise SystemExit(f"regional column {name} ({key}): datum must be bsf and verified yes, found {bad}")
        z = [float(r["layer_top_km"]) for r in rr]
        if z[0] != 0.0 or any(b <= a for a, b in zip(z, z[1:])):
            raise SystemExit(f"regional column {name} ({key}): layer tops not one increasing block from 0: {z}")
        vp = [float(r["vp_kms"]) for r in rr]
        vs = [float(r["vs_kms"]) if r["vs_kms"] not in ("", "-") else float(r["vp_kms"]) / float(r["vpvs"]) for r in rr]
        mo = [zz for zz, v in zip(z, vp) if v >= moho_vp]
        if not mo:
            raise SystemExit(f"regional column {name} ({key}): no layer with Vp >= {moho_vp}")
        out.append({"name": name, "paper_key": key, "doi": rr[0]["doi"], "file": rr[0]["_file"],
                    "source_location": rr[0]["source_location"], "z_top_bsf": z, "vp": vp, "vs": vs,
                    "moho_bsf": mo[0]})
    return out


def inversion_count(v_new, v_model, z, top, h, tol, dz):
    """Plate-top check (PI 2026-12-05): steps between consecutive depth samples (axis 0 = depth, z the sample depths,
    km bsl) that touch the plate-top zone [top - dz, top + h + dz] and where the blended velocity falls with depth by
    more than tol beyond what the model itself does there: dv_new < -tol and dv_new < dv_model - tol. Returns (count,
    worst excess fall, km/s). Model inversions are allowed; inversions made by the rule are not. Callers pass top = NaN
    outside the oceanic domain: in the forearc the subducted crust under v0.4.2's faster overriding plate (6.9-7.8 km/s
    at 7-25 km off Vancouver Island and Washington) is the expected low-velocity slab crust, not a construction step."""
    z = np.asarray(z, "f8").reshape((-1,) + (1,) * (np.ndim(v_new) - 1))
    a, b = z[:-1], z[1:]
    near = (b >= top - dz) & (a <= top + h + dz) & np.isfinite(top)
    dn = np.diff(v_new, axis=0)
    dm = np.diff(v_model, axis=0)
    bad = near & (dn < -tol) & (dn < dm - tol)
    worst = float(np.max(np.where(bad, dm - dn, 0.0))) if bad.any() else 0.0
    return int(bad.sum()), worst


def resolved_axes(ds):
    """trilinear-ready indicator arrays (lon, lat, depth order, as b2_fwd_common.mod_velocity) of resolved nodes."""
    out = {}
    for ph, var in (("P", "resolution_p"), ("S", "resolution_s")):
        out[ph] = (ds[var].values > 0).astype("f8").transpose(2, 1, 0)
    return out


def wedge_columns(csv_path, components):
    """v0.5.3 candidates (D-B172): the published wedge columns of the literature table written by
    b5_start_model.py wedge-table (kind component), for the rule JSON (the product and its fields carry the numbers,
    not a path). components: {name: {paper_key, ref, interp}} (params start_model_v053.components). A component's rows
    must have one paper_key, increasing depths, Vp everywhere and verified 'yes...'. Returns {name: {paper_key, doi,
    datum, ref, interp, z_top, vp}}."""
    import csv
    with open(csv_path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["kind"] == "component"]
    out = {}
    for name, cfg in components.items():
        rr = [r for r in rows if r["paper_key"] == cfg["paper_key"]]
        if not rr:
            raise SystemExit(f"wedge component {name}: paper_key {cfg['paper_key']} not in {csv_path}")
        if any(not r["verified"].startswith("yes") for r in rr):
            raise SystemExit(f"wedge component {name} ({cfg['paper_key']}): rows not verified")
        z = [float(r["z_top_km"]) for r in rr]
        vp = [float(r["vp_kms"]) for r in rr]
        if any(b <= a for a, b in zip(z, z[1:])) or min(vp) <= 0:
            raise SystemExit(f"wedge component {name} ({cfg['paper_key']}): depths not increasing or Vp <= 0: {z} {vp}")
        if cfg["ref"] == "bsf" and z[0] != 0.0:
            raise SystemExit(f"wedge component {name} ({cfg['paper_key']}): a bsf column must start at 0: {z}")
        out[name] = {"paper_key": cfg["paper_key"], "doi": rr[0]["doi"], "datum": rr[0]["datum"], "ref": cfg["ref"],
                     "interp": cfg["interp"], "z_top": z, "vp": vp}
    return out
