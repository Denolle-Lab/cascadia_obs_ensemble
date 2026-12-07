"""locate1d: analytic travel times, swap test and nearest-station jackknife on planted geometry."""
from __future__ import annotations

import numpy as np
import pandas as pd

from seismo_agents import locate1d as L


# ------------------------------------------------------------------ travel times
def test_tt_homogeneous_half_space():
    m = L.Layered1D([0.0], [6.0])
    x = np.array([0.0, 1.0, 10.0, 100.0, 400.0])
    for zs, zr in ((10.0, 0.0), (10.0, 3.0), (2.0, 7.0)):
        t, lab = L.first_arrival(m, zs, zr, x)
        assert np.allclose(t, np.hypot(x, zs - zr) / 6.0, atol=1e-6)
        assert set(lab) == {"direct"}


def test_tt_layer_over_half_space_crossover():
    H, v1, v2 = 5.0, 4.0, 7.0
    m = L.Layered1D([0.0, H], [v1, v2])
    xco = 2 * H * np.sqrt((v2 + v1) / (v2 - v1))
    x = np.array([xco - 0.5, xco + 0.5, 50.0, 120.0])
    t, lab = L.first_arrival(m, 0.0, 0.0, x)
    head = x / v2 + 2 * H * np.sqrt(1 / v1 ** 2 - 1 / v2 ** 2)
    assert np.isclose(t[0], x[0] / v1, atol=1e-9) and lab[0] == "direct"
    assert np.allclose(t[1:], head[1:], atol=1e-9) and all(s.startswith("head@5") for s in lab[1:])
    # at the crossover direct and head arrive together
    t_co, _ = L.first_arrival(m, 0.0, 0.0, [xco])
    assert np.isclose(t_co[0], xco / v1, atol=1e-9)


def test_tt_direct_through_layers_snell():
    m = L.Layered1D([0.0, 2.0, 6.0], [3.0, 5.0, 6.5])
    p = 0.12                                  # pick a ray parameter, compute X and T, then invert
    h, v = np.array([2.0, 4.0, 2.0]), np.array([3.0, 5.0, 6.5])
    q = np.sqrt(1 - (p * v) ** 2)
    X, T = (h * p * v / q).sum(), (h / (v * q)).sum()
    t, lab = L.first_arrival(m, 8.0, 0.0, [X])
    assert abs(t[0] - T) < 1e-6 and lab[0] == "direct"


def test_tt_linear_gradient_and_flattening():
    v0, g = 4.0, 0.05
    df = pd.DataFrame({"depth_km": [0.0, 300.0], "vp": [v0, v0 + g * 300.0], "vs": [2.3, 2.3 + g * 170]})
    m = L.model_from_frame(df, "P", interp="linear", dz=0.05)
    x = np.array([20.0, 80.0])
    t, _ = L.first_arrival(m, 0.0, 0.0, x)
    assert np.allclose(t, (2 / g) * np.arcsinh(g * x / (2 * v0)), atol=2e-3)
    t_flat, _ = L.first_arrival(L.Layered1D([0.0, 30.0], [6.0, 8.0]), 10.0, 0.0, [200.0], flatten=True)
    t_noflat, _ = L.first_arrival(L.Layered1D([0.0, 30.0], [6.0, 8.0]), 10.0, 0.0, [200.0])
    assert 0 < abs(t_flat[0] - t_noflat[0]) < 0.5


def test_tt_water_blocks_s():
    m = L.model_from_frame(pd.DataFrame({"depth_km": [0.0, 3.0], "vp": [1.5, 6.0], "vs": [0.0, 3.5]}), "S")
    t, _ = L.first_arrival(m, 8.0, 0.0, [10.0])     # receiver at sea level, S cannot cross water
    assert np.isinf(t[0])
    t, _ = L.first_arrival(m, 8.0, 3.0, [10.0])     # receiver on the seafloor
    assert np.isclose(t[0], np.hypot(10, 5) / 3.5)


def test_tt_cli(toy, tmp_path, cli):
    p = toy.write_models(("true",))["true"]
    code, out = cli("locate1d", "tt", "--model", p, "--depths", "8", "--distances", "0,50,100",
                    "--receiver-depth", "3", "--phases", "P")
    assert code == 0 and len(out["rows"]) == 3
    assert out["rows"][2]["wave"] == "head@9"


# ------------------------------------------------------------------ swap test
def test_swap_test_flags_model_control_with_one_near_station(toy, tmp_path):
    zg = np.arange(3.0, 30.0, 0.25)
    m = {n: {ph: L.model_from_frame(toy.models[n], ph) for ph in "PS"} for n in ("true", "alt")}
    res, tab = L.swap_test(toy.picks("sparse"), toy.stations("sparse"), toy.epicentres(), m, z_grid=zg,
                           out=tmp_path / "swap.csv")
    assert res.status == "fail" and res.lesson_ids == ["L037", "L039"]
    ev = tab.drop_duplicates("event_id").set_index("event_id")
    assert ev.loc["E000", "model_controlled"]                    # crustal event: 8 km in one, >11 km in the other
    assert ev.loc["E000", "max_depth_change_km"] > 3.0
    best = tab[tab.model == "true"].set_index("event_id").best_depth_km
    assert abs(best["E000"] - 8.0) <= 0.5 and abs(best["E002"] - 12.0) <= 0.5
    assert (tmp_path / "swap.csv").exists()


def test_swap_test_clean_with_near_network(toy):
    zg = np.arange(3.0, 30.0, 0.25)
    m = {n: {ph: L.model_from_frame(toy.models[n], ph) for ph in "PS"} for n in ("true", "alt")}
    res, _ = L.swap_test(toy.picks("dense"), toy.stations("dense"), toy.epicentres(), m, z_grid=zg)
    assert res.status == "pass", res.message


def test_swap_test_misfit_discriminates_slow_model(toy):
    """The slow mantle cannot fit Pn moveout to 150 km: depth changes, but at a much larger misfit,
    so the swap test does not call it model control; the table names the better model."""
    zg = np.arange(3.0, 30.0, 0.25)
    m = {n: {ph: L.model_from_frame(toy.models[n], ph) for ph in "PS"} for n in ("true", "slow")}
    res, tab = L.swap_test(toy.picks("sparse"), toy.stations("sparse"), toy.epicentres(), m, z_grid=zg)
    assert res.status == "pass"
    assert set(tab.lowest_rms_model) == {"true"}
    assert tab.max_depth_change_km.min() > 3.0


def test_swap_test_needs_two_models(toy):
    m = {"true": {ph: L.model_from_frame(toy.models["true"], ph) for ph in "PS"}}
    res, _ = L.swap_test(toy.picks(), toy.stations(), toy.epicentres(), m)
    assert res.status == "error"


def test_swap_test_cli_with_epicentre_box(toy, tmp_path, cli):
    paths = toy.write_models(("true", "alt"))
    toy.picks("sparse").to_csv(tmp_path / "picks.csv", index=False)
    toy.stations("sparse").to_csv(tmp_path / "st.csv", index=False)
    toy.epicentres().to_csv(tmp_path / "ep.csv", index=False)
    code, out = cli("locate1d", "swap-test", "--picks", tmp_path / "picks.csv", "--stations", tmp_path / "st.csv",
                    "--epicentres", tmp_path / "ep.csv", "--model", f"true={paths['true']}",
                    "--model", f"alt={paths['alt']}", "--zmin", "3", "--zmax", "25", "--dz", "0.5",
                    "--box-km", "2", "--box-step", "1", "--events", "E000")
    assert code == 2 and out["status"] == "fail"
    assert out["details"]["n_events"] == 1


# ------------------------------------------------------------------ jackknife
def test_jackknife_flags_nearest_station(toy, tmp_path):
    zg = np.arange(3.0, 30.0, 0.25)
    m = {ph: L.model_from_frame(toy.models["true"], ph) for ph in "PS"}
    res, ev = L.jackknife(toy.picks("sparse"), toy.stations("sparse"), toy.epicentres(), m, z_grid=zg,
                          out=tmp_path / "jk.csv")
    assert res.status == "fail"
    assert set(ev.nearest_station) == {"N01"} and set(ev.most_influential) == {"N01"}
    assert ev.flag.all()
    assert (tmp_path / "jk_drops.csv").exists()


def test_jackknife_clean_with_near_network(toy):
    zg = np.arange(3.0, 30.0, 0.25)
    m = {ph: L.model_from_frame(toy.models["true"], ph) for ph in "PS"}
    res, ev = L.jackknife(toy.picks("dense"), toy.stations("dense"), toy.epicentres(), m, z_grid=zg)
    assert res.status == "pass", res.message
    assert (ev.depth_range_km <= 1.0).all()


def test_jackknife_cli(toy, tmp_path, cli):
    p = toy.write_models(("true",))["true"]
    toy.picks("sparse").to_csv(tmp_path / "picks.csv", index=False)
    toy.stations("sparse").to_csv(tmp_path / "st.csv", index=False)
    toy.epicentres().to_csv(tmp_path / "ep.csv", index=False)
    code, out = cli("locate1d", "jackknife", "--picks", tmp_path / "picks.csv", "--stations", tmp_path / "st.csv",
                    "--epicentres", tmp_path / "ep.csv", "--model", p, "--zmin", "3", "--zmax", "30")
    assert code == 2 and out["check_id"] == "LOCATE1D_JACKKNIFE"
