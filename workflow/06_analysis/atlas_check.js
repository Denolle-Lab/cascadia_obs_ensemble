// atlas_check.js: headless check of a built atlas page (build_v4_atlas.py output).
//
// Loads the page in headless Chromium (Playwright), then for every catalog view and Compare reports:
//   - the number of events shown at Min M 2.0 (each view uses its own catalog's magnitudes, D-B102);
//   - the Mc layer's set, cell count and legend source (D-B104, D-B105);
//   - the velocity-model legend of every model variable: range, end labels, colour map (D-B104).
// Exits 1 on any page error, console error, or count that differs from EXPECT.
// Optional: SHOTS=<folder> saves a screenshot per view (<id>.png, compare.png, model_<var>.png); ABSENT=<id,id,...>
// fails when a catalog view with one of these ids is on the page (D-B163: v5.x / v6.x removed); VIEWS=<id,id,...>
// fails unless the views are exactly these (in this order).
//
// Usage (the Playwright env of this machine; any env with playwright + Chromium works):
//   NE=~/.cache/rattler/cache/cached-envs-v0/55304966f11fb1c1
//   LD_LIBRARY_PATH=$NE/lib PW=$NE/lib/node_modules/playwright PAGE=/path/atlas.html \
//     [EXPECT=expected.json] $NE/bin/node workflow/06_analysis/atlas_check.js
// EXPECT: optional JSON {"<catalog id>": <events with M >= 2.0 drawn in its view>, ...}. Count from the
// registry catalog files: round(M * 100) >= 200 and loc_source != "none" (the reference catalog: every event
// with a magnitude).
const { chromium } = require(process.env.PW || "playwright");
const fs = require("fs");

(async () => {
  const expect = process.env.EXPECT ? JSON.parse(fs.readFileSync(process.env.EXPECT, "utf8")) : {};
  const shots = process.env.SHOTS || "", absent = (process.env.ABSENT || "").split(",").filter(Boolean);
  const want = (process.env.VIEWS || "").split(",").filter(Boolean);
  if (shots) fs.mkdirSync(shots, { recursive: true });
  const b = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
  const p = await b.newPage({ viewport: { width: 1600, height: 1000 } });
  const errs = [];
  p.on("pageerror", e => errs.push(String(e)));
  p.on("console", m => { if (m.type() === "error") errs.push(m.text()); });
  await p.goto("file://" + require("path").resolve(process.env.PAGE));
  await p.waitForTimeout(8000);
  let bad = 0;

  // magnitudes and Mc per view
  await p.$eval("#mmin", el => { el.value = "2"; el.dispatchEvent(new Event("input")); });
  const hasMc = await p.$eval("#mcSel", el => el.options.length > 0).catch(() => false);
  if (hasMc) await p.$eval("#mcSel", el => { el.value = "best"; el.dispatchEvent(new Event("change")); });
  const views = await p.$$eval("#segCat button", bs => bs.map(x => [x.dataset.v, x.textContent]));
  const ids = views.map(([v, label]) => label.replace(/(prelim|unpubl)\.$/, "")).filter(x => x !== "Compare");
  console.log(`views: ${ids.join(", ")}` + (views.some(([v]) => v === "cmp") ? " + Compare" : ""));
  for (const a of absent) if (ids.includes(a)) { console.log(`REMOVED VIEW PRESENT: ${a}`); bad++; }
  if (want.length && want.join(",") !== ids.join(",")) { console.log(`VIEWS DIFFER: expected ${want.join(", ")}`); bad++; }
  for (const [v, label] of views) {
    await p.click(`#segCat button[data-v="${v}"]`);
    await p.waitForTimeout(1500);
    const n = await p.$eval("#nShown", e => e.textContent);
    const id = label.replace(/(prelim|unpubl)\.$/, "");
    let line = `${label} | shown M>=2: ${n}`;
    if (id in expect) {
      const ok = Number(n.replace(/,/g, "")) === expect[id];
      line += ok ? " (= expected)" : ` (EXPECTED ${expect[id]})`;
      if (!ok) bad++;
    }
    if (hasMc) {
      const opt = await p.$eval("#mcSel", e => e.options[e.selectedIndex].textContent);
      const src = await p.$$eval("#legend div", ds => (ds.map(d => d.textContent).find(x => x.startsWith("Nearest 250") || x.startsWith("No Mc map")) || "")
        .replace(/.*deployed\./, "").trim());
      line += ` | Mc: ${opt} | ${src}`;
    }
    const mag = await p.$$eval(".attribution", es => (es.map(e => e.textContent).find(x => x.includes("Magnitudes (")) || "")
      .split("Bathymetry")[0].trim());
    const all = await p.$eval("#nAll", e => e.textContent);
    console.log(line + ` | events: ${all}` + (mag ? ` | ${mag}` : ""));
  }
  // every magnitude: events drawn per view (EXPECT_ALL: optional {"<id>": n}) and a screenshot per view
  const expectAll = process.env.EXPECT_ALL ? JSON.parse(fs.readFileSync(process.env.EXPECT_ALL, "utf8")) : {};
  await p.$eval("#mmin", el => { el.value = "-1"; el.dispatchEvent(new Event("input")); });
  for (const [v, label] of views) {
    await p.click(`#segCat button[data-v="${v}"]`);
    await p.waitForTimeout(1500);
    const n = await p.$eval("#nShown", e => e.textContent), id = label.replace(/(prelim|unpubl)\.$/, "");
    let line = `${label} | shown, all M: ${n}`;
    if (id in expectAll) { const ok = Number(n.replace(/,/g, "")) === expectAll[id]; line += ok ? " (= expected)" : ` (EXPECTED ${expectAll[id]})`; if (!ok) bad++; }
    const air = await p.$eval("#airV", e => e.textContent).catch(() => "");
    console.log(line + ` | ${air}`);
    if (shots) await p.screenshot({ path: `${shots}/${id === "Compare" ? "compare" : id}.png`, timeout: 300000 });   // software GL: slow frames
  }

  // velocity-model legend per variable
  await p.click(`#segCat button[data-v="0"]`);
  const lb = await p.$$("#layers button");
  for (const x of lb) if ((await x.textContent()).includes("Velocity model")) { await x.click(); break; }
  await p.waitForTimeout(1000);
  const vars = await p.$$eval("#tomoVar option", os => os.map(o => o.value)).catch(() => []);
  for (const v of vars) {
    await p.$eval("#tomoVar", (el, v) => { el.value = v; el.dispatchEvent(new Event("change")); }, v);
    await p.waitForTimeout(1200);
    const leg = await p.$$eval("#legend div", ds => {
      const d = ds.find(d => { const h = d.querySelector("h4"); return h && h.textContent.startsWith("Velocity model"); });
      if (!d) return "no model legend";
      const m = d.textContent.match(/Crameri[^)]*\)/);
      return [d.querySelector("h4").textContent, d.querySelector(".ramp-labels").textContent, m ? m[0] : "no colour-map line"].join(" | ");
    });
    console.log(`model ${v} | ${leg}`);
    if (shots && v === vars[0]) await p.screenshot({ path: `${shots}/model_${v}.png`, timeout: 300000 });
  }

  console.log(`page errors: ${errs.length}` + (errs.length ? ` ${JSON.stringify(errs.slice(0, 5))}` : ""));
  await b.close();
  process.exit(errs.length || bad ? 1 : 0);
})();
