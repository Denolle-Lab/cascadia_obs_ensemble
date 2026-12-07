# Licences of methods and codes

A licence decides who may run, change and redistribute a code. It does not decide whether the code suits a
problem: the skeptic check of the methods matrix moved every licence reason out of the verdicts (flag LICENCE).
Record the licence of every code, model weight and data set in the region config `tools` list and in each run's
`manifest.json` (CONSTITUTION D2, D5). The plugin itself is MIT and calls external codes; it never vendors them.

## 1. Decision table

| licence class | examples in the methods matrix | run it? | put it in git, a bundle, a container, a data deposit or a log? | change it? | what to record |
|---|---|---|---|---|---|
| permissive OSI (MIT, BSD, Apache) | GENIE (MIT, per the 12-06 survey; verify on disk), HypoSVI (MIT) | yes | the code: no, call it from its own install; outputs: yes | yes, keep the notice | name, version or commit, licence, path, sha256 |
| copyleft OSI (GPL-3, LGPL-3) | NonLinLoc (GPL-3), TomoATT (GPL-3), GrowClust3D (GPL-3), ELEP (GPLv3), SeisBench (GPLv3), TauP in ObsPy (LGPL-3) | yes | the code: no (distributing it binds the distribution to its terms); outputs such as catalogs: yes | yes; changes stay under the same licence | as above, plus any patch file |
| academic or restricted | tomoDD-SE (WARF academic licence; bring your own copy); VELEST (ETH/SED academic distribution, no OSI licence found) | yes, bring your own | **never**: not the source, not a binary, not a patch, not a log that quotes the source (hook guard-licence, `seismo provenance licence-scan`) | only with the PI's approval and the owner's terms; keep adapted builds frozen outside git | `byo: true`, path and sha256 in the region config; the approval decision |
| no licence file | ADLoc (no licence file and no licence in setup.py at the commit tested, checked on disk 2026-12-07) | internal tests only | no | no | "none: internal tests only"; production use or redistribution needs the authors' permission, which the PI seeks (agents never contact authors, CONSTITUTION F2) (EXP-306) |
| not recorded | CRESCENT Gen0, the deep-learning polarity model, SKHASH, SURF, REAL, PyOcto, GaMMA, HypoInverse, PickBlue and OBSTransformer weights, pykonal (GPL-3 by report, not verified) | treat as "no licence file" until checked | no | no | "unknown" until checked on disk |

Model weights have their own licences, separate from the framework that loads them (SeisBench is GPLv3; the
licences of individual weights were not recorded here). Published velocity models, catalogs and columns are
cited, with their DOI resolved from the source (CONSTITUTION E1); share-alike terms of data carry over to
derived products (D2). Data with no open licence stay in private staging.

## 2. How to check on disk

```bash
ls <src>/ | grep -i -E '^(licen[cs]e|copying|notice)'          # licence files
grep -i -n -E 'licen[cs]e|classifiers' <src>/setup.py <src>/setup.cfg <src>/pyproject.toml 2>/dev/null
python -c "import importlib.metadata as m; print(m.metadata('<dist>').get('License'))"   # installed package
seismo provenance licence-scan --dir <folder>     # refuses licence-restricted files before anything leaves
```

Write the result, the file you read and the date into the method card. A licence taken from a survey table or a
README, not from the source tree, is marked "by report".

## 3. Licence-based workarounds need a reopen trigger

A ray-tracer setting was kept under a no-source-change rule. The licence terms never changed (D-B054), but the
project began adapting the same code for other fixes with PI approval (D-B034, D-B054, D-B081), and nobody
reopened the tracer setting. It cost two weeks of biased runs (EXP-212, EXP-081). Rule: when a licence (or any
constraint) blocks a fix, record the workaround, the constraint and what it blocks in the defect register. When
the project changes how it applies that constraint, reopen every workaround that cites it in the same session.

For tomoDD, the group plans to re-implement the method from the original publications (Zhang & Thurber 2003;
2006) rather than build on the licensed code.
