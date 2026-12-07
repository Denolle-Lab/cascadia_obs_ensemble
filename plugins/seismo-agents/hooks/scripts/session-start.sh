#!/usr/bin/env bash
# SessionStart: remind every session of the look-before-you-run rules (CONSTITUTION G2, G3, F2).
# Prints context only; never blocks, never reads project data, never touches the network.
cat <<'MSG'
seismo-agents: before launching any run (a versioned product, or more than a few core-minutes):
1. Read CONSTITUTION.md (plugin root) once per session.
2. Fill a plan card and run `seismo ledger check <plan_card.yaml> --region-config <region.yaml>`
   (or --ledger <project ledger>). On a stop verdict, run nothing and write the escalation.
3. When the PI doubts a result, record it at once: `seismo ledger record` with entry_type pi-doubt and a
   quantity_key from `seismo ledger keys --region-config <region.yaml>`. A second doubt about the same
   quantity stops building (rule F2).
4. After every run, failed runs included, record the outcome with `seismo ledger record`.
MSG
# One more line when this machine has no site config (region paths ${SEISMO_*} cannot be opened).
site_sh="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/lib/seismo_agents/site.sh"
if [[ -f "$site_sh" ]]; then
  # shellcheck source=../../lib/seismo_agents/site.sh
  source "$site_sh"
  f="$(seismo_site_file)"
  [[ -f "$f" ]] || echo "5. No site config at $f: region paths (\${SEISMO_*}) cannot be opened. Run \`seismo site init\`, edit the file, then \`seismo site check <region.yaml>\`."
fi
exit 0
