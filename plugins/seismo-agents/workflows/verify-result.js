export const meta = {
  name: 'verify-result',
  description: 'Adversarial verification of one run directory: deterministic battery, then data, statistics, physical-plausibility and novelty lenses in parallel, then a synthesis',
  whenToUse: 'Before any result reaches the PI, or after a product changes. args: {run_dir, config, claim}',
  phases: [{ title: 'Battery' }, { title: 'Lenses' }, { title: 'Synthesis' }],
}
const A = args || {}
if (!A.run_dir || !A.config) throw new Error('args.run_dir and args.config are required')
const ISSUES = {
  type: 'object', required: ['lens', 'refuted', 'issues'],
  properties: {
    lens: { type: 'string' }, refuted: { type: 'boolean' },
    severity: { type: 'string', enum: ['critical', 'major', 'minor', 'none'] },
    issues: { type: 'array', items: { type: 'object', required: ['issue', 'evidence', 'action'],
      properties: { issue: { type: 'string' }, evidence: { type: 'string' }, action: { type: 'string' },
        severity: { type: 'string' } } } },
  },
}
phase('Battery')
const battery = await agent(
  `Run \`seismo battery run ${A.run_dir} --config ${A.config}\` and summarise checks.json: verdict, every failed, warned or errored check with its value and threshold. Do not edit any product.`,
  { label: 'battery', phase: 'Battery', agentType: 'seismo-agents:verifier' })
const LENSES = [
  ['data', 'Re-derive the headline numbers from the raw inputs named in manifest.json with your own short script; check row counts, units, datums, joins, self-pairs.'],
  ['statistics', 'Check pre-registration order (seismo prereg check), block bootstrap scale (seismo stats block-n), seed stability (seismo stats seed-spread), bimodal offsets, multiple testing, held-out leakage.'],
  ['physics', 'Look for impossible or implausible values (events above the surface, base of seismicity near mantle temperatures, depths below the slab, Vp/Vs out of range, model nodes equal to the start used as resolved) and name the computation to inspect.'],
  ['novelty', 'Search the literature for the claim; resolve DOIs; name the closest prior works and same-data competitors; judge what is new.'],
]
phase('Lenses')
const lenses = await parallel(LENSES.map(([lens, brief]) => () => agent(
  `Verify the result in ${A.run_dir} (region config ${A.config}). Claim under test: ${A.claim || 'see the run report and claims.json'}.\nBattery summary:\n${battery}\nYour lens: ${lens}. ${brief}\nTry to refute the result. Default to refuted=true only with concrete evidence. Write nothing except into ${A.run_dir}/verification/${lens}.md.`,
  { label: `lens:${lens}`, phase: 'Lenses', agentType: 'seismo-agents:verifier', schema: ISSUES })))
phase('Synthesis')
const ok = lenses.filter(Boolean)
const synthesis = await agent(
  `Combine these verification results for ${A.run_dir} into ${A.run_dir}/verification/verification.csv (lens, issue, evidence, severity, refuted, action) and a verdict: stands, stands with changes, or refuted. Lens results: ${JSON.stringify(ok)}. Battery: ${battery}`,
  { label: 'synthesis', phase: 'Synthesis', agentType: 'seismo-agents:verifier' })
return { battery, lenses: ok, synthesis }
