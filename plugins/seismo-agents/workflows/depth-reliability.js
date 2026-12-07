export const meta = {
  name: 'depth-reliability',
  description: 'Decide which hypocentre depths in a catalog may be interpreted: model audit, swap test, jackknife, station trend and integrity checks, then an independent check of the verdict',
  whenToUse: 'Before any depth-based interpretation. args: {run_dir, config, catalog, model}',
  phases: [{ title: 'Diagnose' }, { title: 'Check' }],
}
const A = args || {}
if (!A.run_dir || !A.config) throw new Error('args.run_dir and args.config are required')
phase('Diagnose')
const diag = await agent(
  `Use the depth-reliability skill on catalog ${A.catalog || '(named in the region config)'} with model ${A.model || '(named in the region config)'} and region config ${A.config}. Write all outputs under ${A.run_dir}. Deliver depth_reliability.csv and a short root-cause note for any unit whose depths are not interpretable. Never clamp or move events.`,
  { label: 'diagnose', phase: 'Diagnose', agentType: 'seismo-agents:relocation' })
phase('Check')
const check = await agent(
  `Independently check the depth-reliability verdict in ${A.run_dir} (config ${A.config}). Rerun the swap test and jackknife on a different sample of events than the one used, rerun the battery, and say whether each unit's verdict stands. Diagnosis summary: ${diag}`,
  { label: 'check', phase: 'Check', agentType: 'seismo-agents:verifier' })
return { diag, check }
