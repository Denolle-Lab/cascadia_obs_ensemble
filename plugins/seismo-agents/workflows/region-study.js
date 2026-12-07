export const meta = {
  name: 'region-study',
  description: 'Run a staged study in one region: config check, data ingest, relocation and depth reliability, model audit and imputation, characterization, interpretation scoping with draft pre-registration, verification and report. Stops at every PI gate.',
  whenToUse: 'Starting or rerunning a study in a region. args: {region_config, question, runs_root, study_id}',
  phases: [{ title: 'Config' }, { title: 'Data' }, { title: 'Locations' }, { title: 'Model' },
    { title: 'Seismicity' }, { title: 'Scoping' }, { title: 'Verify' }, { title: 'Report' }],
}
const A = args || {}
if (!A.region_config || !A.question || !A.study_id) throw new Error('args.region_config, args.question and args.study_id are required (study_id = yyyymmdd-slug, date from the clock)')
const base = `${A.runs_root || '<runs_root from the config>'}/${A.study_id}`
const STATUS = { type: 'object', required: ['ok', 'summary'], properties: {
  ok: { type: 'boolean' }, summary: { type: 'string' }, blocking: { type: 'array', items: { type: 'string' } },
  outputs: { type: 'array', items: { type: 'string' } } } }
const stop = (stage, r) => ({ stopped_at: stage, reason: r && r.summary, blocking: r && r.blocking })

phase('Config')
const cfg = await agent(`Run \`seismo region validate ${A.region_config}\`. Report ok=false if the config is not signed off or has failures other than missing optional files; list them in blocking.`,
  { label: 'config', phase: 'Config', agentType: 'seismo-agents:region-bootstrap', schema: STATUS })
if (!cfg || !cfg.ok) return stop('config', cfg)

phase('Data')
const data = await agent(`Data ingest for the study "${A.question}" with region config ${A.region_config}. Run directory ${base}/ingest. Deliver inventories, availability, timing report, normalized catalogs and manifest.json. ok=false if any critical check fails.`,
  { label: 'ingest', phase: 'Data', agentType: 'seismo-agents:data-ingest', schema: STATUS })
if (!data || !data.ok) return stop('data', data)

phase('Locations')
const loc = await agent(`Depth reliability (and relocation only if the study plan requires it) for region config ${A.region_config}; inputs from ${base}/ingest; run directory ${base}/relocation. Use the depth-reliability skill. ok=false if depths needed for the question are not interpretable; say why in summary.`,
  { label: 'relocation', phase: 'Locations', agentType: 'seismo-agents:relocation', schema: STATUS })

phase('Model')
const model = await agent(`Audit the velocity model named in ${A.region_config} (seismo model audit with the catalog from ${base}/ingest); run directory ${base}/model. If start-model or unresolved nodes affect the question, propose (do not apply) an imputation and its sensitivity test.`,
  { label: 'model', phase: 'Model', agentType: 'seismo-agents:tomography', schema: STATUS })

phase('Seismicity')
const seis = await agent(`Characterize the catalog from ${base}/ingest for region config ${A.region_config}: magnitude types and calibration, Mc, clustering, non-earthquake flags. Run directory ${base}/characterization.`,
  { label: 'characterization', phase: 'Seismicity', agentType: 'seismo-agents:characterization', schema: STATUS })

phase('Scoping')
const scope = await agent(`Scope the question "${A.question}" for region config ${A.region_config} using ${base}/ingest, ${base}/relocation, ${base}/model and ${base}/characterization. Counts, coverage, data quality, literature, power from counts; NO test statistic. Draft RULES.md in ${base}/scoping (do not commit it; the PI approves). Depth status: ${loc && loc.summary}. Model status: ${model && model.summary}.`,
  { label: 'scoping', phase: 'Scoping', agentType: 'seismo-agents:interpretation', schema: STATUS })

phase('Verify')
const ver = await agent(`Verify the scoping and the stage products of ${base} (config ${A.region_config}) with the verify skill. Write ${base}/verification/verification.csv.`,
  { label: 'verify', phase: 'Verify', agentType: 'seismo-agents:verifier', schema: STATUS })

phase('Report')
const rep = await agent(`Write the study report for ${base} with the html-report skill: what was done, every stage status, the depth and model verdicts, the draft RULES awaiting the PI, can-claim and cannot-claim. Stage summaries: ${JSON.stringify({ data, loc, model, seis, scope, ver })}`,
  { label: 'report', phase: 'Report', agentType: 'seismo-agents:reporter', schema: STATUS })
return { config: cfg, data, locations: loc, model, seismicity: seis, scoping: scope, verification: ver, report: rep,
  pi_gates: ['sign off the region config', 'approve and commit RULES.md before any registered analysis'] }
