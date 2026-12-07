export const meta = {
  name: 'region-study',
  description: 'Run a staged study in one region: config check, literature priors, data ingest, model gate and forward check, locations and depth reliability, acceptance gates (catalog-validate and literature-priors), characterization, interpretation scoping with draft pre-registration, verification and report. Every specialist checks its plan against the experiment ledger first. Stops at every PI gate and on every stop verdict.',
  whenToUse: 'Starting or rerunning a study in a region. args: {region_config, question, runs_root (= <runs_root>/<region_id>, must exist), study_id, ledger (optional; default: the project ledger the region config names), kb_index (optional)}',
  phases: [{ title: 'Config' }, { title: 'Literature' }, { title: 'Data' }, { title: 'Model' }, { title: 'Locations' },
    { title: 'Validate' }, { title: 'Seismicity' }, { title: 'Scoping' }, { title: 'Verify' }, { title: 'Report' }],
}
const A = args || {}
if (!A.region_config || !A.question || !A.study_id) throw new Error('args.region_config, args.question and args.study_id are required (study_id = yyyymmdd-slug, date from the clock)')
if (!A.runs_root) throw new Error('args.runs_root is required (<runs_root from the config>/<region_id>; the folder must exist): without it the run directories and the project ledger have no home')
const root = A.runs_root
const base = `${root}/${A.study_id}`
const ledger = A.ledger || null
const LARG = ledger ? `--ledger ${ledger}` : `--region-config ${A.region_config}`
const kb = A.kb_index ? ` Search the project memory first: \`seismo kb search "<question>" --index ${A.kb_index}\`.` : ''
// Rule G2/G3 (CONSTITUTION): look before you run, stop on a stop verdict, record after the run.
const LEDGER = (runDir) => ` Before running anything: search the record and fill a plan card (skill experiment-ledger), then run \`seismo ledger check <plan_card.yaml> ${LARG} --escalation-out ${runDir}/escalation.md --record\`.${kb} If the verdict is stop, run nothing: return ok=false with the escalation path in blocking. After the run, record the outcome with \`seismo ledger record\`, failed runs included.`
const STATUS = { type: 'object', required: ['ok', 'summary'], properties: {
  ok: { type: 'boolean' }, summary: { type: 'string' }, blocking: { type: 'array', items: { type: 'string' } },
  outputs: { type: 'array', items: { type: 'string' } } } }
const stop = (stage, r) => ({ stopped_at: stage, reason: r && r.summary, blocking: r && r.blocking })

phase('Config')
const cfg = await agent(`Run \`seismo region validate ${A.region_config}\`. Check that ${root} exists (\`test -d\`) and that the project ledger is readable (\`seismo ledger keys --region-config ${A.region_config}\`); if ${root} does not exist, report ok=false (do not create it: the PI chooses runs_root). Report ok=false if the config is not signed off or has failures other than missing optional files; list them in blocking. Report any REGION_TOOLS warning about a superseded build in blocking. Also list in blocking any primary catalog or model whose status is superseded (rule D7), and in summary the tectonic units with no literature reference (x_literature.gaps).`,
  { label: 'config', phase: 'Config', agentType: 'seismo-agents:region-bootstrap', schema: STATUS })
if (!cfg || !cfg.ok) return stop('config', cfg)

phase('Literature')
const lit = await agent(`Literature for the study "${A.question}" with region config ${A.region_config}; run directory ${base}/literature. Skill literature-priors, gate G0: load the priors and checks tables named under x_literature, validate them (\`seismo litpriors validate\`), list the debt (\`seismo litpriors debt\`), add rows for papers the question needs (numbers from full text only, with locators), and write a coverage table per sub-region and a ranked list of missing full texts for the PI. Also the novelty note.${LEDGER(`${base}/literature`)}`,
  { label: 'literature', phase: 'Literature', agentType: 'seismo-agents:literature', schema: STATUS })
if (!lit || !lit.ok) return stop('literature', lit)

phase('Data')
const data = await agent(`Data ingest for the study "${A.question}" with region config ${A.region_config}. Run directory ${base}/ingest. Follow catalog-build steps A1-A3. Deliver inventories, availability, timing report, stage counts, normalized catalogs and manifest.json. ok=false if any critical check fails.${LEDGER(`${base}/ingest`)}`,
  { label: 'ingest', phase: 'Data', agentType: 'seismo-agents:data-ingest', schema: STATUS })
if (!data || !data.ok) return stop('data', data)

phase('Model')
const model = await agent(`Model gate for the velocity model named in ${A.region_config}; run directory ${base}/model. Run \`seismo model audit\` with the catalog from ${base}/ingest, the start-model columns from the seafloor down against published local models (\`seismo validate model-columns\`, \`seismo litpriors columns\` and \`seismo litpriors score\`, gate G1), and the forward check of the grids the locator reads against exact 1D times and an independent code (skill method-selection step 7) if it has not passed for this model and code build. ok=false if a STOP-class prior fails or the forward check fails; propose (do not apply) a model fix or an imputation and its sensitivity test.${LEDGER(`${base}/model`)}`,
  { label: 'model', phase: 'Model', agentType: 'seismo-agents:tomography', schema: STATUS })
if (!model || !model.ok) return stop('model', model)

phase('Locations')
const loc = await agent(`Depth reliability (and relocation only if the study plan requires it, following catalog-build steps A0-A11) for region config ${A.region_config}; inputs from ${base}/ingest; run directory ${base}/relocation. Use the depth-reliability skill. Model gate status: ${model && model.summary}. Any new catalog is a candidate. ok=false if depths needed for the question are not interpretable; say why in summary.${LEDGER(`${base}/relocation`)}`,
  { label: 'relocation', phase: 'Locations', agentType: 'seismo-agents:relocation', schema: STATUS })
if (!loc || !loc.ok) return stop('locations', loc)

phase('Validate')
const val = await agent(`Acceptance gates for the catalog the study will use (from ${base}/relocation if a new one was built, else from ${base}/ingest) with region config ${A.region_config}; run directory ${base}/validate. Run the catalog-validate skill (declare and commit gates.yaml first; gates B1-B8) and the literature-priors catalog gate G2 per sub-region and nearest-station stratum. Collect every check with \`seismo validate collect ${base}/validate/checks --gates gates.yaml\` (it reads sub-folders such as checks/forward/). Return the verdict per sub-region and per use (epicentres and times; depths; magnitudes) and the path of the accepted catalog in outputs. ok=false if a blocking gate fails for a use the question needs; the product then stays a candidate.${LEDGER(`${base}/validate`)}`,
  { label: 'validate', phase: 'Validate', agentType: 'seismo-agents:verifier', schema: STATUS })
if (!val || !val.ok) return stop('validate', val)

phase('Seismicity')
const seis = await agent(`Characterize the catalog that passed validation (${(val.outputs || []).join(', ') || `see ${base}/validate`}; verdict per use: ${val.summary}) for region config ${A.region_config}; use only the uses that passed: magnitude types and calibration, Mc by period, clustering, non-earthquake flags. Run directory ${base}/characterization.${LEDGER(`${base}/characterization`)}`,
  { label: 'characterization', phase: 'Seismicity', agentType: 'seismo-agents:characterization', schema: STATUS })
if (!seis || !seis.ok) return stop('seismicity', seis)

phase('Scoping')
const scope = await agent(`Scope the question "${A.question}" for region config ${A.region_config} with the catalog-interpret skill, steps E0-E3 and E6 (draft only): counts, coverage, data quality, literature (${base}/literature), power from counts, input tags per claim with the gate each input passed; NO test statistic. Draft RULES.md with the catalog-interpret addendum in ${base}/scoping (do not commit it; the PI approves). Use ${base}/ingest, ${base}/relocation, ${base}/model, ${base}/validate and ${base}/characterization. Depth status: ${loc && loc.summary}. Model status: ${model && model.summary}. Acceptance: ${val && val.summary}.${LEDGER(`${base}/scoping`)}`,
  { label: 'scoping', phase: 'Scoping', agentType: 'seismo-agents:interpretation', schema: STATUS })
if (!scope || !scope.ok) return stop('scoping', scope)

phase('Verify')
const ver = await agent(`Verify the scoping and the stage products of ${base} (config ${A.region_config}) with the verify skill. Run at least one new discriminating test, and \`seismo ledger loops ${LARG}\`. Write ${base}/verification/verification.csv.`,
  { label: 'verify', phase: 'Verify', agentType: 'seismo-agents:verifier', schema: STATUS })

phase('Report')
const rep = await agent(`Write the study report for ${base} with the html-report skill: what was done, every stage status, the gate verdicts per sub-region and use, the depth and model verdicts, the literature-priors verdicts, the draft RULES awaiting the PI, can-claim and cannot-claim. Run \`seismo interpret lint\` on it. Stage summaries: ${JSON.stringify({ lit, data, model, loc, val, seis, scope, ver })}`,
  { label: 'report', phase: 'Report', agentType: 'seismo-agents:reporter', schema: STATUS })
return { config: cfg, literature: lit, data, model, locations: loc, validation: val, seismicity: seis, scoping: scope,
  verification: ver, report: rep,
  pi_gates: ['sign off the region config', 'answer any escalation from a stop verdict',
    'decide on any product that failed a blocking gate', 'approve and commit RULES.md before any registered analysis'] }
