# First motions of the Alvin Canyon earthquakes: rules (written 2026-12-18 16:52 PST, before any trace was looked at)
- PI, 2026-12-18 16:50:00 PST: "i think we can question the subducted seamount vs transform faults. can we get these polarities since it's closer to shore?"
- Events: the largest with P picks on 25 stations or more. Fault-end patch: 26708, 26478, 26705 (March 2012), 28815 (May 2012), 105525 (October 2014), 152814, 152737 (June 2015). Third group on the trace: 47156, 47132, 47186, 47162 (25 January 2013). Northern cluster: 27724 (April 2012). IDs of the pick file.
- Traces: vertical, raw counts, causal filters only. Read if the largest amplitude in the first 0.5 s is at least 5 times the noise standard deviation (causal 1-10 Hz).
- Reading: by eye (Claude), blind. Station, event and sign are hidden; each trace is shown twice in random order, each time with a random sign flip. Kept only if the two readings agree after the flips are undone. The share of pairs that disagree is reported as the reading error.
- Station signs: the July 2012 airgun shots are explosions, first motion up at every station. A station whose shot stack is clearly down is reversed. Stations not tested this way are listed.
- Takeoff angles: 1-D model OR3 (Trehu et al. 2018) and two variants; source depth sampled over 5-20 km. Depth is not a result.
- Hypotheses, fixed now:
  - thrust: the published 2004 moment tensors (low-angle plane dipping landward) and planes within 20 degrees of them
  - fault: vertical strike-slip on the mapped strike 112 degrees, left-lateral (Goldfinger 1992) and right-lateral, planes within 20 degrees
- Score: share of kept polarities that each hypothesis misfits (best plane within its 20 degrees), by event and for the group; 95 % interval from resampled stations. Free solution with SKHASH, its quality given as is.
- Says "excluded" only if the misfit interval of the difference between the two hypotheses does not contain zero. Otherwise "not decided".

## Deviation 1 (2026-12-18 16:58 PST, after the blind readings and the station table, before any score)
- The airgun stacks start weakly and do not give a clear first motion. They are not used for station signs.
- Station signs come from three deep distant earthquakes instead (14 August 2012, 24 May 2013, 30 May 2015), with the instrument response removed. Reversed: B024, B031 (also in their metadata) and MPO (not in its metadata). HBO and RER give both signs and are dropped. Not tested: M08A, J25A.
- A third thrust reference is added, found in the literature before the readings: planes dipping 45 degrees, compression axis at 275 degrees (Trehu et al. 2018, April 2017; the March 2012 event is called similar). ComCat also lists strike-slip solutions for both 2004 earthquakes; they are scored too.

## Deviation 2 (2026-12-18 17:01 PST, after the scores)
- SKHASH 1.1.4 failed on this velocity table. The free solutions come from the same grid search as the scores. Its takeoff angles match a direct minimisation of travel time (45 cases, largest difference 0.0 degrees).
- Added after the scores, descriptive only: misfit of an exactly vertical fault against strike; same-station comparison of the two groups.
- Verdict by the rule above: not decided (fault minus thrust misfit: fault end [0.00, 0.04], on the trace [-0.09, 0.17], north [0.00, 0.13]).
