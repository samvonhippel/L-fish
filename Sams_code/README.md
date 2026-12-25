# L-fish: learn stickleback courtship automata with L*

Learns deterministic state machines from the BEAST `.CPR` recordings with Angluin's L* against a noise-cleaned
teacher. One state per keystroke (labelled with the keyboard letter, blue = female, orange = male), every state initial.

- `automaton_female`, `automaton_male`, `automaton_combined`: the female's own order of behaviours, the male's, and one machine over the time-merged word of both animals. Each is written as a FULL machine (rare arrows faint) and a COMMON machine (`_common`, no rare arrows).
- Only plain L* machines are built. (Partner-input "reactive" machines and their composition were tried and removed: the partner's latest behaviour did not improve held-out prediction.)

## Use it
    ./run.sh                  # reads every .CPR under the repo, writes results_final/
    ./run.sh --out DIR --root PATH
    ./run.sh --keep-repeats   # keep repeated presses of the same key as separate events (self-loops)

Needs only Python 3 (standard library) and, for the pictures, Graphviz `dot`. Outputs per machine:
`automaton_{combined,female,male}.{dot,png,json,txt}` (the FULL machine: rare arrows drawn faint, common ones solid) and the same with `_common` (the COMMON machine: no rare arrows), plus `recommended.json` (sizes, parameters, self-checks).

## The tool (`lfish/`, ~2,000 lines)
| file | job |
|---|---|
| `cpr.py` | strict .CPR parser, duplicate removal |
| `traces.py` | pair female+male files, merge by onset time, tag `F:`/`M:` |
| `teachers.py` | the noise rule: which (last, next) pairs count as real behaviour; the teacher's equivalence test checks every allowed window, every arrow of the hypothesis, and random walks |
| `lstar.py` | Angluin's L* (observation table, Rivest-Schapire counterexamples) |
| `automata.py` | DFA, minimisation, equivalence, scoring helpers |
| `machines.py` | the own-order machines, one-state-per-keystroke unfolding, key letters, drawing |
| `rare.py` | rare-arrow report |
| `replicates.py` | finds recordings that look like the same tape coded more than once |
| `run.py` | command line |

## Self-loops are removed for now
Consecutive presses of the SAME key by the SAME animal are folded into one bout (`traces.collapse_per_animal`; the bout ends when the last press ends), so no machine has an a -> a arrow. Before folding, 49% of male and 38% of female
transitions were repeats; 38,628 repeated presses are folded (82,230 -> 43,600 events). It is per animal, so a female press between two male presses does not hide the male's repeat. This is the default; `--keep-repeats` restores the self-loops.
The count is in `data_summary.json` (`self_loops`).

Noise rule, chosen by cross-validation on held-out trials (`calibration/cutoff_study.py`, ~2 min):
FULL machine (`machines.DEFAULT`): an arrow a->b is kept iff it occurs in >= 2 INDEPENDENT recordings (a trial counts once: its left-male and right-male traces share one female; any cutoff on its share of
traffic made held-out prediction worse). Nothing is left out for now: male key 22 (the female's flee key in a male file, 10 events) is kept as a male flee state; it can be left out again by adding it to `traces.EXCLUDED_KEYS` (listed in `data_summary.json`). COMMON machine (`DEFAULT_COMMON`, cover 0.99): an arrow is kept if it is one of the commonest exits of its source node (until they account for 99% of its departures) OR one of the commonest entries of its target node (until they account for 99% of its arrivals). RARE arrows are those marginal at BOTH ends (in the full machine, not the common one); rarity is judged against the arrow's own two nodes, never against the total number of transitions. The target-end test keeps the only way into a rare behaviour (head up right -> flee). Pictures draw common
arrows solid and rare arrows faint. Tests: `python -m pytest tests`.

## Layout of this folder (the only part of the repo we add)
- `lfish/`, `tests/`, `run.sh` : the code. It reads the supplied recordings from the repo root (`--root`, default two levels up), which is the material we were given and which is not changed.
- `results_final/` : the current machines (txt, json, dot, png): full and `_common` versions of each.
- `calibration/cutoff_study.py` : the cross-validation that chose the noise rule.
- `docs/L-star_and_the_L-fish_program.docx` : the write-up (what L* is, how we used it, the program, comparison with earlier stickleback models).
- `ethograms_redone_2026-12.pdf` : the redone ethograms the behaviour names come from.

## Rare-arrow report

`./run.sh` also writes `rare_report.{txt,json}` (events, recordings and shares of every rare arrow, `lfish/rare.py`).

## Key names

`lfish/machines.py` (`KEY_LETTERS`, `BEHAVIOUR_NAMES`) holds the full key list from Dr. von Hippel's e-mail of 25 Dec 2026:
females E bump left, R head up left, U head up right, I flee, O bump right; males J zig zag, K lead, V creep, F fan, D glue, S bore,
Z dig, C bring material, X place material, M chase, B bite (B never occurs in the recordings; event 50 is read as M).
Space bar (error), Shift R and Shift L (which male) are control keys (`traces.CONTROL_KEYS`): dropped, counted in `data_summary.json`, never states.


## Replicate recordings (assumption for now)

Every recording is treated as independent evidence, although some are the same tape coded more than once. `lfish/replicates.py`
compares the CONTENT of male files (same key within 1 s at one clock offset) and writes `results_final/replicate_report.txt`.
It finds 7 pairs (match 0.74-0.97): the three files whose headers say "second coding" (`LT1D1#2`, `LT1D2#2`, `RT1D1#2` with their first codings),
`FVH2-16R` and `FVHR151S` ("2nd time coding"), and the 1994 "fvh" files, which are re-codings of the 1993 tank 5 precourtship files
(`FVH2-16R`, `FVHR151S` ~ `RT562151`; `FL62151` ~ `LT562151`). Clock offsets differ from pair to pair (4.5 to 20 s).
Matches of 0.74-0.97 mean two observers coding one tape agree on 74-97% of events, which is a rough measure of coding error.
Other repeats or simultaneous tanks that the content test misses may remain. The pairs are not merged; a confirmed list from Dr. von Hippel would let them be grouped.
