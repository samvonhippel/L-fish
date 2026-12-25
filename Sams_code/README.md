# L-fish: learn stickleback courtship automata with L*

Learns deterministic state machines from the BEAST `.CPR` recordings with Angluin's L* against a noise-cleaned
teacher. One state per keystroke, labelled with the keyboard letter and behaviour name (blue = female, orange = male); every state is initial.
The pictures are plain automata: no widths or percentages (arrow probabilities are in the txt and json files).

## What it builds

Three machines, each written as a FULL machine (rare arrows drawn faint) and a COMMON machine (`_common`, no rare arrows):

| machine | what it is | states | arrows (rare) |
|---|---|---|---|
| `female` | the female's own order of behaviours | 5 | 14 (0) |
| `male` | the male's own order of behaviours | 11 | 67 (6) |
| `combined` | one machine over the time-merged word of both animals | 16 | 150 (10) |

Data: 877 files = 330 unique sessions = 297 recordings (60 joint = 30 courtship trials x left/right male, plus 237 male-alone), 43,600 events, 16 behaviours. About 162 hours of coded observation (median session 30 min); four recordings were always made at once and all are distinct, so roughly 40 hours of clock time.
(Machines that let each animal read its partner's latest behaviour were tried and removed: they predicted held-out events no better.)

## Use it
    ./run.sh                  # reads every .CPR under the repo, writes results_final/
    ./run.sh --out DIR --root PATH
    ./run.sh --keep-repeats   # keep repeated presses of the same key as separate events (self-loops)
    ./run.sh --ethograms      # also write results_final/ethograms.pdf (one page per recording, ~1 min)

Needs Python 3 (the learning code uses only the standard library), matplotlib for the ethogram plots, and Graphviz `dot` for the machine pictures.
Same data and code always give the same output. Tests: `python -m pytest tests` (106).

Outputs in `results_final/`: `automaton_{combined,female,male}[_common].{dot,png,json,txt}`, `recommended.json` (sizes, parameters, self-checks),
`data_summary.json` (what went in and what was left out), `rare_report.{txt,json}` (events, recordings and shares of every rare arrow), `ethograms.pdf`.

## Labels: `ethogram.csv`

One table of event numbers, key letters, behaviour names and control keys; the machines, pictures, reports and ethogram plots all read it (`lfish/ethogram.py`). Change a name there and re-run.
It is Dr. von Hippel's key list of 25 Dec 2026: females E bump left, R head up left, U head up right, I flee, O bump right; males J zig zag, K lead, V creep, F fan, D glue, S bore,
Z dig, C bring material, X place material, M chase, B bite. B never occurs in the recordings; event 50 is read as M and is to be confirmed.
The CPR event number is the keyboard scan code minus one (event 17 = the E key). Space bar (error), Shift R and Shift L (which male) are control keys: dropped, counted, never states.
Male key 22 (the female's flee key in a male file) is a behaviour of the male machine: 10 raw presses in 3 recordings, 3 bouts after folding.

## How the rules work

- **Independent events.** Every recording is its own independent event (a different tank, room or day): a courtship trial (female + left male + right male) counts once and every male-alone file counts once, giving 267 independent male units. Evidence counts, cross-validation folds and the rare shares are all per event. Files of one male on different days therefore count as independent, which may make held-out scores slightly optimistic.
- **Self-loops are removed for now.** Consecutive presses of the same key by the same animal are folded into one bout (`traces.collapse_per_animal`; the bout ends when the last press ends), per animal, so no machine has an a -> a arrow. Before folding 49% of male and 38% of female transitions were repeats; 38,628 presses are folded (82,230 -> 43,600 events). `--keep-repeats` restores them.
- **Full machine** (`machines.DEFAULT`): an arrow a -> b is kept iff it occurs in at least 2 independent recordings. No cutoff on an arrow's share of the traffic: none improved held-out prediction.
- **Common machine** (`machines.DEFAULT_COMMON`, cover 0.99): an arrow is kept if it is one of the commonest exits of its source (until they account for 99% of its departures) OR one of the commonest entries of its target (99% of its arrivals). **Rare** = in the full machine but not the common one, i.e. marginal at both ends, judged against the arrow's own two behaviours and never against all transitions. The target-end test keeps the only way into a rare behaviour (head up right -> flee).
- **Teacher.** L* asks the teacher (a) whether a sequence is possible (every consecutive pair is an allowed arrow) and (b) whether its machine is right. The equivalence check tests every allowed window, every arrow the hypothesis itself proposes, and random walks; passing is evidence, not proof. The every-arrow test was added after a sample-only version let L* accept three wrong arrows out of the rarely visited place-material state.
- **Checks on every run:** the unfolded one-state-per-keystroke machine accepts exactly what L*'s answer accepts, and L*'s answer equals a direct construction that uses no queries (`recommended.json`).

Rules were chosen by 10-fold cross-validation by trial/file, 3 shuffles (`calibration/cutoff_study.py`, a few minutes; held-out nats per event, lower is better):

| | female | male |
|---|---|---|
| order-2 Markov (last two behaviours) | 0.723 | 1.114 |
| order-1 Markov, all arrows | 0.775 | 1.204 |
| full machine (2 recordings) | 0.774 | 1.204 |
| common machine (99%, either end) | 0.774 | 1.204 |
| male with a 5% share cutoff | | 1.245 |

The common machine explains 99.8% of held-out transitions (female 99.77%, male 99.81%). Machines ignore timing.

## The code (`lfish/`, about 1,800 lines)
| file | job |
|---|---|
| `cpr.py` | strict .CPR parser, duplicate removal |
| `traces.py` | pair female + male files, merge by onset time, tag `F:`/`M:`, fold repeats |
| `teachers.py` | the noise rule and the teacher's membership and equivalence queries |
| `lstar.py` | Angluin's L* (observation table, Rivest-Schapire counterexamples) |
| `automata.py` | DFA, minimisation, equivalence, scoring helpers |
| `machines.py` | the three machines, one-state-per-keystroke unfolding, drawing |
| `ethogram.py`, `ethograms.py` | the table `ethogram.csv` and the per-recording ethogram plots |
| `rare.py` | rare-arrow report |
| `run.py` | command line |

## Layout of this folder (the only part of the repo we add)
- `lfish/`, `tests/`, `run.sh`, `ethogram.csv`: the code and the label table. The recordings are read from the repo root (`--root`, default two levels up) and are never changed.
- `results_final/`: the current machines, reports and ethograms.
- `calibration/cutoff_study.py`: the cross-validation that chose the rules.
- `docs/`: `L-star_and_the_L-fish_program.docx` (what L* is, how we used it, the program, comparison with earlier stickleback models) and `How_the_L-fish_code_works.docx`.
