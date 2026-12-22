# L-fish: learn stickleback courtship automata with L*

Learns deterministic state machines from the BEAST `.CPR` recordings with Angluin's L* against a noise-cleaned
teacher. One state per keystroke (labelled with the keyboard letter, blue = female, orange = male), every state initial.

- `automaton_female`, `automaton_male`: each animal's own ordering of behaviours.
- `automaton_female_reactive`, `automaton_male_reactive` + `composition.txt`: **the model of record.** Each animal's
  machine reads the partner's latest behaviour as input (task sheet: P = (I, O, S, T), I = other animal, O = own);
  the two are composed asynchronously (see `lfish/coupled.py`). The female reads the male's latest-started behaviour, the male reads the female's behaviour still in progress (or `idle`). Arrow labels = partner behaviours that enable it, `*` = any.
- `automaton_combined`: baseline, one machine over the time-merged word (kept for comparison; weaker, see extras).
- `--accept W,E` draws the given key letters as accepting states (double circle), for "accepting = mating" once known.

## Use it
    ./run.sh                  # reads every .CPR under the repo, writes results_final/
    ./run.sh --out DIR --root PATH

Needs only Python 3 (standard library) and, for the pictures, Graphviz `dot`. Outputs per machine:
`automaton_{combined,female,male}.{dot,png,json,txt}` and `recommended.json` (sizes, parameters, self-checks).

## The tool (`lfish/`, ~1,600 lines)
| file | job |
|---|---|
| `cpr.py` | strict .CPR parser, duplicate removal |
| `traces.py` | pair female+male files, merge by onset time, tag `F:`/`M:` |
| `teachers.py` | the noise rule: which (last, next) pairs count as real behaviour |
| `lstar.py` | Angluin's L* (observation table, Rivest-Schapire counterexamples) |
| `automata.py` | DFA, minimisation, equivalence, scoring helpers |
| `coupled.py` | reactive (input/output) machines and their asynchronous composition |
| `machines.py` | the own-order machines, one-state-per-keystroke unfolding, key letters, drawing |
| `run.py` | command line |

Noise rule (`machines.DEFAULT`): an arrow a->b is kept iff it occurs in >= 2 recordings and carries >= 5% of
all traffic arriving at b, OR occurs in >= 10 recordings (the rescue: real habits recur across many
independent recordings, observer slips do not; see `extras/rescue_sweep.py`). Tests: `python -m pytest tests`.

## Everything else (`extras/`)
Not needed to run the tool: Alergia cross-check, parameter sweep, synthetic benchmark, noise-rule study,
independent-composition comparison, earlier results. See `extras/README.md`.

## Layout of this folder (the only part of the repo we add)
- `lfish/`, `extras/`, `tests/`, `run.sh` : the code. It reads the supplied recordings from the repo root (`--root`, default two levels up), which is the material we were given and which is not changed.
- `results_final/` : the current machines (txt, json, dot, png).
- `docs/L-star_and_the_L-fish_program.docx` : the write-up (what L* is, how we used it, the program, comparison with earlier stickleback models).
- `ethograms_redone_2026-12.pdf` : the redone ethograms the behaviour names come from.
