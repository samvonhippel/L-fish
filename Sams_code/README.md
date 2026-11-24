# Sams_code - learning the stickleback behaviour automaton

Python (standard library only, plus `matplotlib` for the plot and `pytest` for tests) that
reads the BEAST `.CPR` recordings in this repo and learns a small deterministic finite
automaton (DFA) of behaviour, following the handwritten task sheet:
`P = (I, O, S, T)`, `I` = what the other animal does, `O` = what I do, `T` a function,
smallest DFA that explains as many behaviours as possible, with noise taken seriously.

Behaviours are **opaque key codes** (`F:k17`, `M:k30`). No key-to-behaviour mapping is used.
`F:` / `M:` only say whether the female's or the male's file produced the event.

## Run it

```bash
cd Sams_code
python -m pytest tests -q                                  # 98 tests
python -m lfish.run --root .. --out results --quick        # ~1 minute
python -m lfish.run --root .. --out results                # full: 6 splits, ~6 minutes
python -m lfish.run --root .. --out results --reselect --tol 0.10   # re-pick the model, no rerun
python benchmark_synthetic.py                              # known-answer benchmark with noise
```

## Layout

| File | What it does |
| --- | --- |
| `lfish/cpr.py` | strict `.CPR` parser (both file layouts), drops duplicate sessions |
| `lfish/traces.py` | pairs female + male files of a trial, builds interleaved traces, group-wise train/test split |
| `lfish/automata.py` | `DFA`, minimisation, equivalence, and `explained_fraction` (the scoring DP) |
| `lfish/lstar.py` | L* from scratch: Angluin, Maler-Pnueli and Rivest-Schapire counterexample rules |
| `lfish/teachers.py` | `WindowTeacher` (answers L*'s questions from the corpus) and `window_dfa` (direct cross-check) |
| `lfish/alergia.py` | Alergia, the passive state-merging learner used as a comparison |
| `lfish/evaluate.py` | coverage, shuffled-control coverage and lift |
| `lfish/noise.py` | observer-noise measurement from the replicate codings |
| `lfish/synthetic.py`, `benchmark_synthetic.py` | invent a known machine, corrupt it, test recovery |
| `lfish/run.py` | the end-to-end experiment |
| `results/` | outputs of the full run (CSV tables, `pareto.png`, learned automata as `.dot`/`.json`/`.txt`) |

## What the data turned out to be (all checked by `tests/test_cpr_and_traces.py`)

* 877 `.CPR` files contain only **330 distinct sessions**; the rest are copies in other folders.
* A file records **one animal**: two different behaviours never overlap in time inside a file.
* A courtship trial is a female file + a left-male file + a right-male file (30 trials);
  parental and precourtship sessions are one male alone (236 usable traces).
* Two codings of the same 30 minutes disagree on **31-50% of events**. That is the noise to survive.

## Headline results (held-out traces, mean of 6 group-wise splits)

| Corpus | Recommended automaton | States | Lift |
| --- | --- | --- | --- |
| Courtship (female + male) | L*, window 2, relative threshold 0.02 | ~12 | 0.092 |
| Male alone | L*, window 2, relative threshold 0.15 | ~6 | 0.057 |

"Lift" is coverage of real held-out sequences minus coverage of the same sequences shuffled,
so a model that merely lists allowed behaviours scores zero. Lifts are modest: most of the
predictability is behaviour frequency and repetition, and 30-50% coding noise caps the rest.

## Caveats

* Clock alignment between the female and male files is assumed from identical 30-minute
  windows (all files end near 1800 s); it was not verified at the few-second level.
* The courtship corpus is small (30 trials), so differences under about 0.01 lift are not reliable.
* Without a live teacher L* is not exact here: its equivalence check is a sample, so a
  pass is evidence, not proof.

## All-data run (`results_all/`)
Nothing is thrown away: every behaviour key is kept (`--min-file-share 0`), male-only files without a
female partner are kept as solo traces, and the noise filter protects rare behaviours
(`WindowTeacher(rare_enrich=2)`: a rare behaviour is judged against its own base rate, not the
common-behaviour bar; a window must still occur in >= 2 recordings). Final automata in that folder:
window 2, (superseded: see "Noise rule" below).
Behaviours seen in only ONE recording (joint M:k22, solo M:k35) are the only ones left out; use
min_support=1 to include them.

## One automaton for everything (default)
There is always a female, so all recordings go into ONE automaton over F:/M: behaviours (male-alone
files are the same courtship with her coding missing). Re-run any time on whatever .CPR files are in
the repo:  `./run.sh` (seconds, writes `results_final/automaton_all.{dot,json,txt}`) or
`./run.sh --sweep` (minutes, full parameter sweep with held-out scoring). `--separate` restores
the old two-automaton mode.

## Three machines per run
`./run.sh` now writes `results_final/automaton_{combined,female,male}.{dot,png,json,txt}`: one state per
keystroke (label = keyboard letter, blue female / orange male), every state initial. The combined machine is
learned from the interleaved recordings, the female/male ones from each animal's keystrokes alone.
See `lfish/machines.py`.

## Noise rule (current default, `machines.DEFAULT`)
An arrow a->b is kept iff it occurs in >= 2 recordings and carries >= 8% of all traffic ARRIVING at b
(`share="to"`). Every key keeps a state. 5-10% perform about the same in `noise_study.py` (differences are
within noise); 8% had the best real held-out lift. An association (lift-over-chance) test was tried:
it raises precision but loses most true transitions, so it is not used. Outputs per run:
automaton_{combined,female,male}; `--interaction` adds an optional cross-animal view.
Formal definition of the combination: section 9 of the code document.
