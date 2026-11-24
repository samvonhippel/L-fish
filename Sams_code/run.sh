#!/usr/bin/env bash
# Re-learn the single female+male automaton from every .CPR file under the repo, any time.
#   ./run.sh            -> seconds: learns the default automaton into results_final/
#   ./run.sh --sweep    -> minutes: full parameter sweep + held-out scoring into results_sweep/
cd "$(dirname "$0")"
if [ "$1" = "--sweep" ]; then python -m lfish.run --root .. --out results_sweep; else python -m lfish.run --root .. --out results_final --final-only; fi
