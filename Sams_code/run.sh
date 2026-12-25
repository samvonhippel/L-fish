#!/usr/bin/env bash
# Re-learn the three automata (combined, female, male) from every .CPR file in the repo, any time.
#   ./run.sh                # machines, rare-arrow report, data summary  -> results_final/
#   ./run.sh --ethograms    # also one ethogram page per recording        -> results_final/ethograms.pdf
cd "$(dirname "$0")" && python -m lfish.run "$@"
