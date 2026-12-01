#!/usr/bin/env bash
# Re-learn the three automata (combined, female, male) from every .CPR file in the repo, any time.
cd "$(dirname "$0")" && python -m lfish.run "$@"
