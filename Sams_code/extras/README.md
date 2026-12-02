# Extras (not needed to run the tool)
Run from `Sams_code/`:
- `python -m extras.sweep [--quick]` full parameter sweep with held-out scoring (L* and Alergia), writes `extras/results_sweep/`
- `python extras/benchmark_synthetic.py` known-answer benchmark with injected noise
- `python extras/noise_study.py` compares noise rules (synthetic precision/recall, real held-out lift)
- `python extras/compose_study.py` merged vs independent vs reactive composition: coverage, order lift, timing control, information gain (output in `extras/results/compose_study.txt`)
- `python extras/sample_run.py` event-by-event explanations of held-out traces and preprocessing sensitivity
- `extras/alergia.py` Alergia state-merging learner; `evaluate.py` lift score; `noise.py` observer-noise measurement; `synthetic.py` data generator
- `extras/results*` earlier outputs. Tests: `python -m pytest extras/tests`.
