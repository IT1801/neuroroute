# training/experiments — finished studies

These scripts are not part of building the shipped router. Each one answered a question
and the answer is recorded in [docs/10-decisions.md](../../docs/10-decisions.md) or
[docs/13-model-architecture.md](../../docs/13-model-architecture.md). They are kept so the
results stay reproducible; they still run (`python -m training.experiments.<name>`).

| Script | Question it answered | Record |
|---|---|---|
| `tune_lgbm.py` | LightGBM regularisation per head | D-019, docs/13 |
| `tune_seeds.py` | How many seeds each head averages | D-020 |
| `ceiling.py` | How high can router AUC go on SPROUT labels? | docs/13 |
| `knn_router.py` | Do nearest-neighbour outcome features help? | D-022 |
| `postgen.py` | Post-generation confidence (stage 6) | docs/13, D-023 (proposed) |
| `label_pilot.py` | Do SPROUT's labels transfer to our models and judge? | docs/13 §13 |
| `live_check.py` | Router vs always-X on real models with a live judge | D-012 diagnostic |
| `jev_eval.py` | Jev (via local stand-ins laya / startlux) as router | D-030, D-033: **these were not Jev**; never cite them as Jev results |

To rerun a tuning study after retraining, run it from here; its output still goes to
`runs/`. The active pipeline lives in `../data`, `../features`, `../models`, `../export`
and `../jev`.
