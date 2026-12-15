# Stale test

`test_streamlit_ensemble.py` was written against an older `frontend/app.py`. That file was
later rewritten and `PROMPT_LABELS`, `binary_hint`, `make_prompt` and `recognized_answer`
were removed from it, so this test can no longer import what it needs.

The file is kept here so the old prompt work stays complete and readable. It is outside
`tests/`, and `pytest.ini` sets `testpaths = tests`, so pytest does not collect it and the
test suite stays green.

The script it belongs with, `prompt_experiments/run_prompt_logs.py` (the folder was called
`prompt_engineering` when this test was written), imports the same removed names. It is left
in place because Python imports it from that folder, but it will not run against the current
app either.

## Second stale test

`test_new_model_baselines.py` was written against an older `training/train_probe.py`. That
file was rewritten and `main_new_model` and `train_new_probe_with_epochs` were removed, so
the test cannot import them. Its script, `training/run_new_model_baselines.py`, imports the
same removed name at line 277 and is also stale. The script is left in place because other
old modules sit beside it.
