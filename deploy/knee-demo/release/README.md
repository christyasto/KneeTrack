This folder holds the approved model release the app runs, committed so anyone who clones the repo can use it:

- `random_forest_classifier.pkl`, `random_forest_regressor.pkl`: the two plain-data model files
- `approval.json`, `full-parity.json`: the approval record, pinning the SHA-256 of every file here
- `evidence/`, `evidence-index.json`: training, evaluation, preprocessing, negatives and decision-policy evidence
- `fixtures/`: two synthetic recordings used for the parity check

Release `synthetic-v2-3-rf-20261125-967015f5f8`, built by `knee-rehab-ml/scripts/build_app_model.py` (simulated V2.3 cohort,
NumPy random forests). Results: `knee-rehab-ml/docs/APP_MODEL.md`.

Do not edit these files: changing any byte breaks the hashes in `approval.json` and the app refuses the release.
`.gitattributes` keeps git from rewriting their line endings.

To install a new release, rebuild with the script, copy `knee-rehab-ml/build/app_model/release/` here, and verify and approve
it as in [the model handoff](../docs/model-handoff.md). Both files must share one release identity and identical common
metadata. Install, approve and roll back the pair together.
