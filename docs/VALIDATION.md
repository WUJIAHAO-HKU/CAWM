# Release validation

Checks performed on 2026-12-02. No GPU training or simulator experiments were launched for this source upload.

- Parsed 3,750 published Python source files with Python `ast.parse`: no syntax errors.
- Existing budget allocator CPU tests: 6 passed.
- Existing contact-adhesion and native cube model CPU tests: 11 passed, 1 failed.
- Known failure: `test_config_discloses_microscale_adhesion_is_unqualified` expects `cfg.manifest()['microphysics']['adhesion_enabled'] is False`; the included configuration returns `True`. This historical disagreement was recorded without changing source or test expectations.
- Scanned selected source files for private-key blocks, GitHub access tokens, AWS access-key patterns, embedded credential URLs, and literal credential assignments. Nineteen initial matches were source-code replacement variables named `token`, not credentials.
- Release file hashes are recorded in `SOURCE_MANIFEST.json`.

CPU environment: Python 3.10, PyTorch 2.7.1+cpu, NumPy 1.26.4, pytest 8.4.2. A passing parser/unit check does not stand in for full simulator/training validation. Original execution audit files remain available under `server/` and `handoff/` with their recorded statuses.
