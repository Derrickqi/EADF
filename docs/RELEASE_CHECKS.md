# Release checks and remaining gates

- Source notebooks were stripped of execution output; all notebook JSON schemas were validated. Ordinary Python cells and scripts were compiled. Workspace path substitutions are listed in `notebook_path_changes.csv`; original manifest code hashes are historical, not the modified notebook hashes.
- Aggregate CSV headers were screened for direct instance identifier/text fields. This is not a complete privacy, licensing, or small-cell disclosure review.
- The release omits nested ZIPs, raw datasets, model weights, feature caches, individual predictions, split membership, and author manuscript drafts.
- The historical PHEME cache producer and availability of all local upstream inputs still require confirmation; full training from a clean environment has not been tested.
- Author approval, institutional and third-party rights review, and a chosen license are outstanding. Do not claim publication, public repository availability, or a DOI until actually established.
- Local checks executed successfully: `verify_release.py`, `generate_chance_figures.py` (Figures 7–9), and `run_chance.py --help`. All 22 SVGs parsed as XML without embedded `<image>` elements. Notebook sources were screened for several common secret-token patterns; this is not a comprehensive security audit.
