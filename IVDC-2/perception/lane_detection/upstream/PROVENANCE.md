# Lane source

Repository: https://github.com/sahoopiyushkumar15-cloud/IGVC_lane_detector

Commit: `ba0c6f341198ab5ab3198c60fc2c3d7ead2c3cad`

Fetched 18 November 2026, including the supplied `checkpoints/v2_best.pth`.
Local integration edits: package-relative imports in `vision_pipeline.py`, and
`weights=None` for MobileNet construction in `model.py` because the supplied
complete checkpoint replaces those weights. The optional sample-test script also
uses package-relative imports and a script-relative checkpoint path. No
architecture or checkpoint changes.

The upstream checkout did not include a license file. Preserve attribution and
confirm redistribution rights with its owner before publishing this combined copy.
