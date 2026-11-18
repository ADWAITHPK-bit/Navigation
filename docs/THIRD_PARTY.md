# Source and asset attribution

- The existing `src/` workspace and root license remain from
  [ADWAITHPK-bit/Navigation](https://github.com/ADWAITHPK-bit/Navigation).
- `IVDC-2` derives from the integrated project in
  [Abhinav-7070/IGVC](https://github.com/Abhinav-7070/IGVC). Its original license
  is retained at `IVDC-2/LICENSE`.
- The neural lane architecture, tracker and trained checkpoint come from
  [sahoopiyushkumar15-cloud/IGVC_lane_detector](https://github.com/sahoopiyushkumar15-cloud/IGVC_lane_detector),
  commit `ba0c6f341198ab5ab3198c60fc2c3d7ead2c3cad`. Local integration changes and
  the upstream licensing status are recorded in
  `IVDC-2/perception/lane_detection/upstream/PROVENANCE.md`. The root license does
  not change the licensing status of this upstream material.
- The ground texture was generated from the supplied course reference; the exact
  prompt and provenance are in `simulation/assets/GENERATION.md`.
- Result images are actual MuJoCo camera renders and evaluation plots from the
  saved scenario. They are not photographs of a tested physical vehicle.
