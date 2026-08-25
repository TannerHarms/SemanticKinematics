# Paper figure hook

The eventual paper-1 experimental figure (TurtlePonds detections →
trajectories → LGR results) is generated in the **lgr repo's** `paper/`
layer, consuming this package's output artifacts — not by figure code living
here.

SemanticKinematics' obligations to that consumer:

1. Keep the artifact schemas (detections/tracks parquet, kinematics netCDF)
   stable within a minor version; they are specified in
   [specs/pipeline_stages.md](specs/pipeline_stages.md).
2. Record provenance inside every artifact: the stage config (canonical
   JSON), package versions, and the input video fingerprint live in each
   artifact's manifest and in the kinematics netCDF attrs.

The visual targets for that figure are the 2024 renders in
`Experiments/TurtlePonds/24_04_10/35mmLens/Processed/FIGS/` (private data
folder), produced with kNN=25, no kernel, flow time 8 s.
