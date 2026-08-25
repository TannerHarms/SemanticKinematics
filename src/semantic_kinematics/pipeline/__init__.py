"""Pipeline orchestration: content-addressed artifacts and the stage runner.

The legacy caching scheme encoded parameters into nested directory names,
mutated the config dict at runtime, and treated "directory exists" as
"stage done". Here every stage writes to
``artifacts/<run>/<stage>/<key>/`` where ``key`` hashes the stage config,
its upstream keys, and the input video fingerprint — so any parameter
change anywhere upstream lands in a fresh directory, resumption is a pure
cache hit, and an interrupted run (manifest ``status != "complete"``) is
recomputed instead of trusted.
"""

from semantic_kinematics.pipeline.artifacts import ArtifactStore, stage_key
from semantic_kinematics.pipeline.runner import STAGE_ORDER, run_pipeline

__all__ = ["STAGE_ORDER", "ArtifactStore", "run_pipeline", "stage_key"]
