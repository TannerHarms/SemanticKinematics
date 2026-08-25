# SemanticKinematics design specs

Design documents for the modernization of the original research code
(preserved verbatim under `legacy/` until the port completes) into a
config-driven, extensible package.

- [architecture.md](architecture.md) — package layout, data model, coordinate
  contract, stage ABCs and registries, lgr integration.
- [pipeline_stages.md](pipeline_stages.md) — stage contracts, artifact file
  formats, and the content-addressed caching scheme.
- [model_registry.md](model_registry.md) — model hosting policy (GitHub
  Releases), registry schema, verification process.
- [testing.md](testing.md) — fast/slow/requires_model policy and the
  synthetic-fixture specification.

House conventions follow the lgr repo: hatchling src layout, ruff, flat
pytest suite with an opt-in `slow` marker, ABC + registry extension points,
frozen dataclass containers, `__all__` and a docstring per subpackage.
