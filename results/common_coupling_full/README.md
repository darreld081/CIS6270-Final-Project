# Full non-LLM common-coupling suite (running)

The full paper-scale run is active on the NVIDIA RTX 4060 Laptop GPU, using all three checksum-verified published denoisers.

The final report will replace this page automatically when all stages finish. No final held-out conclusion is available yet.

- [Frozen run configuration](manifest.json)
- [Checkpoint download checksums](download_manifest.json)
- [Protocol, sample counts, stages and reproduction command](../../docs/common_coupling_suite.md)
- [Live progress](../../runs/common_coupling_full/progress.json) (local run directory)
- [Live partial tables](../../runs/common_coupling_full/summary.md) (local run directory)
- [Execution log](../../runs/common_coupling_full/run.log) (local run directory)

Completed seed runs and generated sequences remain under `runs/common_coupling_full/`. Repeating the documented command resumes completed tasks. The automatic exporter will write the final tables, seed-level CSV, and PNG/PDF figures into this directory.
