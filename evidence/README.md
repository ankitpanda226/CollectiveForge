# COOK benchmark evidence

Artifacts here are byte-for-byte copies downloaded from the recorded COOK runs.
provenance.json records source paths, job IDs, snapshots and SHA-256 digests.
The docs/RUN_*.md reports explain timing methods, validation and limits.

- run-3747: historical single-payload diagnostic-enabled measurements.
- run-3833: repeated ten-payload sweep, including all forty raw process records,
  CSVs and stderr logs, aggregate trials/summaries, test output and NCCL log files.
  The latter contain only version banners, with no warning/error records.

GPU binaries, full source snapshots, shared software, build trees and credentials
are excluded. Manifest executable hashes identify historical measured binaries.
CPU CI validates local references and tooling; it does not rerun GPU workloads.
