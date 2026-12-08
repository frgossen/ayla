# B200 numbers for the paper

Read [FINAL_REPORT.md](FINAL_REPORT.md) for the December 8, 2026 measurement report and its coverage limits. Measurements use a frozen December 7 Ayla source/mapping snapshot.

Ratios are baseline latency divided by Ayla latency. Standalone baseline is eager PyTorch/cuBLAS; the model baseline is stock Inductor. The standalone corpus score includes stock fallbacks, so use the native-Ayla subset when discussing native kernel performance.

| Measurement | Result |
|---|---:|
| Unbatched FP16/BF16 MM + ADDMM, including fallbacks | 1.0197×; 1,736 signatures |
| FP16/BF16 MM + ADDMM + BMM, including fallbacks | 1.0249×; 2,421 signatures |
| Actual native Ayla, unfiltered | 0.8470×; 418 signatures |
| Full-mapping captured-model performance | 0.9411×; 48 workloads |
| Native standalone winners | 1.0767×; 25 signatures |
| Same model cohort, routing only those winners | 0.99985×; effectively flat |
| GEMM share of captured graph time | 42.52% |
| Winning signatures' share of total GEMM time | 4.87% |

The final sections in [results.json](results.json) are `standalone`, `fresh_end_to_end`, and `exact_gemm_shares`. Use `exact_profile_rows` for final graph attribution. Earlier result sections are retained for provenance. The report's artifact list explains the CSVs and supporting records.

Each exact standalone signature has equal weight. Model geometric means weight each of the 48 complete workloads equally, after summing its saved graphs. Time shares sum measured GPU activity across all 83 graphs. These three weighting schemes are different.

The model cohort covers 48 of the original 144 GEMM-containing workloads. The report describes captured graphs; Python and graph-break overhead outside the captures is excluded. FP16 OSS and BF16 BetterBenchmark signatures are different shape populations.

All packaged files except this manifest itself are listed with SHA-256 digests in [file_manifest.json](file_manifest.json). Original absolute paths are preserved as provenance; the report and exported rows are available within this folder.
