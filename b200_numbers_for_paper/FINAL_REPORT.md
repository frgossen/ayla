# Blackwell GEMM and BetterBenchmark report

This report compares one frozen Ayla source and mapping snapshot, dated December 7, 2026. The standalone controls run the recorded PyTorch GEMM directly through cuBLAS. End-to-end controls use stock PyTorch Inductor in the unchanged BetterBenchmark harness. Ratios are baseline latency divided by Ayla latency; values above one favor Ayla.

| Comparison | Geomean speedup | Count |
|---|---:|---:|
| All paired FP16/BF16 standalone signatures, including normal fallbacks | 1.0249× | 2421 |
| Standalone signatures that actually execute native Ayla, without filtering wins | 0.8470× | 418 |
| Standalone signatures that execute Ayla and beat cuBLAS | 1.0767× | 25 |
| BetterBenchmark with the original frozen mapping | 0.9411× | 48 workloads |
| BetterBenchmark with only cuBLAS-winning signatures routed to Ayla | 0.9999× | 48 workloads |

The winner-only end-to-end arm retains the same model cohort. It changes which GEMM signatures may use Ayla, rather than selecting models by their measured performance. The allowed signatures were chosen from standalone measurements before the model comparison. Existing schedules are unchanged; the whitelist only enables or disables routes.

The corpus result 1.0249× includes stock Inductor fallbacks measured against eager cuBLAS. It is not a native-Ayla-kernel speedup. The unfiltered native subset is 0.8470×, corresponding to 18.06% longer latency. Original full-mapping model latency is +6.25%; winner-only model latency is +0.01%. These measurements do not establish a general 2% end-to-end improvement.

## Standalone coverage and operator breakdown

FP16 signatures come from the PyTorch OSS shape corpus. BF16 signatures come from BetterBenchmark. These are different shape populations, so differences between their scores cannot be attributed to dtype alone. Each exact operation, dtype, dimensions, batch and operand-stride signature has one weight. BMM is a batched operator; it is reported separately so its fallback-heavy coverage does not hide the MM result.

There are 2443 serialized signatures. Aggregation states: `{"other_dtype": 3, "paired": 2421, "unsupported_build_failure": 7, "zero_matrix_work": 12}`. Twelve zero-dimension signatures perform no matrix work and are excluded from GEMM performance aggregation. Three FP32 signatures are outside the requested FP16/BF16 set. Remaining failures are retained in the exported rows. A measured-subset score is not a claim about unsupported or invalid cases.

| Dtype / operator | All paired | Corpus geomean | Native Ayla count | Native geomean | Native winners | Winner geomean |
|---|---:|---:|---:|---:|---:|---:|
| float16/mm | 847 | 1.1104× | 38 | 0.9665× | 6 | 1.0859× |
| float16/addmm | 309 | 1.0497× | 0 | — | 0 | — |
| float16/bmm | 558 | 1.0448× | 1 | 0.8957× | 0 | — |
| bfloat16/mm | 404 | 0.9084× | 215 | 0.8380× | 10 | 1.0573× |
| bfloat16/addmm | 176 | 0.8384× | 160 | 0.8268× | 5 | 1.0737× |
| bfloat16/bmm | 127 | 1.0096× | 4 | 1.1163× | 4 | 1.1163× |

Across the paired set, 418 signatures execute an Ayla custom operation. The remainder use the normal stock fallback. Literal positive comparisons include 1044 fallback signatures; these are not counted as winning Ayla routes.

For an explicitly unbatched scope, MM plus ADDMM has 1736 paired signatures and geomean 1.0197×; its 21 native winning signatures have geomean 1.0693×. MM alone has 1251 and geomean 1.0407×. Unfiltered corpus figures include ordinary fallback paths. The winner-only model experiment admits all 25 native winning signatures, including four BMM signatures.

## Winner definition and repeatability

The requested winner set uses a three-pair geometric-mean cuBLAS/Ayla ratio greater than one, observed Ayla execution, and successful numerical validation. Selection on measured standalone performance makes this a conditional score, not an unfiltered corpus speedup. Near-parity winners may reflect timing variation.

A stricter supplementary subset requires at least 1% aggregate gain and a positive ratio in every pair: 15 signatures, geomean 1.1187×.

All-standalone per-pair geomeans: `[1.0239883810176167, 1.024767764075816, 1.025916869478053]`. Winning-Ayla per-pair geomeans: `[1.0723103651095927, 1.079227532393159, 1.078507628643934]`.

## End-to-end scope

The scored cohort consists of 48 GEMM-containing model/mode workloads and all 83 saved graphs belonging to those complete workloads. Every graph is summed within its workload before computing the workload geometric mean. The same cohort and original GPU assignment are used for stock, full Ayla and winner-only Ayla.

The original saved corpus contains 144 GEMM-containing workloads. The earlier ordinary-installer sweep did not produce complete paired measurements for the remaining workloads because of preflight exclusions or saved-input/runtime failures. These results therefore describe the 48 complete captured workloads. They include surrounding graph operations; Python execution and graph-break overhead outside the saved captures are not measured.

Fresh full-mapping per-pair geomeans: `[0.9411273262840067, 0.9419962632117667, 0.9402937355222339]`. Fresh winner-only per-pair geomeans: `[1.0001564898627828, 1.0006903427665865, 0.9987161808854749]`.

The winner-only result is effectively flat: its repetition geometric means straddle parity. Three paired runs provide a repeatability check, not a confidence interval or proof of a 0.015% regression. Compile-route logs show admitted native winners in only five of the 48 workloads. Per-model fluctuations in workloads without any admitted route cannot be credited to winning Ayla kernels.

## Winning GEMMs as a share of captured work

The stock captures contain 3498 measured GEMM call/kernel sites. 8 distinct winning standalone signatures match these captures, across 165 sites.

GEMM-associated GPU activity occupies **42.52%** of the profiled graph runtime. Winning signatures account for **4.87% to 4.87%** of total GEMM busy time. The bounds differ only when a fused kernel mixes winning and other GEMM origins.

Standalone measurements cover 69.14% of measured GEMM time in this cohort. Unmatched operations remain in the denominator. Share is based on actual in-graph GPU time, not signature counts or a projected speedup from standalone latency.

The 25 native winners are 1.03% of all paired signatures and 5.98% of measured native-Ayla signatures. Their baseline GPU activity occupies 2.07% of total captured graph time. Counts, time shares and corpus geometric means have different weights and must not be multiplied to claim an end-to-end speedup.

Attribution follows CUDA capture-node identifiers and CUPTI graph-clone relationships. It does not classify work by kernel names: cuDNN can use the same kernel name as an ordinary GEMM. Triton kernels are identified through the compiler scheduler’s structured operation origins. Explicit MM/ADDMM/BMM work is distinguished from fused attention and convolution. Auxiliary GPU operations inside a GEMM call and inseparable fused epilogues are included. Overlapping activity intervals are merged before computing busy-time shares.

Measured profiling graph-time ratio relative to untraced CUDA-event controls is 0.9966× in aggregate. The baseline-normalized share estimate is 42.38%. These are profiling estimates, not a causal attribution of every possible end-to-end gain.

## Protocol, correctness and setup recovery

Standalone comparisons use three paired repetitions on fixed physical GPUs with alternating arm order. Each timing uses the unchanged BetterBenchmark default/coordinate-descent policy and its standard CUDA-graph timing rounds. The cuBLAS control captures the original eager aten operator without allowing Inductor to choose a different GEMM. No synthetic consumer operations are added. Dtypes and strides are preserved.

The fresh model comparison rotates stock, full Ayla and winner-only Ayla order across three repetitions. The winner-only arm has a fresh compile cache because routing registration is not part of the ordinary cache key. Other caches are reused only with identical source and registration. GPU clocks and power limits are unchanged. The reported comparison uses coordinate-descent latency where available and default latency otherwise, following the official comparison policy; it does not pick the faster of the two.

The initial winner-only helper attempted to read physical strides from unrealized pointwise operands, causing twelve workloads to fail. The helper now conservatively leaves such operations on stock Inductor. All 21 graphs belonging to those twelve workloads were retimed in both stock and winner-only arms, with alternating order over three pairs on the original GPUs and new caches. These matched retakes replace both arms for the affected workloads. Successful unaffected workloads retain their original paired measurements. Ayla source, schedules and the 25-signature whitelist stayed frozen. The winner arm also disables the separate float32-result upcast rewrite, because it has no measured FP16/BF16 winning signature in this experiment.

Numerical validation loads and executes the serialized artifacts through the normal installer, exercises changing inputs and CUDA graph replay in default and coordinate-descent modes, and uses independent higher-precision references. Actual custom-operation execution is recorded separately from nominal mapping coverage.

Validation states are `{"error": 15, "numerical_failure": 8, "ok": 2420}`. Empty-output checks and unsupported cases remain visible in the records; they do not become speedup observations.

Every measured native-Ayla signature, including all 25 admitted winners, passed validation. Eight stock-fallback signatures exceeded the strict 0.2% RMS comparison with a higher-precision reference; fresh stock-versus-Ayla controls confirmed bitwise-identical outputs in both compiler modes for two changing-input seeds. They remain in the fallback corpus comparison, with their numerical flags visible. Seven BF16 MM signatures failed to build because the frozen mapping supplies an unsupported split_k schedule argument. Eight empty-output artifacts hit the validator’s empty max-reduction error; all twelve zero-matrix-work signatures are excluded from the performance score.

Two cache symlinks initially pointed to directories belonging to an initial Ayla arm that had not started. Those setup failures were repaired. Both baseline and Ayla were retimed for the affected points on their original physical GPU; the failed attempts are not included as performance results. Earlier profiling pilots and failed capture attempts are retained, while the complete attribution uses the corrected capture-node method.

## Artifacts

This committed folder contains the report, exported measurement rows, aggregate data, protocol and audit records. Original absolute paths in the data identify the measurement machine and frozen snapshot.

- [results.json](results.json): statistics and detailed standalone, model and graph-attribution rows. The final result sections are `standalone`, `fresh_end_to_end`, and `exact_gemm_shares`; the final attribution rows are `exact_profile_rows`. Earlier `end_to_end`, `gemm_shares`, and `profile_rows` sections remain as historical intermediate results.
- [standalone_results.csv](standalone_results.csv): all 2,443 serialized signatures and their statuses; exact operand signatures and three-pair timings are in `results.json`.
- [model_results.csv](model_results.csv): three paired measurements for each of 48 workloads under full and winner-only mappings.
- [gemm_graph_rows.csv](gemm_graph_rows.csv): final attribution measurements for all 83 graphs, with durations in microseconds.
- [fresh_protocol.json](fresh_protocol.json), [profiling_v4_manifest.json](profiling_v4_manifest.json), [source_manifest.json](source_manifest.json): protocol, original source hashes and GPU assignments.
- [winner_whitelist.json](winner_whitelist.json): the 25 admitted winning standalone signatures.
- [FINAL_AUDIT.json](FINAL_AUDIT.json): matched-retake, route and source-hash checks.
- [validation_summary.json](validation_summary.json), [fallback_controls.json](fallback_controls.json): numerical-validation coverage and stock-equivalent fallback controls.
- [file_manifest.json](file_manifest.json): SHA-256 digests for the packaged files.

Original harness outputs, compilation caches, raw CUPTI activities and validation logs remain under `.benchmarks/three_numbers_20261208/` on the measurement machine. Those directories are not included in this folder. The exported rows retain failed and excluded signatures, exact standalone timing pairs, final model pairs and per-call graph attribution.
