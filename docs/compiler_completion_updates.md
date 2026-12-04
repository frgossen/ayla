Final TCGEN05 completion now publishes older accumulator writes from the same engine and issuer without requiring a scheduling attribute. It does not complete a different issuer's writes, retire another event observation, or release input-bank storage.

TMEM deallocation moves past independent output work while remaining before the next TMEM allocation. Rolled-loop peeling and unrolling retain values defined outside the generated loop. Shared-bank staging recognizes column-major banks. Fragment lowering uses the bit within an eight-warp group, and transposed STMatrix stores retain the root allocation's physical block width. Affine index division and remainder fold when their scale is divisible by the constant divisor.

These changes preserve existing round-robin schedules and routing tables. Optional decoder, L2 placement, Stream-K, tail-trimming and alternative writeback-swizzle experiments are outside this change.

The selected 1152x768x3072 FP16 kernel has exactly the same PTX as the version measured on B200: 1.65% lower cold latency and 2.39% lower warm latency than the prior committed compiler, using the unchanged route. This is one measured route, not a universal speedup. Regression tests cover completion ownership, event lifetime, external values during loop transforms, constant index arithmetic and physical fragment addressing.
