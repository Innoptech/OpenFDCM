# DT3 evaluation scheduling

## The problem

`FeatureMap::evaluate(templates, translations)` is already a *batch* primitive,
and `OptimizeStrategy::optimize(templates, alignments, featuremap)` already
receives the whole template vector. The implementations threw that shape away:
they looped over templates and evaluated one `(template, translation)` pair at a
time, parallelising across templates with a CPU thread pool.

That is the right shape for a CPU map, where a score costs microseconds, and the
worst possible shape for a device-resident map, where every call pays a fixed
cost (workspace mutex, host packing, upload, kernel launch, synchronisation)
measured at about 0.23 ms. In mfdetect this made GPU candidate evaluation cost
1353 ms per capture against 24 ms on CPU, while the GPU map itself builds 2.5x
faster.

## The rule

**The algorithm decides which scores it needs; the backend decides how they are
computed.** No caller should ever have to know that evaluation is batched, and
no strategy should contain a per-candidate `evaluate` call on a batched backend.

## The design

1. `FeatureMap` exposes one capability query next to `evaluate`:

   ```cpp
   /// True when one batched evaluate() call is much cheaper than many small
   /// ones (device-resident maps). Strategies use it to pick their schedule.
   [[nodiscard]] bool prefersBatchedEvaluation() const noexcept;
   ```

   `Dt3Cpu` returns false, `Dt3Gpu` returns true.

2. The 1D line search exists in two schedules that share the same score-reading
   code, so there is one rule and not three copies:

   - `optimizeIncremental`: today's per-template, early-breaking walk, parallel
     across templates on the thread pool. Used when the map does not prefer
     batching.
   - `optimizeLockstep`: all templates advance together. Each step issues one
     `evaluate` call covering every still-active template; a template stops as
     soon as its score does not improve, which is exactly the incremental early
     break. Used when the map prefers batching.

   Both schedules return identical `OptimalTranslation` results: the early break
   only decides which scores are read, never which one is best. A test asserts
   their equality on a fixed scene.

3. Workspaces (active indices, translations, scores) are RAII members owned by
   the strategy, sized once and reused. No globals, no static mutable state. The
   device map keeps owning its own evaluation workspace; with lockstep
   scheduling its mutex is taken once per step instead of once per candidate.

4. The public API is unchanged: `search`, `optimize`, `FeatureMap`, and the
   strategy types keep their signatures, so callers such as mfdetect need no
   change.

## What this is not

Not a new optimizer, not a change of algorithm, not a CUDA-specific code path in
the strategies: the schedule is chosen from the map's capability, and the CPU
map keeps the schedule that is fastest for it.
