# Local pose refinement

`DefaultMatch` ends every search with `detail::refineMatchPoses()`
(`matchstrategies/poserefinement.h`). This note records what it does, why it is
shaped that way, and what it cannot do.

## What it does

1. **Rescore** every returned match with `evaluate()` (the continuous
   evaluator), so that all scores are on one scale.
2. **Refine the 32 best matches** with a deterministic pattern search over the
   image-plane translation and the in-plane rotation. Each of five levels
   evaluates, in one batch, the 3x3 translation neighbourhood combined with a
   rotation of `{-step, 0, +step}` about the template centre, and moves to the
   best strictly improving neighbour. Steps halve between levels.

| Quantity | First level | Total reach |
|---|---|---|
| Translation step | 0.5 px | about 1 px |
| Rotation step | the angle moving the template rim by 1 px (at most 2 degrees) | about 2 px at the rim |

Consequences that the tests pin down: the result is deterministic, a refined
score is never worse than the rescored one, the returned transform stays rigid
(`Match::scale` is preserved), and matches beyond the best 32 are only rescored.

## Decisions

**Rotation is an arc length, not an angle.** A chamfer score responds to how far
the template moves in pixels. Expressing the rotation step as an arc at the
template rim gives a rotation neighbour the same kind of displacement as a
translation neighbour, for a 30 px template as for a 300 px one.

**Rotation is refined only where the score is a sound objective for it.**
`FeatureMap` has a capability query for this:

```cpp
/// True when evaluate() varies continuously with template rotation, so
/// that pose refinement may refine the in-plane rotation on this map.
[[nodiscard]] bool refinesRotation() const noexcept;
```

It defaults to true, which is right for a distance sampled along the template
(`EdgeMaskCpu`, `EdgeMaskGpu`, and wrappers around them). `Dt3Cpu` and `Dt3Gpu`
return false: DT3 scores each template line on the orientation channel nearest
its direction, so the score steps whenever a rotating line changes channel. On
an exact synthetic scene the DT3 score was 2141 at the true angle and 1246 a
quarter of a degree away; refining against that would trade a correct rotation
for a quantisation artefact. On DT3 maps the search is translation-only.

**Neighbours are batched per rotation.** The neighbours of a pose that share a
rotation are submitted as one template with up to nine translations, because
`evaluate()` renders a template once for all of its translations. For 32 poses
this made one level 13x cheaper on a device-resident edge mask (10.4 ms to
0.8 ms) and 2x cheaper on the CPU one.

**32 matches, not 4.** A search returns several hypotheses per object instance,
and a scene can hold twenty instances. Refining four matches left most instances
unrefined and ranked them against refined ones on scores that are not
comparable. The count was chosen on the T-LESS benchmark (141, 142 and 145
correct scenes out of 150 for 4, 16 and 32 refined matches) and checked on the
independent custom dataset.

## Limits

- **Out-of-plane rotation is not refined, and cannot be here.** A template is an
  opaque 2D line set: a `Match` reports a template index and an image-plane
  transform, and the client derives the 3D orientation from those two. Nothing
  in that contract can express a view between two templates. On T-LESS with 48
  views per model the out-of-plane error (about 10 degrees median) dominates the
  in-plane one (under 1 degree); a denser template set, or a 3D refinement in
  the client, is where the remaining accuracy is.
- **Cost grows with the template length and the number of refined matches.**
  The search evaluates up to 26 neighbours per pose and level. That is a few
  milliseconds per search on a device-resident map, but tens of milliseconds on
  the CPU edge mask for a long template (about 1700 samples).
- **A better score is not always a better pose.** Refinement lowers the score of
  wrong hypotheses too. A client that ranks detections on this score alone can
  see a correct detection displaced by a wrong, better-fitting one.
