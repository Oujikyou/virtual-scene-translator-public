# Composition target version 1

The offline model predicts `composition_skeleton`, an image composition rather
than a list of Cube/Cylinder transforms. This target is identical for quick,
balanced and detailed generation. Geometry expansion runs locally afterward.
Entity outlines are refined by local image masks before expansion. The original
model target and pixel-source report remain separate checkpoints; unconfirmed
regions are shown as drafts. Routes, water and openings retain their topology.
Quick mode may split the refined base into up to 12 rule regions from tone and
long edges. These are not new model predictions or training targets. The base
and partition are cached separately; balanced/detailed modes restore the base.
Open display paths omit auxiliary polygon closure edges, while geometry keeps
its closed regions. A tone difference alone never creates a passage or depth.
`team_training/examples/synthetic_composition.sample.json` is an invented example;
it is **not** a label for a training screenshot.

## Teacher target

The top level has exactly `version`, `summary`, `focus`, `groups`, and `links`.
`version` is integer 1, `summary` is at most 320 characters, `focus` is an image
point `[u,v]` or null, and all image coordinates are normalized to 0..1000.
Describe the visual center and the broad spatial composition before small props.
Use one group for a coherent tree canopy or mountain mass. Smooth the tree-top
outline; do not reproduce each branch, leaf, or texture edge.

Teacher import supports 1..16 groups for compatibility. New annotations and
model inference normally use 3..8 groups, with integer image anchors. Use short
depth/thickness ratios, usually tenths, instead of long fractional values.

Each of 1..16 groups has exactly these fields:

| Field | Meaning |
| --- | --- |
| `id` | Stable `[a-z][a-z0-9_]{0,31}` identifier. |
| `category` | `terrain`, `path`, `bridge`, `tree_group`, `building`, `mountain`, `rock`, `landmark`, `opening`, `water`. Selects a fixed geometry macro. `landmark` describes the static silhouette of a statue, large creature, radar or other focal object without pretending it is terrain. |
| `depth` | `foreground`, `midground`, `background`: visible scene organization. |
| `role` | `visual_center`, `frame`, `guide`, `passage`, `support`, `mass`, `negative_space`. |
| `outline` | A simple, unclosed polygon of 3..8 image anchors describing the broad visible envelope. |
| `spine` | Empty or 2..6 connected image anchors. Mandatory for a path or bridge; optional for a dominant tree trunk. |
| `depth_scale` | `[near,far]`, ordered reference-distance ratios, each 0.35..12. Bottom image anchors use near; top anchors use far. A facade can use equal values. |
| `thickness_scale` | 0.02..4 times reference height. Terrain/path/bridge slab thickness; solid mass longitudinal depth. |

Openings use `negative_space` and produce no solids. Their protection is local
to the authored depth interval: an explicitly farther backdrop can remain
visible through a gate or canyon slot. Ground/water support extending beyond
the entrance also remains visible; it does not fill the passage cavity. A route
can reach its declared `leads_to` destination without that destination being
silently deleted as a stray obstruction. Water uses a thin Cube
surface (at most 0.04 times reference height), as requested for the blockout;
its role can be `support`, `guide`, `mass`, or another non-void role. The explicit path
spine preserves route continuity; a mountain mass cannot silently fill its
image corridor. Avoid giving one group an outline that contradicts an opening
or passage. `depth` expresses semantic depth organization; `depth_scale`
supplies the separate uncertain geometry assumption, so changing scale never
silently changes the image grouping.

Links are at most 24 objects `{from,to,type}`, referencing existing, distinct
groups. `type` is `leads_to`, `frames`, or `connects`. They retain visual intent
for inspection and supervision; they do not invent geometry or alter the
teacher's anchors. A `connects` relationship should also have physically
meeting spine endpoints in the authored view.

## Independent camera and reference metadata

`composition_metadata` has this separate contract. It is not part of the model
composition target and has no requested detail level:

```json
{
  "version": 1,
  "image_size": [1920, 1080],
  "camera": {"horizontal_fov_deg": 90, "pitch_deg": 18},
  "reference": {"height_cm": 170, "bbox": [460, 540, 520, 800], "pose": "standing"}
}
```

`horizontal_fov_deg` is 35..110; `pitch_deg` is -15..45 degrees downward.
Reference height is 1..10000 cm. `bbox` is image-normalized
`[left,top,right,bottom]`; a visible reference uses `standing` or `seated`.
Without a reference use `bbox: null, pose: "none"`. Seated visible height is
0.6 times standing height. A visible reference calibrates camera distance from
its image extent. Otherwise the distance is estimated as 8 times reference
height. There is no attempt to identify a source camera from one screenshot.
The camera is centered at world origin, X forward, Y right, Z up; its projection
is reversible and FOV/pitch are explicit. Certain extreme combinations of
camera estimate and anchors put rays behind the camera and are rejected.

## APIs and generation invariants

```python
from composition_contracts import validate_composition_skeleton, make_composition_metadata
from composition_geometry import composition_to_scene, composition_to_plan, composition_camera

skeleton = validate_composition_skeleton(teacher_target)
metadata = make_composition_metadata(image_size=(1920, 1080), reference_height_cm=170)
scene = composition_to_scene(skeleton, metadata, coarseness="coarse")
plan, fit = composition_to_plan(skeleton, metadata, coarseness="fine", source="local")
```

`coarse`, `medium`, `fine` correspond to quick, balanced, detailed; aliases
`fast`, `balanced`, `detailed` are accepted by the geometry API. All modes keep
the same `comp_{group_id}_core_*` IDs and exact transforms. Detailed generation
adds macro accents after constructing the complete core. It does not shorten
the model target or discard groups to meet a fixed object-count tier. The
scene's existing 200-object limit applies. If the core exceeds it, conversion
fails explicitly and asks for simpler grouping, instead of truncating topology.

`composition_to_plan` returns the existing validated `TranslationPlan` plus a
fit report. Reports preserve focus, groups, relationships, and camera premises;
measured bounds and opening blockers help review the result. No operation in
these modules reads an image, calls an API/model, executes model-generated code,
or sends anything to UE. Reprojected bounds measure only envelope fit, not
semantic correctness or successful reconstruction.

## Independent inference adapter

`CompositionVision(base).analyze_skeleton(image_bytes, instruction, image_size,
reference_height_cm=170, compute_mode="auto", coarseness="medium")` returns
`(skeleton, metadata, plan, fit, analysis_preview)`. The caller owns real image
dimensions, reference height and placement instructions. Person bbox is null
until a separate reference annotation is available. The adapter reads only the
`composition_skeleton_v1` installation contract. `snapshot()` reports that new
training is being prepared when no new model is installed; old complete-plan
weights are not presented as a composition model.

All modes use `COMPOSITION_SYSTEM_PROMPT`, the same constrained schema, 8192
context tokens and at most 3072 output tokens. The fixed model schema uses
3..8 groups and whole-number 0..1000 anchors. Short enum values constrain depth
and thickness ratios to avoid decimal-output runaway. CPU-only synthetic
preflight currently fits 4 groups in 1403 total tokens; the actual longest
complete teacher answer still requires dataset preflight before training and
release. Budgets must not be justified by truncating a teacher target.

`composition_to_analysis(skeleton)` preserves the image `outline` and `spine`
for the frontend. Its regions carry `category`, `role`, and `solid`, with
`kind: "opening"` and `solid: false` for openings, and `kind: "water"` with
`solid: true` for the thin water surface. `source` is `composition_skeleton`.
This separate preview must not go through the old solid-only silhouette
validator, which rejects these kinds and discards composition fields.

Per-request streaming guards reject duplicate group IDs, identical polygon
envelopes (including rotated corner order/reversed winding), excess groups,
and long numeric lexemes. Completed output still passes strict JSON and schema
checks. `CompositionOutputError` retains bounded `partial_content`, engine
counters and `as_metadata()` alongside its failure stage/reason; it is an
`InferenceOutputLimit` for existing failure artifacts. Invalid or incomplete
model JSON is never repaired, silently replaced, or sent through UE generation.

## Legacy migration

Existing v1 complete `TranslationPlan` geometry stays importable through
`validate_plan`. `adopt_legacy_plan(old_plan, authored_skeleton, metadata)`
preserves the old plan and associates a newly authored skeleton. The author
must inspect the actual screenshot. There is deliberately no automatic
Transform-to-composition conversion: object coordinates do not reveal visual
center, framing intent, or an occluded passage. A training label must be a real
teacher annotation or a teacher answer explicitly containing this schema.
