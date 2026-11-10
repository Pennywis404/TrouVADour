# Alignment and presentation verification — 10 November 2026

**Boundary calibration and completed warm-starts on 100 and 720 examples did not fix the
requested scenes: a1, a2, a3 and a4 each passed 0/3 complete-scene semantic checks.** The
720-example run raises fixed-DEV operation F1 from 0.085714 to 0.131579, with five of 43
gold-operation hits and zero exact DEV examples. Its a4 replay recovers a yellow house for
example 31, while both trees remain absent. Cached/online feature comparisons show matching
frame counts, near-identical float16 values and zero best frame shift. The Kenney environment
improves presentation independently of these decoding failures.

## Boundary control and calibration

The [example-31 diagnostic](../data/runs/live/diagnostic-20261110-ex31-boundaries.json)
holds cached acoustic vectors fixed. Gold TTS boundaries produce the expected yellow house,
right tree, mirrored left tree and commit, with either KV caching enabled or disabled.
Replaying the recorded a1 CTC partitions produces the live failure: the house and one left
tree. This establishes that partition changes are sufficient to cause this case's failure;
it does not establish decoder adequacy on other audio or exact equivalence of cached and
online encoder features. The gold-boundary control is offline, not a streaming result.

The [calibration report](../data/runs/boundary-calibration-20261110-a1/report.json)
fits candidates on **100 TRAIN examples / 1,443 words** and selects on **13 VALID examples /
204 words**, without TEST supervision. Selection uses VALID error after rounding endpoints
to the projector's 160 ms grid. It chooses the constant correction **−0.400 s**, rather than
the fitted linear candidate.

| Split | Endpoint MAE, raw → selected | 160 ms grid endpoint MAE, raw → selected |
|---|---:|---:|
| TRAIN | 373.7 → 98.5 ms | 366.2 → 103.0 ms |
| VALID | 393.7 → 114.5 ms | 386.7 → 114.5 ms |

Coverage is restricted to CTC text that exactly agrees with the saved split words: 720 of
1,897 available TRAIN cases qualify, of which 100 are selected deterministically by hashed
key order; only 13 of 50 VALID cases qualify. Calibration evaluates the frozen CTC head on
full cached features. These numbers therefore do not measure online-prefix timing, CTC text
errors, semantic accuracy or independently recorded human speech.

At runtime, [BoundaryPolicy](../audio-bridge/boundary_calibration.py)
uses CTC offsets, committed word index and known final-word status. The chosen endpoint is
`max(0, (end_offset + 1) * 0.08 - 0.400)`, then rounded to an exclusive projector pair,
kept monotonic and clipped to available frames. No reference alignment enters the live path.
CTC words remain boundary labels and trace/UI metadata; the acoustic decoder receives
projected frames, the initial scene and prior responses, **not a transcript prompt**.

The selected [policy.json](../data/runs/boundary-calibration-20261110-a1/policy.json)
has SHA-256 `f231f643021e6464afa3b267b8148822e67c3c7c119475fef4cad33765abb467`.
All three a2 client `source.start` events record this hash and the `constant` candidate.
Paired gold timestamps remain in the separate offline `paired_boundaries.json` manifest.

## Progressive recorded-audio acceptance: a1 → a2

Both attempts replay the same three preselected existing English WAVs progressively at
their recorded pace, starting from empty scenes. Both use FastConformer and the existing
`adapters/audio-build` projector/LoRA with Qwen3-4B-Instruct-2507-4bit. a1 uses raw CTC
endpoints; a2 enables the TRAIN/VALID-selected policy. These are single-take development
checks, not an unseen benchmark or a live-human microphone test.

| Case and request | WAV duration | First rendered predicted geometry, a1 → a2 | a2 decoded outcome |
|---|---:|---:|---|
| 28 — house + garage | 6.200 s | 1.580 → 5.505 s | Two houses mirrored across the first house's own center; overlapping houses, garage absent |
| 31 — yellow house + two trees | 7.320 s | 2.134 s → none | All 20 model responses are waits; zero edits and zero predicted geometry |
| 40 — yellow bench, length correction and mirror | 7.480 s | 0.992 → 1.669 s | One yellow `box w=1 h=1 d=1`; benches and correction behavior absent |

The a2 raw edit streams confirm the failures directly: case 28 emits `house1`, a mirror
`house2 axis=x across=house1`, and a commit in one response; case 31 emits nothing; case 40
emits only `+ crate1: box w=1 h=1 d=1 color=yellow`. Improved endpoint MAE did not translate
to improved complete-scene semantics, and case 31 regressed from partial geometry to none.

a1 has 49 requests, eight nonempty responses and ten edit operations; a2 has the same 49
requests, two nonempty responses and four operations. Operations include commits. Both
attempts report zero model errors, committed-CTC revisions and render warnings. This does
not make either attempt semantically successful.

The first-geometry times come from matching-session viewer acknowledgements emitted after
`renderer.render()`, relative to the client's `source.start` wall clock. They verify that
predicted geometry reached the renderer before WAV completion for 3/3 a1 cases and 2/3 a2
cases. They do not measure display scan-out or establish pixel/semantic correctness.
`captured_s` is not used as proof of pre-completion rendering. The summaries deliberately
retain `pixel_and_semantic_correctness: unverified`; the scene assessments above separately
inspect the decoded edit streams against the requests.

Evidence is in the six [acceptance summaries and matching client traces](../data/runs/live)
named `accept-20261110-ex{28,31,40}-a{1,2}-{summary.json,client.jsonl}`, matching server JSONL
sessions, and saved `*-view.jpg`/`*-console.log` files. The [a1 manifest](../data/runs/live/acceptance-20261110-manifest.json)
records input/weight hashes and a1 artifact paths; it is not an a2 manifest. The earlier
[streaming verification](../docs/STREAMING_VERIFICATION_2026-11-10.md)
documents the full baseline evidence chain and reference-label limitations.

## Presentation assets and attribution

[environment.mjs](../viewer/environment.mjs) reuses
the existing Three.js r160 renderer with atmospheric sky, fog, green ground, soft shadows
and ACES tone mapping. Environment objects stay outside the predicted `world` group and
do not count as decoded objects or positive predicted-geometry evidence. No hand-placed
castle or forest substitutes for the decoder's edit stream.

The local [Kenney Nature Kit](https://kenney.nl/assets/nature-kit) supplies only
`tree_default.glb` and `tree_pineDefaultA.glb` as skins for actual predicted `tree` objects.
These two files and the original [CC0 license](../viewer/environment-assets/kenney/License.txt)
are included in the tracked `viewer/environment-assets/kenney` directory, approximately
27 KB total; a clone does not require downloading the ignored 1.9 GB asset collection.
Credit is appreciated but not required. No new asset download or engine migration was needed.

Both skins preload before live connection becomes available. A failed load logs a warning
and leaves the procedural tree fallback. A synchronous builder centers each asset and
normalizes its bounds to `[0.5*h, h, 0.5*h]`; the caller applies DSL scale, position and
rotation once. Fresh materials preserve finish, ghost/revision/commit behavior and original
palette, unless an explicit DSL color overrides it. Local GLB vertex checks passed at
heights 0, 1, 4 and 7.25. A browser smoke check rendered the gold example-31 reference with
tree clones and shadows, without console errors, saved as
[environment-20261110-gold-reference-only.jpg](../data/runs/live/environment-20261110-gold-reference-only.jpg).
**That screenshot is a renderer reference, not a neural prediction or semantic success.**

## a3 warm-start — completed

The 200-step warm-start on **100 TRAIN / the same 13 DEV examples** completed in **8.5 minutes**
under `adapters/audio-build-ctc-20261110-a1`. It uses the frozen −0.400 s policy, batch 4 and
learning rate `1e-5`. Fixed-DEV operation F1 selects **step 50**, which is restored into the
saved adapter; the step-200 checkpoint has DEV loss approximately **0.686** and is discarded.
The [training configuration](../adapters/audio-build-ctc-20261110-a1/config.json) records the
baseline, selection and evaluation history.

| DEV measure | Baseline → selected step 50 |
|---|---:|
| Operation F1 | 0.085714 → 0.089552 |
| Operation precision | 3/27 → 3/24 |
| Operation recall | 3/43 → 3/43 |
| Exact examples | 0/13 → 0/13 |
| Loss | 0.323697 → 0.462806 |

The small F1 increase comes from fewer false operations; it adds no correct operation hits.
Fresh progressive-WAV a3 takes use this selected step-50 adapter, the same boundary policy
and empty initial scenes. All three requested final scenes remain incorrect.

| Case | Reference last-word end | First rendered predicted geometry | a3 decoded outcome |
|---|---:|---:|---|
| 28 — house + garage | 5.200 s | 5.597934 s | Two overlapping 8×8 houses, both centered at `[8, 3.1, 0]`; garage absent |
| 31 — yellow house + two trees | 6.320 s | none | All 20 responses are waits; no predicted objects |
| 40 — corrected yellow benches | 6.000 s | 1.580032 s | One yellow cylinder, `pot1`; benches and corrections absent |

Case 28 emits `at=right_of(house1)` while creating `house1`, then mirrors it across itself
and commits both houses. The interpreter accepts this self-reference and renders the two
coincident houses; it produces no crash or rejected edit. Case 40 emits only
`+ pot1: cylinder r=0.4 h=0.4 color=yellow`.

Across a3 there are **49 requests, 47 waits, two nonempty responses and four operations**,
including a commit. There are zero model errors, committed-CTC revisions, rendering warnings
or rejected edits. These execution counts do not change the **0/3 semantic result**.

The reference last-word endpoints are approximate voicing annotations used only for offline
timing assessment; runtime never reads them. Case 28's first geometry arrives after its
5.200 s reference speech end, despite preceding its padded 6.200 s WAV end. It therefore
receives no credit for rendering before speech completion. Case 40 renders before its
6.000 s reference speech end but renders the wrong requested object. Viewer acknowledgements
remain renderer-call evidence rather than proof of display scan-out or semantic correctness.

The [a3 summaries and client traces](../data/runs/live) are named
`accept-20261110-ex{28,31,40}-a3-{summary.json,client.jsonl}`. Matching server sessions are
`0ee189f4433b` (28), `57cc0772067f` (31) and `2a5982c3b8a9` (40). These are repeated development
diagnostics on previously inspected recordings, not an unseen benchmark or human-speech test.
The a1/a2 results above remain attached to their original adapter and boundary policy.

### Cached/online feature parity

CPU comparisons of the saved a3 online features against the original cached arrays find
matching `(T, 512)` shapes, no unmatched tail, and **best shift zero frames** in every case.
Both inputs are float16. Full-array metrics are:

| Case | Frames, cached = online | Mean row cosine | Relative RMSE | Maximum absolute difference |
|---|---:|---:|---:|---:|
| 28 | 79 | 0.999999999851 | 1.72247×10⁻⁵ | 2.44141×10⁻⁴ |
| 31 | 93 | 0.999999999849 | 1.77972×10⁻⁵ | 2.44141×10⁻⁴ |
| 40 | 95 | 0.999999999639 | 2.70644×10⁻⁵ | 4.88281×10⁻⁴ |

The reports are `accept-20261110-ex{28,31,40}-a3-parity.json` in the
[local evidence directory](../data/runs/live). All pass the documented engineering
near-identity screen. This argues against a substantial encoder-feature mismatch on these
three recordings; it does not establish bitwise equality, universal feature parity or
identical decoder outputs. No alignment or model weight is changed by the comparison.

### Broader controlled supervised adaptation — completed a4

The separate **200-step run on 720 TRAIN / the same 13 DEV examples** completed in
**9.9 minutes** under `adapters/audio-build-ctc720-20261110-a1`. It retains the original
constant-policy bytes and the same optimization settings; no boundary policy is refitted
or reselected. Fixed-DEV operation F1 selects **step 100**, restored into the saved adapter.
The [adapter notes](../adapters/audio-build-ctc720-20261110-a1/README.md) describe the coupled
checkpoint/policy experiment; the original default weights remain separate.

| DEV measure | Baseline → selected step 100 |
|---|---:|
| Operation F1 | 0.085714 → 0.131579 |
| Operation precision | 3/27 → 5/33 |
| Operation recall | 3/43 → 5/43 |
| Exact examples | 0/13 → 0/13 |
| Loss | 0.323697 → 0.329298 |

Three fresh a4 progressive-WAV takes and UI captures use this selected adapter and the
identical frozen policy, with empty initial scenes. They establish **0/3 complete-scene
semantic success** despite the higher DEV operation F1.

| Case | Reference last-word end | First rendered predicted geometry | Actual final viewer state |
|---|---:|---:|---|
| 28 — house + garage | 5.200 s | 5.278825 s | One 6×6 house centered at `[6, 2.7, 0]`; garage absent |
| 31 — yellow house + two trees | 6.320 s | 2.127906 s | One yellow 6×6 house; both trees absent |
| 40 — corrected yellow benches | 6.000 s | 1.543633 s | One yellow window/panel (`win1`, `w=1 h=1.2`); benches and correction absent |

Case 28 again creates `house1` with the accepted self-reference `at=right_of(house1)`, then
emits `commit house1, roof`. Case 31 emits only the yellow house. Case 40 emits
`+ win1: window w=1 h=1.2 color=yellow`. These outcomes come from the actual matching-session
viewer acknowledgements and captured UI, alongside the raw model output.

a4 contains **49 requests, 46 waits, three nonempty responses and four operations**, including
a commit. Model errors, committed-CTC revisions, rendering warnings and rejected edits are
all zero. Geometry reaches the renderer before WAV completion in all three cases, and
before the supplied reference speech end in cases 31 and 40. Case 28 misses its reference
speech deadline by approximately 79 ms; trailing WAV silence gives it no pre-speech-end
credit. Approximate TTS speech-end annotations remain offline evaluation inputs only.

The summaries are `accept-20261110-ex{28,31,40}-a4-summary.json`, using both WAV duration and
reference speech end. Matching server sessions are `bddf33cca396`, `ce01c98da502` and
`508732524e60`. Each case also has the actual client trace, saved online features, final
`*-view.jpg` and timestamped `*-capture/frames.json` plus image sequence. The
[a4 artifact manifest](../data/runs/live/acceptance-20261110-a4-manifest.json) records their
hashes, model/config/policy/audio hashes, all 386 UI-capture frame hashes, and the final
actual viewer event. Its scene state is not reconstructed by a scripted edit replay.

New a4 CPU parity reports again pass the engineering near-identity screen: cached/online
frame counts are 79/79, 93/93 and 95/95, with no unmatched tails and best shift zero.
These repeated development diagnostics do not establish unseen-test or human-speech quality.

## RL/Tinker decision

Tinker supports [SFT and RL](https://tinker-docs.thinkingmachines.ai/tinker/sdk-cheatsheet/).
Its [audio recipe](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/audio/) uses
Inkling/Smallaudio with WAV, MP3 or FLAC and eager DMel input; it does not demonstrate
incremental responses before audio ends. The [public input schema](https://github.com/thinking-machines-lab/tinker/blob/1e5777ef1e0bb2bae6d9b8d63a6144eec405377d/src/tinker/types/model_input_chunk.py)
lists text, image and DMel chunks. **Inference:** direct replacement of the custom
FastConformer → projector → Qwen path is unconfirmed; arbitrary projector inputs are not
established by these sources.

The 200-step experiment on 100 TRAIN / 13 DEV examples already shows overfitting: TRAIN
loss falls from 0.131 to approximately zero while final VALID loss rises from 0.324 to
0.686. Selected checkpoint 50 changes DEV operation F1 from 0.085714 to 0.089552, with the
same three of 43 gold-operation hits and zero exact examples out of 13. This does not
establish that RL or simply more examples will solve the failure.

First make causal training features consistent with streaming inference, diversify clean
source families, split by source family, and correct labels. A later RL reward should
verify scene objects, relations, color, corrections, latency and absence of false objects;
syntax alone is insufficient. No paid cloud job was launched.
