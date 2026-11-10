# TrouVADour synthetic-data review — 10 November 2026

## Decision for tonight

The generation pipeline is a reasonable prototype foundation. Its main unverified parts are
semantic label quality, evaluation independence and the match between training and live audio
boundaries. Fix and measure the streaming path before buying compute or generating more data.
This review did not generate examples, train a model or run new inference.

## What was built

1. [Minecraft ingestion](../data-gen/ingest/minecraft.py) extracts human Architect instructions
   from the [Minecraft Structured Dialogue Corpus](https://huggingface.co/datasets/linagora/MinecraftStructuredDialogueCorpus),
   preserving source IDs, dialogue IDs and three previous instructions for context.
2. [The generator](../data-gen/generate.py) asks a Claude teacher to transpose seeds into a
   constrained scene-edit language. Personas, worlds, complexity and disfluencies vary.
3. [The prompt](../data-gen/prompts/system_v0.3.1.txt) asks that same teacher to provide the
   utterance, initial scene, edits and markers for the first word at which each edit is allowed.
4. [Validation](../data-gen/validate.py) rejects malformed syntax, bad references and marker
   mismatches. It explicitly does not establish that the edits match the utterance's meaning.
5. [Streaming conversion](../data-gen/make_streaming.py) makes word-by-word examples. Audio
   synthesis supplies 2,180 utterances across 25 ElevenLabs voices. Training segments use the
   TTS character timestamps through [c5_data.py](../audio-bridge/c5_data.py).

## Findings from the saved corpus

| Check | Observation | Meaning |
|---|---|---|
| Exact seed IDs across audio train/validation/test | No overlap found | Individual seed turns are separated. |
| Exact saved utterances | No cross-split collisions found | Exact deduplication is useful, but does not prove family independence. |
| Original source dialogues | 116 of 120 test dialogues also occur in training; 45 of 46 validation dialogues also occur in training | Current scores measure new turns within mostly familiar source conversations. They do not establish unseen-dialogue generalization. |
| Speakers | All 25 synthetic voices occur in training and test | No speaker-held-out or human-microphone result is established. |
| Teacher provenance | One unrequested seed ID was found in accepted output | Validate returned seed membership, uniqueness and cardinality before future generation. |
| Semantic quality | Teacher labels pass structural checks without independent semantic review | A syntactically valid target can still be wrong or require information not yet spoken. |
| Timing | Training uses TTS endpoints; runtime estimates boundaries from streaming CTC | This distribution difference needs an explicit diagnostic. The runtime must not use gold alignment. |

The source-dialogue overlap comes from splitting generated examples randomly, rather than
partitioning source families before augmentation. It does not mean every example is duplicated
or that existing scores are meaningless; it limits the generalization claim they support.

## Practical changes

For tonight:

- Preserve the existing test set and report its limitations; do not reshuffle it after looking
  at results or call previously inspected examples a new blind test.
- Run the repaired acoustic stream on the three preselected recorded inputs and preserve
  every result, including failures. A recording replay is labelled as such.
- Freeze five to ten independently written commands before testing the microphone. Manually
  specify the expected scene changes, including a correction and a no-action instruction.
- Measure syntax validity, final-scene agreement, time to first edit and successful rendering
  separately. A correct final scene produced after speech ends does not prove streaming.
- Trace input time and wall time separately: a backlogged audio pipe can make `captured_s`
  look early even when the model result arrives after the physical utterance ends.

For the next data/training pass:

- Split by original dialogue/family before teacher generation and audio augmentation.
- Reserve unseen synthetic voices and independently recorded human speech.
- Review a stratified sample for semantic correctness, ambiguous references, corrections and
  whether each edit is justified by its audio prefix. Record disagreements and rejected labels.
- Check requested seed IDs against returned IDs, and save prompt/config hashes with provenance.
- Compare gold TTS boundaries with boundaries produced by the actual online frontend. Train
  with the intended runtime segmentation when the diagnostic shows a material mismatch.
- Select prompts/checkpoints on development data; use a frozen final set once for reporting.

## What the research supports

[1: Self-Instruct](https://aclanthology.org/2023.acl-long.754/) describes generating instruction
data with filtering for invalid and similar examples. It supports a filtered synthesis workflow;
it does not certify these scene-edit labels.

[2: Generating Synthetic Audio Data for Attention-Based Speech Recognition Systems](https://doi.org/10.1109/ICASSP40776.2020.9053008)
reports controlled experiments using synthetic speech for ASR. That is evidence that synthetic
audio can be useful, not that performance on these TTS voices transfers to a live microphone.

[3: Rethinking Benchmark and Contamination for Language Models with Rephrased Samples](https://arxiv.org/abs/2311.04850)
illustrates why exact-text checks alone can miss related benchmark material. Dialogue-family
separation here is an evaluation design recommendation, not a claim that this paper measured
TrouVADour.

These papers were located through Consensus and their records were fetched before use. Code
and corpus findings above come from this checkout, independently of those papers.

## Compute and environment

The actual FastConformer checkpoint uses `normalize: NA`. Installed NeMo code and the
[official streaming configuration](https://github.com/NVIDIA/NeMo/blob/v2.4.0/examples/asr/conf/fastconformer/hybrid_cache_aware_streaming/fastconformer_hybrid_transducer_ctc_bpe_streaming.yaml)
do not support the earlier suspicion of full-utterance mel normalization. No normalization
change or retraining is justified by that suspicion.

[HF Jobs](https://huggingface.co/docs/hub/jobs-overview) can run isolated CPU/GPU workloads.
No job was launched. Current [pricing](https://huggingface.co/docs/hub/jobs-pricing) is billed
by the minute; a paid job should follow a concrete experiment with an explicit budget and timeout.

[Current MLX documentation](https://ml-explore.github.io/mlx/build/html/install.html#cuda)
includes Linux CUDA support. This repository still hardcodes NeMo's MPS device and uses a
custom projector plus MLX adapters, so Linux compatibility needs a smoke test and device
adaptation. A remote environment is not an already verified replacement for the Mac pipeline.
