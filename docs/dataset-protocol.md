# Dataset protocol

Which data is used for training, fine-tuning, checkpoint selection and testing. The machine-readable version is [`data/mixes.yaml`](../data/mixes.yaml); `python scripts/check_mixes.py` verifies it against the files on disk.

All datasets are Jirka Mayer's solo-staff exports in `/lnet/troja/work/people/mayer/ijdar/datasets`, with his splits and labels. Own datasets with own labels (the Smashcima layout sets, `authentic-solo-*`) are not part of this protocol: their labels differ from his, so their numbers are not comparable.


## Rules

1. **Train only on `train` splits.** No validation or test split is ever trained on.
2. **Select checkpoints on OmniOMR `validation` only**, all 218 staves. Never on Dolores validation or OLiMPiC scanned validation: the released Zeus AYCE model trained on those two.
3. **Test on the whole test suite**, each set reported separately: OmniOMR, OmniOMR rendered, Dolores, Dolores rendered, OLiMPiC scanned, OLiMPiC synthetic.
4. **Compare only within one protocol.** A single-stage number is not comparable with a two-stage number.
5. **Same budget and augmentation** for every model within a protocol.
6. **At least 3 seeds, each covering the whole pipeline.** The base stage is retrained per seed.


## Protocols

| Protocol | Base mix | Fine-tune | Compares with | Reference SER on OmniOMR test |
| --- | --- | --- | --- | --- |
| `single-stage` | `orig3` (29,025 staves) | none | HanNoReE v1.0.0 (MuSViT + Zeus decoder) | 15.5 |
| `two-stage` | `nosmash-withomni` (35,749) | OmniOMR train (695) | Zeus `smc-nosmash-withomni-ft` | 24.7 |
| `two-stage-smashcima` | `gboth-s1-withomni` (70,159) | OmniOMR train (695) | Zeus `smc-gboth-s1-withomni-ft` | 26.8 |

The Smashcima effect is the difference between `two-stage` and `two-stage-smashcima`. These two mixes differ only by the Smashcima sources.

The references are not yet reproduced here. HanNoReE was trained on a separate MusiCorpus export, so its splits and labels should be checked against Jirka's folders before its number is quoted beside ours.


## Mixes

| Source | Kind | Train staves | `orig3` | `nosmash-withomni` | `gboth-s1-withomni` |
| --- | --- | ---: | :---: | :---: | :---: |
| OLiMPiC synthetic | born-digital | 22,036 | x | x | x |
| Dolores | handwritten scan | 6,294 | x | x | x |
| Dolores rendered | born-digital | 6,031 | | x | x |
| OmniOMR | handwritten scan | 695 | x | x | x |
| OmniOMR rendered | born-digital | 693 | | x | x |
| OLiMPiC Smashcima, copy 1 | Smashcima | 21,024 | | | x |
| Dolores Smashcima, copies 1 and 2 | Smashcima | 12,066 | | | x |
| OmniOMR Smashcima, copies 1 and 2 | Smashcima | 1,320 | | | x |

Counts are staves whose image exists on disk; some renders failed, so the rendered and Smashcima sets are slightly smaller than their originals.


## Known limits of the data

- **Splits are page-level, not document-level.** No page crosses splits, but about 70% of OmniOMR test staves and 66% of Dolores test staves come from a document that also has pages in train (documents inferred from folder names). Test scores on these two sets measure new pages by known writers. Only OLiMPiC has fully unseen pieces. This is Jirka's deliberate default and affects every model equally.
- **OmniOMR test has 257 staves.** Seed noise in the earlier C-RADIO runs was 2.2 to 2.4 SER points on it.
- **Smashcima glyphs for OmniOMR come from OmniOMR train pages.** Test stays clean; cross-validation over OmniOMR would be contaminated.
- **OLiMPiC scanned exists only as Zeus pickles** in this folder, with no train split.


## What the earlier cradiov4 runs did differently

- Study B trained on `orig3` but was compared with Zeus `nosmash-withomni`, which also has the rendered sets.
- The Smashcima comparison was `orig3` against `gboth-s1-withomni`, which adds rendered images and Smashcima at once. `nosmash-withomni` was never run.
- Both seeds started from one shared frozen base.
- Base stages saw about 240k samples with no augmentation, against 7.5M with augmentation for Zeus.
- Only OmniOMR test was reported.

## Metrics

Every reported model gets both, from its selected checkpoint:

| Metric | Tool | Test sets |
| --- | --- | --- |
| SER on LMX | `hannoree train` / `slurm/evaluate.sh` | the whole test suite |
| OMR-NED | musibench (`slurm/benchmark.sh`), musicdiff 6.0 | OmniOMR staves |

- `slurm/train.sh` runs musibench when the training is complete. For any other checkpoint, submit `slurm/benchmark.sh`.
- All compared models are scored by the same musibench commit and musicdiff version: the version changes the values.
- musibench scores 260 OmniOMR test staves, the SER test set has 257 (it leaves out 3). musibench's own SER skips the
  same number, and reproduces ours: 15.57 for HanNoReE v1.0.0, whose OMR-NED is 27.68.
- Only `splits.json`. Of the 20 test pages of `splits.book-consistent.json`, 14 are in our training split and 3 in
  validation.
- LMX has no lyrics here, so no model predicts them and OMR-NED charges all of them. It affects all LMX models alike,
  but not a comparison with a system that reads lyrics.
- Checkpoints are selected on validation SER, never on OMR-NED of the test split.
