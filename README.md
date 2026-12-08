# Kandinsky 2.2 Generation Pipeline

DIMER-oriented pipeline for **Kandinsky 2.2 Text-to-Image** (`kandinsky-community/kandinsky-2-2-decoder`, the 1.25 B-parameter UNet diffusion model for 512 × 512 and 1024 × 1024 text-to-image generation), pinned to an immutable Hugging Face revision together with the shared `kandinsky-community/kandinsky-2-2-prior` and a CLIP scorer for evaluation. The repository exposes seeded text-to-image generation, a held-out denoising-loss and CLIP-scored evaluation beside a leave-one-out real-photo reference line, a captioned-image contract with explicit limits, a bounded LoRA fine-tuning contract with a portable safetensors adapter, a `MODEL_CARD.md` at DIMER Model Card Specification 1.2, and a standalone `E2E` tutorial at DIMER Notebook Specification 2.2.

## Upstream alignment

- Model: `kandinsky-community/kandinsky-2-2-decoder`
- Revision: `9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3`
- Prior: `kandinsky-community/kandinsky-2-2-prior` at `9fc51ad5732afc5d031724219d22e6c42179c5a8` (shared prior model, CLIP text encoder, CLIP ViT-G image encoder); scorer `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` at `1a25a446712ba5ee05982a381eed697ef9b435cf` (evaluation only)
- Upstream weight license: **Apache-2.0** for both decoder and prior; MIT for the scorer
- Upstream task: text-to-image generation at 512 × 512 — a two-stage latent diffusion system: prior maps text to CLIP image embeddings, and decoder UNet denoises latents conditioned on image embeddings
- Runtime: `diffusers==0.40.0` + `transformers==5.20.2` + `peft==0.21.0` + `torch==2.14.0` — every weight file is safetensors, **nothing is unpickled and no Hub-hosted code is executed**
- Repository adaptation: **E2E** (bounded LoRA fine-tuning of the UNet attention projections on captioned images, with a portable safetensors adapter)

## Two things to know before you start

**The prior pipeline is loaded once, used once and released.** The prior pipeline takes ~7 GB in float16 — releasing it before training leaves the GPU with maximum VRAM headroom for the UNet training graph. `encode_prompts()` encodes text prompts into CLIP image embeddings, and `release_prior()` drops the prior; `generate()`, `evaluate()` and `adapt()` read the prompt cache, and `export_prompt_cache()` / `import_prompt_cache()` hand it to a second pipeline without reloading the prior.

**Generation has no ground truth, and the numbers say what they are.** `evaluate()` reports the held-out *denoising loss* — the training objective on photographs the model never trained on, at fixed timesteps with seeded noise, so the frozen and adapted models see identical inputs. `metrics.score_generations()` reports CLIP prompt similarity, label accuracy, and reference similarity to real photographs; `real_photo_reference()` (the earlier name `real_photo_baseline()` is an alias) reports the same three numbers on the real photographs, each photo's reference similarity measured against the *other* photos of its caption (leave-one-out) — a reference line, not a ceiling: generated images can score above it. None of these is a human judgement of image quality.

## Quick start

```python
from kandinsky_generation_pipeline import KandinskyPipeline, fetch_sample_dataset, sample_prompts
from kandinsky_generation_pipeline.metrics import ClipScorer, real_photo_reference, score_generations

pipe = KandinskyPipeline.from_pretrained(use_lora=True)     # verifies snapshots, loads decoder UNet + LoRA, MoVQ
splits = fetch_sample_dataset()                              # 36 / 12 / 12 pinned CC0 iNaturalist bird photographs, six captions
pipe.encode_prompts(sample_prompts(splits["train"] + splits["validation"] + splits["test"]))
pipe.release_prior()                                         # prior released; image embeddings cached
print(pipe.evaluate(splits["test"])["denoising_mse"])       # frozen model, held-out denoising loss
scorer = ClipScorer()
images = pipe.generate(sample_prompts(splits["test"]), seed=1000)["images"]
print(score_generations(scorer, images, references=splits["test"]), real_photo_reference(scorer, splits["test"]))
pipe.adapt(splits["train"], splits["validation"])            # bounded LoRA fine-tuning, epoch selected by validation loss
print(pipe.evaluate(splits["test"])["denoising_mse"])       # adapted model, identical inputs
pipe.save_artifact("outputs/adapter")
```

## Weights layout

```
weights/kandinsky-2-2-decoder/    README.md  model_index.json  scheduler/  movq/  unet/  dimer-base-manifest.json
                                  unet/diffusion_pytorch_model.safetensors  (git-ignored, 5.01 GB)
                                  movq/diffusion_pytorch_model.safetensors  (git-ignored, 271 MB)
weights/kandinsky-2-2-prior/      README.md  model_index.json  prior/  image_encoder/  text_encoder/  scheduler/
                                  dimer-base-manifest.json  (git-ignored, 10.57 GB)
weights/clip-vit-b-32-laion2b/    config, tokenizer and preprocessor files  dimer-base-manifest.json  model.safetensors  (git-ignored, 605 MB)
weights/inat-birds/               the 60 pinned photographs, cached on first fetch (git-ignored)
```

`from_pretrained()` calls `stage_missing_files()` and `stage_missing_prior_files()` (fetch only absent manifest entries at pinned revisions with `allow_download=True`), then `verify_snapshot()` and `verify_prior_snapshot()` (byte size + SHA-256 of every entry). `docs/WEIGHTS.md` records the provenance of all snapshots and the large-weights gate waiver.

## Sample data

`fetch_sample_dataset()` fetches 60 research-grade iNaturalist photographs of six North American birds (10 per species, CC0 1.0) from the public open-data bucket, each pinned by byte size and SHA-256 in `SAMPLE_RECORDS`. Captions come from one template per species. `build_sample_dataset` draws a seeded 6 / 2 / 2 stratified split per species (36 / 12 / 12) and `check_split_disjoint` asserts no image appears twice. `write_dataset_csv` / `load_byod_dataset` support BYOD workflows.

## Adapter artifacts

`save_artifact(dir)` writes `adapter.safetensors` (the 176 LoRA tensors — rank 8 on `to_q`, `to_k`, `to_v`, `to_out.0` of attention blocks, 1,646,592 parameters) and `manifest.json`. `KandinskyPipeline.from_artifact(dir)` re-verifies snapshots, checks the manifest, scope and digest before deserialising, and rebuilds the pipeline with the trained adapter.

## Tests

```
pip install -e . --no-deps
pytest
```

Tests run offline: temporary manifests, synthetic images, stub UNet, never requiring network weights or heavyweight libraries.

## Tutorial

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kurtvalcorza/kandinsky-generation-pipeline/blob/main/tutorials/kandinsky_generation_colab.ipynb)

`tutorials/kandinsky_generation_colab.ipynb` is declared `E2E` and is **standalone** (DIMER Notebook Specification 2.2 §4): it is generated by `tools/build_notebook.py` from `tools/notebook_template.py` and carries, byte for byte and SHA-256-verified, the package's four modules, the stage runner `tools/tutorial_stages.py`, the hash-locked requirements `tutorials/requirements-colab.lock.txt`, the three snapshot manifests and the licence.

The notebook installs nothing into its own kernel. It downloads a pinned `uv` wheel (checked by size and SHA-256), builds an isolated CPython 3.12.12 environment, and installs the lock into it with `--require-hashes --only-binary :all:`; each stage (`weights`, `prepare`, `encode`, `frozen`, `adapt`, `evaluate`, `reload`, optional `activity`) then runs in its own process and hands results to the next only through files. A hosted runtime's preloaded packages are never replaced, so `Run all` needs no restart. The lock is compiled from the `pyproject.toml` pins for Colab and Kaggle (`uv pip compile pyproject.toml --python-version 3.12 --python-platform x86_64-manylinux_2_28 --generate-hashes --index-url https://pypi.org/simple --only-binary :all: -o tutorials/requirements-colab.lock.txt`); recompile it and regenerate the notebook whenever a pin changes.

## Release status

**Candidate** — The current blob is `35772a6d` (branch `deps/transformers-5.20.2` at `006e3f5`, unpushed; the transformers 5.20.2 / huggingface-hub 1.32.0 lock; not yet on `main`): it differs from `main`'s blob `c4740636` (`c635d58`, the filelock 4.3.3 regeneration of PR #9) only in the carried lock's `transformers` pin (5.17.0 → 5.20.2) with its hashes, the lock and source digests, and the carried source revision (`c499aaa` → `e0d596b`). Its default path passed on a hosted Colab Tesla T4 on 2026-12-08 (Colab CLI 0.8.0 `colab exec -f`, not a browser `Run all`; 11/11 code cells, exit 0, 0 errors, 1168.2 s): the frozen-model figures, label accuracy, train losses, best epoch and reload parity equal the 2026-11-02 run of `980b2968`, and the adapted-model figures differ from it in the third or fourth significant digit, as they did between earlier hosted runs. No DAT20 refusal run was made of `35772a6d`, and no hosted run of `c4740636` was made. The blob `980b2968` (`main` at `a258aae`, the lock-upgrade revision of PRs #6 and #7) passed its default path and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH=/etc`: exactly one `Refused:` line at cell `kandinsky_generation-18`, no traceback, earlier cells clean, VM released) on a hosted Colab T4 on 2026-11-02; those runs and the runs of earlier blobs are history for the current blob (REL14). Blob `59b28920` (code commit `dd08232`), which was the current blob on 2026-10-26 and is history now (REL14), shows a refused BYOD input as one `Refused: <file>: <reason>` line with no traceback and removes the earlier run's results (NOTEBOOK_SPEC 3.0 DAT19/DAT20); passed on a hosted Colab T4 on 2026-10-26: its default path (11/11 code cells, one pass, no restart, 0 errors) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH=/etc`: one `Refused:` line, no traceback). Remaining gates: REL12 (an accepted hosted BYOD input) and REL2 (a browser `Run all`). The runs of blob `6b261feb` and earlier are history (REL14). the tutorial notebook runs in an isolated hash-locked environment; its previous revision passed `Run all` in one pass on Google Colab and on a strict Kaggle T4 run, plus the REL12 BYOD journey, at `256fcb2`, but the notebook was regenerated for the 2026-10-02 review fixes (KGN-M1, KGN-m1..m4), so its blob is no longer the `26a6d018` blob the hosted runs at `256fcb2` executed. Blob `6b261feb` passed the default path in one pass in a Colab CLI sequential execution on a fresh Colab T4 (2026-10-04), history under REL14; see `docs/release-verification.md` and `STATUS.md`.

## Licensing

- Upstream weights: Apache-2.0 (`kandinsky-community/kandinsky-2-2-decoder` and `kandinsky-community/kandinsky-2-2-prior`). Scorer is MIT.
- Tutorial data: iNaturalist research-grade photographs, each CC0 1.0 (observers credited in `samples.py`).
- This repository's code and documentation: Apache-2.0 (`LICENSE`).

## AI Assistance Disclosure

This repository’s code and accompanying documentation were developed with generative AI assistance for code development and technical writing under maintainer direction. The maintainer remains responsible for reviewing the implementation, validating results, and making release decisions. AI assistance does not constitute independent verification, provider endorsement, or release approval.
