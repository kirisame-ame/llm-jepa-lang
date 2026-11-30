# LLM-JEPA

## Set Up

See `setup.sh`.

**NOTE**: Do NOT run `setup.sh` directly. Read the file, choose the configuration for your envirnoment, and execute the relevant commands manually.

<a id="stp"></a>
## Semantic Tube Prediction

The fine-tuning script is in `stp.py`. A convenient driver script, `run_stp.sh`, provides `run_regular()` for standard fine-tuning, and `run_stp_jepa()` for Semantic Tupe Prediction fine-tuning.

General flags:

*   `--linear=random_span` for Semantic Tube Prediction.
*   `--linear_predictor` for training a linear predictor.

Ablation study flags:

*   `--linear=e2e` for Two View in ablation study.
*   `--random_span_mask` and `--random_span_mask_recover` for Mask in ablation study.
*   `--linear=curvature` for Curvature in ablation study.

Other flags are documented in `stp.py`.

`run_stp_jepa()` will ignore `predictors`.

## LLM-JEPA Fine-tuning

The fine-tuning script is in `finetune.py`. A convenient driver script, `run.sh`, provides `run_regular()` for standard fine-tuning, and `run_jepa()` for LLM-JEPA fine-tuning.

For all experiments, we fix number of epochs to 4. The `last_token` setting depends on the model family; see the commented lines in `run.sh` for how to set it. Each configuration is run with 5 random seeds. We report mean accuracy and standard deviation.

The original implementation required two additional forward passes to encode `Text` and `Code` separately. The latest version combines them into a single forward pass using a 4D additive attention mask. Enable this feature with `--additive_mask`. **NOTE**: `--additive_mask` may not work if the tokenizer applies left-padding.

## Large models

Similarly, we provide `finetune8bh200.py` and `run8bh200.sh` for training modesl up to 8B parameters on NVIDIA H200 GPUs.

## LLM-JEPA with LoRA

Use `--lora` and `--lora_rank <N>` to enable LoRA fine-tuning for LLM-JEPA.

## Indonesian-English transfer with Global-MMLU

`prepare_global_mmlu.py` pairs the English and Indonesian rows by `sample_id` and writes both transfer directions. Each row contains a question and four answer choices; Global-MMLU does not provide a passage field. The JEPA fields `jepa_text` and `jepa_target` hold the matching question-and-choice prompts in the source and translated language. A pair is rejected if its answer letters disagree.

Global-MMLU exposes `dev` and `test` but no `train` split. By default the data builder uses `test` as the training pool and `dev` for validation. Do not report the repurposed `test` examples as a held-out Global-MMLU score; use Belebele as the separate benchmark.

The current English and Indonesian test splits align on 14,042 sample IDs; `dev` aligns on 285. The builder emits both directions, for 28,084 training examples and 570 validation examples.

```bash
python prepare_global_mmlu.py --output-dir data/global_mmlu_id_en
```

The Kaggle notebooks share the importable `llm_jepa_lang` package for Global-MMLU pairing, chat-template tokenization, LoRA model setup, JEPA loss, batch collation, and choice-accuracy evaluation. Both notebooks pin the package to commit `4949d0b0b776cbbefc517fed7cdd8fde711d9c4b` from this repository, so they use the same tested code:

* `notebooks/kaggle_llm_jepa_lora_global_mmlu.ipynb`
* `notebooks/kaggle_baseline_lora_global_mmlu.ipynb`

The package lives in `llm_jepa_lang/global_mmlu.py`, `llm_jepa_lang/tokenization.py`, and `llm_jepa_lang/kaggle_training.py`. `notebooks/prepare_kaggle_runs.py` configures private Kaggle CLI folders and can update the package pin with `--repo-revision <full-commit-sha>`. Its defaults are 1,000 optimizer steps, 500-step validation/checkpoints, and the `NvidiaTeslaT4` accelerator. Push the source commit before running the notebooks so Kaggle can install it from GitHub.

For the command-line trainer, install `requirements-kaggle.txt`, which pins Transformers 5.24.1 to match the notebooks. In this API, `warmup_steps=0.03` means a 3% warmup. Use `--unmask_assistant_special_tokens` with this dataset so labels start at the assistant response, and `--use_default_data_collator` so custom masked labels are preserved. Example JEPA run:

```bash
python finetune.py \
  --train_file data/global_mmlu_id_en/train.jsonl \
  --eval_file data/global_mmlu_id_en/validation.jsonl \
  --model_name Qwen/Qwen3.5-0.8B \
  --lora --lora_rank 16 --save_lora_adapter \
  --predictors 1 --last_token -2 --lbd 0.1 \
  --unmask_assistant_special_tokens --use_default_data_collator \
  --max_length 2048 --batch_size 1 --grad_accum 16 \
  --eval_steps 500 --num_epochs 3 \
  --output_dir outputs/global_mmlu_jepa_lora
```

Use `--regular` and omit `--predictors` for the normal LoRA baseline.

## Pretraining

Use `--pretrain` to start from randomly initialized weights.

For pretraining on the `paraphrase` dataset, pass `--plain --trainall` to disable the OpenAI message format, train next-token prediction, and jointly minimize distances between paraphrase variants.

After pretaining, fine-tune with `--plain` on `rotten_tomatoes` and `yelp`. For evaluation, run with `--plain --statswith` to bypass the OpenAI message format and score only the first token(the model isn't instruction-tuned, so it may not emit a clean stop).

## Ablation of JEPA-loss

We provide several options for ablating JEPA-loss in `finetune.py`:

*  L2 norm: pass `--jepa_l2`
*  Mean squred error: pass `--jepa_mse`
*  Prepend `[PRED]` token to `Text`: pass `--front_pred`
*  Let `Code` predict `Text`: pass `--reverse_pred`
*  Use InfoNCE loss, pass `--infonce`

## FLOPs

To track FLOPs per step, pass `--track_flop` to `finetune.py`. This prints the FLOPs for the first 10 steps. The total FLOPs can be estimated as `PER_STEP_FLOPS * NUMBER_OF_STEPS`. When `--jepa_ratio` is enabled (see [Random JEPA-loss Dropout](#random-jepa-loss-dropout) below), FLOPs may vary across steps; in this case, use the _average_ FLOPs per step instead.

For fair comparisons, we provide `--same_flop`, which computes the number of training steps required to match the total FLOPs of standard fine-tuning, taking into account `--additive_mask` and/or `--jepa_ratio`. Checkpoints are saved at those steps and can be used for evaluatioin. 

*  If `--additive_mask` is enabled, the same number of steps requires `2X` the compute.
*  If `--jepa_ratio` is set to `1 - alpha`, the same number of steps use `(2 - alpha)X` the compute.

## Random JEPA-loss Dropout

The fine-tuning script `finetune.py` supports `--jepa_ratio` to implement **random JEPA-loss dropout**. The idea is that randomly dorpping some JEPA-loss has little impact on performance, but can substaintially reduce compute cost.

When dropout is active, the extra forward pass for `Enc(Text)` and `Enc(Code)` is skipped. If the dropout rate `LD = alpha`, then correspondingly `--jepa_ratio` should be set to `1 - alpha`. On average, one training step costs `(2 - alpha)X` the compute of standard fine-tuning.

Empirical results show that LLM-JEPA can tolerate aggressive dropout rate (e.g., `LD = 0.75`), requiring `1.25X` the compute while maintaining fine-tuning performance.

## Datasets

Most datasets include `_train.jsonl` and `_test.jsonl` files for fine-tuning and evaluation, repsectively. The originals come from prior publications; we preprocessed them and include the results here for convenience.

*  `synth` and `turk`, from https://arxiv.org/abs/1608.03000
*  `gsm8k`, from https://arxiv.org/abs/2110.14168
*  `spider`, from https://arxiv.org/abs/1809.08887. You aslo need to unzip `spider_data.zip` which contains `sqlite` databases to execute and evaluate the generated queries.
*  `paraphrase`, from HuggingFace `cestwc/paraphrase` dataset. Only have `train` split, for pre-training only.
*  `rotten_tomatoes`, from HuggingFace `cornell-movie-review-data/rotten_tomatoes` dataset. Used for fine-tuning and evaluating models pretrained by `paraphrase` dataset.
*  `yelp`, from HuggingFace `Yelp/yelp_review_full` dataset. Used for fine-tuning and evaluating models pretrained by `paraphrase` dataset.
*  `nq_open`, from https://arxiv.org/abs/1906.00300.
*  `hellaswag`, from HuggingFace `hellaswag` dataset.
