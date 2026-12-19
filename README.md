# ICU-RoleQA: dataset construction and role-conditioned fine-tuning

This repository contains the code used to build ICU-RoleQA, a question-answering dataset based on published open-access intensive care guidelines, and to fine-tune and evaluate models on it. Each question has three answers, written for a physician, an ICU nurse and a medical student. All three answers are based on the same question and source guideline, but are adapted to the responsibilities of each role.

The dataset is not included here. This repository holds the code, together with the small result files the figures are drawn from.

The code and data files use "triple" for what the paper calls a question with three role-specific answers (QA pairs).

![The full pipeline, Phase 1 and Phase 2](figures/full_pipeline_overview.png)


## What's here

### Phase 1: dataset construction

The pipeline runs in four steps, in this order:

- [`2_multimodal_parser.py`](phase1/2_multimodal_parser.py) Converts guideline PDFs into clean text. Tables and figures
  are extracted using a vision model, and the extracted content is checked by a second model.

- [`3_generate_questions.py`](phase1/3_generate_questions.py) Generates clinical questions from each guideline and
  stores them in a common question pool.

- [`4_generation_and_filter_pipeline.py`](phase1/4_generation_and_filter_pipeline.py) Generates three role-specific answers
  for each question and performs the automated quality checks.

- [`build_squad.py`](phase1/build_squad.py) Converts the master dataset into SQuAD format.

Numbering starts at 2. There is no step 1 script: the source guidelines were selected by hand and recorded in `sources.csv`.

- [`sample_for_review.py`](phase1/sample_for_review.py) This script is used to select a stratified sample from the dataset. It makes a blinded Word document for expert review.

- [`data/review_sample.jsonl`](data/review_sample.jsonl) Contains the questions and answers selected for expert review, along with their similarity scores, sampling groups and random seed.

The sampling groups recorded in `data/review_sample.jsonl` refer to these bands, taken from the highest of the three pairwise answer similarities:

| band | highest similarity | meaning |
|---|---|---|
| high | 0.85 – 1.00 | closest to being judged too similar |
| mid | 0.78 – 0.85 | typical |
| low | below 0.78 | most clearly differentiated |

A high band means the three answers were close to each other, not that the answers are worse.

### Phase 2: fine-tuning and evaluation

Six steps, in this order. Steps 7 and 8 need a GPU; the rest run on a laptop.

- [`5_split.py`](phase2/5_split.py) Splits the dataset into train, dev and test by question, so every guideline appears in all three sets.

- [`6_build_training_data.py`](phase2/6_build_training_data.py) Prepares the training data for fine-tuning. It creates a separate file for each role and a combined file which contains all three roles for the shared adapter.

- [`7_train_adapter.py`](phase2/7_train_adapter.py) Fine-tunes one LoRA adapter with QLoRA. Run once per adapter.

- [`8_generate_answers.py`](phase2/8_generate_answers.py) Answers the test questions with one setup. Run once per setup.

- [`9_evaluate.py`](phase2/9_evaluate.py) Uses BERTScore to compare the generated answers with the reference answers and calculates the cross-target margin and ranking accuracy. It also checks whether the answers stay within their intended role boundaries.

- [`10_bootstrap.py`](phase2/10_bootstrap.py) Uses paired bootstrap resampling of the question-level margins to calculate confidence intervals and p-values.

These scripts do not belong to the chain:

- [`faithfulness.py`](phase2/faithfulness.py) Splits each generated answer into claims and checks each claim against its source guideline. It reads the output of step 8 and does not need step 9.

- [`make_figures.py`](phase2/make_figures.py) Draws the figures.

- [`expert_review_tables.py`](phase2/expert_review_tables.py) Produces the expert review tables from [`phase2/data/expert_review_phase2.csv`](phase2/data/expert_review_phase2.csv).

The result files the figures are drawn from are included:

| file | holds |
|---|---|
| [`evaluation_test.json`](phase2/data/evaluation_test.json) | margins, ranking accuracy and the similarity matrices |
| [`bootstrap_test_prompted.json`](phase2/data/bootstrap_test_prompted.json) | confidence intervals and p-values |
| [`scope_test.json`](phase2/data/scope_test.json) | role boundary violations per condition |
| [`faithfulness_test.json`](phase2/data/faithfulness_test.json) | claim-level faithfulness per condition |
| [`expert_review_phase2.csv`](phase2/data/expert_review_phase2.csv) | the 240 reviewer judgements |


### Shared files

- [`config.py`](config.py) Contains model configurations, thresholds, file paths, word limits and prompt filenames.

- [`pipeline_utils.py`](pipeline_utils.py) Contains shared functions for API calls, response caching, progress tracking and file writing.

- [`prompts/`](prompts/) has every prompt used for generation and judging in Phase 1, and the three role prompts used at inference in Phase 2.

- [`sources.csv`](sources.csv) Contains information about the source guidelines, including filename, title, URL, licence, access date and clinical domain.

- [`roles.md`](roles.md) Contains the definitions of the three clinical roles used in the generation prompts.

- [`VERIFICATION.md`](VERIFICATION.md) Describes the models, licences and settings used in the pipeline and the reasons for selecting them.


## What is not here

**The source PDFs.** Every URL is in [`sources.csv`](sources.csv). They belong in `data/guidelines_raw/`.

**API keys.** Create a `.env` file in the repository root:

```
DEEPSEEK_API_KEY=...
DEEPINFRA_API_KEY=...
```
**The extracted guideline texts and the dataset.** Neither is included in this repository.


## Setup

Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
mkdir -p data/guidelines_raw
```

Steps 7 and 8 were run on Colab with the same requirements file.


## Running the full pipeline

### Phase 1
```bash
python phase1/2_multimodal_parser.py              # PDFs        -> data/enriched/*.txt
python phase1/3_generate_questions.py             # text        -> data/question_pool.jsonl
python phase1/4_generation_and_filter_pipeline.py # questions   -> data/dataset_master.jsonl
python phase1/build_squad.py                      # master      -> the SQuAD release file
```
`data/dataset_master.jsonl` is the source of truth. The SQuAD file is a view of it and can be rebuilt at any time.

### Phase 2
```bash
python phase2/5_split.py                   # master      -> train/dev/test splits
python phase2/6_build_training_data.py     # splits      -> training files
```

Steps 7 and 8 need a GPU. Both are run once per adapter or condition:

```bash
python phase2/7_train_adapter.py --data train_shared.jsonl \
    --dev dev_shared.jsonl --name shared
python phase2/8_generate_answers.py --condition shared --split test --adapter shared
```

The remaining steps run on a laptop:

```bash
python phase2/9_evaluate.py --scope         # answers     -> evaluation_test.json
python phase2/10_bootstrap.py               # margins     -> bootstrap_test_prompted.json
python phase2/faithfulness.py --conditions shared separate grounded grounded_reminder
python phase2/make_figures.py
```

`faithfulness.py` defaults to two conditions. The four above are the ones reported in the paper.

`--scope` on step 9 runs the role boundary judge and writes `scope_test.json`, which figure 5B is drawn from.

`9_evaluate.py` takes about an hour on a CPU the first time, since it scores every answer with BERTScore. `10_bootstrap.py` reuses those margins.

Two figures need the dataset file rather than the result files above. Place it in `phase2/data/` or pass its path:

```bash
python phase2/make_figures.py path/to/clinical_role_qa_squad_open.json
```


## How the filtering works

Before generating the answers, we check whether each question can be answered differently for the three roles. Questions that would have more or less the same answer for all three roles are removed.

After answer generation, we perform the following checks:

- Faithfulness — We divide each answer into individual claims and check whether each claim is supported by the source guideline.
- Comprehensiveness — We check whether the answer covers all the information required for the respective role.
- Role boundary — We check whether the answer stays within the professional scope of the role.
- Conciseness and fluency — We check the fluency of each answer and record its word count. Answers are not rejected for exceeding the word limit alone.
- Role differentiation — We calculate the pairwise semantic similarity between the three answers to see whether any two answers are too similar.

The numbering of the stages in the code is different. In the code, `stage4` refers to role differentiation and `stage5` refers to conciseness and fluency.

If an answer fails an individual check, we send the reason for failure back to the generation model and ask it to generate the answer again. The number of regeneration attempts is limited.

In some cases, the results of the role boundary or role differentiation checks fall within the borderline range. We decided to keep these records but marked them as `flagged_for_review: true` in the released dataset. Users can therefore identify these records and review the answers themselves.

We used a model from a different model family for judging the answers. The idea was to avoid having the same model generate and evaluate its own answers.

We also kept the results of the individual checks in the metadata of each record. The dropped answers, along with the reasons for their rejection, can be found in `data/logs/drops.jsonl`.


## Crash safety and the cache

Running the entire pipeline takes time and requires many API calls. We wanted to be able to stop a run and continue it later without having to repeat the work that was already done.

**Ledgers.** Each stage keeps track of the items it has already processed. These items are skipped when the script is run again. `EnrichmentLedger` in [`2_multimodal_parser.py`](phase1/2_multimodal_parser.py) and `GuidelineLedger` in [`3_generate_questions.py`](phase1/3_generate_questions.py), with their paths in [`config.py`](config.py).

**Atomic writes.** Instead of overwriting a file directly, the script first writes to a temporary file. Once the writing is complete, it replaces the original file. `atomic_write_text` in [`pipeline_utils.py`](pipeline_utils.py).

**Append and flush.** Each new record is appended to the output file and flushed immediately rather than waiting until the end of the run. If the run stops, the records already written are still in the file. `JsonlSink` in [`pipeline_utils.py`](pipeline_utils.py).

**Response cache.** Each API response is saved using a hash of the request. If the same request is made again, the saved response is used instead of making another API call. `ResponseCache` in [`pipeline_utils.py`](pipeline_utils.py).

The model, temperature, seed and token limit are also part of the hash. If any of these settings are changed, the cached responses for those requests will no longer be used. Changing the temperature re-runs every call.


## Reproducibility notes

A temperature of 0 and a fixed seed were used for both generation and judging. The exact model versions and settings are documented in [`VERIFICATION.md`](VERIFICATION.md).

Each record also contains metadata about the model, prompt checksums and settings used during its generation. This makes it possible to trace the conditions under which individual records were created.


## How to cite

(To be added once the paper has a DOI.)


## Licence

The code in this repository is released under the MIT licence, in [`LICENSE`](LICENSE).

The dataset is licensed separately. The source guidelines used in the published dataset carry a CC BY 4.0 licence, and their attribution details are provided in [`sources.csv`](sources.csv).

