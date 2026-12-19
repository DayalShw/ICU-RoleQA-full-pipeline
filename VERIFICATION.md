# Model verification

This file lists the models used to build and check the dataset and explains what each one did. It also gives the licence, commit and serving precision where those details are available.

Each record in the published dataset carries a checksum of the role prompt that produced it, together with the response id, the provider's system fingerprint and the finish reason. The prompts, including the judge prompts, are in [`prompts/`](prompts/).


## Phase 1 models

| model | commit | precision | what it did |
|---|---|---|---|
| [`Qwen/Qwen3-VL-30B-A3B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct) | 9c4b90e | FP8 | classified each page |
| [`Qwen/Qwen3-VL-235B-A22B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-235B-A22B-Instruct) | 710c138 | FP8 | read figures and tables |
| [`google/gemma-4-31B-it`](https://huggingface.co/google/gemma-4-31B-it) | 842da37 | FP4 | verified those readings |
| `deepseek-v4-flash` | 60d8d70 | not stated | wrote questions and answers |
| [`mistralai/Mistral-Small-3.2-24B-Instruct-2506`](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506) | 95a6d26 | FP8 | judged at each filter stage |
| [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | none | local | compared the three answers |

Four of these models ran through the same DeepInfra account, which serves the Gemma weights as `google/gemma-4-31B-it-turbo`. `deepseek-v4-flash` was accessed through the DeepSeek API at `https://api.deepseek.com`. all-MiniLM-L6-v2 ran locally.


## Why these models

Flash over Pro for text generation: Both models were tested on the same guideline. They showed similar coverage of the guideline content and adherence to question categories. Flash was selected because of its lower cost.

Qwen 235B for table and figure extraction: Both Qwen 235B and Qwen 30B were tested on the same guidelines. The extractions from Qwen 30B were rejected more frequently during verification. Therefore, Qwen 235B was selected for this task.

Qwen 30B for page classification: This step only required the model to classify each page as noise, text or visual content. Page classification was a simpler task than extracting information from tables and figures. Therefore, we used the smaller and less expensive model.

Gemma Turbo over the standard variant: Both variants produced the same results when tested on the same guidelines. Therefore, we chose the cheaper variant.

Gemma for verification: Gemma was used to verify the extractions from Qwen. Since the two models were developed by different organizations: Qwen by Alibaba, Gemma by Google; the aim was to reduce the chances of both models making the same errors.


## Phase 1 settings

### Token limits

The token limit for judge response was increased from 1,500 to 4000 tokens. Most judges return short responses, but the faithfulness judge returns a JSON response containing all the individual claims in an answer. For longer answers, the responses were sometimes incomplete due to the lower total limit.

 For question generation, the total limit was set to 72,000. DeepSeek generates reasoning tokens before generating the questions, and these tokens also count towards the limit. Increasing the number of questions also increased the generation cost per question.

 The token limit for visual extraction was set to 6,000. Some guidelines contain large and detailed tables, such as drug dosing charts, which require more tokens during extractions.

 For verification, the total limit was kept at 1,000. During testing, higher total limits led to more rejections without sufficient justification.


### Thresholds and other pipeline settings

 The number of questions generated per guideline was based on the word count of the enriched text rather than the original page count. This is because some pages were removed during document preprocessing.

 The answer similarity threshold was increased from 0.82 to 0.90 after manually reviewing QA pairs with different similarity scores. We observed that answers below 0.90 still showed clear differences between the three roles.

 Each comprehensiveness criterion was evaluated in a separate judge call. During initial testing, evaluating all three criteria in a single call led to incorrect rejections, particularly for longer answers.

 The role definition was placed in the system message, and the guideline text was in the user message. Placing the guideline in the system message would have allowed the use of provider-side caching and reduced cost. However, we observed weaker separation with this approach.

 The comprehensiveness criteria for the physician and medical student roles were revised during initial testing. The original criteria accounted for most of the failures in stage 2, as they required information that was often not available in the source guidelines.



## Phase 2 models

| model | revision | what it did |
|---|---|---|
| [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) | b968826 | base model for all six conditions |
| [`roberta-large`](https://huggingface.co/FacebookAI/roberta-large) | none | BERTScore similarity in evaluation |

The four LoRA adapters, one shared and three per role, were trained on top of Qwen3-8B. `8_generate_answers.py` pins the base model revision so that every condition answers from the same weights. The training script does not take a revision, so the adapters' own configs do not record one.

BERTScore is called with `lang="en"` and baseline rescaling. For English, bert-score 0.3.13 selects `roberta-large`.

The faithfulness judge is the same Mistral model listed above.


### Library versions

The three per-role adapters record their environment in their `run_config.json`, included under [`phase2/adapters/`](phase2/adapters/):

| package | version |
|---|---|
| torch | 2.11.0+cu130 |
| transformers | 5.18.0 |
| peft | 0.21.1 |
| trl | 1.15.0 |
| bitsandbytes | 0.50.2 |
| accelerate | 1.15.0 |
| datasets | 4.8.5 |

GPU Tesla T4, mixed precision off.

The shared adapter was trained before the script logged versions, so its [`run_config.json`](phase2/adapters/shared/run_config.json) has no `library_versions` and no `mixed_precision` field. Its training log records `compute dtype: bfloat16`, which means it ran with mixed precision on an Ampere-class GPU. So the shared and the per-role adapters were not trained in identical numerical settings.


## Licence

| model | licence |
|---|---|
| `deepseek-v4-flash` | MIT |
| `google/gemma-4-31B-it` | Gemma 4 licence (Google) |
| the other four Phase 1 models | Apache 2.0 |
| `Qwen/Qwen3-8B` | Apache 2.0 |
| `roberta-large` | MIT |


