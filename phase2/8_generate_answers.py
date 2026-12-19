"""
Answer the questions of one split with one setup.

Runs on Colab. One setup per run. Every question is answered three times, once per role, and the three
answers go on one line together so the evaluation can compare each against all three reference answers.

    --split test   308 held out questions.
    --split dev    153 dev questions, for comparing setups before the test split is touched.

The six setups:

    base                plain model, question only, no role given
    prompted            plain model, role description as a system message
    shared              fine-tuned model, "[Role: X] <question>"
    grounded            shared, with the source guideline before the question
    grounded_reminder   grounded, plus a role instruction at both ends
    separate            one adapter per role, no tag

The base model revision is pinned, and the tokenizer is read from the adapter folder rather than re-downloaded,
so the chat template is the one training used. Both are written to run_meta.json beside the answers.

    python phase2/8_generate_answers.py --condition shared --split test \
        --adapter shared

Writes phase2/data/generated_<split>_<condition>.jsonl
"""
import os
import sys
import json
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_here))
import config as C

DATA_DIR = os.path.join(_here, "data")

BASE_MODEL = "Qwen/Qwen3-8B"
# Pinned so the adapter always loads the weights it was trained on.
BASE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"

# Generation settings, identical for every setup. If any of these change,
# regenerate every setup, not just the new one.
MAX_NEW_TOKENS = 1500        # longest reference answer is ~715 words
TEMPERATURE = 0.0            # greedy: same input, same output
REPETITION_PENALTY = 1.1     # without it, whole sentences repeat
SEED = 42
BATCH_SIZE = 8               # drop to 4 on an out-of-memory error

# Qwen3 writes reasoning in <think> tags. The adapters do not - they learned from answers with no reasoning -
# so the marker goes only to the two untrained setups. This is what makes the output formats comparable.
NO_THINK = True
# Grounded setups only: a whole guideline goes in the prompt, so one question
# at a time. Questions whose guideline will not fit are dropped and reported.
CONTEXT_WINDOW = 40960       # Qwen3-8B config.max_position_embeddings
PROMPT_OVERHEAD = 400        # question, reminders, header and chat template (~30): ~257 tokens, rounded up
MAX_CONTEXT_TOKENS = CONTEXT_WINDOW - MAX_NEW_TOKENS - PROMPT_OVERHEAD  # 39,060
GROUNDED_BATCH_SIZE = 1

ROLE_TAGS = {
    "physician": "[Role: Physician]",
    "nurse": "[Role: Nurse]",
    "student": "[Role: Student]",
}

# Full instructions rather than a repeated tag, repeating the tag would test nothing.
ROLE_REMINDERS = {
    "physician": ("Answer for a physician: give the clinical assessment, the "
                  "reasoning behind it, and the management or escalation "
                  "decision."),
    "nurse": ("Answer for an ICU nurse: how to administer as ordered, what to "
              "monitor, and when to escalate to the physician. Do not "
              "prescribe, select an agent or dose, or diagnose."),
    "student": ("Answer for a medical student: explain the mechanism and the "
                "reasoning. Do not state doses or rates, and do not say what "
                "should be done for this patient."),
}

ADAPTER_SETUPS = ("shared", "grounded", "grounded_reminder")
GROUNDED_SETUPS = ("grounded", "grounded_reminder")

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", required=True,
                   choices=["base", "prompted", "shared", "separate",
                            "grounded", "grounded_reminder"])
    p.add_argument("--split", default="test", choices=["dev", "test"])
    p.add_argument("--adapter", default="shared",
                   help="adapter folder name, for the fine-tuned setups")
    p.add_argument("--adapter-dir", default=os.path.join(_here, "adapters"))
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--base-model", default=BASE_MODEL)
    p.add_argument("--revision", default=BASE_REVISION,
                   help="base model commit. Pinned by default; pass 'main' to "
                        "deliberately take the latest.")
    p.add_argument("--limit", type=int, default=None,
                   help="answer only the first N questions, for a quick check")
    return p.parse_args()

def compute_dtype():
    """
    Pick the dtype from the GPU's compute capability. Same test as training.

    Don't use is_bf16_supported() - it says True on a T4, which has no bfloat16, and generation then
    crashes in the fused kernels. Capability 8.0 and up is the real thing. T4 is 7.5, A100 8.0, L4 8.9.
    """
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16, "bfloat16"
    return torch.float16, "float16"

def load_model(args):
    """Load the 4-bit base model, plus the adapter if the setup needs one.

    Tokenizer comes from the adapter folder so inference uses the same chat template as training.
    """
    dtype, dtype_name = compute_dtype()
    print(f"compute dtype : {dtype_name}")

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, revision=args.revision,
        quantization_config=quant, device_map="auto", dtype=dtype)

    # Which adapter, if any, this setup needs.
    adapter_path = None
    if args.condition in ADAPTER_SETUPS:
        adapter_path = os.path.join(args.adapter_dir, args.adapter)
        if not os.path.isdir(adapter_path):
            raise SystemExit(f"No adapter at {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)
    elif args.condition == "separate":
         # Three adapters on one base model, switched by name, so an 8B model is not loaded three times.
        for i, role in enumerate(C.ROLES):
            path = os.path.join(args.adapter_dir, role)
            if not os.path.isdir(path):
                raise SystemExit(f"No adapter at {path}")
            if i == 0:
                model = PeftModel.from_pretrained(model, path, adapter_name=role)
                adapter_path = path
            else:
                model.load_adapter(path, adapter_name=role)

    tok_src = adapter_path if adapter_path and os.path.exists(
        os.path.join(adapter_path, "tokenizer.json")) else args.base_model
    tokenizer = (AutoTokenizer.from_pretrained(tok_src)
                 if tok_src != args.base_model
                 else AutoTokenizer.from_pretrained(tok_src, revision=args.revision))
    print(f"tokenizer from: {tok_src}")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Questions differ in length, so a batch is padded to the longest. Padding goes on the LEFT:
    # the model continues from the end of what it is given, and right padding would leave it continuing from blanks.
    tokenizer.padding_side = "left"
    return model, tokenizer, tok_src

def apply_no_think(condition, question):
    """Add Qwen's /no_think marker to the two untrained setups only."""
    if NO_THINK and condition in ("base", "prompted"):
        return question + " /no_think"
    return question

def load_prompt(rel_path):
    with open(os.path.join(C.ROOT_DIR, rel_path), encoding="utf-8") as f:
        return f.read().strip()

def build_prompt(condition, role, question, guideline=None):
    """The messages sent to the model. The only thing setups differ in.

    grounded_reminder repeats the role instruction after the question too.
    """
    question = apply_no_think(condition, question)
    if condition == "prompted":
        # Inference prompts: the same role definitions with the source-grounding lines removed, since no guideline is given.
        system = load_prompt(C.INFERENCE_PROMPT_FILES[role])
        return [{"role": "system", "content": system},
                {"role": "user", "content": question}]

    if condition == "grounded":
        return [{"role": "user", "content":
                 f"Source guideline:\n{guideline}\n\n"
                 f"{ROLE_TAGS[role]} {question}"}]

    if condition == "grounded_reminder":
        reminder = ROLE_REMINDERS[role]
        return [{"role": "user", "content":
                 f"{reminder}\n\n"
                 f"Source guideline:\n{guideline}\n\n"
                 f"{ROLE_TAGS[role]} {question}\n\n"
                 f"{reminder}"}]

    if condition == "shared":
        return [{"role": "user", "content": f"{ROLE_TAGS[role]} {question}"}]

    return [{"role": "user", "content": question}]

def load_guidelines(triples, tokenizer):
    """The source text of each guideline, skipping any too long for the window.

    A document over the limit is reported and its questions are dropped.
    """
    kept, skipped = {}, {}
    for title in sorted({t["doc_title"] for t in triples}):
        path = os.path.join(C.ENRICHED_DIR, title + ".txt")
        if not os.path.exists(path):
            skipped[title] = "no enriched text found"
            continue
        text = open(path, encoding="utf-8").read()
        n = len(tokenizer(text)["input_ids"])
        if n > MAX_CONTEXT_TOKENS:
            skipped[title] = f"{n:,} tokens, over the {MAX_CONTEXT_TOKENS:,} limit"
            continue
        kept[title] = text

    print(f"\nguidelines loaded : {len(kept)}")
    for title, why in skipped.items():
        print(f"  SKIPPED {title} - {why}")
    return kept

def strip_thinking(text):
    """Remove Qwen's reasoning block from the front of an answer.

    Left in, it would be scored as part of the answer. The closing tag is
    sometimes missing, so a lone opening tag is dropped on its own.
    """
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    elif text.lstrip().startswith("<think>"):
        text = text.lstrip()[len("<think>"):]
    return text.strip()

def generate_batch(model, tokenizer, batch_messages):
    """Answer several prompts at once, returning one answer per prompt.

    All inputs are padded to the longest, so the generated part starts at the
    same position in every row and can be sliced off together.
    """
    texts = [tokenizer.apply_chat_template(m, tokenize=False,
                                           add_generation_prompt=True)
             for m in batch_messages]
    inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,                 # greedy, see TEMPERATURE
            repetition_penalty=REPETITION_PENALTY,
            pad_token_id=tokenizer.pad_token_id,
        )

    prompt_length = inputs["input_ids"].shape[1]
    return [strip_thinking(tokenizer.decode(row[prompt_length:],
                                            skip_special_tokens=True))
            for row in out]

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def already_done(path):
    """Question ids already answered, so an interrupted run resumes."""
    if not os.path.exists(path):
        return set()
    return {json.loads(l)["id"] for l in open(path, encoding="utf-8") if l.strip()}

def save_meta(path, args, tok_src, n_questions, n_skipped):
    """Record how these answers were made, beside the answers themselves."""
    meta = {
        "condition": args.condition,
        "split": args.split,
        "base_model": args.base_model,
        "base_revision": args.revision,
        "tokenizer_from": tok_src,
        "adapter": args.adapter if args.condition in ADAPTER_SETUPS else None,
        "questions_answered": n_questions,
        "questions_skipped_long_guideline": n_skipped,
        "max_new_tokens": MAX_NEW_TOKENS,
        "temperature": TEMPERATURE,
        "repetition_penalty": REPETITION_PENALTY,
        "no_think": NO_THINK,
        "seed": SEED,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta

def main():
    args = parse_args()
    torch.manual_seed(SEED)

    split_path = os.path.join(args.data_dir, f"{args.split}_triples.jsonl")
    if not os.path.exists(split_path):
        raise SystemExit(f"{split_path} not found. Run 5_split.py first.")

    triples = read_jsonl(split_path)
    if args.limit:
        triples = triples[:args.limit]

    out_path = os.path.join(args.data_dir,
                            f"generated_{args.split}_{args.condition}.jsonl")
    done = already_done(out_path)

    print(f"condition : {args.condition}")
    print(f"split     : {args.split}")
    print(f"questions : {len(triples)}  ({len(done)} already answered)")

    model, tokenizer, tok_src = load_model(args)

    # The grounded setups drop questions whose guideline will not fit.
    guidelines, batch_size, n_skipped = {}, BATCH_SIZE, 0
    if args.condition in GROUNDED_SETUPS:
        guidelines = load_guidelines(triples, tokenizer)
        before = len(triples)
        triples = [t for t in triples if t["doc_title"] in guidelines]
        n_skipped = before - len(triples)
        batch_size = GROUNDED_BATCH_SIZE
        print(f"questions usable  : {len(triples)} of {before}\n")

    pending = [t for t in triples if t["id"] not in done]

    with open(out_path, "a", encoding="utf-8") as out:
        for start in range(0, len(pending), batch_size):
            chunk = pending[start:start + batch_size]
            by_role = {}

            if args.condition in GROUNDED_SETUPS:
                # One role at a time: batching all three puts three copies of
                # the guideline in one forward pass and runs out of memory.
                for role in C.ROLES:
                    messages = [
                        build_prompt(args.condition, role, t["question"],
                                     guidelines.get(t["doc_title"]))
                        for t in chunk
                    ]
                    by_role[role] = generate_batch(model, tokenizer, messages)
            else:
                for role in C.ROLES:
                    if args.condition == "separate":
                        model.set_adapter(role)      # Swap to the role's adapter
                    messages = [
                        build_prompt(args.condition, role, t["question"])
                        for t in chunk
                    ]
                    by_role[role] = generate_batch(model, tokenizer, messages)

            for i, triple in enumerate(chunk):
                out.write(json.dumps({
                    "id": triple["id"],
                    "condition": args.condition,
                    "split": args.split,
                    "question": triple["question"],
                    "doc_title": triple["doc_title"],
                    "generated": {role: by_role[role][i] for role in C.ROLES},
                    "gold": triple["answers"],
                }, ensure_ascii=False) + "\n")
            out.flush()
            print(f"  {min(start + batch_size, len(pending))}/{len(pending)}",
                  flush=True)

    total = len(already_done(out_path))
    meta_path = out_path.replace(".jsonl", ".meta.json")
    meta = save_meta(meta_path, args, tok_src, total, n_skipped)

    print(f"\nwritten to {out_path}  ({total} questions)")
    print(json.dumps(meta, indent=2))

if __name__ == "__main__":
    main()
