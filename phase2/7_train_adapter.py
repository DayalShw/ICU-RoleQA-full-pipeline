"""
Fine-tune one LoRA adapter with QLoRA.

This runs on Colab. One adapter per run:
    separate   --data train_physician.jsonl --name physician
               --data train_nurse.jsonl     --name nurse
               --data train_student.jsonl   --name student
    shared     --data train_shared.jsonl    --name shared

The base model is loaded in 4-bit and frozen; only the small LoRA matrices are trained. Training examples
are question in, answer out, with no source context.
With --dev, the dev set is evaluated every 50 steps and the checkpoint with the lowest dev loss is kept. It is never trained on.
Settings used for a run are written next to the adapter as run_config.json, so a saved adapter always says how it was made.
"""
import os
import csv
import json
import inspect
import argparse

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
from transformers import TrainerCallback

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
ADAPTER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "adapters")

BASE_MODEL = "Qwen/Qwen3-8B"

LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
LEARNING_RATE = 2e-4
# With --dev the checkpoint is chosen on dev loss, so training longer costs time but not quality:
# if the model overfits at epoch three, the epoch three checkpoint is kept.
EPOCHS = 5
BATCH_SIZE = 2
GRAD_ACCUM = 8               # effective batch size 16
MAX_SEQ_LENGTH = 1536        # longest answer is 568 words plus a 67-word
                             # question, roughly 850 tokens, so 1024 is tight

SEED = 42
EVAL_STEPS = 50              # must match save_steps for best-checkpoint selection

LOG_FIELDS = ["step", "epoch", "loss", "eval_loss", "learning_rate",
              "mean_token_accuracy", "grad_norm"]

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True,
                   help="training file, e.g. train_shared.jsonl")
    p.add_argument("--dev", default=None,
                   help="dev file, e.g. dev_shared.jsonl. Omit to train "
                        "without evaluation.")
    p.add_argument("--name", required=True,
                   help="adapter name, e.g. shared")
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--out-dir", default=ADAPTER_DIR)
    p.add_argument("--base-model", default=BASE_MODEL)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--lr", type=float, default=LEARNING_RATE,
                   help="learning rate. The default suits the shared adapter; "
                        "the per-role adapters diverged at this rate under "
                        "--fp32, which removes the gradient scaler.")
    p.add_argument("--fp32", action="store_true",
                   help="turn off mixed precision, avoiding a scaler mismatch "
                        "in some transformers versions. The base model "
                        "stays 4-bit either way.")
    p.add_argument("--limit", type=int, default=None,
                   help="use only the first N examples (for the learning curve)")
    return p.parse_args()

def compute_dtype():
    """Pick the dtype from the GPU's compute capability.

    Don't use is_bf16_supported() - it says True on a T4, which has no bfloat16, and training then
    crashes in the fused kernels. Capability 8.0 and up is the real thing. T4 is 7.5, A100 8.0, L4 8.9.
    """
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16, "bfloat16"
    return torch.float16, "float16"

def load_model_and_tokenizer(base_model):
    """Load the base model in 4-bit and attach an untrained LoRA adapter."""
    dtype, dtype_name = compute_dtype()
    print(f"compute dtype: {dtype_name}")

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=quant,
        device_map="auto",
        dtype=dtype,
    )
    model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    # QLoRA keeps the frozen base in 4-bit and trains the adapter in fp32.Recent peft versions leave the adapter
    # in the model's compute dtype instead, and a float16 GradScaler cannot unscale bfloat16 gradients.
    # Setting it here makes the run independent of that default.
    before = sorted({str(p.dtype) for p in model.parameters() if p.requires_grad})
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    print(f"trainable params: {before} -> float32")

    model.print_trainable_parameters()

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer

def library_versions():
    """What this run actually ran on, so the adapter records its own setup."""
    import importlib
    out = {}
    for name in ("torch", "transformers", "peft", "trl", "bitsandbytes", "accelerate", "datasets"):
        try:
            out[name] = importlib.import_module(name).__version__
        except Exception:
            out[name] = "not installed"
    if torch.cuda.is_available():
        out["gpu"] = torch.cuda.get_device_name(0)
    return out

def save_run_config(out_path, args, n_train, n_dev):
    """Record how this adapter was made, alongside the adapter itself."""
    config = {
        "adapter_name": args.name,
        "base_model": args.base_model,
        "training_file": args.data,
        "training_examples": n_train,
        "dev_file": args.dev,
        "dev_examples": n_dev,
        "checkpoint_selected_on": "lowest eval_loss" if args.dev else "last step",
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "target_modules": TARGET_MODULES,
        "learning_rate": args.lr,
        "epochs": args.epochs,
        "batch_size": BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "max_seq_length": MAX_SEQ_LENGTH,
        "seed": SEED,
        "mixed_precision": "off" if args.fp32 else compute_dtype()[1],
        "library_versions": library_versions(),
    }
    with open(os.path.join(out_path, "run_config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return config

def build_sft_config(out_path, epochs, has_dev, fp32=False, lr=LEARNING_RATE):
    """Trainer settings, filtered to what this version of trl accepts.

    Argument names change between trl releases, and an unsupported one stops the run after the base model has already
    downloaded. Anything this version does not recognise is dropped and reported rather than raising - except the evaluation
    settings, where silently dropping them would mean training with a dev set that is never looked at. That case stops the run.
    """
    _, dtype_name = compute_dtype()
    wanted = dict(
        output_dir=os.path.join(out_path, "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        # Save every 50 steps and keep the last two. Colab drops an idle session, and without
        # checkpoints a disconnect at hour three loses the whole run. With them it costs a few minutes.
        save_strategy="steps",
        save_steps=EVAL_STEPS,
        save_total_limit=2,
        bf16=(not fp32 and dtype_name == "bfloat16"),
        fp16=(not fp32 and dtype_name == "float16"),
        gradient_checkpointing=True,
        seed=SEED,
        max_length=MAX_SEQ_LENGTH,
        # Train on the answer only. Without this the model also learns to reproduce the question, which is not the task.
        completion_only_loss=True,
        report_to="none",
    )

    if has_dev:
        wanted.update(
            eval_strategy="steps",
            eval_steps=EVAL_STEPS,
            per_device_eval_batch_size=BATCH_SIZE,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
        )

    accepted = set(inspect.signature(SFTConfig.__init__).parameters)
    dropped = sorted(set(wanted) - accepted)
    if dropped:
        print(f"note: this version of trl does not accept {dropped} - skipped")

    config = SFTConfig(**{k: v for k, v in wanted.items() if k in accepted})

    if has_dev and str(getattr(config, "eval_strategy", "no")) in ("no", "IntervalStrategy.NO"):
        raise SystemExit(
            "A dev file was given but this version of trl did not take the "
            "evaluation settings, so the dev set would never be scored and the "
            "run would be pointless. Older releases call it "
            "'evaluation_strategy' rather than 'eval_strategy'; rename it in "
            f"build_sft_config. Settings dropped: {dropped}")

    return config

class LossLogger(TrainerCallback):
    """Write every logged step to a CSV beside the adapter.

    The trainer prints loss to the screen, which is lost when the Colab session closes. Both 'loss' and
    'eval_loss' rows are kept, since the dev curve is the reason the dev set exists.
    """
    def __init__(self, path):
        self.path = path
        self.rows = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or not {"loss", "eval_loss"} & set(logs):
            return
        self.rows.append({
            "step": state.global_step,
            "epoch": round(logs.get("epoch", 0), 4),
            "loss": logs.get("loss"),
            "eval_loss": logs.get("eval_loss"),
            "learning_rate": logs.get("learning_rate"),
            "mean_token_accuracy": logs.get("mean_token_accuracy"),
            "grad_norm": logs.get("grad_norm"),
        })
        with open(self.path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)

def latest_checkpoint(out_path):
    """The most recent saved checkpoint, if training was interrupted."""
    folder = os.path.join(out_path, "checkpoints")
    if not os.path.isdir(folder):
        return None
    saved = [d for d in os.listdir(folder) if d.startswith("checkpoint-")]
    if not saved:
        return None
    newest = max(saved, key=lambda d: int(d.split("-")[1]))
    return os.path.join(folder, newest)

def main():
    args = parse_args()
    data_path = os.path.join(args.data_dir, args.data)
    if not os.path.exists(data_path):
        raise SystemExit(f"{data_path} not found. Run 6_build_training_data.py first.")

    dev_path = None
    if args.dev:
        dev_path = os.path.join(args.data_dir, args.dev)
        if not os.path.exists(dev_path):
            raise SystemExit(f"{dev_path} not found.")

    out_path = os.path.join(args.out_dir, args.name)
    os.makedirs(out_path, exist_ok=True)

    dataset = load_dataset("json", data_files=data_path, split="train")
    if args.limit:
        dataset = dataset.select(range(min(args.limit, len(dataset))))

    dev_dataset = None
    if dev_path:
        dev_dataset = load_dataset("json", data_files=dev_path, split="train")

    print(f"adapter   : {args.name}")
    print(f"base model: {args.base_model}")
    print(f"data      : {args.data}  ({len(dataset)} examples)")
    if dev_dataset is None:
        print("dev       : none - the last step is kept, not the best one")
    else:
        print(f"dev       : {args.dev}  ({len(dev_dataset)} examples), "
              f"scored every {EVAL_STEPS} steps")
    print()

    model, tokenizer = load_model_and_tokenizer(args.base_model)

    loss_log = LossLogger(os.path.join(out_path, "training_log.csv"))

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        eval_dataset=dev_dataset,
        processing_class=tokenizer,
        args=build_sft_config(out_path, args.epochs, dev_dataset is not None,
                              fp32=args.fp32, lr=args.lr),
        callbacks=[loss_log],
    )

    resume = latest_checkpoint(out_path)
    if resume:
        print(f"resuming from {os.path.basename(resume)}")
    trainer.train(resume_from_checkpoint=resume)

    model.save_pretrained(out_path)
    tokenizer.save_pretrained(out_path)
    config = save_run_config(out_path, args, len(dataset),
                             len(dev_dataset) if dev_dataset else 0)

    print(f"\nadapter saved to {out_path}")
    print(f"training curve: {os.path.join(out_path, 'training_log.csv')}")
    print(json.dumps(config, indent=2))

if __name__ == "__main__":
    main()
