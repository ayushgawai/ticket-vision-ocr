"""LoRA fine-tuning through Hugging Face PEFT with an Optuna hyperparameter search.

  python train/lora_tune.py --smoke                  # tiny random Qwen2-architecture text model, CPU
  python train/lora_tune.py --trials 8 --n 2000      # Qwen2.5-VL-3B on synthetic photos (GPU)

Smoke mode checks the plumbing (data, PEFT wrapping, label masking, Optuna pruning, adapter save)
on a 2-layer randomly initialised model fed noisy OCR text; its loss numbers say nothing about
extraction quality. Full mode fine-tunes the real VLM on rendered + photographed tickets.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import optuna  # noqa: E402
import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402

from ticketocr.synth import make_photo, noisy_ocr_lines, random_ticket  # noqa: E402
from ticketocr.vlm import PROMPT  # noqa: E402

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]


def target(t):
    return json.dumps(t, separators=(",", ":"))


# --- smoke mode: char-level tokens, tiny model, no downloads ---

def text_examples(n, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        t = random_ticket(rng)
        lines = noisy_ocr_lines(t, rng, rng.betavariate(5, 1.5))
        out.append(("\n".join(" ".join(w for w, _ in line) for line in lines) + "\n=>", target(t)))
    return out


def tiny_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    return Qwen2ForCausalLM(cfg)


def char_batches(pairs, bs):
    """Yield padded batches; prompt tokens are masked out of the loss with -100."""
    for i in range(0, len(pairs), bs):
        seqs, labels = [], []
        for prompt, tgt in pairs[i:i + bs]:
            p = [min(ord(c), 127) for c in prompt]
            t = [min(ord(c), 127) for c in tgt] + [10]
            seqs.append(p + t)
            labels.append([-100] * len(p) + t)
        L = max(map(len, seqs))
        ids = torch.zeros(len(seqs), L, dtype=torch.long)
        att = torch.zeros_like(ids)
        lab = torch.full_like(ids, -100)
        for j, (s, lb) in enumerate(zip(seqs, labels)):
            ids[j, :len(s)], att[j, :len(s)], lab[j, :len(lb)] = torch.tensor(s), 1, torch.tensor(lb)
        yield {"input_ids": ids, "attention_mask": att, "labels": lab}


# --- full mode: Qwen2.5-VL on photographed tickets ---

def vl_examples(n, seed):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        t = random_ticket(rng)
        out.append((make_photo(t, rng, occlude=i % 2 == 0), target(t)))
    return out


class VL:
    def __init__(self, model_id):
        from transformers import AutoProcessor
        self.model_id = model_id
        self.processor = AutoProcessor.from_pretrained(model_id)

    def model(self):
        from transformers import Qwen2_5_VLForConditionalGeneration
        return Qwen2_5_VLForConditionalGeneration.from_pretrained(self.model_id, torch_dtype=torch.bfloat16,
                                                                  device_map="auto")

    def batches(self, pairs, bs):
        import cv2
        from PIL import Image
        for img, tgt in pairs:  # ponytail: batch size 1 + grad accumulation; pad/batch if GPU sits idle
            pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}
            bot = {"role": "assistant", "content": [{"type": "text", "text": tgt}]}
            full = self.processor.apply_chat_template([user, bot], tokenize=False)
            prompt = self.processor.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
            enc = self.processor(text=[full], images=[pil], return_tensors="pt")
            plen = self.processor(text=[prompt], images=[pil], return_tensors="pt")["input_ids"].shape[1]
            enc["labels"] = enc["input_ids"].clone()
            enc["labels"][:, :plen] = -100
            yield dict(enc)


def eval_loss(model, batches):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for b in batches:
            b = {k: v.to(model.device) for k, v in b.items()}
            total += model(**b).loss.item()
            count += 1
    model.train()
    return total / max(count, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--n", type=int, default=None, help="training examples")
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None, help="optimizer steps per trial")
    ap.add_argument("--accum", type=int, default=8, help="gradient accumulation (full mode)")
    ap.add_argument("--out", default="adapters/best")
    args = ap.parse_args()

    if args.smoke:
        n, trials, steps, bs, accum = args.n or 96, args.trials or 3, args.steps or 30, 8, 1
        train, val = text_examples(n, 1), text_examples(32, 2)
        make_model, batches = tiny_model, char_batches
    else:
        n, trials, steps, bs, accum = args.n or 2000, args.trials or 8, args.steps or 300, 1, args.accum
        vl = VL(args.model)
        train, val = vl_examples(n, 1), vl_examples(64, 2)
        make_model, batches = vl.model, vl.batches

    best = {"loss": float("inf")}

    def objective(trial):
        cfg = LoraConfig(
            r=trial.suggest_categorical("r", [4, 8, 16]),
            lora_alpha=trial.suggest_categorical("alpha", [8, 16, 32]),
            lora_dropout=trial.suggest_float("dropout", 0.0, 0.1),
            target_modules=TARGET_MODULES, task_type="CAUSAL_LM",
        )
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        model = get_peft_model(make_model(), cfg)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
        rng = random.Random(trial.number)
        model.train()
        first = None
        for step in range(steps):
            for _ in range(accum):
                b = next(batches(rng.sample(train, bs), bs))
                loss = model(**{k: v.to(model.device) for k, v in b.items()}).loss / accum
                loss.backward()
            opt.step()
            opt.zero_grad()
            first = first if first is not None else loss.item() * accum
            if (step + 1) % 10 == 0:
                trial.report(eval_loss(model, batches(val, bs)), step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        val_loss = eval_loss(model, batches(val, bs))
        print(f"trial {trial.number}: params={trial.params} first_train_loss={first:.3f} val_loss={val_loss:.3f} "
              f"trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)}")
        if val_loss < best["loss"]:
            best["loss"] = val_loss
            model.save_pretrained(args.out)
        return val_loss

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0),
                                pruner=optuna.pruners.MedianPruner(n_warmup_steps=10))
    study.optimize(objective, n_trials=trials)
    print(f"best val_loss={study.best_value:.3f} params={study.best_params} adapter={args.out}")


if __name__ == "__main__":
    main()
