"""Field extractors that run after OCR.

MockVLM is the CPU default: the rule-based parser over OCR words. QwenVLM runs Qwen2.5-VL
(optionally with a LoRA adapter) on the preprocessed image plus the OCR text as a hint.
Both expose extract(image, lines) -> (fields, confidence).
"""
import json
import os
import re

from .fields import FIELDS, INVALID_PENALTY, parse_lines, validate

PROMPT = (
    "Extract the printed lottery ticket fields as JSON with keys ticket_id (12 digits), game, "
    "draw_date (YYYY-MM-DD), numbers (list of ints), price (e.g. \"2.00\"). Reply with JSON only."
)


class MockVLM:
    name = "mock"

    def __init__(self, repair=True):
        self.repair = repair

    def extract(self, image, lines):
        return parse_lines(lines, repair=self.repair)


class QwenVLM:
    name = "qwen2.5-vl"

    def __init__(self, model_id=None, adapter=None):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        model_id = model_id or os.environ.get("QWEN_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, torch_dtype="auto", device_map="auto")
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(model_id)

    def extract(self, image, lines):
        import cv2
        from PIL import Image
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB if image.ndim == 2 else cv2.COLOR_BGR2RGB)
        hint = "\n".join(" ".join(t for t, _ in line) for line in lines)
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": f"{PROMPT}\nOCR hint (may contain errors):\n{hint}"}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[Image.fromarray(rgb)], return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=160, do_sample=False,
                                      output_scores=True, return_dict_in_generate=True)
        new = out.sequences[0, inputs["input_ids"].shape[1]:]
        reply = self.processor.decode(new, skip_special_tokens=True)
        probs = [self.torch.softmax(s[0].float(), -1)[tok].item() for s, tok in zip(out.scores, new)]
        # ponytail: one sequence-level confidence shared by all fields; per-field token spans if calibration needs it
        seq_conf = sum(probs) / max(len(probs), 1)
        m = re.search(r"\{.*\}", reply, re.S)
        try:
            data = json.loads(m[0]) if m else {}
        except json.JSONDecodeError:
            data = {}
        fields = {f: data.get(f) for f in FIELDS}
        ok = validate(fields)
        conf = {f: 0.0 if fields[f] is None else round(seq_conf * (1.0 if ok[f] else INVALID_PENALTY), 4)
                for f in FIELDS}
        return fields, conf


def make_vlm():
    if os.environ.get("TICKET_VLM", "mock") == "qwen":
        return QwenVLM(adapter=os.environ.get("LORA_ADAPTER") or None)
    return MockVLM()
