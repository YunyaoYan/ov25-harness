"""Private JSON-lines worker. It can run in a separate OV2.5 Python environment."""

import json
import multiprocessing
import os
from pathlib import Path
import sys

# This worker runs as a standalone script, possibly in a different Python environment.
# Keep the prompt budget and generate() in sync with video_input.ANSWER_TOKENS.
MAX_NEW_TOKENS = 1024


def stop_ids(model, tokenizer):
    # The released model can specify end-of-text while its chat template ends with im_end.
    eos = model.generation_config.eos_token_id
    ids = list(eos) if isinstance(eos, (tuple, list)) else [eos]
    return list(dict.fromkeys(i for i in [*ids, tokenizer.eos_token_id] if i is not None))


class Model:
    def __init__(self, directory):
        from transformers import AutoProcessor

        self.directory = directory
        self.processor = AutoProcessor.from_pretrained(directory, local_files_only=True, trust_remote_code=True)
        self.model = None
        cfg = json.loads((Path(directory) / "config.json").read_text())
        self.max_length = cfg["text_config"]["max_position_embeddings"]
        self.image_id = cfg["image_token_id"]

    def prepare(self, path, question, config):
        messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": question}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=prompt, videos=[path], video_backend="codec", codec_config=config,
                                max_pixels=config["max_pixels"], truncation=False, return_tensors="pt")
        grid = inputs["image_grid_thw"]
        patches = int(grid.prod(-1).sum())
        visual = patches // self.processor.spatial_merge_size ** 2
        if (not visual or inputs["patch_positions"].shape != (patches, 3)
                or int((inputs["input_ids"] == self.image_id).sum()) != visual):
            raise ValueError("inconsistent codec positions, visual grid or placeholders")
        return inputs, dict(canvases=len(grid), visual_tokens=visual, input_tokens=inputs["input_ids"].shape[-1])

    def infer(self, path, question, config, context_tokens, encoder_tokens):
        inputs, info = self.prepare(path, question, config)
        # Use the final grid after padding removal and the full timestamped prompt.
        if encoder_tokens is not None and info["visual_tokens"] > encoder_tokens:
            return dict(info, budget="encoder_tokens", required=info["visual_tokens"], limit=encoder_tokens)
        context = min(context_tokens, self.max_length)
        required = info["input_tokens"] + MAX_NEW_TOKENS
        if required > context:
            return dict(info, budget="context_tokens", required=required, limit=context)
        text, finish = self.generate(inputs, info["input_tokens"])
        return dict(info, text=text, finish_reason=finish)

    def generate(self, inputs, prompt_length):
        import torch
        from transformers import AutoModelForImageTextToText

        if self.model is None:
            # CPU hosts without native bfloat16 instructions emulate the matrix products.
            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.directory, trust_remote_code=True, local_files_only=True, dtype=dtype,
                attn_implementation="sdpa", device_map="auto",
            ).eval()
        tokenizer = self.processor.tokenizer
        eos = stop_ids(self.model, tokenizer)
        with torch.inference_mode():
            ids = self.model.generate(**inputs.to(self.model.device), max_new_tokens=MAX_NEW_TOKENS,
                                      do_sample=False, use_cache=True, logits_to_keep=1,
                                      eos_token_id=eos, pad_token_id=tokenizer.pad_token_id)
        answer = ids[0, prompt_length:]
        finish = "length" if len(answer) == MAX_NEW_TOKENS and int(answer[-1]) not in eos else "stop"
        return self.processor.decode(answer, skip_special_tokens=True), finish


def main():
    # Keep native decoder output and interactive library prompts off the RPC pipes.
    with os.fdopen(os.dup(0)) as requests, os.fdopen(os.dup(1), "w") as replies, open(os.devnull) as empty:
        os.dup2(empty.fileno(), 0)
        os.dup2(2, 1)
        # The reader starts a process pool on each turn. Forking a live CUDA worker can
        # inherit locked threads after the first answer. Only set this in the private worker.
        multiprocessing.set_start_method("forkserver" if sys.platform == "linux" else "spawn", force=True)
        model = Model(sys.argv[1])
        for line in requests:
            print(json.dumps(model.infer(**json.loads(line))), file=replies, flush=True)


if __name__ == "__main__":
    main()
