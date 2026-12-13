"""Single-request CUDA graph for the stock full-attention Qwen3 chat checkpoint."""
import torch
from transformers import (LogitsProcessorList, StaticCache, TemperatureLogitsWarper,
                          TopKLogitsWarper, TopPLogitsWarper)


class GraphDecoder:
    """Own the KV cache on the worker's single inference thread. Prefill stays dynamic."""

    def __init__(self, model, length=1024):
        if model.config.model_type != "qwen3" or model.config.sliding_window:
            raise ValueError("--cuda-graph 需要全注意力 Qwen3 模型")
        self.model = model
        self.length = length
        self.cache = StaticCache(config=model.config, max_cache_len=length)
        self.token = torch.zeros((1, 1), dtype=torch.long, device=model.device)
        self.keys = torch.arange(length, device=model.device)
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._prefill(self.token)
            for _ in range(3):
                self._step()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            self.scores = self._step()
        self.cache.reset()

    def _prefill(self, tokens):
        self.cache.reset()
        return self.model(tokens, return_dict=True, logits_to_keep=1, use_cache=True,
                          past_key_values=self.cache).logits[:, -1].float()

    def _step(self):
        # Read the live cache length on device at replay time, before appending this token.
        position = self.cache.get_seq_length().clone().view(1, 1)
        visible = (self.keys <= position).view(1, 1, 1, self.length)
        return self.model(self.token, return_dict=True, logits_to_keep=1, use_cache=True,
                          past_key_values=self.cache, position_ids=position,
                          attention_mask={"full_attention": visible}).logits[:, -1].float()

    def decode(self, tokens, limit, temperature, cancelled):
        config = self.model.generation_config
        processors = LogitsProcessorList([TemperatureLogitsWarper(temperature),
                                          TopKLogitsWarper(config.top_k), TopPLogitsWarper(config.top_p)])
        eos = config.eos_token_id
        stop = [eos] if isinstance(eos, int) else eos
        scores = self._prefill(tokens)
        for step in range(limit):
            if cancelled.is_set():
                return
            if step:
                self.graph.replay()
                scores = self.scores
            probabilities = torch.softmax(processors(tokens, scores), dim=-1)
            self.token.copy_(torch.multinomial(probabilities, num_samples=1))
            value = self.token[:, 0].cpu()
            yield value
            if value.item() in stop:
                return
