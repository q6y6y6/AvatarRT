import os
from importlib.util import find_spec
from threading import Event
from unittest import TestCase, skipUnless
from unittest.mock import Mock

from avatarrt.adapters.dialogue.qwen_worker import QwenDialogue


@skipUnless(find_spec("torch") and find_spec("transformers"), "requires the dialogue environment")
class DialogueDispatchTests(TestCase):
    def test_full_window_then_fallback_then_cancel(self):
        import torch
        from transformers import BatchEncoding

        model = QwenDialogue.__new__(QwenDialogue)
        model.model = Mock(device="cpu")
        model.decoder = Mock(length=8)
        model.decoder.decode.return_value = [torch.tensor([2])]
        model.tokenizer = Mock()
        prompt = torch.tensor([[10, 11, 12]])
        model.tokenizer.return_value = BatchEncoding({"input_ids": prompt})
        model.model.generate.return_value = torch.tensor([[10, 11, 12, 2]])
        model.tokenizer.decode.return_value = "八"
        messages = [{"role": "user", "content": "三加五？"}]
        chunks, cancelled = [], Event()

        model.generate(messages, 5, 0.3, chunks.append, cancelled)
        model.decoder.decode.assert_called_once_with(prompt, 5, 0.3, cancelled)
        self.assertEqual("".join(chunks), "八")
        model.model.generate.assert_not_called()

        model.generate(messages, 6, 0.3, chunks.append, cancelled)
        self.assertIs(model.model.generate.call_args.kwargs["input_ids"], prompt)
        self.assertEqual(model.model.generate.call_args.kwargs["max_new_tokens"], 6)
        cancelled.set()
        model.generate(messages, 1, 0.3, chunks.append, cancelled)
        self.assertEqual(model.tokenizer.call_count, 2)
        self.assertEqual(model.model.generate.call_count, 1)
        self.assertEqual(model.decoder.decode.call_count, 1)

    def test_both_decoders_distinguish_an_eos_on_the_last_slot_from_truncation(self):
        import torch
        from transformers import BatchEncoding

        model = QwenDialogue.__new__(QwenDialogue)
        model.model = Mock(device="cpu")
        model.tokenizer = Mock()
        prompt = [10, 11]
        model.tokenizer.return_value = BatchEncoding({"input_ids": torch.tensor([prompt])})
        model.tokenizer.decode.return_value = "八"
        messages = [{"role": "user", "content": "三加五？"}]
        for graph in (False, True):
            for eos, output, expected in ((2, [8, 7], "length"), (2, [8, 2], "stop"),
                                          ([2, 5], [8, 5], "stop"), ([2, 5], [8, 6], "length"),
                                          ([2, 5], [2], "stop")):
                with self.subTest(graph=graph, eos=eos, output=output):
                    model.decoder = Mock(length=4) if graph else None
                    if graph:
                        model.decoder.decode.return_value = [torch.tensor([item]) for item in output]
                    model.model.generation_config.eos_token_id = eos
                    model.model.generate.return_value = torch.tensor([prompt + output])
                    reason = model.generate(messages, 2, 0.3, lambda _: None, Event())
                    self.assertEqual(reason, expected)


@skipUnless(os.environ.get("AVATARRT_TEST_CUDA") == "1", "set AVATARRT_TEST_CUDA=1 on a free GPU")
class QwenGraphTests(TestCase):
    def test_replay_after_cancel_matches_full_context(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM

        from avatarrt.adapters.dialogue.qwen_graph import GraphDecoder

        config = Qwen3Config(vocab_size=64, hidden_size=64, intermediate_size=128, head_dim=16,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=64, eos_token_id=63, pad_token_id=0)
        with torch.inference_mode(), torch.random.fork_rng(devices=[0]):
            torch.manual_seed(30)
            model = Qwen3ForCausalLM(config).eval().cuda().half()
            model.generation_config.do_sample = True
            model.generation_config.top_k = 20
            model.generation_config.top_p = 0.95
            decoder = GraphDecoder(model, 32)
            cancel = Event()
            stream = decoder.decode(torch.tensor([[9, 3, 6]], device="cuda"), 8, 0.3, cancel)
            next(stream)
            cancel.set()
            self.assertEqual(list(stream), [])

            for length in (24, 2, 8, 2):
                prompt = torch.arange(1, length + 1, device="cuda")[None, :]
                torch.manual_seed(4)
                expected = model.generate(prompt, do_sample=True, max_new_tokens=8, temperature=0.3)
                torch.manual_seed(4)
                actual = torch.cat(list(decoder.decode(prompt, 8, 0.3, Event())))
                self.assertEqual(actual.tolist(), expected[0, length:].tolist())
