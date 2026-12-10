# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Contract tests for the runtime boundary."""

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from heretic.model import Model
from heretic.runtime import ModelRuntime, ModifierRuntime


def test_model_declares_runtime_contracts() -> None:
    assert ModelRuntime in Model.__mro__
    assert ModifierRuntime in Model.__mro__


def make_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    vocab.update({f"t{i}": i + 3 for i in range(8)})
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    fast.chat_template = (
        "{% for message in messages %}{{ message['content'] }}{% endfor %}"
    )
    return fast


def test_chat_and_token_helpers() -> None:
    # Exercise the real methods without the heavyweight ``Model.__init__``.
    model = object.__new__(Model)
    model.tokenizer = make_tokenizer()

    assert model.count_tokens("t1 t2") == 2
    assert model.count_tokens("") == 0
    assert (
        model.apply_chat_template([{"role": "user", "content": "hello t3"}])
        == "hello t3"
    )
