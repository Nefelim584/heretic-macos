# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import lm_eval
from lm_eval.models.huggingface import HFLM
from pydantic import BaseModel, Field, NonNegativeInt

from heretic.model import Model
from heretic.scorer import Context, Score, Scorer
from heretic.utils import print


class Settings(BaseModel):
    score_name: str = Field(
        default="PIQA acc_norm",
        description="Name that describes what the configured benchmark score measures.",
    )

    task: str = Field(
        default="piqa",
        description="Task ID of the benchmark in the Language Model Evaluation Harness.",
    )

    metric: str = Field(
        default="acc_norm,none",
        description="Task metric to use as the benchmark score.",
    )

    batch_size: NonNegativeInt = Field(
        default=0,  # auto
        description="Number of input sequences to process in parallel (0 = auto).",
    )


class BenchmarkScore(Scorer):
    """
    Calculates the score of a benchmark from the Language Model Evaluation Harness.
    """

    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def score_name(self) -> str:
        return self.settings.score_name

    def get_score(self, ctx: Context) -> Score:
        model = ctx.get_model()

        if not isinstance(model, Model):
            raise TypeError(
                f"{self.__class__.__name__} requires the Torch runtime; "
                f"got {type(model).__name__}. Disable this scorer for "
                "non-Torch runtimes."
            )

        expected_device = model.backend.eval_device(model.model)

        # lm-eval 0.4.x derives the device from an already-initialized model.
        # Do not pass device= here; only log if the derived device differs from
        # the backend's expectation.
        hflm = HFLM(
            pretrained=model.model,
            tokenizer=model.tokenizer,
            batch_size="auto"
            if self.settings.batch_size == 0
            else self.settings.batch_size,
        )

        actual_device = str(hflm.device)
        if expected_device is not None and actual_device != expected_device:
            print(
                f"[yellow]Warning: lm-eval selected device [bold]{actual_device}[/], "
                f"but Heretic expected [bold]{expected_device}[/].[/]"
            )

        results = lm_eval.simple_evaluate(
            model=hflm,
            tasks=[self.settings.task],
        )

        if self.settings.batch_size == 0 and hflm.batch_sizes:
            # Cache automatically determined batch size to avoid re-determining
            # the batch size on every future run.
            self.settings.batch_size = min(hflm.batch_sizes.values())

        benchmark_score = float(
            results["results"][self.settings.task][self.settings.metric]
        )

        return Score(
            value=benchmark_score,
            rich_display=f"[bold]{benchmark_score:.4f}[/]",
            md_display=f"{benchmark_score:.4f}",
        )
