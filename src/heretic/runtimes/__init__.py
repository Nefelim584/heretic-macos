# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Alternative model runtimes.

Each runtime implements (parts of) the contracts in ``heretic.runtime`` on a
different inference stack. ``mlx`` is opt-in; the Torch/Transformers/PEFT
runtime lives in ``heretic.model`` and remains the default.
"""
