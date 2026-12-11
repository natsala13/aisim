# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Jinja environments for the generator's text artifacts."""

from typing import Any

from jinja2 import Environment, select_autoescape

# The generator renders shell scripts, YAML, CLI arguments and rule
# expressions, never markup. HTML escaping would corrupt that text (quotes,
# ampersands, angle brackets), so autoescaping is on only for a template named
# as HTML or XML. No such template exists.
TEXT_AUTOESCAPE = select_autoescape(
    enabled_extensions=("html", "htm", "xml"),
    default_for_string=False,
    default=False,
)


def text_environment(**options: Any) -> Environment:
    """Return a Jinja environment that renders generator text unescaped."""
    return Environment(autoescape=TEXT_AUTOESCAPE, **options)
