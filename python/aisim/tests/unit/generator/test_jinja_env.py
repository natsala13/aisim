# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The generator's Jinja environments must leave rendered text unescaped."""

from pathlib import Path

import pytest

from aisim.generator.jinja_env import TEXT_AUTOESCAPE, text_environment

pytestmark = pytest.mark.unit

_GENERATOR_DIR = Path(__file__).resolve().parents[3] / "src" / "aisim" / "generator"
_MARKUP_SENSITIVE = """--arg '{"a": 1}' && echo <x> "q" """


def test_every_shipped_template_renders_unescaped():
    names = sorted(path.name for path in _GENERATOR_DIR.rglob("*.j2"))

    assert names
    assert [name for name in names if TEXT_AUTOESCAPE(name)] == []


def test_string_templates_and_rule_expressions_stay_unescaped():
    env = text_environment()

    assert env.from_string("{{ value }}").render(value=_MARKUP_SENSITIVE) == _MARKUP_SENSITIVE
    assert env.compile_expression("value")(value=_MARKUP_SENSITIVE) == _MARKUP_SENSITIVE


def test_markup_named_templates_are_escaped():
    assert TEXT_AUTOESCAPE("report.html")
    assert TEXT_AUTOESCAPE("feed.xml")
    assert not TEXT_AUTOESCAPE("k8s_deploy.yaml.j2")
    assert not TEXT_AUTOESCAPE(None)
