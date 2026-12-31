# -*- coding: utf-8 -*-
# ------------------------------------------------------------------------------
#
#   Copyright 2026 Valory AG
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
#
# ------------------------------------------------------------------------------

"""Tests for the output of the manual image generation scripts."""

import json
import runpy
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
KEY_VALUE = "dummy-value"
IMAGE_HASH = "bafy-image"
KEYCHAIN_MODULE = "packages.valory.skills.task_execution.utils.apis"


@pytest.mark.parametrize(
    ("script", "env_var", "tool_module"),
    [
        (
            "test_image_gen.py",
            "GEMINI_API_KEY",
            "packages.agents_fun.customs.google_image_gen.google_image_gen",
        ),
        (
            "test_recraft_image_gen.py",
            "RECRAFT_API_KEY",
            "packages.agents_fun.customs.recraft_image_gen.recraft_image_gen",
        ),
    ],
)
def test_script_output_omits_api_key(
    script: str,
    env_var: str,
    tool_module: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The script reports the tool result and leaves the API key out of its output."""
    result = json.dumps({"image_hash": IMAGE_HASH})
    tool = MagicMock()
    tool.run.return_value = (result, "prompt", None, None, None)
    monkeypatch.setitem(sys.modules, tool_module, tool)
    monkeypatch.setitem(sys.modules, KEYCHAIN_MODULE, MagicMock())
    monkeypatch.setattr("dotenv.load_dotenv", lambda: None)
    monkeypatch.setenv(env_var, KEY_VALUE)

    runpy.run_path(str(SCRIPTS_DIR / script), run_name="__main__")

    output = capsys.readouterr()
    assert f"Image Hash: {IMAGE_HASH}" in output.out
    assert KEY_VALUE not in output.out + output.err
