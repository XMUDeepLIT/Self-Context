"""Check the packaged actor configuration used by native harnesses."""

from pathlib import Path

import yaml


def test_bundled_native_config_settings():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(
        (root / "benchmarks/configs/native/mini_swe.yaml").read_text()
    )
    assert config["agent"]["step_limit"] == 100
    assert config["agent"]["cost_limit"] == 0
    assert config["model"]["model_kwargs"]["max_tokens"] == 32768
    assert config["model"]["model_kwargs"]["temperature"] == 0.6
    assert (
        "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
        in config["agent"]["instance_template"]
    )
