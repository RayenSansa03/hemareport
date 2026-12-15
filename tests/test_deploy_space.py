import subprocess
import sys

import pytest

pytest.importorskip("gradio")
pytest.importorskip("huggingface_hub")


def test_staged_space_has_what_the_app_imports(tmp_path):
    from src.demo.deploy_space import stage

    stage(tmp_path)
    for name in ("app.py", "abstention.json", "examples/examples.json", "src/common.py",
                 "src/eval/abstain.py", "src/eval/class_scoring.py", "requirements.txt"):
        assert (tmp_path / name).exists(), name
    code = ("import sys; sys.path.insert(0, '.')\n"
            "from src.common import PROMPTS\n"
            "from src.eval.abstain import UNCERTAIN_TEXT, decide, load_thresholds\n"
            "import src.eval.class_scoring\n"
            "print(load_thresholds('abstention.json'))")
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
