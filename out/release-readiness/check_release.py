"""Run the release regression checks against a Git ref without checking it out."""

import argparse
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def read_at_ref(path):
    return subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=ROOT, text=True)


def workflow_steps(workflow, job):
    data = yaml.load(read_at_ref(f".github/workflows/{workflow}.yml"), Loader=yaml.BaseLoader)
    return data["jobs"][job]["steps"]


def publish_condition(condition, event, git_ref):
    for term in condition.split(" && "):
        event_match = re.fullmatch(r"github\.event_name == '([^']+)'", term)
        if event_match:
            if event != event_match[1]:
                return False
            continue
        prefix_match = re.fullmatch(r"startsWith\(github\.ref, '([^']+)'\)", term)
        if not prefix_match:
            raise ValueError(f"unexpected publish condition: {term}")
        if not git_ref.startswith(prefix_match[1]):
            return False
    return True


class ReleaseReadiness(unittest.TestCase):
    def test_gpu_install_requests_test_and_torch_extras(self):
        commands = [shlex.split(step["run"]) for step in workflow_steps("gpu", "cuda-tests") if "run" in step]
        install = next(command for command in commands if "-e" in command)
        editable = install[install.index("-e") + 1]
        extras = re.fullmatch(r"\.\[(.*?)\]", editable)
        self.assertIsNotNone(extras, f"fresh venv installs {editable!r} with no extras")
        self.assertTrue({"test", "torch"}.issubset(extras[1].split(",")))

    def test_gpu_preflight_precedes_pytest(self):
        commands = "\n".join(step.get("run", "") for step in workflow_steps("gpu", "cuda-tests"))
        self.assertIn("svo.cuda_enabled()", commands)
        self.assertIn("torch.cuda.is_available()", commands)
        self.assertLess(commands.index("torch.cuda.is_available()"), commands.index("-m pytest"))

    def test_publish_routes(self):
        data = yaml.load(read_at_ref(".github/workflows/publish.yml"), Loader=yaml.BaseLoader)
        jobs = data["jobs"]
        conditions = [jobs[name]["if"] for name in ("publish-testpypi", "publish-pypi")]
        for event, git_ref, expected in [
            ("workflow_dispatch", "refs/heads/main", (True, False)),
            ("workflow_dispatch", "refs/tags/v0.2.0", (True, False)),
            ("push", "refs/tags/v0.2.0", (False, True)),
            ("push", "refs/heads/main", (False, False)),
        ]:
            with self.subTest(event=event, git_ref=git_ref):
                self.assertEqual(tuple(publish_condition(c, event, git_ref) for c in conditions), expected)

    def test_release_repair_precedes_smoke_and_upload(self):
        for workflow, job in [("publish", "build"), ("ci", "package")]:
            with self.subTest(workflow=workflow):
                steps = workflow_steps(workflow, job)
                repair = next((i for i, step in enumerate(steps) if "auditwheel repair" in step.get("run", "")), None)
                self.assertIsNotNone(repair, "upload uses the raw Linux wheel")
                smoke = next(i for i, step in enumerate(steps) if "scripts/check_package.py" in step.get("run", ""))
                upload = next(i for i, step in enumerate(steps) if "actions/upload-artifact" in step.get("uses", ""))
                self.assertLess(repair, smoke)
                self.assertLess(smoke, upload)

    def test_python_matrix_selects_its_interpreter(self):
        commands = (step.get("run", "") for step in workflow_steps("ci", "python-tests"))
        pytest_command = next(command for command in commands if "-m pytest" in command)
        self.assertIn("--python ${{ matrix.python-version }}", pytest_command)

    def test_publish_build_uses_public_version(self):
        build = next(step for step in workflow_steps("publish", "build") if "uv build" in step.get("run", ""))
        self.assertIn(
            "no-local-version",
            build.get("env", {}).get("SETUPTOOLS_SCM_OVERRIDES_FOR_SPARSE_VOXEL_OCTREE", ""),
        )

    def test_raw_development_artifacts_fail_upload_check(self):
        with tempfile.TemporaryDirectory(prefix="svo-release-fixture-") as scratch:
            directory = Path(scratch)
            checker = directory / "check_package.py"
            checker.write_text(read_at_ref("scripts/check_package.py"))
            # The upload guard rejects these names before archive inspection.
            (directory / "sparse_voxel_octree-0.2.1.dev3+gd33e66abb-cp310-cp310-linux_x86_64.whl").touch()
            (directory / "sparse_voxel_octree-0.2.1.dev3+gd33e66abb.tar.gz").touch()
            result = subprocess.run(
                [sys.executable, str(checker), "--dist-dir", scratch, "--skip-install", "--for-upload"],
                capture_output=True,
                text=True,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("upload requires a manylinux wheel without a local version", result.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ref", nargs="?", default="HEAD")
    ref = parser.parse_args().ref
    unittest.main(argv=[sys.argv[0]], verbosity=2)
