"""Check the publishing identities for all generated jobs without invoking Actions."""

import json
import runpy
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def check() -> None:
    if not __debug__:
        raise RuntimeError("do not run publisher checks with optimization")
    source = runpy.run_path(str(HERE / "generate.py"))
    packages = source["PACKAGES"]
    records = json.loads((HERE / "revisions.json").read_bytes())
    identities = set()
    covered = set()
    for name in source["ORDER"]:
        body = yaml.safe_load(source["render"](name, records))
        jobs = body["jobs"]
        repo = packages[name]["repo"]
        # PyYAML treats the bare workflow key 'on' as True in YAML 1.1.
        events = body.get("on", body.get(True))
        choices = events["workflow_dispatch"]["inputs"]["package"]["options"]
        expected = {n for n, item in packages.items() if item["repo"] == repo}
        assert sorted(choices) == sorted(expected)
        assert body["permissions"] == {} and jobs["verify"]["permissions"] == {
            "contents": "read"
        }
        publishers = {
            key
            for key, job in jobs.items()
            if job.get("permissions", {}).get("id-token") == "write"
        }
        publishers.remove("attest")
        for project in choices:
            for registry, url in (
                ("testpypi", "https://test.pypi.org/legacy/"),
                ("pypi", "https://upload.pypi.org/legacy/"),
            ):
                env = registry + ("-server" if project == source["SERVER"] else "")
                job = jobs[env]
                publishers.remove(env)
                assert job["environment"] == env and (repo, env) not in identities
                identities.add((repo, env))
                gate = f"inputs.destination == '{registry}'"
                if len(expected) > 1:
                    gate += f" && inputs.package == '{project}'"
                assert job["if"] == gate and job["needs"] == "approve-inputs"
                assert job["permissions"] == {"id-token": "write"}
                download, select, publish = job["steps"]
                assert download["uses"].startswith("actions/download-artifact@")
                assert publish["uses"].startswith("pypa/gh-action-pypi-publish@")
                assert publish["with"] == {
                    "packages-dir": "dist/",
                    "attestations": True,
                    "skip-existing": False,
                    "repository-url": url,
                }
                base = source["artifact"](project)
                selected = [
                    line.strip()
                    for line in select["run"].splitlines()
                    if "cp payload/" in line
                ]
                assert selected == [
                    f"{project}) cp payload/{base}-py3-none-any.whl payload/{base}.tar.gz dist/ ;;"
                ]
                covered.add((registry, project))
        assert not publishers
    assert len(identities) == len(covered) == len(packages) * 2
    print(f"Verified {len(identities)} package-specific registry jobs")


if __name__ == "__main__":
    check()
