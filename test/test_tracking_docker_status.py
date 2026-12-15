"""Docker submission returns the aggregate container exit status."""
from types import SimpleNamespace
import sys
import pytest


@pytest.mark.parametrize("exit_code", [0, 7])
def test_container_exit_status(monkeypatch, tmp_path, exit_code):
    import bb_hpc
    settings = SimpleNamespace(
        docker={"image": "test", "containers_per_gpu": 1},
        k8s={}, track_settings={"gpu": False}, jobdir_local=tmp_path, jobdir_hpc=tmp_path,
        resultdir_local=tmp_path, pipeline_root_local=tmp_path,
    )
    monkeypatch.setattr(bb_hpc, "settings", settings, raising=False)
    from bb_hpc.running_docker import tracking_submit as submit
    monkeypatch.setattr(submit, "settings", settings)
    monkeypatch.setattr(sys, "argv", ["tracking_untagged_submit", "--dates", "20260902"])
    monkeypatch.setattr(submit, "generate_jobs_tracking", lambda **kw: [{"job_args_list": [{"cam_id": 0}]}])
    calls = []
    def run_container(cmd):
        calls.append(cmd)
        return exit_code
    monkeypatch.setattr(submit.subprocess, "call", run_container)
    if exit_code:
        with pytest.raises(SystemExit) as result:
            submit.main(untagged=True)
        assert result.value.code == 1
    else:
        submit.main(untagged=True)
    assert len(calls) == 1
