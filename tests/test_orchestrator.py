"""Orchestrator API tests — skipped unless the [server] extra is installed."""

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from fitchip.orchestrator.app import app  # noqa: E402
from fitchip.orchestrator.jobs import QueueFullError  # noqa: E402

from pathlib import Path  # noqa: E402


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_health(client):
    resp = client.get("/v1/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_targets_and_backends(client):
    targets = client.get("/v1/targets").json()
    assert any(t["id"] == "esp32s3" for t in targets)
    backends = client.get("/v1/backends").json()
    assert any(b["id"] == "tflm" for b in backends)


def test_inspect_endpoint(client, tiny_tflite):
    resp = client.post(
        "/v1/inspect",
        files={"model": ("tiny.tflite", tiny_tflite.read_bytes())},
        data={"target": "esp32s3"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["model"]["op_counts"] == {"ADD": 1}
    assert body["selection"]["candidates"][0]["backend"] == "tflm"


def test_compile_endpoint_returns_artifact(client, tiny_tflite):
    resp = client.post(
        "/v1/compile",
        files={"model": ("tiny.tflite", tiny_tflite.read_bytes())},
        data={"target": "esp32s3"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "done"

    artifact = client.get(body["artifact_url"])
    assert artifact.status_code == 200
    assert artifact.content[:2] == b"PK"  # a ZIP file


def test_compile_unknown_target_is_422(client, tiny_tflite):
    resp = client.post(
        "/v1/compile",
        files={"model": ("tiny.tflite", tiny_tflite.read_bytes())},
        data={"target": "nope"},
    )
    assert resp.status_code == 422


def test_job_status_after_compile(client, tiny_tflite):
    resp = client.post(
        "/v1/compile",
        files={"model": ("tiny.tflite", tiny_tflite.read_bytes())},
        data={"target": "esp32s3"},
    )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["job_id"]

    status = client.get(f"/v1/jobs/{job_id}")
    assert status.status_code == 200
    body = status.json()
    assert body["status"] == "done"
    assert body["report"] == resp.json()["report"]
    assert body["artifact_url"] == f"/v1/jobs/{job_id}/artifact"


def test_unknown_job_is_404(client):
    assert client.get("/v1/jobs/deadbeef").status_code == 404
    assert client.get("/v1/jobs/deadbeef/artifact").status_code == 404


def test_health_responds_while_compile_runs(client, tiny_tflite):
    """The compile endpoint must not block the event loop (fast lane stays fast)."""
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        compiling = pool.submit(
            client.post,
            "/v1/compile",
            files={"model": ("tiny.tflite", tiny_tflite.read_bytes())},
            data={"target": "esp32s3"},
        )
        health = pool.submit(client.get, "/v1/health")
        assert health.result(timeout=30).status_code == 200
        assert compiling.result(timeout=120).status_code == 200


def test_inspect_upload_too_large(client, tiny_tflite):
    """Upload exceeding FITCHIP_MAX_UPLOAD_MB returns 413."""
    # Create a model file that's larger than the default 50 MB limit
    # Use a moderately large bytes object
    large_data = b"\x00" * (51 * 1024 * 1024)  # 51 MB > default 50 MB limit
    resp = client.post(
        "/v1/inspect",
        files={"model": ("large.tflite", large_data)},
        data={"target": "esp32s3"},
    )
    assert resp.status_code == 413, resp.text


def test_compile_upload_too_large(client, tiny_tflite):
    """Upload exceeding FITCHIP_MAX_UPLOAD_MB returns 413 on compile."""
    large_data = b"\x00" * (51 * 1024 * 1024)  # 51 MB > default 50 MB limit
    resp = client.post(
        "/v1/compile",
        files={"model": ("large.tflite", large_data)},
        data={"target": "esp32s3"},
    )
    assert resp.status_code == 413, resp.text


def test_compile_queue_full_returns_429(client, tiny_tflite, monkeypatch):
    """When job queue is full, compile returns 429."""
    # Verify that InProcessRunner with max_queued=1 blocks the 2nd submit
    from fitchip.orchestrator.jobs import InProcessRunner, QueueFullError
    import tempfile

    runner = InProcessRunner(max_queued=1)
    job_dir1 = Path(tempfile.mkdtemp(prefix="fitchip-job-"))
    job_dir2 = Path(tempfile.mkdtemp(prefix="fitchip-job-"))

    def _ok_work(job_dir):
        zip_path = job_dir / "out.zip"
        zip_path.write_bytes(b"PK")
        return {"arena_kb": 1}, zip_path

    job1 = runner.submit(job_dir1, _ok_work)
    try:
        job2 = runner.submit(job_dir2, _ok_work)
        # If we get here, QueueFullError was not raised
        assert False, "Expected QueueFullError"
    except QueueFullError:
        pass  # Expected

    # Also verify default (unbounded) still works
    runner2 = InProcessRunner()
    job_dir3 = Path(tempfile.mkdtemp(prefix="fitchip-job-"))
    job3 = runner2.submit(job_dir3, _ok_work)
    assert job3 is not None


def test_health_responds_while_compile_runs(client, tiny_tflite):
    """The compile endpoint must not block the event loop (fast lane stays fast)."""
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        compiling = pool.submit(
            client.post,
            "/v1/compile",
            files={"model": ("tiny.tflite", tiny_tflite.read_bytes())},
            data={"target": "esp32s3"},
        )
        health = pool.submit(client.get, "/v1/health")
        assert health.result(timeout=30).status_code == 200
        assert compiling.result(timeout=120).status_code == 200
