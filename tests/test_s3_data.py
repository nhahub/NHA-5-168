"""
Tests for src/s3_data.py. No AWS account is used: a small fake S3 client keeps
the objects in a dict. Run from the project root:  pytest tests/test_s3_data.py
"""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import s3_data  # noqa: E402


# ------------------------------------------------------------------ fake S3
class FakeS3Client:
    """Keeps objects as {key: (bytes, metadata)}; enough for head/upload/download."""

    def __init__(self):
        self.objects = {}

    def head_object(self, Bucket, Key):
        from botocore.exceptions import ClientError
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {"Metadata": self.objects[Key][1]}

    def upload_file(self, Filename, Bucket, Key, ExtraArgs):
        self.objects[Key] = (Path(Filename).read_bytes(), dict(ExtraArgs["Metadata"]))

    def download_file(self, Bucket, Key, Filename):
        Path(Filename).write_bytes(self.objects[Key][0])


# ------------------------------------------------------------------ fake project
def make_project(root):
    """A tiny project: raw csv, three splits, and a summary with their real hashes."""
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "processed").mkdir(parents=True)
    (root / "data" / "raw" / "tickets.csv").write_text("subject,body\na,b\n")

    files_info = {}
    for split_name in ["train", "validation", "test"]:
        content = f"{split_name} rows".encode()
        (root / "data" / "processed" / f"{split_name}.parquet").write_bytes(content)
        files_info[split_name] = {"file": f"{split_name}.parquet", "sha256": hashlib.sha256(content).hexdigest()}
    (root / "data" / "processed" / "split_summary.json").write_text(json.dumps({"files": files_info}))

    return {
        "data": {
            "raw_path": "data/raw/tickets.csv",
            "processed_dir": "data/processed",
            "output": {
                "files": {"train": "train.parquet", "validation": "validation.parquet", "test": "test.parquet"},
                "summary_file": "split_summary.json",
            },
        },
        "aws": {"s3_data": {"raw_prefix": "data/raw", "processed_prefix": "data/processed/v1"}},
    }


# ------------------------------------------------------------------ 1. file list
def test_file_list_is_fixed_and_summary_comes_before_splits(tmp_path):
    config = make_project(tmp_path)
    keys = [item["s3_key"] for item in s3_data.build_file_list(config, tmp_path)]
    assert keys == [
        "data/raw/tickets.csv",
        "data/processed/v1/split_summary.json",
        "data/processed/v1/train.parquet",
        "data/processed/v1/validation.parquet",
        "data/processed/v1/test.parquet",
    ]


# ------------------------------------------------------------------ 2. upload decision
def test_decide_upload_action():
    assert s3_data.decide_upload_action("abc", None) == "upload"
    assert s3_data.decide_upload_action("abc", "abc") == "skip"
    assert s3_data.decide_upload_action("abc", "xyz") == "refuse"


# ------------------------------------------------------------------ 3. upload
def test_upload_twice_sends_each_file_once(tmp_path):
    config = make_project(tmp_path)
    file_list = s3_data.build_file_list(config, tmp_path)
    client = FakeS3Client()

    first = s3_data.upload_files(client, "bucket", file_list)
    second = s3_data.upload_files(client, "bucket", file_list)

    assert first["upload"] == 5 and first["skip"] == 0
    assert second["upload"] == 0 and second["skip"] == 5
    for key, (content, metadata) in client.objects.items():
        assert metadata["sha256"] == hashlib.sha256(content).hexdigest()


def test_upload_refuses_to_overwrite_a_stored_file(tmp_path):
    config = make_project(tmp_path)
    file_list = s3_data.build_file_list(config, tmp_path)
    client = FakeS3Client()
    s3_data.upload_files(client, "bucket", file_list)

    (tmp_path / "data" / "raw" / "tickets.csv").write_text("changed\n")
    with pytest.raises(ValueError, match="different content"):
        s3_data.upload_files(client, "bucket", file_list)


def test_upload_stops_when_a_split_does_not_match_the_summary(tmp_path):
    config = make_project(tmp_path)
    (tmp_path / "data" / "processed" / "test.parquet").write_bytes(b"edited by hand")
    with pytest.raises(ValueError, match="does not match split_summary"):
        s3_data.upload_files(FakeS3Client(), "bucket", s3_data.build_file_list(config, tmp_path))


# ------------------------------------------------------------------ 4. download
def test_download_into_an_empty_project_gets_identical_files(tmp_path):
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    source_root.mkdir()
    config = make_project(source_root)
    client = FakeS3Client()
    s3_data.upload_files(client, "bucket", s3_data.build_file_list(config, source_root))

    counts = s3_data.download_files(client, "bucket", s3_data.build_file_list(config, target_root))

    assert counts["download"] == 5
    for relative in ["data/raw/tickets.csv", "data/processed/test.parquet", "data/processed/split_summary.json"]:
        assert (target_root / relative).read_bytes() == (source_root / relative).read_bytes()
    assert list(target_root.rglob("*.part")) == []


def test_download_rejects_a_corrupted_object(tmp_path):
    source_root = tmp_path / "source"
    source_root.mkdir()
    config = make_project(source_root)
    client = FakeS3Client()
    s3_data.upload_files(client, "bucket", s3_data.build_file_list(config, source_root))

    content, metadata = client.objects["data/processed/v1/test.parquet"]
    client.objects["data/processed/v1/test.parquet"] = (b"corrupted", metadata)

    target_root = tmp_path / "target"
    with pytest.raises(ValueError, match="does not match its hash"):
        s3_data.download_files(client, "bucket", s3_data.build_file_list(config, target_root))
    assert not (target_root / "data" / "processed" / "test.parquet").exists()
