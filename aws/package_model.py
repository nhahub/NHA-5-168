"""
A2: build model.tar.gz for the SageMaker endpoint and upload it to S3.

    s3://<bucket>/<model_prefix>/<version>/model.tar.gz
    s3://<bucket>/<model_prefix>/<version>/manifest.json   (hash of every file inside)

Rules (the same as src/s3_data.py):
    - The archive is built the same way every time (fixed order, dates and owners), so the same
      files always give the same SHA-256.
    - Same hash already on S3 -> skip. Different hash -> refuse: a published version never changes.
      A new model gets a new version in config.yaml (inference.model.version).
    - requirements.txt pins the scikit-learn and PyYAML versions installed HERE, the versions the
      models were trained with: joblib files do not load across scikit-learn versions.

Run from the project root:
    python aws/package_model.py            build and upload
    python aws/package_model.py --dry-run  build only (dist/<version>/model.tar.gz)
"""

import argparse
import gzip
import hashlib
import io
import json
import logging
import sys
import tarfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import preprocess                          # noqa: E402
import s3_data                             # noqa: E402

logger = logging.getLogger("package_model")

TARGETS = ["type", "department"]


# ====================================================================== 1. what goes inside
def requirements_text():
    """Pin the libraries the models need, at the versions installed on this machine."""
    import sklearn
    import yaml

    lines = [
        f"scikit-learn=={sklearn.__version__}",
        f"PyYAML=={yaml.__version__}",
    ]
    return "\n".join(lines) + "\n"


def archive_members(config):
    """
    Return the list of (path inside the archive, bytes) in a fixed order.
    Everything is read into memory first: the archive holds a few MB.
    """
    models_dir = PROJECT_ROOT / config["baseline"]["models_dir"]
    members = []

    for target_name in TARGETS:
        for file_name in ["pipeline.joblib", "best_config.json"]:
            source = models_dir / target_name / file_name
            if not source.exists():
                raise FileNotFoundError(f"{source} not found: run python src/train_baseline.py first.")
            members.append((f"{target_name}/{file_name}", source.read_bytes()))

    members.append(("config.yaml", (PROJECT_ROOT / "config.yaml").read_bytes()))
    members.append(("code/inference.py", (PROJECT_ROOT / "aws" / "inference.py").read_bytes()))
    members.append(("code/predict.py", (PROJECT_ROOT / "src" / "predict.py").read_bytes()))
    members.append(("code/preprocess.py", (PROJECT_ROOT / "src" / "preprocess.py").read_bytes()))
    members.append(("code/validation.py", (PROJECT_ROOT / "src" / "validation.py").read_bytes()))
    members.append(("code/requirements.txt", requirements_text().encode("utf-8")))
    return members


# ====================================================================== 2. reproducible archive
def build_archive(members, output_path):
    """
    Write a .tar.gz whose bytes depend only on the members: sorted names, date 0,
    owner 0, mode 0644, and gzip without a timestamp.
    """
    sorted_members = sorted(members, key=lambda member: member[0])
    tar_buffer = io.BytesIO()
    with tarfile.open(fileobj=tar_buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for name, content in sorted_members:
            info = tarfile.TarInfo(name)
            info.size = len(content)
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(content))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as raw_file:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_file, mtime=0) as gzip_file:
            gzip_file.write(tar_buffer.getvalue())
    return output_path


def build_manifest(members, version, archive_hash):
    """Hash of each file inside, so anyone can check which models are deployed."""
    files = {}
    for name, content in sorted(members, key=lambda member: member[0]):
        files[name] = hashlib.sha256(content).hexdigest()
    return {"version": version, "model_tar_gz_sha256": archive_hash, "files": files}


# ====================================================================== 3. upload
def upload_package(s3_client, bucket, key_prefix, archive_path, manifest):
    """Upload model.tar.gz and manifest.json with the same skip / refuse rules as the data."""
    manifest_path = archive_path.parent / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    uploads = [(archive_path, key_prefix + "/model.tar.gz"), (manifest_path, key_prefix + "/manifest.json")]
    for local_path, key in uploads:
        local_hash = s3_data.sha256_of_file(local_path)
        remote_hash = s3_data.remote_hash_of(s3_client, bucket, key)
        action = s3_data.decide_upload_action(local_hash, remote_hash)
        if action == "refuse":
            raise ValueError(
                f"s3://{bucket}/{key} already exists with different content. A published model never "
                "changes: set a new inference.model.version in config.yaml."
            )
        if action == "skip":
            logger.info("skip      %s (same content already on S3)", key)
            continue
        s3_client.upload_file(str(local_path), bucket, key,
                              ExtraArgs={"Metadata": {s3_data.HASH_METADATA_KEY: local_hash}})
        logger.info("uploaded  %s (%.1f MB)", key, local_path.stat().st_size / 1024 / 1024)


# ====================================================================== main
def main():
    parser = argparse.ArgumentParser(description="Build model.tar.gz and upload it to S3.")
    parser.add_argument("--dry-run", action="store_true", help="build only, do not upload")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = preprocess.load_config(PROJECT_ROOT / "config.yaml")
    version = config["inference"]["model"]["version"]
    members = archive_members(config)
    archive_path = build_archive(members, PROJECT_ROOT / "dist" / version / "model.tar.gz")
    archive_hash = s3_data.sha256_of_file(archive_path)
    manifest = build_manifest(members, version, archive_hash)
    logger.info("built %s (%d files, sha256 %s)", archive_path, len(members), archive_hash[:12])
    logger.info("requirements: %s", requirements_text().strip().replace("\n", ", "))

    if arguments.dry_run:
        return

    bucket = config["aws"]["s3_bucket"]
    key_prefix = config["aws"]["serving"]["model_prefix"] + "/" + version
    s3_client = s3_data.make_s3_client(config, PROJECT_ROOT)
    upload_package(s3_client, bucket, key_prefix, archive_path, manifest)
    logger.info("model data: s3://%s/%s/model.tar.gz", bucket, key_prefix)


if __name__ == "__main__":
    main()
