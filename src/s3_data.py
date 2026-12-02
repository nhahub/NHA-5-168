"""
Upload the project data to S3, or download it from S3 (FR-1, NFR-7).

Files (a fixed list, nothing else is ever sent):
    data/raw/<raw file>                    -> s3://<bucket>/<raw_prefix>/<raw file>
    data/processed/train.parquet           -> s3://<bucket>/<processed_prefix>/train.parquet
    data/processed/validation.parquet      -> ...
    data/processed/test.parquet            -> ...
    data/processed/split_summary.json      -> ...  (holds the SHA-256 of the three splits)

Rules:
    - Every uploaded file carries its SHA-256 in the S3 metadata ("sha256").
    - A file already on S3 with the same hash is skipped.
    - A file already on S3 with a DIFFERENT hash is refused: the stored version never
      changes, so every model is compared on the same test set (BR-5).
      A new split goes to a new prefix (data/processed/v2).
    - A downloaded file is checked against its expected hash before it is kept.

Credentials come from .env (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY), never from code
or config (NFR-5). Bucket and region come from config.yaml (FR-7).

Run from the project root:
    python src/s3_data.py upload
    python src/s3_data.py download
"""

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess                          # noqa: E402  (find_project_root, load_config)

logger = logging.getLogger("s3_data")

HASH_METADATA_KEY = "sha256"
READ_CHUNK_BYTES = 1024 * 1024             # hash files 1 MB at a time


# ====================================================================== 1. file list
def build_file_list(config, project_root):
    """
    Return the fixed list of files to move, in the order they should be moved.

    Each item is a dict: {"local_path": Path, "s3_key": str, "split_name": str or None}.
    split_name is "train" / "validation" / "test" for the parquet splits, else None.
    split_summary.json comes before the splits, so a download can read the
    expected hashes from it before it checks the splits.
    """
    data_config = config["data"]
    output_config = data_config["output"]
    s3_config = config["aws"]["s3_data"]

    file_list = []

    # the raw dataset file
    raw_path = project_root / data_config["raw_path"]
    raw_key = s3_config["raw_prefix"] + "/" + raw_path.name
    file_list.append({"local_path": raw_path, "s3_key": raw_key, "split_name": None})

    # the split summary (holds the hashes of the splits)
    processed_dir = project_root / data_config["processed_dir"]
    summary_name = output_config["summary_file"]
    summary_key = s3_config["processed_prefix"] + "/" + summary_name
    file_list.append({"local_path": processed_dir / summary_name, "s3_key": summary_key, "split_name": None})

    # the three parquet splits
    for split_name in ["train", "validation", "test"]:
        file_name = output_config["files"][split_name]
        split_key = s3_config["processed_prefix"] + "/" + file_name
        file_list.append({"local_path": processed_dir / file_name, "s3_key": split_key, "split_name": split_name})

    return file_list


# ====================================================================== 2. hashes
def sha256_of_file(path):
    """SHA-256 of a file, read in chunks so a large file does not fill the memory."""
    hasher = hashlib.sha256()
    with open(path, "rb") as file:
        while True:
            chunk = file.read(READ_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def read_split_hashes(summary_path):
    """Return {"train": hash, "validation": hash, "test": hash} from split_summary.json."""
    with open(summary_path, encoding="utf-8") as summary_file:
        summary = json.load(summary_file)
    split_hashes = {}
    for split_name, file_info in summary["files"].items():
        split_hashes[split_name] = file_info["sha256"]
    return split_hashes


def decide_upload_action(local_hash, remote_hash):
    """
    What to do with one file on upload:
        "upload" -> not on S3 yet
        "skip"   -> already on S3 with the same content
        "refuse" -> on S3 with different content (the stored version never changes)
    """
    if remote_hash is None:
        return "upload"
    if remote_hash == local_hash:
        return "skip"
    return "refuse"


# ====================================================================== 3. S3 helpers
def make_s3_client(config, project_root):
    """Load the keys from .env into the environment, then open an S3 client for the configured region."""
    import boto3
    from dotenv import load_dotenv

    env_path = project_root / ".env"
    if not env_path.exists():
        raise FileNotFoundError(f"{env_path} not found: put AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY there.")
    load_dotenv(env_path)
    return boto3.client("s3", region_name=config["aws"]["region"])


def remote_hash_of(s3_client, bucket, key):
    """The sha256 stored in the S3 metadata of an object, or None if the object does not exist."""
    from botocore.exceptions import ClientError

    try:
        response = s3_client.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        error_code = error.response["Error"]["Code"]
        if error_code in ("404", "NoSuchKey", "NotFound"):
            return None
        raise
    metadata = response.get("Metadata", {})
    return metadata.get(HASH_METADATA_KEY)


# ====================================================================== 4. upload
def check_local_splits(file_list):
    """Before uploading, make sure the local splits still match the hashes in split_summary.json."""
    summary_path = None
    for item in file_list:
        if item["local_path"].name.endswith(".json"):
            summary_path = item["local_path"]
    split_hashes = read_split_hashes(summary_path)

    for item in file_list:
        if item["split_name"] is None:
            continue
        expected_hash = split_hashes[item["split_name"]]
        actual_hash = sha256_of_file(item["local_path"])
        if actual_hash != expected_hash:
            raise ValueError(
                f"{item['local_path'].name} does not match split_summary.json: "
                "run python src/preprocess.py again before uploading."
            )


def upload_files(s3_client, bucket, file_list):
    """Upload every file that is not on S3 yet. Return the counts per action."""
    for item in file_list:
        if not item["local_path"].exists():
            raise FileNotFoundError(f"{item['local_path']} not found: nothing was uploaded.")
    check_local_splits(file_list)

    counts = {"upload": 0, "skip": 0, "bytes": 0}
    for item in file_list:
        local_hash = sha256_of_file(item["local_path"])
        remote_hash = remote_hash_of(s3_client, bucket, item["s3_key"])
        action = decide_upload_action(local_hash, remote_hash)

        if action == "refuse":
            raise ValueError(
                f"s3://{bucket}/{item['s3_key']} already exists with different content. "
                "Stored data never changes: use a new prefix (for example data/processed/v2) in config.yaml."
            )

        if action == "skip":
            logger.info("skip      %s (same content already on S3)", item["s3_key"])
            counts["skip"] += 1
            continue

        file_size = item["local_path"].stat().st_size
        s3_client.upload_file(
            str(item["local_path"]), bucket, item["s3_key"],
            ExtraArgs={"Metadata": {HASH_METADATA_KEY: local_hash}},
        )
        logger.info("uploaded  %s (%.1f MB)", item["s3_key"], file_size / 1024 / 1024)
        counts["upload"] += 1
        counts["bytes"] += file_size

    return counts


# ====================================================================== 5. download
def expected_hash_for(item, s3_client, bucket, split_hashes):
    """
    The hash a downloaded file must have:
        - a split: the hash written in split_summary.json
        - any other file: the hash stored with it on S3
    """
    if item["split_name"] is not None:
        return split_hashes[item["split_name"]]
    remote_hash = remote_hash_of(s3_client, bucket, item["s3_key"])
    if remote_hash is None:
        raise FileNotFoundError(f"s3://{bucket}/{item['s3_key']} not found (or has no sha256): run the upload first.")
    return remote_hash


def download_files(s3_client, bucket, file_list):
    """Download every file whose local copy is missing or different. Return the counts per action."""
    counts = {"download": 0, "skip": 0, "bytes": 0}
    split_hashes = {}

    for item in file_list:
        expected_hash = expected_hash_for(item, s3_client, bucket, split_hashes)
        local_path = item["local_path"]

        if local_path.exists() and sha256_of_file(local_path) == expected_hash:
            logger.info("skip      %s (local copy already correct)", local_path.name)
            counts["skip"] += 1
        else:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = local_path.with_name(local_path.name + ".part")
            s3_client.download_file(bucket, item["s3_key"], str(temporary_path))

            downloaded_hash = sha256_of_file(temporary_path)
            if downloaded_hash != expected_hash:
                temporary_path.unlink()
                raise ValueError(f"{local_path.name}: downloaded content does not match its hash, file not kept.")

            temporary_path.replace(local_path)
            file_size = local_path.stat().st_size
            logger.info("downloaded %s (%.1f MB)", local_path.name, file_size / 1024 / 1024)
            counts["download"] += 1
            counts["bytes"] += file_size

        # once the summary is local, the split hashes can be read from it
        if local_path.name.endswith(".json"):
            split_hashes = read_split_hashes(local_path)

    return counts


# ====================================================================== main
def main():
    parser = argparse.ArgumentParser(description="Upload the project data to S3, or download it from S3.")
    parser.add_argument("action", choices=["upload", "download"])
    parser.add_argument("--config", default=None, help="path to config.yaml (default: project root)")
    arguments = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    project_root = preprocess.find_project_root()
    config_path = arguments.config or project_root / "config.yaml"
    config = preprocess.load_config(config_path)

    bucket = config["aws"]["s3_bucket"]
    file_list = build_file_list(config, project_root)
    s3_client = make_s3_client(config, project_root)

    if arguments.action == "upload":
        counts = upload_files(s3_client, bucket, file_list)
        logger.info("done: %d uploaded, %d skipped, %.1f MB sent to s3://%s",
                    counts["upload"], counts["skip"], counts["bytes"] / 1024 / 1024, bucket)
    else:
        counts = download_files(s3_client, bucket, file_list)
        logger.info("done: %d downloaded, %d skipped, %.1f MB received from s3://%s",
                    counts["download"], counts["skip"], counts["bytes"] / 1024 / 1024, bucket)


if __name__ == "__main__":
    main()
