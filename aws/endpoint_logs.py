"""
Print the CloudWatch logs of the SageMaker endpoint (why did the model process exit?).

Reads every log stream of /aws/sagemaker/Endpoints/<endpoint name> from the last N minutes
and prints the lines in time order. Read only: it changes nothing on AWS.

Run from the project root:
    python aws/endpoint_logs.py              last 60 minutes
    python aws/endpoint_logs.py --minutes 15
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import preprocess                          # noqa: E402
import s3_data                             # noqa: E402  (make_s3_client loads .env)


def main():
    parser = argparse.ArgumentParser(description="Print the endpoint's CloudWatch logs.")
    parser.add_argument("--minutes", type=int, default=60)
    arguments = parser.parse_args()

    config = preprocess.load_config(PROJECT_ROOT / "config.yaml")
    region = config["aws"]["region"]
    group = "/aws/sagemaker/Endpoints/" + config["aws"]["endpoint"]["name"]

    s3_data.make_s3_client(config, PROJECT_ROOT)   # same .env loading as the other scripts
    import boto3
    logs = boto3.client("logs", region_name=region)

    start_ms = int((time.time() - arguments.minutes * 60) * 1000)
    lines = []
    next_token = None
    while True:
        request = {"logGroupName": group, "startTime": start_ms}
        if next_token is not None:
            request["nextToken"] = next_token
        response = logs.filter_log_events(**request)
        for event in response["events"]:
            lines.append((event["timestamp"], event["logStreamName"], event["message"].rstrip()))
        next_token = response.get("nextToken")
        if next_token is None:
            break

    lines.sort()
    print(f"{len(lines)} lines from {group} (last {arguments.minutes} min)")
    for timestamp, stream, message in lines:
        clock = time.strftime("%H:%M:%S", time.localtime(timestamp / 1000))
        print(f"{clock} [{stream[-8:]}] {message}")


if __name__ == "__main__":
    main()
