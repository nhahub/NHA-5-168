# IAM setup for the deployment (done once by the account owner)

Everything is limited to region `eu-north-1` and to resources whose names start with `nha-5-168-`.
Replace `ACCOUNT_ID` with the 12-digit account ID in every file before pasting it.
No keys or secrets are in these files.

## 1. Checks before anything else (console, region eu-north-1)

| # | Where | What to look for |
|---|---|---|
| 1 | Service Quotas → Amazon SageMaker → search "serverless" | "Maximum number of serverless endpoints" and "Maximum total concurrency that can be allocated across all serverless endpoints" must be above 0. If 0: request an increase now (it can take days). |
| 2 | Settings / Billing → Free Tier | Remaining credits and the date the free plan ends (6 months after sign-up, or earlier if the credits run out). It must end after the project delivery date. |
| 3 | SageMaker AI console | It opens in eu-north-1 without an access error. |

## 2. Role for the SageMaker endpoint: `nha-5-168-sagemaker-exec`

IAM → Roles → Create role → Custom trust policy:
- Trust policy: `sagemaker-exec-role-trust.json`
- Add an inline policy: `sagemaker-exec-role-policy.json` (reads the model from `s3://nha-5-168-document-routing/models/*`, pulls the prebuilt scikit-learn container, writes logs and metrics)

## 3. Role for the Lambda function: `nha-5-168-lambda-exec`

- Trust policy: `lambda-exec-role-trust.json`
- Inline policy: `lambda-exec-role-policy.json` (calls the project endpoint only, writes its own logs)

## 4. Extra permissions for the IAM user `abdelrahman`

IAM → Users → abdelrahman → Add permissions → Create inline policy → JSON:
- `abdelrahman-deploy-policy.json`

It allows: create, update, delete and call SageMaker models, endpoint configs and endpoints named `nha-5-168-*`;
pass only the two roles above; manage Lambda functions named `nha-5-168-*`; manage API Gateway REST APIs, API keys
and usage plans in eu-north-1; read the project's logs. It does not allow creating users, roles or policies.

Also check that the existing S3 policy of `abdelrahman` allows `s3:PutObject` on
`arn:aws:s3:::nha-5-168-document-routing/*` (the model is uploaded to `models/`).

## 5. Send back

The answers to the three checks in section 1, and a confirmation that the two roles and the user policy exist.
