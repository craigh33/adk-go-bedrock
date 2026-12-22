# S3 artifact service

Persists ADK artifacts in Amazon S3 via [`artifact/s3`](../../artifact/s3), instead of the in-memory service the other examples use. The program wires the service the same way you would in `runner.Config{ArtifactService: ...}`, then saves an artifact, reloads it, and generates a pre-signed 15-minute GET URL.

Each version has its own S3 object under `[prefix/]appName/userID/sessionID/fileName/version` (or `.../userID/user/...` for `user:`-scoped filenames). The example loads and signs the version it just saved.

## Requirements

- AWS credentials via the default chain
- An S3 bucket you can read/write: `s3:PutObject`, `s3:GetObject`, `s3:DeleteObject`, `s3:ListBucket` on the configured prefix (plus KMS permissions if you set `SSEKMSKeyID`)

## Run

```bash
export ARTIFACT_S3_BUCKET=my-artifacts-bucket
export ARTIFACT_S3_PREFIX=adk-artifacts   # optional
go run ./examples/bedrock-artifact-s3
```

## Expected output

```
saved "greeting.txt" version 0
loaded: hello from S3-backed artifacts
pre-signed URL (expires 2026-07-07T16:15:00Z):
https://my-artifacts-bucket.s3.eu-west-1.amazonaws.com/adk-artifacts/artifact-s3-example/demo-user/demo-session/greeting.txt/0?X-Amz-…
```
