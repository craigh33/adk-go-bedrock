# s3artifact

`s3artifact` implements `google.golang.org/adk/v2/artifact.Service` backed by Amazon S3.

## Usage

```go
ctx := context.Background()

awsCfg, err := config.LoadDefaultConfig(ctx)
if err != nil {
    log.Fatal(err)
}

svc, err := s3artifact.NewService(
    s3.NewFromConfig(awsCfg),
    s3artifact.Config{
        Bucket:      "my-artifact-bucket",
        KeyPrefix:   "adk",            // optional; share a bucket with other data
        SSEKMSKeyID: "arn:aws:kms:…",  // optional; leave empty to use bucket default encryption
    },
)
if err != nil {
    log.Fatal(err)
}

r, err := runner.New(runner.Config{
    AppName:         "my-app",
    Agent:           agent,
    ArtifactService: svc,
})
```

See [`examples/bedrock-artifact-s3`](../../examples/bedrock-artifact-s3) for a runnable setup.

## Required IAM Actions

The AWS principal needs the following permissions on the bucket:

- `s3:GetObject` — `arn:aws:s3:::<bucket>/*`
- `s3:PutObject` — `arn:aws:s3:::<bucket>/*`
- `s3:DeleteObject` — `arn:aws:s3:::<bucket>/*`
- `s3:ListBucket` — `arn:aws:s3:::<bucket>`

## Storage Shape

Each artifact version occupies one S3 object. The key depends on the artifact's scope.

```
[keyPrefix/]<appName>/<userID>/<sessionID>/<fileName>/<version>   # session-scoped
[keyPrefix/]<appName>/<userID>/user/<fileName>/<version>           # user-scoped (fileName has "user:" prefix)
```

S3 bucket versioning is not used and is not required.

## Version Semantics

- `Save` starts at version `0` and then uses the highest stored version plus one. Existing objects keep their version numbers. ADK ignores the deprecated `SaveRequest.Version` field.
- Omit `Version` or set it to `nil` to load or inspect the latest version. **Deleting with a nil version removes every version.** Use `Version: &saved.Version` to load, inspect, or delete a specific version, including version `0`.
- When writers compete for the same version, `Save` lists versions again before retrying the conditional write. It waits a random interval between attempts. The maximum wait starts at 10 ms and doubles up to one second. After 16 conflicts, callers can check `errors.Is(err, s3artifact.ErrVersionConflict)` and retry. All writers must use conditional writes to prevent overwrites.

## Pre-signed URLs

`PresignLoad` generates a short-lived S3 GET URL so callers can hand a
direct-download link to a client without streaming bytes through the
application layer. `PresignLoadRequest.Version` now takes an `*int64`.
Omit it or set it to `nil` for the latest version. Use `Version: &saved.Version`
to sign a specific version, including `0`.

```go
pc := s3.NewPresignClient(s3Client)

svc, err := s3artifact.NewService(s3Client, s3artifact.Config{
    Bucket:     "my-artifact-bucket",
    Presigner:  s3artifact.PresignClientAdapter{Client: pc},
    PresignTTL: 15 * time.Minute, // default; override per-request with PresignLoadRequest.TTL
})

resp, err := svc.PresignLoad(ctx, &s3artifact.PresignLoadRequest{
    AppName: "my-app", UserID: "u1", SessionID: "s1",
    FileName: "report.pdf",
    TTL:      time.Hour,      // overrides PresignTTL for this request
})
// resp.URL   — signed https://… URL
// resp.Version — resolved version
// resp.Expires — approximate expiry time
```

`Config.Presigner` is opt-in: services that do not set it are unaffected and
`PresignLoad` returns an error if called without one.

No additional S3 actions are needed beyond `s3:GetObject` (already required for `Load`), but if objects are encrypted with SSE-KMS you may also need `kms:Decrypt` on the KMS key.
The credentials embedded in the signed URL belong to the signer at signing time.

## Limitations

- Listing uses `ListObjectsV2` with a delimiter and requires `s3:ListBucket` on the bucket (not just the prefix).
