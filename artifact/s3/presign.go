package s3artifact

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/s3"
	"google.golang.org/adk/v2/artifact"
)

const defaultPresignTTL = 15 * time.Minute

// Presigner generates pre-signed S3 GET URLs. Use [PresignClientAdapter] to
// wrap *s3.PresignClient from your configured AWS SDK.
type Presigner interface {
	PresignGetObject(ctx context.Context, bucket, key string, ttl time.Duration) (url string, err error)
}

// PresignClientAdapter adapts *s3.PresignClient to [Presigner].
//
//	pc := s3.NewPresignClient(s3Client)
//	svc, _ := s3artifact.NewService(s3Client, s3artifact.Config{
//	    Bucket:    "my-bucket",
//	    Presigner: s3artifact.PresignClientAdapter{Client: pc},
//	})
type PresignClientAdapter struct {
	Client *s3.PresignClient
}

func (a PresignClientAdapter) PresignGetObject(
	ctx context.Context,
	bucket, key string,
	ttl time.Duration,
) (string, error) {
	if a.Client == nil {
		return "", errors.New("s3artifact: PresignClientAdapter.Client is nil")
	}
	req, err := a.Client.PresignGetObject(ctx, &s3.GetObjectInput{
		Bucket: aws.String(bucket),
		Key:    aws.String(key),
	}, func(opts *s3.PresignOptions) {
		opts.Expires = ttl
	})
	if err != nil {
		return "", err
	}
	return req.URL, nil
}

// PresignLoadRequest is the input to [Service.PresignLoad].
type PresignLoadRequest struct {
	AppName   string
	UserID    string
	SessionID string
	FileName  string
	// ExactVersion selects a specific version, including zero. Omit both
	// version fields to sign the latest version.
	ExactVersion *int64
	// Version retains the original convention where zero means latest.
	//
	// Deprecated: use ExactVersion to select a version.
	Version int64
	// TTL overrides [Config.PresignTTL] for this request.
	// 0 falls back to Config.PresignTTL, then to 15 minutes.
	TTL time.Duration
}

// PresignLoadResponse is the output of [Service.PresignLoad].
type PresignLoadResponse struct {
	// URL is the pre-signed GET URL for the artifact.
	URL string
	// Version is the resolved version the URL points at.
	Version int64
	// Expires is the approximate wall-clock time the URL becomes invalid.
	Expires time.Time
}

// PresignLoad returns a pre-signed GET URL for an artifact. It uses the
// latest version by default and requires [Config.Presigner] to be set.
func (s *Service) PresignLoad(ctx context.Context, req *PresignLoadRequest) (*PresignLoadResponse, error) {
	if s.cfg.Presigner == nil {
		return nil, errors.New("s3artifact: Presigner not configured in Config")
	}
	if req.TTL < 0 {
		return nil, errors.New("TTL must be non-negative")
	}
	load := artifact.LoadRequest{
		AppName: req.AppName, UserID: req.UserID, SessionID: req.SessionID, FileName: req.FileName,
		Version: req.ExactVersion,
	}
	if req.Version != 0 {
		if load.Version != nil {
			return nil, errors.New("cannot set both Version and ExactVersion")
		}
		load.Version = &req.Version
	}
	if load.Version != nil && *load.Version < 0 {
		return nil, errors.New("version must be non-negative")
	}
	if err := load.Validate(); err != nil {
		return nil, fmt.Errorf("request validation failed: %w", err)
	}

	version, err := s.resolveVersion(ctx, req.AppName, req.UserID, req.SessionID, req.FileName, load.Version)
	if err != nil {
		return nil, err
	}

	// resolveVersion returns an explicit version as-is without an S3 probe.
	// Verify the object exists so callers get fs.ErrNotExist rather than a
	// signed URL that returns 404 on use.
	key := s.objectKey(req.AppName, req.UserID, req.SessionID, req.FileName, version)
	if load.Version != nil {
		if _, err := s.client.HeadObject(ctx, &s3.HeadObjectInput{
			Bucket: aws.String(s.cfg.Bucket),
			Key:    aws.String(key),
		}); err != nil {
			if isNotFound(err) {
				return nil, fmt.Errorf("artifact %q version %d not found: %w", req.FileName, version, fs.ErrNotExist)
			}
			return nil, fmt.Errorf("could not verify artifact %q version %d: %w", req.FileName, version, err)
		}
	}

	ttl := req.TTL
	if ttl <= 0 {
		ttl = s.cfg.PresignTTL
	}
	if ttl <= 0 {
		ttl = defaultPresignTTL
	}

	url, err := s.cfg.Presigner.PresignGetObject(ctx, s.cfg.Bucket, key, ttl)
	if err != nil {
		return nil, fmt.Errorf("failed to presign s3://%s/%s: %w", s.cfg.Bucket, key, err)
	}

	return &PresignLoadResponse{
		URL:     url,
		Version: version,
		Expires: time.Now().Add(ttl),
	}, nil
}
