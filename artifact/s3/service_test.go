package s3artifact

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"slices"
	"sort"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/s3"
	"github.com/aws/aws-sdk-go-v2/service/s3/types"
	"github.com/aws/smithy-go"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/artifact"
)

// fakeS3 is an in-memory Client, storing objects by key.
type fakeS3 struct {
	mu      sync.Mutex
	objects map[string]fakeObject
	// listPageSize forces ListObjectsV2 pagination when > 0.
	listPageSize int
	// putSSE records the encryption settings of the last PutObject.
	putSSE         types.ServerSideEncryption
	putSSEKeyID    string
	putIfNoneMatch string
	putCalls       int
	putErr         error
	putDelay       time.Duration
}

type fakeObject struct {
	data         []byte
	contentType  string
	lastModified time.Time
}

func newFakeS3() *fakeS3 {
	return &fakeS3{objects: map[string]fakeObject{}}
}

func (f *fakeS3) PutObject(
	_ context.Context,
	in *s3.PutObjectInput,
	_ ...func(*s3.Options),
) (*s3.PutObjectOutput, error) {
	data, err := io.ReadAll(in.Body)
	if err != nil {
		return nil, err
	}
	if f.putDelay > 0 {
		time.Sleep(f.putDelay)
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.putCalls++
	if f.putErr != nil {
		return nil, f.putErr
	}
	key := aws.ToString(in.Key)
	if _, exists := f.objects[key]; exists && aws.ToString(in.IfNoneMatch) == "*" {
		return nil, &smithy.GenericAPIError{Code: "PreconditionFailed"}
	}
	f.objects[key] = fakeObject{
		data:         data,
		contentType:  aws.ToString(in.ContentType),
		lastModified: time.Unix(1700000000, 0),
	}
	f.putSSE = in.ServerSideEncryption
	f.putSSEKeyID = aws.ToString(in.SSEKMSKeyId)
	f.putIfNoneMatch = aws.ToString(in.IfNoneMatch)
	return &s3.PutObjectOutput{}, nil
}

func (f *fakeS3) GetObject(
	_ context.Context,
	in *s3.GetObjectInput,
	_ ...func(*s3.Options),
) (*s3.GetObjectOutput, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	obj, ok := f.objects[aws.ToString(in.Key)]
	if !ok {
		return nil, &types.NoSuchKey{}
	}
	return &s3.GetObjectOutput{
		Body:        io.NopCloser(bytes.NewReader(obj.data)),
		ContentType: aws.String(obj.contentType),
	}, nil
}

func (f *fakeS3) HeadObject(
	_ context.Context,
	in *s3.HeadObjectInput,
	_ ...func(*s3.Options),
) (*s3.HeadObjectOutput, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	obj, ok := f.objects[aws.ToString(in.Key)]
	if !ok {
		return nil, &types.NotFound{}
	}
	return &s3.HeadObjectOutput{
		ContentType:  aws.String(obj.contentType),
		LastModified: aws.Time(obj.lastModified),
		Metadata:     map[string]string{"origin": "test"},
	}, nil
}

func (f *fakeS3) DeleteObject(
	_ context.Context,
	in *s3.DeleteObjectInput,
	_ ...func(*s3.Options),
) (*s3.DeleteObjectOutput, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	delete(f.objects, aws.ToString(in.Key))
	return &s3.DeleteObjectOutput{}, nil
}

func (f *fakeS3) ListObjectsV2(
	_ context.Context,
	in *s3.ListObjectsV2Input,
	_ ...func(*s3.Options),
) (*s3.ListObjectsV2Output, error) {
	prefix := aws.ToString(in.Prefix)
	delimiter := aws.ToString(in.Delimiter)

	var allKeys []string
	f.mu.Lock()
	for k := range f.objects {
		if strings.HasPrefix(k, prefix) {
			allKeys = append(allKeys, k)
		}
	}
	f.mu.Unlock()
	sort.Strings(allKeys)

	if delimiter != "" {
		return f.listWithDelimiter(allKeys, prefix, delimiter, aws.ToString(in.ContinuationToken))
	}

	start := pageStart(allKeys, aws.ToString(in.ContinuationToken))
	end, truncated := pageEnd(len(allKeys), start, f.listPageSize)
	out := &s3.ListObjectsV2Output{IsTruncated: aws.Bool(truncated)}
	for _, k := range allKeys[start:end] {
		out.Contents = append(out.Contents, types.Object{Key: aws.String(k)})
	}
	if truncated {
		out.NextContinuationToken = aws.String(allKeys[end-1])
	}
	return out, nil
}

// listWithDelimiter collapses keys that share a common prefix (up to the first
// occurrence of delimiter after the listing prefix) into CommonPrefixes entries,
// mirroring real S3 behaviour. Pagination uses the same token scheme as the
// non-delimiter path.
func (f *fakeS3) listWithDelimiter(
	allKeys []string,
	prefix, delimiter, token string,
) (*s3.ListObjectsV2Output, error) {
	seen := map[string]bool{}
	var items []string
	for _, k := range allKeys {
		rest := k[len(prefix):]
		if idx := strings.Index(rest, delimiter); idx >= 0 {
			cp := prefix + rest[:idx+1]
			if !seen[cp] {
				seen[cp] = true
				items = append(items, cp)
			}
		} else {
			items = append(items, k)
		}
	}

	start := pageStart(items, token)
	end, truncated := pageEnd(len(items), start, f.listPageSize)
	out := &s3.ListObjectsV2Output{IsTruncated: aws.Bool(truncated)}
	for _, item := range items[start:end] {
		if strings.HasSuffix(item, delimiter) {
			out.CommonPrefixes = append(out.CommonPrefixes, types.CommonPrefix{Prefix: aws.String(item)})
		} else {
			out.Contents = append(out.Contents, types.Object{Key: aws.String(item)})
		}
	}
	if truncated {
		out.NextContinuationToken = aws.String(items[end-1])
	}
	return out, nil
}

func pageStart(items []string, token string) int {
	if token == "" {
		return 0
	}
	for i, item := range items {
		if item > token {
			return i
		}
	}
	return len(items)
}

func pageEnd(total, start, pageSize int) (int, bool) {
	if pageSize > 0 && start+pageSize < total {
		return start + pageSize, true
	}
	return total, false
}

func newTestService(t *testing.T, client Client, cfg Config) *Service {
	t.Helper()
	svc, err := NewService(client, cfg)
	if err != nil {
		t.Fatalf("NewService: %v", err)
	}
	return svc
}

func saveRequest(fileName, text string) *artifact.SaveRequest {
	return &artifact.SaveRequest{
		AppName: "app", UserID: "u1", SessionID: "s1", FileName: fileName,
		Part: genai.NewPartFromText(text),
	}
}

func saveText(t *testing.T, svc *Service, fileName, text string) int64 {
	t.Helper()
	resp, err := svc.Save(t.Context(), saveRequest(fileName, text))
	if err != nil {
		t.Fatalf("Save(%s): %v", fileName, err)
	}
	return resp.Version
}

func TestSaveAssignsIncrementingVersionsAndKeys(t *testing.T) {
	fake := newFakeS3()
	svc := newTestService(t, fake, Config{Bucket: "b", KeyPrefix: "adk-artifacts"})

	if v := saveText(t, svc, "report.txt", "one"); v != 0 {
		t.Fatalf("first version = %d, want 0", v)
	}
	if v := saveText(t, svc, "report.txt", "two"); v != 1 {
		t.Fatalf("second version = %d, want 1", v)
	}
	if _, ok := fake.objects["adk-artifacts/app/u1/s1/report.txt/1"]; !ok {
		t.Fatalf("expected prefixed session-scoped key, got %v", keys(fake))
	}
	if fake.putIfNoneMatch != "*" {
		t.Fatalf("IfNoneMatch = %q, want *", fake.putIfNoneMatch)
	}
}

func TestSave_IgnoresExplicitVersion(t *testing.T) {
	fake := newFakeS3()
	fake.objects["app/u1/s1/report.txt/5"] = fakeObject{data: []byte("existing")}
	svc := newTestService(t, fake, Config{Bucket: "b"})

	resp, err := svc.Save(t.Context(), &artifact.SaveRequest{
		AppName: "app", UserID: "u1", SessionID: "s1", FileName: "report.txt",
		Part:    genai.NewPartFromText("next"),
		Version: 5,
	})
	if err != nil {
		t.Fatalf("Save with explicit version: %v", err)
	}
	if resp.Version != 6 {
		t.Fatalf("response version = %d, want 6", resp.Version)
	}
	if got := string(fake.objects["app/u1/s1/report.txt/5"].data); got != "existing" {
		t.Fatalf("previous version = %q, want existing", got)
	}
}

func TestSave_Concurrent(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		fake := newFakeS3()
		// Virtual time only advances once both writers have listed the empty prefix.
		fake.putDelay = time.Millisecond
		svc := newTestService(t, fake, Config{Bucket: "b"})
		var wg sync.WaitGroup
		for _, text := range []string{"first", "second"} {
			wg.Go(func() {
				resp, err := svc.Save(t.Context(), saveRequest("report.txt", text))
				if err != nil {
					t.Error(err)
					return
				}
				got, err := svc.Load(t.Context(), &artifact.LoadRequest{
					AppName: "app", UserID: "u1", SessionID: "s1", FileName: "report.txt", Version: &resp.Version,
				})
				if err != nil {
					t.Error(err)
					return
				}
				if data := string(got.Part.InlineData.Data); data != text {
					t.Errorf("version %d = %q, want %q", resp.Version, data, text)
				}
			})
		}
		wg.Wait()
		if fake.putCalls != 3 || len(fake.objects) != 2 {
			t.Fatalf("got %d writes and keys %v, want 3 writes and 2 versions", fake.putCalls, keys(fake))
		}
	})
}

func TestSave_WriteError(t *testing.T) {
	for _, tc := range []struct {
		code     string
		attempts int
	}{
		{"PreconditionFailed", 16},
		{"ConditionalRequestConflict", 16},
		{"AccessDenied", 1},
	} {
		t.Run(tc.code, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				fake := newFakeS3()
				fake.putErr = fmt.Errorf("put: %w", &smithy.GenericAPIError{Code: tc.code})
				svc := newTestService(t, fake, Config{Bucket: "b"})
				_, err := svc.Save(t.Context(), saveRequest("report.txt", "one"))
				want := fake.putErr
				if tc.attempts > 1 {
					want = ErrVersionConflict
				}
				if !errors.Is(err, want) {
					t.Errorf("Save error = %v, want %v", err, want)
				}
				if fake.putCalls != tc.attempts {
					t.Errorf("writes = %d, want %d", fake.putCalls, tc.attempts)
				}
			})
		})
	}
}

func TestSave_Canceled(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		fake := newFakeS3()
		fake.putErr = &smithy.GenericAPIError{Code: "PreconditionFailed"}
		svc := newTestService(t, fake, Config{Bucket: "b"})
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		done := make(chan error, 1)
		go func() {
			_, err := svc.Save(ctx, saveRequest("report.txt", "one"))
			done <- err
		}()
		synctest.Wait()
		attempts := fake.putCalls
		cancel()
		if err := <-done; !errors.Is(err, context.Canceled) || fake.putCalls != attempts {
			t.Fatalf("Save returned %v after %d writes, want cancellation after %d", err, fake.putCalls, attempts)
		}
	})
}

func TestSave_VersionLimit(t *testing.T) {
	fake := newFakeS3()
	fake.objects[fmt.Sprintf("app/u1/s1/report.txt/%d", int64(math.MaxInt64))] = fakeObject{}
	svc := newTestService(t, fake, Config{Bucket: "b"})
	_, err := svc.Save(t.Context(), saveRequest("report.txt", "one"))
	if err == nil || fake.putCalls != 0 {
		t.Fatalf("Save returned %v with %d writes at the version limit", err, fake.putCalls)
	}
}

func TestUserNamespacedKeys(t *testing.T) {
	fake := newFakeS3()
	svc := newTestService(t, fake, Config{Bucket: "b"})

	saveText(t, svc, "user:prefs.txt", "dark mode")
	if _, ok := fake.objects["app/u1/user/user:prefs.txt/0"]; !ok {
		t.Fatalf("expected user-scoped key, got %v", keys(fake))
	}
}

func TestLoadLatestAndSpecificVersion(t *testing.T) {
	fake := newFakeS3()
	svc := newTestService(t, fake, Config{Bucket: "b"})
	saveText(t, svc, "report.txt", "one")
	saveText(t, svc, "report.txt", "two")

	latest, err := svc.Load(context.Background(), &artifact.LoadRequest{
		AppName: "app", UserID: "u1", SessionID: "s1", FileName: "report.txt",
	})
	if err != nil {
		t.Fatalf("Load latest: %v", err)
	}
	if got := string(latest.Part.InlineData.Data); got != "two" {
		t.Fatalf("latest = %q, want %q", got, "two")
	}
	if mime := latest.Part.InlineData.MIMEType; mime != "text/plain" {
		t.Fatalf("mime = %q, want text/plain", mime)
	}

	first, err := svc.Load(context.Background(), &artifact.LoadRequest{
		AppName: "app", UserID: "u1", SessionID: "s1", FileName: "report.txt", Version: aws.Int64(0),
	})
	if err != nil {
		t.Fatalf("Load v0: %v", err)
	}
	if got := string(first.Part.InlineData.Data); got != "one" {
		t.Fatalf("v0 = %q, want %q", got, "one")
	}
}

func TestLoadMissingArtifactIsErrNotExist(t *testing.T) {
	svc := newTestService(t, newFakeS3(), Config{Bucket: "b"})
	_, err := svc.Load(context.Background(), &artifact.LoadRequest{
		AppName: "app", UserID: "u1", SessionID: "s1", FileName: "nope.txt",
	})
	if !isFSNotExist(err) {
		t.Fatalf("want fs.ErrNotExist, got %v", err)
	}
}

func TestDeleteSpecificVersionExposesPreviousAsLatest(t *testing.T) {
	fake := newFakeS3()
	svc := newTestService(t, fake, Config{Bucket: "b"})
	saveText(t, svc, "report.txt", "one")
	saveText(t, svc, "report.txt", "two")

	if err := svc.Delete(context.Background(), &artifact.DeleteRequest{
		AppName: "app", UserID: "u1", SessionID: "s1", FileName: "report.txt", Version: aws.Int64(1),
	}); err != nil {
		t.Fatalf("Delete v1: %v", err)
	}

	latest, err := svc.Load(context.Background(), &artifact.LoadRequest{
		AppName: "app", UserID: "u1", SessionID: "s1", FileName: "report.txt",
	})
	if err != nil {
		t.Fatalf("Load latest after delete: %v", err)
	}
	if got := string(latest.Part.InlineData.Data); got != "one" {
		t.Fatalf("latest after delete = %q, want %q", got, "one")
	}
}

func TestDelete_VersionZero(t *testing.T) {
	svc := newTestService(t, newFakeS3(), Config{Bucket: "b"})
	saveText(t, svc, "report.txt", "one")
	saveText(t, svc, "report.txt", "two")

	if err := svc.Delete(t.Context(), &artifact.DeleteRequest{
		AppName: "app", UserID: "u1", SessionID: "s1", FileName: "report.txt", Version: aws.Int64(0),
	}); err != nil {
		t.Fatal(err)
	}
	got, err := svc.Versions(t.Context(), &artifact.VersionsRequest{
		AppName: "app", UserID: "u1", SessionID: "s1", FileName: "report.txt",
	})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got.Versions, []int64{1}) {
		t.Fatalf("versions after deleting 0 = %v, want [1]", got.Versions)
	}
}

func TestDelete_AllVersions(t *testing.T) {
	fake := newFakeS3()
	svc := newTestService(t, fake, Config{Bucket: "b"})
	saveText(t, svc, "report.txt", "one")
	saveText(t, svc, "report.txt", "two")

	if err := svc.Delete(context.Background(), &artifact.DeleteRequest{
		AppName: "app", UserID: "u1", SessionID: "s1", FileName: "report.txt",
	}); err != nil {
		t.Fatalf("Delete all: %v", err)
	}
	if len(fake.objects) != 0 {
		t.Fatalf("expected no objects, got %v", keys(fake))
	}
}

func TestListUnionsSessionAndUserScopesAcrossPages(t *testing.T) {
	fake := newFakeS3()
	fake.listPageSize = 1 // force pagination
	svc := newTestService(t, fake, Config{Bucket: "b"})
	saveText(t, svc, "a.txt", "x")
	saveText(t, svc, "b.txt", "y")
	saveText(t, svc, "user:c.txt", "z")

	resp, err := svc.List(context.Background(), &artifact.ListRequest{
		AppName: "app", UserID: "u1", SessionID: "s1",
	})
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	want := []string{"a.txt", "b.txt", "user:c.txt"}
	if len(resp.FileNames) != len(want) {
		t.Fatalf("List = %v, want %v", resp.FileNames, want)
	}
	for i := range want {
		if resp.FileNames[i] != want[i] {
			t.Fatalf("List = %v, want %v", resp.FileNames, want)
		}
	}
}

func TestVersionsNumericOrder(t *testing.T) {
	fake := newFakeS3()
	svc := newTestService(t, fake, Config{Bucket: "b"})
	// Include version 10 so lexicographic order differs from numeric order.
	for range 11 {
		saveText(t, svc, "report.txt", "v")
	}

	resp, err := svc.Versions(context.Background(), &artifact.VersionsRequest{
		AppName: "app", UserID: "u1", SessionID: "s1", FileName: "report.txt",
	})
	if err != nil {
		t.Fatalf("Versions: %v", err)
	}
	if want := []int64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}; !slices.Equal(resp.Versions, want) {
		t.Fatalf("Versions = %v, want %v", resp.Versions, want)
	}
}

func TestVersionsErrorsWhenEmpty(t *testing.T) {
	svc := newTestService(t, newFakeS3(), Config{Bucket: "b"})
	_, err := svc.Versions(context.Background(), &artifact.VersionsRequest{
		AppName: "app", UserID: "u1", SessionID: "s1", FileName: "nope.txt",
	})
	if !isFSNotExist(err) {
		t.Fatalf("want fs.ErrNotExist, got %v", err)
	}
}

func TestGetArtifactVersionMetadata(t *testing.T) {
	fake := newFakeS3()
	svc := newTestService(t, fake, Config{Bucket: "b"})
	saveText(t, svc, "report.txt", "one")
	saveText(t, svc, "report.txt", "two")

	resp, err := svc.GetArtifactVersion(context.Background(), &artifact.GetArtifactVersionRequest{
		AppName: "app", UserID: "u1", SessionID: "s1", FileName: "report.txt",
	})
	if err != nil {
		t.Fatalf("GetArtifactVersion: %v", err)
	}
	av := resp.ArtifactVersion
	if av.Version != 1 {
		t.Fatalf("version = %d, want 1", av.Version)
	}
	if av.CanonicalURI != "s3://b/app/u1/s1/report.txt/1" {
		t.Fatalf("canonicalURI = %q", av.CanonicalURI)
	}
	if av.MimeType != "text/plain" {
		t.Fatalf("mimeType = %q", av.MimeType)
	}
	if av.CustomMetadata["origin"] != "test" {
		t.Fatalf("customMetadata = %v", av.CustomMetadata)
	}
	if av.CreateTime.IsZero() {
		t.Fatal("createTime not populated")
	}

	first, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{
		AppName: "app", UserID: "u1", SessionID: "s1", FileName: "report.txt", Version: aws.Int64(0),
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := first.ArtifactVersion; got.Version != 0 || got.CanonicalURI != "s3://b/app/u1/s1/report.txt/0" {
		t.Fatalf("version 0 metadata = %+v", got)
	}
}

func TestSaveInlineBytesKeepsMIMETypeAndSSEKMS(t *testing.T) {
	fake := newFakeS3()
	svc := newTestService(t, fake, Config{Bucket: "b", SSEKMSKeyID: "kms-key-1"})

	if _, err := svc.Save(context.Background(), &artifact.SaveRequest{
		AppName: "app", UserID: "u1", SessionID: "s1", FileName: "img.png",
		Part: genai.NewPartFromBytes([]byte{0x89, 0x50}, "image/png"),
	}); err != nil {
		t.Fatalf("Save: %v", err)
	}

	obj := fake.objects["app/u1/s1/img.png/0"]
	if obj.contentType != "image/png" {
		t.Fatalf("contentType = %q, want image/png", obj.contentType)
	}
	if fake.putSSE != types.ServerSideEncryptionAwsKms || fake.putSSEKeyID != "kms-key-1" {
		t.Fatalf("SSE not applied: %v %q", fake.putSSE, fake.putSSEKeyID)
	}
}

func keys(f *fakeS3) []string {
	var out []string
	for k := range f.objects {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func isFSNotExist(err error) bool {
	return errors.Is(err, fs.ErrNotExist)
}

// smithyNotFoundError wraps a raw smithy.GenericAPIError so tests can exercise
// the error-code fallback path in isNotFound without a concrete SDK type.
type smithyNotFoundError struct{ code string }

func (e *smithyNotFoundError) Error() string                 { return e.code }
func (e *smithyNotFoundError) ErrorCode() string             { return e.code }
func (e *smithyNotFoundError) ErrorMessage() string          { return e.code }
func (e *smithyNotFoundError) ErrorFault() smithy.ErrorFault { return smithy.FaultClient }

func TestIsNotFoundSmithyFallback(t *testing.T) {
	for _, code := range []string{"NoSuchKey", "NotFound"} {
		wrapped := fmt.Errorf("outer: %w", &smithyNotFoundError{code: code})
		if !isNotFound(wrapped) {
			t.Errorf("isNotFound(%q via smithy code) = false, want true", code)
		}
	}
	// Unrelated error codes must not match.
	if isNotFound(&smithyNotFoundError{code: "AccessDenied"}) {
		t.Error("isNotFound(AccessDenied) = true, want false")
	}
}
