package browser

import (
	"context"
	"net/http"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockagentcore"
)

func TestRequestPolicyValidatesFinalMiddlewareURL(t *testing.T) {
	t.Parallel()
	const allowedURL = "https://example.com/page"
	const rewrittenURL = "https://example.com/rewritten"
	const deniedURL = "https://blocked.test/page"
	for _, tc := range []struct {
		name       string
		initialURL string
		middleware RequestMiddleware
		wantChecks []string
		wantError  bool
	}{
		{
			name:       "unchanged request is validated once",
			initialURL: allowedURL,
			middleware: func(next RequestHandler) RequestHandler { return next },
			wantChecks: []string{allowedURL},
		},
		{
			name:       "allowed rewrite after next is revalidated",
			initialURL: allowedURL,
			middleware: rewriteAfterNext(rewrittenURL),
			wantChecks: []string{allowedURL, rewrittenURL},
		},
		{
			name:       "denied rewrite after next is rejected",
			initialURL: allowedURL,
			middleware: rewriteAfterNext(deniedURL),
			wantChecks: []string{allowedURL, deniedURL},
			wantError:  true,
		},
		{
			name:       "replacement context and request cannot authorize the final URL",
			initialURL: allowedURL,
			middleware: func(next RequestHandler) RequestHandler {
				return func(_ context.Context, request *Request) (*Response, error) {
					response, err := next(context.Background(), &Request{URL: rewrittenURL})
					request.URL = deniedURL
					return response, err
				}
			},
			wantChecks: []string{rewrittenURL, deniedURL},
			wantError:  true,
		},
		{
			name:       "clone passed to next does not validate the original mutation",
			initialURL: allowedURL,
			middleware: func(next RequestHandler) RequestHandler {
				return func(ctx context.Context, request *Request) (*Response, error) {
					clone := cloneBrowserRequest(request)
					clone.URL = rewrittenURL
					response, err := next(ctx, clone)
					request.URL = deniedURL
					return response, err
				}
			},
			wantChecks: []string{rewrittenURL, deniedURL},
			wantError:  true,
		},
		{
			name:       "swallowed base policy error does not allow the request",
			initialURL: deniedURL,
			middleware: func(next RequestHandler) RequestHandler {
				return func(ctx context.Context, request *Request) (*Response, error) {
					_, _ = next(ctx, request)
					return nil, nil
				}
			},
			wantChecks: []string{deniedURL, deniedURL},
			wantError:  true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var checks []string
			observer := func(next URLHandler) URLHandler {
				return func(ctx context.Context, check URLCheck) error {
					checks = append(checks, check.URL.String())
					return next(ctx, check)
				}
			}
			bt, err := newBrowserTool(Config{
				API:                &fakeAgentCoreAPI{},
				Region:             "us-east-1",
				Credentials:        testCreds(),
				AllowedHosts:       []string{"example.com"},
				RequestMiddlewares: []RequestMiddleware{tc.middleware},
				URLMiddlewares:     []URLMiddleware{observer},
			})
			if err != nil {
				t.Fatal(err)
			}
			response, err := bt.requestHandler(t.Context(), &Request{URL: tc.initialURL, Method: http.MethodGet})
			if (err != nil) != tc.wantError {
				t.Fatalf("request error = %v, wantError = %v", err, tc.wantError)
			}
			if err != nil && !strings.Contains(err.Error(), "is not allowed") {
				t.Errorf("request error = %v, want host policy rejection", err)
			}
			if response != nil {
				t.Errorf("unexpected response: %+v", response)
			}
			if !slices.Equal(checks, tc.wantChecks) {
				t.Errorf("URL policy checks = %v, want %v", checks, tc.wantChecks)
			}
		})
	}
}

func rewriteAfterNext(url string) RequestMiddleware {
	return func(next RequestHandler) RequestHandler {
		return func(ctx context.Context, request *Request) (*Response, error) {
			response, err := next(ctx, request)
			request.URL = url
			return response, err
		}
	}
}

func TestRequestPolicyPreservesExplicitReplacementAndFulfillment(t *testing.T) {
	t.Parallel()
	const deniedURL = "https://blocked.test/page"
	for _, tc := range []struct {
		name         string
		callNext     bool
		response     *Response
		wantURLCalls int
	}{
		{name: "middleware replaces policy without next"},
		{
			name:     "middleware fulfills without next",
			response: &Response{StatusCode: http.StatusOK, Body: []byte("synthetic")},
		},
		{
			name:         "middleware fulfills after base rejects",
			callNext:     true,
			response:     &Response{StatusCode: http.StatusOK, Body: []byte("synthetic")},
			wantURLCalls: 1,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			urlCalls := 0
			middleware := func(next RequestHandler) RequestHandler {
				return func(ctx context.Context, request *Request) (*Response, error) {
					if tc.callNext {
						_, _ = next(ctx, request)
					}
					return tc.response, nil
				}
			}
			observer := func(next URLHandler) URLHandler {
				return func(ctx context.Context, check URLCheck) error {
					urlCalls++
					return next(ctx, check)
				}
			}
			bt, err := newBrowserTool(Config{
				API:                &fakeAgentCoreAPI{},
				Region:             "us-east-1",
				Credentials:        testCreds(),
				AllowedHosts:       []string{"example.com"},
				RequestMiddlewares: []RequestMiddleware{middleware},
				URLMiddlewares:     []URLMiddleware{observer},
			})
			if err != nil {
				t.Fatal(err)
			}
			response, err := bt.requestHandler(t.Context(), &Request{URL: deniedURL, Method: http.MethodGet})
			if err != nil || response != tc.response {
				t.Errorf("request returned (%+v, %v), want (%+v, nil)", response, err, tc.response)
			}
			if urlCalls != tc.wantURLCalls {
				t.Errorf("URL policy calls = %d, want %d", urlCalls, tc.wantURLCalls)
			}
		})
	}
}

func TestNavigateBlocksRequestRewrittenAfterPolicyCheck(t *testing.T) {
	t.Parallel()
	var blocked, continued atomic.Bool
	wsURL := fakeCDPServerWithHook(t, "", func(method string, params map[string]any) {
		if params[cdpKeyRequestID] != "request-1" {
			return
		}
		switch method {
		case "Fetch.failRequest":
			blocked.Store(params["errorReason"] == "BlockedByClient")
		case "Fetch.continueRequest":
			continued.Store(true)
		}
	})
	api := &fakeAgentCoreAPI{
		startOut: &bedrockagentcore.StartBrowserSessionOutput{
			SessionId: aws.String("session-1"),
			Streams:   browserStreams(wsURL),
		},
	}
	tl, err := New(Config{
		API:          api,
		Region:       "us-east-1",
		Credentials:  testCreds(),
		AllowedHosts: []string{"example.com"},
		RequestMiddlewares: []RequestMiddleware{
			func(next RequestHandler) RequestHandler {
				return func(_ context.Context, request *Request) (*Response, error) {
					return next(context.Background(), request)
				}
			},
			rewriteAfterNext("https://blocked.test/page"),
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	_, err = tl.(*browserTool).Run(newFakeToolCtx(&fakeArtifacts{}), map[string]any{
		paramAction: actionNavigate,
		paramURL:    "https://example.com",
	})
	if err == nil || !strings.Contains(err.Error(), "is not allowed") {
		t.Fatalf("navigate error = %v, want post-middleware policy rejection", err)
	}
	if !blocked.Load() || continued.Load() {
		t.Errorf("rewritten request blocked = %v, continued = %v", blocked.Load(), continued.Load())
	}
}
