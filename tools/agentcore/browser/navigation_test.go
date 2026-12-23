package browser

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coder/websocket"
)

func TestNavigateWaitsForRequestedDocumentLifecycle(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name      string
		waitUntil WaitUntil
		lifecycle string
	}{
		{name: "load", waitUntil: WaitUntilLoad, lifecycle: "load"},
		{name: "DOMContentLoaded", waitUntil: WaitUntilDOMContentLoaded, lifecycle: "DOMContentLoaded"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			t.Run("before navigate response", func(t *testing.T) {
				testNavigationEventWait(t, tc.waitUntil, navigationEventScript{lifecycle: tc.lifecycle, early: true})
			})
			t.Run("after navigate response", func(t *testing.T) {
				testNavigationEventWait(t, tc.waitUntil, navigationEventScript{lifecycle: tc.lifecycle})
			})
			t.Run("before request continuation response", func(t *testing.T) {
				testNavigationEventWait(t, tc.waitUntil, navigationEventScript{
					lifecycle: tc.lifecycle, beforeContinueReply: true,
				})
			})
		})
	}
}

func TestNavigateWithoutLoaderID(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		mode      WaitUntil
		lifecycle string
	}{
		{WaitUntilNone, ""},
		{WaitUntilLoad, "load"},
		{WaitUntilDOMContentLoaded, "DOMContentLoaded"},
	} {
		t.Run(string(tc.mode), func(t *testing.T) {
			t.Parallel()
			t.Run("before navigate response", func(t *testing.T) {
				testNavigationEventWait(t, tc.mode, navigationEventScript{
					omitLoader: true, lifecycle: tc.lifecycle, early: true,
				})
			})
			t.Run("after navigate response", func(t *testing.T) {
				testNavigationEventWait(t, tc.mode, navigationEventScript{
					omitLoader: true, lifecycle: tc.lifecycle, lateCommit: true,
				})
			})
			if tc.mode != WaitUntilNone {
				t.Run("lifecycle after buffered commit", func(t *testing.T) {
					testNavigationEventWait(
						t,
						tc.mode,
						navigationEventScript{omitLoader: true, lifecycle: tc.lifecycle},
					)
				})
				t.Run("redirect before request continuation response", func(t *testing.T) {
					testNavigationEventWait(t, tc.mode, navigationEventScript{
						omitLoader: true, lifecycle: tc.lifecycle, redirect: true, beforeContinueReply: true,
					})
				})
			}
		})
	}
}

func TestNavigateSameDocumentWaitsForCommit(t *testing.T) {
	t.Parallel()
	for _, mode := range []WaitUntil{WaitUntilLoad, WaitUntilDOMContentLoaded, WaitUntilNone} {
		t.Run(string(mode), func(t *testing.T) {
			t.Parallel()
			t.Run("before navigate response", func(t *testing.T) {
				testNavigationEventWait(t, mode, navigationEventScript{sameDocument: true, early: true})
			})
			t.Run("after navigate response", func(t *testing.T) {
				testNavigationEventWait(t, mode, navigationEventScript{sameDocument: true})
			})
			t.Run("before request continuation response", func(t *testing.T) {
				testNavigationEventWait(t, mode, navigationEventScript{sameDocument: true, beforeContinueReply: true})
			})
		})
	}
}

func TestNavigateFollowsClientSideRedirectLifecycle(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		waitUntil WaitUntil
		lifecycle string
	}{
		{waitUntil: WaitUntilLoad, lifecycle: "load"},
		{waitUntil: WaitUntilDOMContentLoaded, lifecycle: "DOMContentLoaded"},
	} {
		t.Run(string(tc.waitUntil), func(t *testing.T) {
			t.Parallel()
			t.Run("before navigate response", func(t *testing.T) {
				testNavigationEventWait(t, tc.waitUntil, navigationEventScript{
					lifecycle: tc.lifecycle, redirect: true, early: true,
				})
			})
			t.Run("before request continuation response", func(t *testing.T) {
				testNavigationEventWait(t, tc.waitUntil, navigationEventScript{
					lifecycle: tc.lifecycle, redirect: true, beforeContinueReply: true,
				})
			})
		})
	}
}

func testNavigationEventWait(t *testing.T, mode WaitUntil, script navigationEventScript) {
	t.Helper()
	var enabled, requestSeen atomic.Bool
	srv := newNavigationEventTestServer(t, script, &enabled)
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()
	conn, _, err := websocket.Dial(ctx, "ws"+strings.TrimPrefix(srv.URL, "http"), nil)
	if err != nil {
		t.Fatal(err)
	}
	cdp := &cdpConn{conn: conn, pageSessionID: "page-session"}
	defer cdp.close()
	handler := func(context.Context, *Request) (*Response, error) {
		requestSeen.Store(true)
		return nil, nil //nolint:nilnil // A nil response continues the paused request unchanged.
	}
	if err := cdp.navigate(ctx, "https://example.com/#section", mode, handler, nil); err != nil {
		t.Fatalf("navigate: %v", err)
	}
	if mode != WaitUntilNone && !enabled.Load() {
		t.Error("navigation did not enable scoped lifecycle events")
	}
	if !script.early && !requestSeen.Load() {
		t.Error("navigation accepted an unrelated event before the requested completion")
	}
}

type navigationEventScript struct {
	lifecycle           string
	sameDocument        bool
	omitLoader          bool
	lateCommit          bool
	early               bool
	redirect            bool
	beforeContinueReply bool
}

func (s navigationEventScript) writeEvent(conn *testWSConn, session, frame, loader, name string) {
	method := "Page.lifecycleEvent"
	params := map[string]any{"frameId": frame, "loaderId": loader, "name": name}
	if s.sameDocument {
		method = "Page.navigatedWithinDocument"
		params = map[string]any{"frameId": frame, "url": "https://example.com/#section"}
	}
	_ = conn.WriteJSON(map[string]any{"method": method, "sessionId": session, "params": params})
}

func writeNavigationCommit(conn *testWSConn, session, frame, loader, parent string) {
	_ = conn.WriteJSON(map[string]any{
		"method": "Page.frameNavigated", "sessionId": session,
		"params": map[string]any{
			"frame": map[string]any{"id": frame, "loaderId": loader, "parentId": parent},
		},
	})
}

func (s navigationEventScript) writeCompletion(conn *testWSConn) {
	loader := "new-loader"
	if s.lateCommit {
		writeNavigationCommit(conn, "page-session", "main-frame", loader, "")
	}
	if !s.sameDocument && s.lifecycle == "" {
		return
	}
	if s.redirect {
		loader = "redirect-loader"
	}
	s.writeEvent(conn, "page-session", "main-frame", loader, s.lifecycle)
}

func (s navigationEventScript) writeContinuationResponse(conn *testWSConn, requestID int64) {
	if s.beforeContinueReply {
		s.writeCompletion(conn)
	}
	_ = conn.WriteJSON(map[string]any{"id": requestID, "result": map[string]any{}})
	if !s.beforeContinueReply {
		s.writeCompletion(conn)
	}
}

func (s navigationEventScript) navigationResult(conn *testWSConn) map[string]any {
	const sessionID, frameID, loaderID = "page-session", "main-frame", "new-loader"
	s.writeEvent(conn, "other-session", frameID, loaderID, s.lifecycle)
	s.writeEvent(conn, sessionID, "child-frame", loaderID, s.lifecycle)
	result := map[string]any{"frameId": frameID}
	if !s.sameDocument {
		if !s.omitLoader {
			result["loaderId"] = loaderID
			writeNavigationCommit(conn, sessionID, frameID, "old-loader", "")
		}
		s.writeEvent(conn, sessionID, frameID, "old-loader", s.lifecycle)
		writeNavigationCommit(conn, "other-session", frameID, loaderID, "")
		writeNavigationCommit(conn, sessionID, "child-frame", loaderID, "")
		writeNavigationCommit(conn, sessionID, frameID, loaderID, "parent-frame")
		if !s.lateCommit {
			writeNavigationCommit(conn, sessionID, frameID, loaderID, "")
		}
		s.writeEvent(conn, sessionID, frameID, loaderID, "networkIdle")
	}
	if s.redirect {
		writeNavigationCommit(conn, sessionID, frameID, "redirect-loader", "")
		writeNavigationCommit(conn, "other-session", frameID, "wrong-loader", "")
		writeNavigationCommit(conn, sessionID, "child-frame", "wrong-loader", "")
		writeNavigationCommit(conn, sessionID, frameID, "wrong-loader", "parent-frame")
		s.writeEvent(conn, sessionID, frameID, loaderID, s.lifecycle)
		navigationEventScript{sameDocument: true}.writeEvent(conn, sessionID, frameID, "", "")
	}
	if s.early {
		s.writeCompletion(conn)
	}
	return result
}

func newNavigationEventTestServer(t *testing.T, script navigationEventScript, enabled *atomic.Bool) *httptest.Server {
	t.Helper()
	const sessionID, frameID = "page-session", "main-frame"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := acceptTestWS(w, r)
		if err != nil {
			t.Errorf("accept CDP connection: %v", err)
			return
		}
		defer conn.Close()
		for {
			var request struct {
				ID     int64          `json:"id"`
				Method string         `json:"method"`
				Params map[string]any `json:"params"`
			}
			if err := conn.ReadJSON(&request); err != nil {
				return
			}
			result := map[string]any{}
			switch request.Method {
			case "Page.enable":
				// Older unscoped events cannot establish completion of this navigation.
				writeNavigationCommit(conn, sessionID, frameID, "old-loader", "")
				_ = conn.WriteJSON(map[string]any{"method": "Page.loadEventFired", "sessionId": sessionID})
				_ = conn.WriteJSON(map[string]any{"method": "Page.domContentEventFired", "sessionId": sessionID})
				_ = conn.WriteJSON(map[string]any{
					"method": "Page.navigatedWithinDocument", "sessionId": sessionID,
					"params": map[string]any{"frameId": frameID, "url": "https://example.com/#previous"},
				})
			case "Page.setLifecycleEventsEnabled":
				enabled.Store(request.Params["enabled"] == true)
				// Enabling the domain can report the existing document's lifecycle.
				_ = conn.WriteJSON(map[string]any{
					"method": "Page.lifecycleEvent", "sessionId": sessionID,
					"params": map[string]any{"frameId": frameID, "loaderId": "old-loader", "name": script.lifecycle},
				})
			case "Page.navigate":
				result = script.navigationResult(conn)
			case "Fetch.continueRequest":
				script.writeContinuationResponse(conn, request.ID)
				continue
			}
			_ = conn.WriteJSON(map[string]any{"id": request.ID, "result": result})
			if request.Method == "Page.navigate" && !script.early {
				// The requested event is withheld until the client handles another request.
				_ = conn.WriteJSON(map[string]any{
					"method": "Fetch.requestPaused", "sessionId": sessionID,
					"params": map[string]any{
						"requestId": "completion-barrier", "resourceType": "Image",
						"request": map[string]any{"url": "https://example.com/image.png", "method": "GET"},
					},
				})
			}
		}
	}))
	t.Cleanup(srv.Close)
	return srv
}
