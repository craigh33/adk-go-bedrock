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
				testNavigationEventWait(t, tc.waitUntil, tc.lifecycle, false, true)
			})
			t.Run("after navigate response", func(t *testing.T) {
				testNavigationEventWait(t, tc.waitUntil, tc.lifecycle, false, false)
			})
		})
	}
}

func TestNavigateSameDocumentWaitsForCommit(t *testing.T) {
	t.Parallel()
	for _, mode := range []WaitUntil{WaitUntilLoad, WaitUntilDOMContentLoaded, WaitUntilNone} {
		t.Run(string(mode), func(t *testing.T) {
			t.Parallel()
			t.Run("before navigate response", func(t *testing.T) {
				testNavigationEventWait(t, mode, "", true, true)
			})
			t.Run("after navigate response", func(t *testing.T) {
				testNavigationEventWait(t, mode, "", true, false)
			})
		})
	}
}

func testNavigationEventWait(t *testing.T, mode WaitUntil, lifecycle string, sameDocument, early bool) {
	t.Helper()
	var enabled, requestSeen atomic.Bool
	script := navigationEventScript{lifecycle: lifecycle, sameDocument: sameDocument, early: early}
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
	if !early && !requestSeen.Load() {
		t.Error("navigation accepted an unrelated event before the requested completion")
	}
}

type navigationEventScript struct {
	lifecycle    string
	sameDocument bool
	early        bool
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

func (s navigationEventScript) navigationResult(conn *testWSConn) map[string]any {
	const sessionID, frameID, loaderID = "page-session", "main-frame", "new-loader"
	s.writeEvent(conn, "other-session", frameID, loaderID, s.lifecycle)
	s.writeEvent(conn, sessionID, "child-frame", loaderID, s.lifecycle)
	result := map[string]any{"frameId": frameID}
	if !s.sameDocument {
		s.writeEvent(conn, sessionID, frameID, "old-loader", s.lifecycle)
		s.writeEvent(conn, sessionID, frameID, loaderID, "networkIdle")
		result["loaderId"] = loaderID
	}
	if s.early {
		s.writeEvent(conn, sessionID, frameID, loaderID, s.lifecycle)
	}
	return result
}

func newNavigationEventTestServer(t *testing.T, script navigationEventScript, enabled *atomic.Bool) *httptest.Server {
	t.Helper()
	const sessionID, frameID, loaderID = "page-session", "main-frame", "new-loader"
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
				_ = conn.WriteJSON(map[string]any{"method": "Page.loadEventFired", "sessionId": sessionID})
				_ = conn.WriteJSON(map[string]any{"method": "Page.domContentEventFired", "sessionId": sessionID})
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
				_ = conn.WriteJSON(map[string]any{"id": request.ID, "result": result})
				script.writeEvent(conn, sessionID, frameID, loaderID, script.lifecycle)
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
