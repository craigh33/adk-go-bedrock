package browser

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/coder/websocket"
	"github.com/coder/websocket/wsjson"
)

type cdpConn struct {
	conn            *websocket.Conn
	nextID          int64
	pageSessionID   string
	sessionTargetID *string // Interactive actions share a target across CDP connections.
	events          []cdpMessage
	responses       map[int64]cdpMessage
	requestHandler  RequestHandler
	authHandler     AuthHandler
}

type defaultWebSocketDialer struct{}

func (defaultWebSocketDialer) Dial(
	ctx context.Context,
	endpoint string,
	opts *websocket.DialOptions,
) (*websocket.Conn, *http.Response, error) {
	client := *http.DefaultClient
	client.CheckRedirect = func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	}
	dialOpts := *opts
	dialOpts.HTTPClient = &client
	return websocket.Dial(ctx, endpoint, &dialOpts)
}

type cdpMessage struct {
	ID        int64           `json:"id,omitempty"`
	SessionID string          `json:"sessionId,omitempty"`
	Method    string          `json:"method,omitempty"`
	Params    json.RawMessage `json:"params,omitempty"`
	Result    json.RawMessage `json:"result,omitempty"`
	Error     *cdpError       `json:"error,omitempty"`
}

type cdpError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

func (e *cdpError) Error() string {
	return e.Message
}

type runtimeEvaluateResult struct {
	Result struct {
		Value json.RawMessage `json:"value"`
	} `json:"result"`
	ExceptionDetails *runtimeExceptionDetails `json:"exceptionDetails,omitempty"`
}

type runtimeExceptionDetails struct {
	Text      string `json:"text,omitempty"`
	Exception *struct {
		Description string `json:"description,omitempty"`
	} `json:"exception,omitempty"`
}

type pageMetadata struct {
	URL        string `json:"url"`
	Title      string `json:"title"`
	HTTPStatus int    `json:"http_status"`
}

// Read the current document's status alongside its URL, including after redirects.
const pageMetadataExpression = `(() => {
    const page = {url: location.href, title: document.title};
    try {
        const status = performance.getEntriesByType("navigation")[0]?.responseStatus;
        if (Number.isInteger(status) && status >= 100 && status <= 599) page.http_status = status;
    } catch {
        // A page can disable the timing API.
    }
    return page;
})()`

type frameNavigated struct {
	Frame struct {
		ID       string `json:"id"`
		LoaderID string `json:"loaderId"`
		ParentID string `json:"parentId"`
	} `json:"frame"`
}

type textResult struct {
	pageMetadata

	Text      string `json:"text"`
	Truncated bool   `json:"truncated"`
}

type pausedRequest struct {
	RequestID           string `json:"requestId"`
	ResourceType        string `json:"resourceType"`
	FrameID             string `json:"frameId"`
	NetworkID           string `json:"networkId"`
	RedirectedRequestID string `json:"redirectedRequestId"`
	Request             struct {
		URL      string            `json:"url"`
		Method   string            `json:"method"`
		Headers  map[string]string `json:"headers"`
		PostData *string           `json:"postData"`
	} `json:"request"`
}

type authRequired struct {
	RequestID    string `json:"requestId"`
	ResourceType string `json:"resourceType"`
	FrameID      string `json:"frameId"`
	Request      struct {
		URL      string            `json:"url"`
		Method   string            `json:"method"`
		Headers  map[string]string `json:"headers"`
		PostData *string           `json:"postData"`
	} `json:"request"`
	AuthChallenge struct {
		Source string `json:"source"`
		Origin string `json:"origin"`
		Scheme string `json:"scheme"`
		Realm  string `json:"realm"`
	} `json:"authChallenge"`
}

func (c *cdpConn) close() {
	_ = c.conn.CloseNow()
}

func (c *cdpConn) navigate(
	ctx context.Context,
	rawURL string,
	waitUntil WaitUntil,
	handler RequestHandler,
	authHandler AuthHandler,
) error {
	sessionID, err := c.pageSession(ctx)
	if err != nil {
		return err
	}
	if err := c.enableRequestInterception(ctx, handler, authHandler); err != nil {
		return err
	}
	if _, err := c.call(ctx, "Page.enable", nil, sessionID); err != nil {
		return err
	}
	if waitUntil != WaitUntilNone {
		if _, err := c.call(
			ctx,
			"Page.setLifecycleEventsEnabled",
			map[string]any{"enabled": true},
			sessionID,
		); err != nil {
			return err
		}
	}
	// Events from the existing document cannot complete this navigation.
	c.events = nil
	raw, err := c.call(ctx, "Page.navigate", map[string]any{paramURL: rawURL}, sessionID)
	if err != nil {
		return err
	}
	var result struct {
		FrameID    string `json:"frameId"`
		LoaderID   string `json:"loaderId"`
		ErrorText  string `json:"errorText"`
		IsDownload bool   `json:"isDownload"`
	}
	if err := json.Unmarshal(raw, &result); err != nil {
		return fmt.Errorf("parse navigation result: %w", err)
	}
	if result.ErrorText != "" {
		return fmt.Errorf("navigate: %s", result.ErrorText)
	}
	if result.IsDownload {
		return errors.New("navigate: URL started a download")
	}
	if result.FrameID == "" {
		return errors.New("navigate: response has no frame ID")
	}
	return c.waitForNavigation(ctx, sessionID, result.FrameID, result.LoaderID, waitUntil)
}

func (c *cdpConn) waitForNavigation(ctx context.Context, sessionID, frameID, loaderID string, mode WaitUntil) error {
	var name string
	switch mode {
	case WaitUntilNone:
		name = "main-frame navigation commit"
	case WaitUntilDOMContentLoaded:
		name = "DOMContentLoaded"
	case WaitUntilLoad:
		name = "load"
	default:
		return fmt.Errorf("navigate: invalid wait mode %q", mode)
	}

	committed := false
	return c.waitForEvent(ctx, name, func(msg cdpMessage) bool {
		if msg.SessionID != sessionID {
			return false
		}
		switch msg.Method {
		case cdpEventSameDocument:
			var params struct {
				FrameID string `json:"frameId"`
			}
			return loaderID == "" && json.Unmarshal(msg.Params, &params) == nil && params.FrameID == frameID
		case cdpEventFrameNavigated:
			var params frameNavigated
			if json.Unmarshal(msg.Params, &params) != nil || params.Frame.ID != frameID ||
				params.Frame.ParentID != "" || params.Frame.LoaderID == "" {
				return false
			}
			if !committed && loaderID != "" && params.Frame.LoaderID != loaderID {
				return false
			}
			// The first commit supplies an omitted loader. A client redirect can replace it before load.
			committed = true
			loaderID = params.Frame.LoaderID
			return mode == WaitUntilNone
		case cdpEventLifecycle:
			var params struct {
				FrameID  string `json:"frameId"`
				LoaderID string `json:"loaderId"`
				Name     string `json:"name"`
			}
			return mode != WaitUntilNone && loaderID != "" && json.Unmarshal(msg.Params, &params) == nil &&
				params.FrameID == frameID && params.LoaderID == loaderID && params.Name == name
		default:
			return false
		}
	})
}

func (c *cdpConn) enableRequestInterception(
	ctx context.Context,
	handler RequestHandler,
	authHandler AuthHandler,
) error {
	sessionID, err := c.pageSession(ctx)
	if err != nil {
		return err
	}
	c.requestHandler = handler
	c.authHandler = authHandler
	params := map[string]any{
		"patterns": []map[string]any{{
			"urlPattern":   "*",
			"requestStage": "Request",
		}},
	}
	if authHandler != nil {
		params["handleAuthRequests"] = true
	}
	_, err = c.call(ctx, "Fetch.enable", params, sessionID)
	if err != nil {
		c.requestHandler = nil
		c.authHandler = nil
	}
	return err
}

func (c *cdpConn) waitForSelector(ctx context.Context, selector string) error {
	sessionID, err := c.pageSession(ctx)
	if err != nil {
		return err
	}
	selectorJSON, _ := json.Marshal(selector)
	expr := `new Promise((resolve, reject) => {
const selector = ` + string(selectorJSON) + `;
let observer;
const find = () => {
    try {
        if (!document.querySelector(selector)) return false;
        if (observer) observer.disconnect();
        resolve(true);
        return true;
    } catch (error) {
        if (observer) observer.disconnect();
        reject(error);
        return true;
    }
};
if (find()) return;
observer = new MutationObserver(find);
observer.observe(document.documentElement || document, {attributes: true, childList: true, subtree: true});
})`
	params := map[string]any{
		cdpKeyExpression:    expr,
		"awaitPromise":      true,
		cdpKeyReturnByValue: true,
	}
	raw, err := c.call(ctx, "Runtime.evaluate", params, sessionID)
	if protocolErr, ok := errors.AsType[*cdpError](err); ok && protocolErr.Code == -32000 &&
		protocolErr.Message == "Inspected target navigated or closed" && ctx.Err() == nil {
		// A redirect can destroy the observer's document. Install it once on the replacement.
		raw, err = c.call(ctx, "Runtime.evaluate", params, sessionID)
	}
	if err != nil {
		return err
	}
	var found bool
	if err := unmarshalRuntimeValue(raw, "wait_for_selector", &found); err != nil {
		return err
	}
	if !found {
		return fmt.Errorf("wait_for_selector %q did not resolve", selector)
	}
	return nil
}

// innerText handles layout and visibility overrides, but includes transparent
// descendants. Only assemble text manually along paths to those descendants.
const visibleTextExpression = `(node => {
    if (!node) return "";
    const hidden = (el, style) => style.display !== "contents" &&
        (style.opacity === "0" || !el.checkVisibility());
    for (let el = node; el; el = el.parentElement) {
        if (hidden(el, getComputedStyle(el))) return "";
    }

    const split = new Set();
    for (const child of node.querySelectorAll("*")) {
        const style = getComputedStyle(child);
        if (style.opacity !== "0" || style.display === "contents" || !child.checkVisibility()) continue;
        for (let p = child.parentElement; p && !split.has(p); p = p.parentElement) {
            split.add(p);
            if (p === node) break;
        }
    }
    if (!split.size) return node.innerText ?? "";

    let text = "", breaks = 0, space = false;
    const append = (value, collapse = false) => {
        if (collapse && value.startsWith(" ")) {
            space = true;
            value = value.slice(1);
        }
        if (!value) return;
        if (breaks && text) text += "\n".repeat(breaks);
        else if (space && text && !text.endsWith("\n") && value !== "\n") text += " ";
        space = collapse && value.endsWith(" ");
        text += space ? value.slice(0, -1) : value;
        breaks = 0;
    };
    const visit = el => {
        const style = getComputedStyle(el);
        if (hidden(el, style)) return;
        if (el.tagName === "BR") return append("\n");
        const collapse = style.whiteSpace === "normal" || style.whiteSpace === "nowrap";
        const block = style.display !== "contents" && !style.display.startsWith("inline");
        const lines = block ? (el.tagName === "P" ? 2 : 1) : 0;
        breaks = Math.max(breaks, lines);
        if (split.has(el)) {
            for (const child of el.childNodes) {
                if (child.nodeType === Node.ELEMENT_NODE) visit(child);
                if (child.nodeType === Node.TEXT_NODE && style.visibility === "visible") {
                    let value = child.data;
                    if (style.textTransform === "uppercase") value = value.toUpperCase();
                    if (style.textTransform === "lowercase") value = value.toLowerCase();
                    append(collapse ? value.replace(/[\t\n\f\r ]+/g, " ") : value, collapse);
                }
            }
        } else {
            append(el.innerText ?? "", collapse);
        }
        breaks = Math.max(breaks, lines);
    };
    visit(node);
    return text;
})`

func (c *cdpConn) extractText(ctx context.Context, selector string, maxBytes int) (*textResult, error) {
	sessionID, err := c.pageSession(ctx)
	if err != nil {
		return nil, err
	}
	selectorJSON := "null"
	if selector != "" {
		b, _ := json.Marshal(selector)
		selectorJSON = string(b)
	}
	expr := `(() => {
const selector = ` + selectorJSON + `;
const maxBytes = ` + strconv.Itoa(maxBytes) + `;
const node = selector ? document.querySelector(selector) : document.body;
let text = ` + visibleTextExpression + `(node);
const bytes = new TextEncoder().encode(text);
const truncated = maxBytes > 0 && bytes.length > maxBytes;
if (truncated) {
    let end = maxBytes;
    while (end > 0 && (bytes[end] & 0xc0) === 0x80) {
        end--;
    }
    text = new TextDecoder().decode(bytes.subarray(0, end));
}
return {text, truncated, ...` + pageMetadataExpression + `};
})()`
	raw, err := c.call(ctx, "Runtime.evaluate", map[string]any{
		cdpKeyExpression:    expr,
		cdpKeyReturnByValue: true,
	}, sessionID)
	if err != nil {
		return nil, err
	}
	var result textResult
	if err := unmarshalRuntimeValue(raw, "extract_text", &result); err != nil {
		return nil, err
	}
	return &result, nil
}

func (c *cdpConn) pageMetadata(ctx context.Context) (*pageMetadata, error) {
	sessionID, err := c.pageSession(ctx)
	if err != nil {
		return nil, err
	}
	raw, err := c.call(ctx, "Runtime.evaluate", map[string]any{
		cdpKeyExpression:    pageMetadataExpression,
		cdpKeyReturnByValue: true,
	}, sessionID)
	if err != nil {
		return nil, err
	}
	var result pageMetadata
	if err := unmarshalRuntimeValue(raw, "page metadata", &result); err != nil {
		return nil, err
	}
	return &result, nil
}

// A reload replaces the document even when the URL stays the same.
func (c *cdpConn) mainFrameNavigated() bool {
	for _, event := range c.events {
		if event.SessionID != c.pageSessionID || event.Method != cdpEventFrameNavigated {
			continue
		}
		var params frameNavigated
		if json.Unmarshal(event.Params, &params) != nil || params.Frame.ParentID == "" {
			return true
		}
	}
	return false
}

func (c *cdpConn) screenshot(
	ctx context.Context,
	format string,
	fullPage bool,
	quality *int,
	maxBytes int64,
) ([]byte, error) {
	sessionID, err := c.pageSession(ctx)
	if err != nil {
		return nil, err
	}
	params := map[string]any{
		"format":                format,
		"captureBeyondViewport": fullPage,
	}
	if quality != nil {
		params[paramQuality] = *quality
	}
	raw, err := c.call(ctx, "Page.captureScreenshot", params, sessionID)
	if err != nil {
		return nil, err
	}
	var out struct {
		Data string `json:"data"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, fmt.Errorf("parse screenshot result: %w", err)
	}
	decodedLen := base64DecodedLen(out.Data)
	if decodedLen > maxBytes {
		return nil, fmt.Errorf("screenshot exceeds MaxScreenshotBytes (%d)", maxBytes)
	}
	data, err := base64.StdEncoding.DecodeString(out.Data)
	if err != nil {
		return nil, fmt.Errorf("decode screenshot: %w", err)
	}
	if int64(len(data)) > maxBytes {
		return nil, fmt.Errorf("screenshot exceeds MaxScreenshotBytes (%d)", maxBytes)
	}
	return data, nil
}

func base64DecodedLen(encoded string) int64 {
	decodedLen := base64.StdEncoding.DecodedLen(len(encoded))
	if strings.HasSuffix(encoded, "=") {
		decodedLen--
	}
	if strings.HasSuffix(encoded, "==") {
		decodedLen--
	}
	return int64(max(decodedLen, 0))
}

func (c *cdpConn) pageSession(ctx context.Context) (string, error) {
	if c.pageSessionID != "" {
		return c.pageSessionID, nil
	}
	raw, err := c.call(ctx, "Target.getTargets", nil, "")
	if err != nil {
		return "", err
	}
	var targets struct {
		TargetInfos []struct {
			TargetID string `json:"targetId"`
			Type     string `json:"type"`
		} `json:"targetInfos"`
	}
	if err := json.Unmarshal(raw, &targets); err != nil {
		return "", fmt.Errorf("parse targets: %w", err)
	}
	if c.sessionTargetID == nil {
		c.sessionTargetID = new(string)
	}
	pinned := *c.sessionTargetID
	var targetID string
	for _, info := range targets.TargetInfos {
		if info.Type == "page" && (pinned == "" || pinned == info.TargetID) {
			targetID = info.TargetID
			break
		}
	}
	if targetID == "" && pinned != "" {
		return "", errors.New("original browser page is no longer available. Call stop before navigating again")
	}
	if targetID == "" {
		raw, err = c.call(ctx, "Target.createTarget", map[string]any{paramURL: "about:blank"}, "")
		if err != nil {
			return "", err
		}
		var created struct {
			TargetID string `json:"targetId"`
		}
		if err := json.Unmarshal(raw, &created); err != nil {
			return "", fmt.Errorf("parse created target: %w", err)
		}
		targetID = created.TargetID
	}
	if targetID == "" {
		return "", errors.New("create target returned empty targetId")
	}
	raw, err = c.call(ctx, "Target.attachToTarget", map[string]any{
		"targetId": targetID,
		"flatten":  true,
	}, "")
	if err != nil {
		return "", fmt.Errorf("attach to browser page: %w", err)
	}
	var attached struct {
		SessionID string `json:"sessionId"`
	}
	if err := json.Unmarshal(raw, &attached); err != nil {
		return "", fmt.Errorf("parse attached target: %w", err)
	}
	if attached.SessionID == "" {
		return "", errors.New("attach target returned empty sessionId")
	}
	*c.sessionTargetID = targetID
	c.pageSessionID = attached.SessionID
	return attached.SessionID, nil
}

func unmarshalRuntimeValue(raw json.RawMessage, op string, out any) error {
	var eval runtimeEvaluateResult
	if err := json.Unmarshal(raw, &eval); err != nil {
		return fmt.Errorf("parse %s result: %w", op, err)
	}
	if eval.ExceptionDetails != nil {
		return fmt.Errorf("%s JavaScript exception: %s", op, eval.ExceptionDetails.message())
	}
	if err := json.Unmarshal(eval.Result.Value, out); err != nil {
		return fmt.Errorf("parse %s value: %w", op, err)
	}
	return nil
}

func (d *runtimeExceptionDetails) message() string {
	if d == nil {
		return "unknown exception"
	}
	if d.Exception != nil && strings.TrimSpace(d.Exception.Description) != "" {
		return strings.TrimSpace(d.Exception.Description)
	}
	if strings.TrimSpace(d.Text) != "" {
		return strings.TrimSpace(d.Text)
	}
	return "unknown exception"
}

func (c *cdpConn) call(ctx context.Context, method string, params any, sessionID string) (json.RawMessage, error) {
	c.nextID++
	id := c.nextID
	msg := map[string]any{
		"id":         id,
		cdpKeyMethod: method,
	}
	if params != nil {
		msg["params"] = params
	}
	if sessionID != "" {
		msg["sessionId"] = sessionID
	}
	if err := wsjson.Write(ctx, c.conn, msg); err != nil {
		return nil, fmt.Errorf("cdp %s: %w", method, err)
	}
	for {
		if resp, ok := c.takeResponse(id); ok {
			return c.callResult(method, resp)
		}
		resp, err := c.readMessage(ctx)
		if err != nil {
			return nil, fmt.Errorf("cdp %s: %w", method, err)
		}
		if handled, err := c.handleInterceptedEvent(ctx, resp); handled {
			if err != nil {
				return nil, err
			}
			continue
		}
		if resp.ID != id {
			c.bufferMessage(resp)
			continue
		}
		return c.callResult(method, resp)
	}
}

func (c *cdpConn) waitForEvent(ctx context.Context, name string, matches func(cdpMessage) bool) error {
	for {
		// Fetch calls can buffer navigation events while waiting for their replies.
		for len(c.events) > 0 {
			event := c.events[0]
			c.events = c.events[1:]
			if matches(event) {
				return nil
			}
		}
		msg, err := c.readMessage(ctx)
		if err != nil {
			return fmt.Errorf("wait for %s: %w", name, err)
		}
		if handled, err := c.handleInterceptedEvent(ctx, msg); handled {
			if err != nil {
				return err
			}
			continue
		}
		c.bufferMessage(msg)
	}
}

func (c *cdpConn) handleInterceptedEvent(ctx context.Context, msg cdpMessage) (bool, error) {
	switch msg.Method {
	case cdpEventRequestPaused:
		return c.handlePausedRequest(ctx, msg)
	case cdpEventAuthRequired:
		return c.handleAuthRequired(ctx, msg)
	default:
		return false, nil
	}
}

func (c *cdpConn) handlePausedRequest(ctx context.Context, msg cdpMessage) (bool, error) {
	if c.requestHandler == nil {
		return false, nil
	}
	var paused pausedRequest
	if err := json.Unmarshal(msg.Params, &paused); err != nil {
		return true, fmt.Errorf("parse paused browser request: %w", err)
	}
	sessionID := msg.SessionID
	if sessionID == "" {
		sessionID = c.pageSessionID
	}
	if paused.RequestID == "" {
		return true, errors.New("paused browser request has no requestId")
	}
	request := newBrowserRequest(paused)
	original := cloneBrowserRequest(request)
	response, err := c.requestHandler(ctx, request)
	if err != nil {
		// Managed Chrome can request extension assets while a page is loading.
		// Block the asset and let the page load continue.
		if errors.Is(err, errChromeExtensionRequest) && paused.ResourceType != "" && paused.ResourceType != "Document" {
			return true, c.blockPausedRequest(ctx, sessionID, paused.RequestID)
		}
		return true, c.failPausedRequest(ctx, sessionID, paused.RequestID, err)
	}
	if response != nil {
		return true, c.fulfillPausedRequest(ctx, sessionID, paused.RequestID, response)
	}
	return true, c.continuePausedRequest(ctx, sessionID, paused.RequestID, original, request)
}

func (c *cdpConn) handleAuthRequired(ctx context.Context, msg cdpMessage) (bool, error) {
	if c.authHandler == nil {
		return false, nil
	}
	var required authRequired
	if err := json.Unmarshal(msg.Params, &required); err != nil {
		return true, fmt.Errorf("parse browser authentication challenge: %w", err)
	}
	if required.RequestID == "" {
		return true, errors.New("browser authentication challenge has no requestId")
	}
	sessionID := msg.SessionID
	if sessionID == "" {
		sessionID = c.pageSessionID
	}
	challenge := AuthChallenge{
		Request: Request{
			URL:          required.Request.URL,
			Method:       required.Request.Method,
			Headers:      stringMapHeader(required.Request.Headers),
			ResourceType: required.ResourceType,
			FrameID:      required.FrameID,
		},
		Source: required.AuthChallenge.Source,
		Origin: required.AuthChallenge.Origin,
		Scheme: required.AuthChallenge.Scheme,
		Realm:  required.AuthChallenge.Realm,
	}
	if required.Request.PostData != nil {
		challenge.Request.PostData = []byte(*required.Request.PostData)
	}
	response, err := c.authHandler(ctx, challenge)
	if err != nil {
		return true, c.cancelAuthChallenge(
			ctx,
			sessionID,
			required.RequestID,
			fmt.Errorf("authentication handler: %w", err),
		)
	}
	response, err = normalizeAuthResponse(response)
	if err != nil {
		return true, c.cancelAuthChallenge(ctx, sessionID, required.RequestID, err)
	}
	return true, c.continueWithAuth(ctx, sessionID, required.RequestID, response)
}

func stringMapHeader(values map[string]string) http.Header {
	headers := make(http.Header, len(values))
	for name, value := range values {
		headers.Set(name, value)
	}
	return headers
}

func normalizeAuthResponse(response AuthResponse) (AuthResponse, error) {
	if response.Action == "" {
		response.Action = AuthActionDefault
	}
	switch response.Action {
	case AuthActionDefault, AuthActionCancel:
		if response.Username != "" || response.Password != "" {
			return AuthResponse{}, fmt.Errorf(
				"authentication action %q cannot include credentials",
				response.Action,
			)
		}
	case AuthActionProvideCredentials:
	default:
		return AuthResponse{}, fmt.Errorf("invalid authentication action %q", response.Action)
	}
	return response, nil
}

func (c *cdpConn) cancelAuthChallenge(
	ctx context.Context,
	sessionID string,
	requestID string,
	cause error,
) error {
	cancelErr := c.continueWithAuth(ctx, sessionID, requestID, AuthResponse{Action: AuthActionCancel})
	if cancelErr != nil {
		return errors.Join(cause, cancelErr)
	}
	return cause
}

func (c *cdpConn) continueWithAuth(
	ctx context.Context,
	sessionID string,
	requestID string,
	response AuthResponse,
) error {
	protocolAction := cdpAuthDefault
	switch response.Action {
	case AuthActionDefault:
	case AuthActionCancel:
		protocolAction = cdpAuthCancel
	case AuthActionProvideCredentials:
		protocolAction = cdpAuthCredentials
	default:
		return fmt.Errorf("invalid authentication action %q", response.Action)
	}
	authResponse := map[string]any{"response": protocolAction}
	if response.Action == AuthActionProvideCredentials {
		authResponse["username"] = response.Username
		authResponse["password"] = response.Password
	}
	_, err := c.call(ctx, "Fetch.continueWithAuth", map[string]any{
		cdpKeyRequestID:         requestID,
		"authChallengeResponse": authResponse,
	}, sessionID)
	return err
}

func newBrowserRequest(paused pausedRequest) *Request {
	headers := make(http.Header, len(paused.Request.Headers))
	for name, value := range paused.Request.Headers {
		headers.Set(name, value)
	}
	var postData []byte
	if paused.Request.PostData != nil {
		postData = []byte(*paused.Request.PostData)
	}
	return &Request{
		URL:                 paused.Request.URL,
		Method:              paused.Request.Method,
		Headers:             headers,
		PostData:            postData,
		ResourceType:        paused.ResourceType,
		FrameID:             paused.FrameID,
		NetworkID:           paused.NetworkID,
		RedirectedRequestID: paused.RedirectedRequestID,
	}
}

func cloneBrowserRequest(request *Request) *Request {
	cloned := *request
	cloned.Headers = request.Headers.Clone()
	cloned.PostData = slices.Clone(request.PostData)
	return &cloned
}

func (c *cdpConn) continuePausedRequest(
	ctx context.Context,
	sessionID string,
	requestID string,
	original *Request,
	request *Request,
) error {
	params := map[string]any{cdpKeyRequestID: requestID}
	if request.URL != original.URL {
		params[paramURL] = request.URL
	}
	if request.Method != original.Method {
		params["method"] = request.Method
	}
	if !headersEqual(request.Headers, original.Headers) {
		params["headers"] = headerEntries(request.Headers)
	}
	if (request.PostData == nil) != (original.PostData == nil) ||
		!bytes.Equal(request.PostData, original.PostData) {
		// CDP defines Fetch.continueRequest.postData as base64 when passed over JSON.
		params["postData"] = base64.StdEncoding.EncodeToString(request.PostData)
	}
	_, err := c.call(ctx, "Fetch.continueRequest", params, sessionID)
	return err
}

func (c *cdpConn) fulfillPausedRequest(
	ctx context.Context,
	sessionID string,
	requestID string,
	response *Response,
) error {
	statusCode := response.StatusCode
	if statusCode == 0 {
		statusCode = http.StatusOK
	}
	if statusCode < 100 || statusCode > 599 {
		return c.failPausedRequest(ctx, sessionID, requestID, fmt.Errorf(
			"request middleware returned invalid response status %d",
			statusCode,
		))
	}
	params := map[string]any{
		cdpKeyRequestID: requestID,
		"responseCode":  statusCode,
	}
	if response.StatusText != "" {
		params["responsePhrase"] = response.StatusText
	}
	if response.Headers != nil {
		params["responseHeaders"] = headerEntries(response.Headers)
	}
	if response.Body != nil {
		params["body"] = base64.StdEncoding.EncodeToString(response.Body)
	}
	_, err := c.call(ctx, "Fetch.fulfillRequest", params, sessionID)
	return err
}

func (c *cdpConn) failPausedRequest(
	ctx context.Context,
	sessionID string,
	requestID string,
	cause error,
) error {
	requestErr := fmt.Errorf("browser request: %w", cause)
	if failErr := c.blockPausedRequest(ctx, sessionID, requestID); failErr != nil {
		return errors.Join(requestErr, failErr)
	}
	return requestErr
}

func (c *cdpConn) blockPausedRequest(ctx context.Context, sessionID, requestID string) error {
	_, err := c.call(ctx, "Fetch.failRequest", map[string]any{
		cdpKeyRequestID: requestID,
		"errorReason":   "BlockedByClient",
	}, sessionID)
	return err
}

func headersEqual(a, b http.Header) bool {
	return maps.EqualFunc(a, b, slices.Equal)
}

func headerEntries(headers http.Header) []map[string]string {
	names := make([]string, 0, len(headers))
	for name := range headers {
		names = append(names, name)
	}
	sort.Strings(names)
	entries := make([]map[string]string, 0, len(headers))
	for _, name := range names {
		for _, value := range headers[name] {
			entries = append(entries, map[string]string{"name": name, "value": value})
		}
	}
	return entries
}

func (c *cdpConn) callResult(method string, resp cdpMessage) (json.RawMessage, error) {
	if resp.Error != nil {
		return nil, fmt.Errorf("cdp %s: %w", method, resp.Error)
	}
	return resp.Result, nil
}

func (c *cdpConn) readMessage(ctx context.Context) (cdpMessage, error) {
	var msg cdpMessage
	if err := wsjson.Read(ctx, c.conn, &msg); err != nil {
		return cdpMessage{}, err
	}
	return msg, nil
}

func (c *cdpConn) bufferMessage(msg cdpMessage) {
	if msg.ID != 0 {
		if c.responses == nil {
			c.responses = map[int64]cdpMessage{}
		}
		c.responses[msg.ID] = msg
		return
	}
	switch msg.Method {
	case cdpEventFrameNavigated, cdpEventSameDocument, cdpEventLifecycle:
		c.events = append(c.events, msg)
	}
}

func (c *cdpConn) takeResponse(id int64) (cdpMessage, bool) {
	if c.responses == nil {
		return cdpMessage{}, false
	}
	msg, ok := c.responses[id]
	if ok {
		delete(c.responses, id)
	}
	return msg, ok
}
