package browser

import (
	"math"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockagentcore/types"
)

func TestAgentCoreBrowserSessionInputs(t *testing.T) {
	t.Parallel()
	start := AgentCoreBrowserStartInput(AgentCoreBrowserStartParams{
		BrowserIdentifier:     "browser-id",
		FunctionCallID:        "tooluse_abc",
		SessionTimeoutSeconds: 60,
		ViewportWidth:         1280,
		ViewportHeight:        720,
	})
	if aws.ToString(start.BrowserIdentifier) != "browser-id" || aws.ToString(start.Name) != "adk-browser" {
		t.Fatalf("start input identity = %#v", start)
	}
	if token := aws.ToString(start.ClientToken); !strings.HasPrefix(token, "tooluse-abc-") || len(token) < 33 {
		t.Fatalf("start client token = %q", token)
	}
	if aws.ToInt32(start.SessionTimeoutSeconds) != 60 || start.ViewPort == nil ||
		aws.ToInt32(start.ViewPort.Width) != 1280 || aws.ToInt32(start.ViewPort.Height) != 720 {
		t.Fatalf("start input settings = %#v", start)
	}

	get := AgentCoreBrowserGetInput("browser-id", "session-id")
	if aws.ToString(get.BrowserIdentifier) != "browser-id" || aws.ToString(get.SessionId) != "session-id" {
		t.Fatalf("get input = %#v", get)
	}
	stop := AgentCoreBrowserStopInput("browser-id", "session-id", "tooluse_abc")
	if aws.ToString(stop.BrowserIdentifier) != "browser-id" || aws.ToString(stop.SessionId) != "session-id" {
		t.Fatalf("stop input = %#v", stop)
	}
}

func TestAgentCoreBrowserStopClientTokenScope(t *testing.T) {
	t.Parallel()
	stopToken := func(browserID, sessionID, callID string) string {
		return aws.ToString(AgentCoreBrowserStopInput(browserID, sessionID, callID).ClientToken)
	}
	const callID = "tooluse_abc"
	token := stopToken("browser-id", "session-id", callID)
	pattern := regexp.MustCompile(`^[a-zA-Z0-9](-*[a-zA-Z0-9])*$`)
	if len(token) < agentCoreBrowserMinClientTokenLen || len(token) > agentCoreBrowserMaxClientTokenLen ||
		!pattern.MatchString(token) {
		t.Fatalf("invalid stop client token %q", token)
	}
	if retry := stopToken("browser-id", "session-id", callID); retry != token {
		t.Errorf("retry token = %q, want %q", retry, token)
	}
	for _, tc := range []struct {
		name  string
		token string
	}{
		{name: "start operation", token: AgentCoreBrowserClientToken(callID)},
		{name: "other browser", token: stopToken("other-browser", "session-id", callID)},
		{name: "other session", token: stopToken("browser-id", "other-session", callID)},
		{name: "other function call", token: stopToken("browser-id", "session-id", "tooluse_def")},
	} {
		if tc.token == token {
			t.Errorf("%s reused the stop client token", tc.name)
		}
	}
}

func TestAgentCoreBrowserStreamValues(t *testing.T) {
	t.Parallel()
	streams := &types.BrowserSessionStream{
		AutomationStream: &types.AutomationStream{StreamEndpoint: aws.String("wss://automation.example")},
		LiveViewStream:   &types.LiveViewStream{StreamEndpoint: aws.String("https://live.example")},
	}
	if got := AgentCoreBrowserAutomationEndpoint(streams); got != "wss://automation.example" {
		t.Fatalf("automation endpoint = %q", got)
	}
	if got := AgentCoreBrowserLiveViewEndpoint(streams); got != "https://live.example" {
		t.Fatalf("live view endpoint = %q", got)
	}
	if AgentCoreBrowserAutomationEndpoint(nil) != "" || AgentCoreBrowserLiveViewEndpoint(nil) != "" {
		t.Fatal("nil streams should map to empty endpoints")
	}
	now := time.Date(2026, time.July, 16, 12, 30, 0, 123, time.UTC)
	if got := AgentCoreBrowserTimeValue(&now); got != "2026-07-16T12:30:00.000000123Z" {
		t.Fatalf("time value = %q", got)
	}
	value := int32(42)
	if AgentCoreBrowserInt32Value(&value) != 42 || AgentCoreBrowserInt32Value(nil) != 0 {
		t.Fatal("unexpected optional int mapping")
	}
}

func TestAgentCoreBrowserScreenshotMapping(t *testing.T) {
	t.Parallel()
	format, mimeType, err := AgentCoreBrowserScreenshotFormat("", "page.JPG")
	if err != nil || format != "jpeg" || mimeType != "image/jpeg" {
		t.Fatalf("inferred screenshot format = %q %q, err %v", format, mimeType, err)
	}
	if err := AgentCoreBrowserValidateScreenshotFileName("page", "png"); err != nil {
		t.Fatalf("extensionless artifact name: %v", err)
	}
	if err := AgentCoreBrowserValidateScreenshotFileName("page.png", "jpeg"); err == nil {
		t.Fatal("expected mismatched extension error")
	}
	if _, _, err := AgentCoreBrowserScreenshotFormat("webp", ""); err == nil {
		t.Fatal("expected unsupported format error")
	}
}

func TestAgentCoreBrowserHostMapping(t *testing.T) {
	t.Parallel()
	for _, host := range []string{
		"*", "example.*", "*.*.example.com", "*..example.com", "example.com..", "", "  ", "*.", "[::1", "[[::1]]", "fe80::1%",
		"bad\u200dname.com", "foo。．example.com", "example。com。。", "xn--.com",
		strings.Repeat("a", 64) + ".com", strings.Repeat("a.", 127) + "com",
	} {
		if _, err := AgentCoreBrowserNormalizeHosts("AllowedHosts", []string{host}); err == nil {
			t.Errorf("expected invalid host error for %q", host)
		}
	}
	normalized, err := AgentCoreBrowserNormalizeHosts("AllowedHosts", []string{"*.Example.COM."})
	if err != nil {
		t.Fatalf("normalize valid wildcard: %v", err)
	}
	if len(normalized) != 1 || normalized[0] != "example.com" {
		t.Fatalf("normalized hosts = %v", normalized)
	}
	if !AgentCoreBrowserHostMatches(normalized, "sub.example.com") {
		t.Fatal("expected subdomain match")
	}
	for _, host := range []string{
		"localhost", "127.0.0.1", "0x7f.0.0.1", "2001:db8::1",
		"64:ff9b::7f00:1", "64:ff9b::a00:1", "2002:7f00:1::1", "192.88.99.1",
	} {
		if !AgentCoreBrowserRequiresExplicitAllow(host) {
			t.Errorf("expected %q to require an explicit allow", host)
		}
	}
	if AgentCoreBrowserRequiresExplicitAllow("8.8.8.8") {
		t.Fatal("public IP unexpectedly requires an explicit allow")
	}
}

func TestAgentCoreBrowserHostMatches(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		pattern string
		host    string
		want    bool
	}{
		{"*.Example.COM.", "Sub.example.com.", true},
		{"example.com", "otherexample.com", false},
		{"example.com", "ｅｘａｍｐｌｅ。com。", true},
		{"*.exämple.com", "sub.xn--exmple-cua.com", true},
		{"xn--exmple-cua.com", "EXÄMPLE.com.", true},
		{"exämple.com", "otherexämple.com", false},
		{"127.0.0.1", "foo.１２７。０。０。１", false},
		{"127.0.0.1", "127.0.0.1", true},
		{"127.0.0.1", "foo.127.0.0.1", false},
		{"169.254.169.254", "foo.169.254.169.254", false},
		{"127.1", "192.0.127.1", false},
		{"0x7f.1", "foo.0x7f.1", false},
		{"[2001:0db8::1]", "2001:db8::1", true},
		{"::ffff:127.0.0.1", "127.0.0.1", true},
		{"127.0.0.1", "::ffff:7f00:1", true},
		{"[fe80::1%en0]", "fe80::1%en0", true},
		{"fe80::1%en0", "fe80::1%en1", false},
	} {
		patterns, err := AgentCoreBrowserNormalizeHosts("AllowedHosts", []string{tc.pattern})
		if err != nil {
			t.Fatal(err)
		}
		host, err := AgentCoreBrowserNormalizeHost(tc.host)
		if err != nil {
			t.Fatal(err)
		}
		if got := AgentCoreBrowserHostMatches(patterns, host); got != tc.want {
			t.Errorf("pattern %q matched %q = %v, want %v", tc.pattern, tc.host, got, tc.want)
		}
	}
}

func TestAgentCoreBrowserResponseLimits(t *testing.T) {
	t.Parallel()
	limit, err := AgentCoreBrowserAutomationReadLimit(16<<20, 64<<10)
	if err != nil || limit <= 16<<20 {
		t.Fatalf("automation read limit = %d, err %v", limit, err)
	}
	if _, err := AgentCoreBrowserAutomationReadLimit(math.MaxInt64, 1); err == nil {
		t.Fatal("expected oversized screenshot limit error")
	}
	got, truncated := AgentCoreBrowserTruncateUTF8("héllo", 2)
	if got != "h" || !truncated {
		t.Fatalf("truncate UTF-8 = %q %v", got, truncated)
	}
}
