package mappers

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/credentials"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/smithy-go/document"
	smithyhttp "github.com/aws/smithy-go/transport/http"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"
)

func TestConverseInputFromLLMRequest_memoryToolResultSerializes(t *testing.T) {
	t.Parallel()

	const (
		count          = int64(9007199254740993)
		rememberedText = "Ramen in Shinjuku 🍜"
	)
	timestamp := time.Date(2026, time.November, 11, 10, 44, 41, 0, time.UTC)
	response := map[string]any{"memories": []memory.Entry{{
		ID:             "memory-1",
		Content:        genai.NewContentFromText(rememberedText, genai.RoleUser),
		Timestamp:      timestamp,
		CustomMetadata: map[string]any{"count": count},
	}}}
	in, err := ConverseInputFromLLMRequest("model-id", &model.LLMRequest{
		Contents: []*genai.Content{{
			Role: genai.RoleUser,
			Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
				ID:       "tool-1",
				Name:     "load_memory",
				Response: response,
			}}},
		}},
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	var body []byte
	client := bedrockruntime.NewFromConfig(aws.Config{
		Region:      "eu-west-2",
		Credentials: credentials.NewStaticCredentialsProvider("test", "test", ""),
		HTTPClient: smithyhttp.ClientDoFunc(func(req *http.Request) (*http.Response, error) {
			data, err := io.ReadAll(req.Body)
			if err != nil {
				return nil, err
			}
			body = data
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"stopReason":"end_turn"}`)),
			}, nil
		}),
	})
	if _, err := client.Converse(t.Context(), in); err != nil {
		t.Fatal(err)
	}

	var wire struct {
		Messages []struct {
			Content []struct {
				ToolResult struct {
					Content []struct {
						JSON map[string][]memory.Entry `json:"json"`
					} `json:"content"`
				} `json:"toolResult"`
			} `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(body, &wire); err != nil {
		t.Fatalf("SDK request is invalid JSON: %v\n%s", err, body)
	}
	if len(wire.Messages) != 1 || len(wire.Messages[0].Content) != 1 ||
		len(wire.Messages[0].Content[0].ToolResult.Content) != 1 {
		t.Fatalf("expected one tool result, got %s", body)
	}
	memories := wire.Messages[0].Content[0].ToolResult.Content[0].JSON["memories"]
	if len(memories) != 1 {
		t.Fatalf("memories = %#v, want one entry", memories)
	}
	got := memories[0]
	if got.Content == nil || len(got.Content.Parts) != 1 || got.Content.Parts[0].Text != rememberedText {
		t.Fatalf("memory content = %#v, want original text", got.Content)
	}
	if got.ID != "memory-1" || !got.Timestamp.Equal(timestamp) {
		t.Errorf("memory = %#v, want original ID and timestamp", got)
	}
	if !bytes.Contains(body, []byte(`"count":9007199254740993`)) {
		t.Errorf("large integer changed during serialization: %s", body)
	}
}

func TestFunctionResponseToToolResult_marshalError(t *testing.T) {
	t.Parallel()

	_, err := functionResponseToToolResult(&genai.FunctionResponse{
		Name: "load_memory",
		Response: map[string]any{"memories": []memory.Entry{{
			CustomMetadata: map[string]any{"invalid": make(chan string)},
		}}},
	})
	var unsupported *json.UnsupportedTypeError
	if !errors.As(err, &unsupported) {
		t.Errorf("error = %v, want wrapped JSON unsupported type error", err)
	}

	_, err = functionResponseToToolResult(&genai.FunctionResponse{
		Name:     "invalid_result",
		Response: map[string]any{"": "invalid key"},
	})
	var invalid *document.InvalidMarshalError
	if !errors.As(err, &invalid) {
		t.Errorf("error = %v, want wrapped Smithy marshal error", err)
	}
}
