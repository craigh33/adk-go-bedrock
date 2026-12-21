package agentcorememory

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockagentcore"
	"github.com/aws/aws-sdk-go-v2/service/bedrockagentcore/types"
	"github.com/google/uuid"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/session"
	"google.golang.org/genai"

	memorymappers "github.com/craigh33/adk-go-bedrock/internal/mappers/agentcore/memory"
)

// fakeAPI is a test double for the AgentCore Memory API.
type fakeAPI struct {
	createInputs []*bedrockagentcore.CreateEventInput
	createErr    error

	retrieveIn  *bedrockagentcore.RetrieveMemoryRecordsInput
	retrieveOut *bedrockagentcore.RetrieveMemoryRecordsOutput
	retrieveErr error
}

func (f *fakeAPI) CreateEvent(
	_ context.Context,
	in *bedrockagentcore.CreateEventInput,
	_ ...func(*bedrockagentcore.Options),
) (*bedrockagentcore.CreateEventOutput, error) {
	f.createInputs = append(f.createInputs, in)
	if f.createErr != nil {
		return nil, f.createErr
	}
	return &bedrockagentcore.CreateEventOutput{}, nil
}

func (f *fakeAPI) RetrieveMemoryRecords(
	_ context.Context,
	in *bedrockagentcore.RetrieveMemoryRecordsInput,
	_ ...func(*bedrockagentcore.Options),
) (*bedrockagentcore.RetrieveMemoryRecordsOutput, error) {
	f.retrieveIn = in
	if f.retrieveErr != nil {
		return nil, f.retrieveErr
	}
	if f.retrieveOut != nil {
		return f.retrieveOut, nil
	}
	return &bedrockagentcore.RetrieveMemoryRecordsOutput{}, nil
}

type seedEvent struct {
	id          string
	author      string
	role        string
	text        string // "" => content-less event (should be skipped)
	llmResponse bool
}

// newSession builds an in-memory session populated with the given events. Event
// timestamps are set deterministically so assertions are stable.
func newSession(t *testing.T, req session.CreateRequest, events []seedEvent) session.Session {
	t.Helper()
	ctx := context.Background()
	svc := session.InMemoryService()
	resp, err := svc.Create(ctx, &req)
	if err != nil {
		t.Fatalf("create session: %v", err)
	}
	base := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	for i, e := range events {
		ev := session.NewEvent(ctx, "inv")
		if e.id != "" {
			ev.ID = e.id
		}
		ev.Author = e.author
		ev.Timestamp = base.Add(time.Duration(i) * time.Minute)
		if e.text != "" {
			content := genai.NewContentFromText(e.text, genai.Role(e.role))
			if e.llmResponse {
				ev.LLMResponse.Content = content
			} else {
				ev.Content = content
			}
		}
		if err := svc.AppendEvent(ctx, resp.Session, ev); err != nil {
			t.Fatalf("append event: %v", err)
		}
	}
	return resp.Session
}

func conversational(t *testing.T, in *bedrockagentcore.CreateEventInput) types.Conversational {
	t.Helper()
	if len(in.Payload) != 1 {
		t.Fatalf("payload len = %d, want 1", len(in.Payload))
	}
	c, ok := in.Payload[0].(*types.PayloadTypeMemberConversational)
	if !ok {
		t.Fatalf("payload type = %T, want conversational", in.Payload[0])
	}
	return c.Value
}

func TestAddSessionToMemory(t *testing.T) {
	t.Parallel()
	api := &fakeAPI{}
	svc, err := NewWithAPI(api, "mem-1")
	if err != nil {
		t.Fatal(err)
	}

	sess := newSession(t, session.CreateRequest{AppName: "app", UserID: "u1"}, []seedEvent{
		{author: "user", role: genai.RoleUser, text: "hi"},
		{author: "agent", role: genai.RoleModel, text: "hello", llmResponse: true},
		{author: "user", role: genai.RoleUser, text: ""}, // skipped
	})

	if err := svc.AddSessionToMemory(context.Background(), sess); err != nil {
		t.Fatal(err)
	}

	if len(api.createInputs) != 2 {
		t.Fatalf("CreateEvent calls = %d, want 2 (content-less event skipped)", len(api.createInputs))
	}

	// Collect the source events to compare ids/order.
	var srcIDs []string
	for ev := range sess.Events().All() {
		content := ev.Content
		if content == nil {
			content = ev.LLMResponse.Content
		}
		if memorymappers.TextFromContent(content) != "" {
			srcIDs = append(srcIDs, ev.ID)
		}
	}

	want := []struct {
		text string
		role types.Role
	}{
		{"hi", types.RoleUser},
		{"hello", types.RoleAssistant},
	}
	for i, in := range api.createInputs {
		assertCreateEvent(t, i, in, sess, srcIDs[i], want[i].text, want[i].role)
	}
}

// assertCreateEvent checks a single CreateEvent input built by AddSessionToMemory.
func assertCreateEvent(
	t *testing.T,
	i int,
	in *bedrockagentcore.CreateEventInput,
	sess session.Session,
	wantToken, wantText string,
	wantRole types.Role,
) {
	t.Helper()
	if got := aws.ToString(in.MemoryId); got != "mem-1" {
		t.Errorf("call %d MemoryId = %q, want mem-1", i, got)
	}
	if got := aws.ToString(in.ActorId); got != "u1" {
		t.Errorf("call %d ActorId = %q, want u1 (default {userId})", i, got)
	}
	if got := aws.ToString(in.SessionId); got != sess.ID() {
		t.Errorf("call %d SessionId = %q, want %q", i, got, sess.ID())
	}
	if in.EventTimestamp == nil {
		t.Errorf("call %d EventTimestamp is nil", i)
	}
	if got := aws.ToString(in.ClientToken); got != wantToken {
		t.Errorf("call %d ClientToken = %q, want event id %q", i, got, wantToken)
	}
	conv := conversational(t, in)
	if conv.Role != wantRole {
		t.Errorf("call %d role = %q, want %q", i, conv.Role, wantRole)
	}
	ct, ok := conv.Content.(*types.ContentMemberText)
	if !ok {
		t.Fatalf("call %d content type = %T, want text", i, conv.Content)
	}
	if ct.Value != wantText {
		t.Errorf("call %d text = %q, want %q", i, ct.Value, wantText)
	}
	assertMetadata(t, in.Metadata, "app_name", "app")
	assertMetadata(t, in.Metadata, "user_id", "u1")
	assertMetadata(t, in.Metadata, "session_id", sess.ID())
}

func assertMetadata(t *testing.T, md map[string]types.MetadataValue, key, want string) {
	t.Helper()
	v, ok := md[key]
	if !ok {
		t.Errorf("metadata missing key %q", key)
		return
	}
	sv, ok := v.(*types.MetadataValueMemberStringValue)
	if !ok {
		t.Errorf("metadata %q type = %T, want string value", key, v)
		return
	}
	if sv.Value != want {
		t.Errorf("metadata %q = %q, want %q", key, sv.Value, want)
	}
}

func TestAddSessionToMemory_customEventID(t *testing.T) {
	t.Parallel()

	const eventID = "event:1"
	api := &fakeAPI{}
	svc, err := NewWithAPI(api, "mem-1")
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{"first", "second"} {
		sess := newSession(t, session.CreateRequest{AppName: "app", UserID: "user", SessionID: id}, []seedEvent{
			{id: eventID, author: "user", role: genai.RoleUser, text: "hello"},
		})
		for range 2 {
			if err := svc.AddSessionToMemory(t.Context(), sess); err != nil {
				t.Fatal(err)
			}
		}
	}

	if got := len(api.createInputs); got != 4 {
		t.Fatalf("CreateEvent calls = %d, want 4", got)
	}
	first := aws.ToString(api.createInputs[0].ClientToken)
	second := aws.ToString(api.createInputs[2].ClientToken)
	if first == second {
		t.Errorf("both sessions used client token %q", first)
	}
	for i, want := range []string{first, first, second, second} {
		in := api.createInputs[i]
		got := aws.ToString(in.ClientToken)
		if err := uuid.Validate(got); err != nil {
			t.Errorf("call %d invalid client token %q: %v", i, got, err)
		}
		if got != want {
			t.Errorf("call %d ClientToken = %q, want %q", i, got, want)
		}
		assertMetadata(t, in.Metadata, "event_id", eventID)
	}
}

func TestAddSessionToMemory_propagatesError(t *testing.T) {
	t.Parallel()
	api := &fakeAPI{createErr: errors.New("boom")}
	svc, err := NewWithAPI(api, "mem-1")
	if err != nil {
		t.Fatal(err)
	}
	sess := newSession(t, session.CreateRequest{AppName: "app", UserID: "u1"}, []seedEvent{
		{author: "user", role: genai.RoleUser, text: "hi"},
	})
	if err := svc.AddSessionToMemory(context.Background(), sess); err == nil {
		t.Fatal("want error from CreateEvent, got nil")
	}
}

func TestMemoryMapsADKIdentifiers(t *testing.T) {
	t.Parallel()
	const (
		userID       = "alice@example.com"
		sessionID    = "session:1"
		agentActor   = "adk-id-928ce2a127dae5a1380b26a50c7db99da77166ad21342bb05859d98ae3fe25c7"
		agentSession = "adk-id-74cf818b29b0bc453f4a7263107b1d9d828c39645dc27416d22e1a7227c681db"
	)
	api := &fakeAPI{}
	svc, err := NewWithAPI(api, "mem-1",
		WithNamespacePath("/actors/{actorId}"),
		WithActorIDTemplate("{appName}:{userId}"),
	)
	if err != nil {
		t.Fatal(err)
	}
	sess := newSession(t, session.CreateRequest{AppName: "app", UserID: userID, SessionID: sessionID}, []seedEvent{
		{author: "user", role: genai.RoleUser, text: "hi"},
	})
	if err := svc.AddSessionToMemory(t.Context(), sess); err != nil {
		t.Fatal(err)
	}
	if len(api.createInputs) != 1 {
		t.Fatalf("CreateEvent calls = %d, want 1", len(api.createInputs))
	}
	in := api.createInputs[0]
	if got := aws.ToString(in.ActorId); got != agentActor {
		t.Errorf("ActorId = %q, want %q", got, agentActor)
	}
	if got := aws.ToString(in.SessionId); got != agentSession {
		t.Errorf("SessionId = %q, want %q", got, agentSession)
	}
	assertMetadata(t, in.Metadata, "user_id", userID)
	assertMetadata(t, in.Metadata, "session_id", sessionID)

	if _, err := svc.SearchMemory(t.Context(), &memory.SearchRequest{AppName: "app", UserID: userID}); err != nil {
		t.Fatal(err)
	}
	if got, want := aws.ToString(api.retrieveIn.NamespacePath), "/actors/"+agentActor+"/"; got != want {
		t.Errorf("NamespacePath = %q, want %q", got, want)
	}
}

func TestSearchMemory_buildsRequest(t *testing.T) {
	t.Parallel()
	api := &fakeAPI{}
	svc, err := NewWithAPI(api, "mem-1",
		WithNamespace("/actors/{actorId}/facts"),
		WithStrategyID("strat-1"),
		WithTopK(5),
		WithMaxResults(10),
	)
	if err != nil {
		t.Fatal(err)
	}

	if _, err := svc.SearchMemory(context.Background(), &memory.SearchRequest{
		Query:   "what is my name",
		UserID:  "u1",
		AppName: "app",
	}); err != nil {
		t.Fatal(err)
	}

	in := api.retrieveIn
	if in == nil {
		t.Fatal("RetrieveMemoryRecords not called")
	}
	if got := aws.ToString(in.MemoryId); got != "mem-1" {
		t.Errorf("MemoryId = %q, want mem-1", got)
	}
	if got := aws.ToString(in.Namespace); got != "/actors/u1/facts" {
		t.Errorf("Namespace = %q, want /actors/u1/facts", got)
	}
	if in.NamespacePath != nil {
		t.Errorf("NamespacePath = %v, want nil", aws.ToString(in.NamespacePath))
	}
	if got := aws.ToInt32(in.MaxResults); got != 10 {
		t.Errorf("MaxResults = %d, want 10", got)
	}
	if in.SearchCriteria == nil {
		t.Fatal("SearchCriteria is nil")
	}
	if got := aws.ToString(in.SearchCriteria.SearchQuery); got != "what is my name" {
		t.Errorf("SearchQuery = %q", got)
	}
	if got := aws.ToString(in.SearchCriteria.MemoryStrategyId); got != "strat-1" {
		t.Errorf("MemoryStrategyId = %q, want strat-1", got)
	}
	if got := aws.ToInt32(in.SearchCriteria.TopK); got != 5 {
		t.Errorf("TopK = %d, want 5", got)
	}
}

func TestSearchMemory_namespacePath(t *testing.T) {
	t.Parallel()
	api := &fakeAPI{}
	svc, err := NewWithAPI(api, "mem-1",
		WithNamespacePath("/apps/{appName}/users/{userId}"),
		WithNamespace("/facts"),
	)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := svc.SearchMemory(context.Background(), &memory.SearchRequest{
		Query: "q", UserID: "u1", AppName: "app",
	}); err != nil {
		t.Fatal(err)
	}
	if got := aws.ToString(api.retrieveIn.NamespacePath); got != "/apps/app/users/u1/" {
		t.Errorf("NamespacePath = %q, want /apps/app/users/u1/", got)
	}
	if api.retrieveIn.Namespace != nil {
		t.Errorf("Namespace = %v, want nil", aws.ToString(api.retrieveIn.Namespace))
	}
}

func TestSearchMemory_actorID(t *testing.T) {
	t.Parallel()
	api := &fakeAPI{}
	svc, err := NewWithAPI(api, "mem-1", WithNamespacePath("/actors/{actorId}"))
	if err != nil {
		t.Fatal(err)
	}
	const userID = "group/member"
	sess := newSession(t, session.CreateRequest{AppName: "app", UserID: userID}, []seedEvent{
		{author: "user", role: genai.RoleUser, text: "hello"},
	})
	if err := svc.AddSessionToMemory(t.Context(), sess); err != nil {
		t.Fatal(err)
	}
	if got := len(api.createInputs); got != 1 {
		t.Fatalf("CreateEvent calls = %d, want 1", got)
	}
	actorID := aws.ToString(api.createInputs[0].ActorId)
	if strings.Contains(actorID, "/") {
		t.Errorf("CreateEvent actor ID %q spans multiple namespace segments", actorID)
	}

	if _, err := svc.SearchMemory(t.Context(), &memory.SearchRequest{UserID: userID, Query: "q"}); err != nil {
		t.Fatal(err)
	}
	childPath := aws.ToString(api.retrieveIn.NamespacePath)
	if want := "/actors/" + actorID + "/"; childPath != want {
		t.Errorf("NamespacePath = %q, want %q", childPath, want)
	}
	if _, err := svc.SearchMemory(t.Context(), &memory.SearchRequest{UserID: "group", Query: "q"}); err != nil {
		t.Fatal(err)
	}
	groupPath := aws.ToString(api.retrieveIn.NamespacePath)
	if groupPath != "/actors/group/" {
		t.Errorf("NamespacePath = %q, want /actors/group/", groupPath)
	}
	if strings.HasPrefix(childPath, groupPath) {
		t.Errorf("group namespace %q also covers the other actor's namespace %q", groupPath, childPath)
	}
}

func TestSearchMemory_invalidNamespace(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name string
		opt  Option
		req  memory.SearchRequest
	}{
		{
			name: "user wildcard",
			opt:  WithNamespacePath("/actors/{userId}/"),
			req:  memory.SearchRequest{UserID: "*"},
		},
		{
			name: "app separator",
			opt:  WithNamespace("/apps/{appName}/actors/{actorId}/"),
			req:  memory.SearchRequest{AppName: "group/app", UserID: "user"},
		},
		{
			name: "empty user",
			opt:  WithNamespacePath("/actors/{userId}/"),
		},
		{
			name: "actor wildcard",
			opt:  WithNamespacePath("/actors/{actorId}*"),
			req:  memory.SearchRequest{UserID: "user"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			api := &fakeAPI{}
			svc, err := NewWithAPI(api, "mem-1", tc.opt)
			if err != nil {
				t.Fatal(err)
			}
			req := tc.req
			req.Query = "q"
			if _, err := svc.SearchMemory(t.Context(), &req); err == nil {
				t.Error("SearchMemory accepted an unsafe namespace value")
			}
			if api.retrieveIn != nil {
				t.Error("SearchMemory sent an unsafe namespace to AgentCore")
			}
		})
	}
}

func TestSearchMemory_requiresNamespace(t *testing.T) {
	t.Parallel()
	api := &fakeAPI{}
	svc, err := NewWithAPI(api, "mem-1")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := svc.SearchMemory(context.Background(), &memory.SearchRequest{Query: "q", UserID: "u1"}); err == nil {
		t.Fatal("want error when no namespace configured, got nil")
	}
}

func TestSearchMemory_mapsRecords(t *testing.T) {
	t.Parallel()
	created := time.Date(2026, 5, 6, 7, 8, 9, 0, time.UTC)
	api := &fakeAPI{
		retrieveOut: &bedrockagentcore.RetrieveMemoryRecordsOutput{
			MemoryRecordSummaries: []types.MemoryRecordSummary{
				{
					MemoryRecordId:   aws.String("rec-1"),
					Content:          &types.MemoryContentMemberText{Value: "user lives in Berlin"},
					CreatedAt:        aws.Time(created),
					MemoryStrategyId: aws.String("strat-1"),
					Namespaces:       []string{"/actors/u1/facts"},
					Score:            aws.Float64(0.87),
				},
			},
		},
	}
	svc, err := NewWithAPI(api, "mem-1", WithNamespace("/actors/{actorId}/facts"))
	if err != nil {
		t.Fatal(err)
	}

	res, err := svc.SearchMemory(context.Background(), &memory.SearchRequest{Query: "where", UserID: "u1"})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Memories) != 1 {
		t.Fatalf("memories = %d, want 1", len(res.Memories))
	}
	e := res.Memories[0]
	if e.ID != "rec-1" {
		t.Errorf("ID = %q, want rec-1", e.ID)
	}
	if e.Content == nil || len(e.Content.Parts) == 0 || e.Content.Parts[0].Text != "user lives in Berlin" {
		t.Errorf("Content = %+v, want text 'user lives in Berlin'", e.Content)
	}
	if !e.Timestamp.Equal(created) {
		t.Errorf("Timestamp = %v, want %v", e.Timestamp, created)
	}
	if got := e.CustomMetadata["score"]; got != 0.87 {
		t.Errorf("score = %v, want 0.87", got)
	}
	if got := e.CustomMetadata["memory_strategy_id"]; got != "strat-1" {
		t.Errorf("memory_strategy_id = %v, want strat-1", got)
	}
}

func TestNewWithAPI_validation(t *testing.T) {
	t.Parallel()
	if _, err := NewWithAPI(nil, "m"); err == nil {
		t.Error("want error for nil api")
	}
	if _, err := NewWithAPI(&fakeAPI{}, ""); err == nil {
		t.Error("want error for empty MemoryID")
	}
}

func TestNewWithAWSConfig_region(t *testing.T) {
	t.Parallel()
	const (
		configuredRegion = "eu-west-1"
		overrideRegion   = "eu-west-2"
	)
	for _, tc := range []struct {
		name string
		opts []Option
		want string
	}{
		{name: "configured region", want: configuredRegion},
		{name: "region override", opts: []Option{WithRegion(overrideRegion)}, want: overrideRegion},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			svc, err := NewWithAWSConfig(aws.Config{Region: configuredRegion}, "mem-1", tc.opts...)
			if err != nil {
				t.Fatal(err)
			}
			client, ok := svc.api.(*bedrockagentcore.Client)
			if !ok {
				t.Fatalf("API = %T, want *bedrockagentcore.Client", svc.api)
			}
			if got := client.Options().Region; got != tc.want {
				t.Errorf("client region = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestNewWithAPI_copiesMetadataFilters(t *testing.T) {
	t.Parallel()

	key := &types.MemoryRecordLeftExpressionMemberMetadataKey{Value: "category"}
	values := []string{"food"}
	value := &types.MemoryRecordMetadataValueMemberStringListValue{Value: values}
	right := &types.MemoryRecordRightExpressionMemberMetadataValue{Value: value}
	filters := []types.MemoryMetadataFilterExpression{{
		Left:  key,
		Right: right,
	}}
	api := &fakeAPI{}
	svc, err := NewWithAPI(api, "mem-1", WithNamespace("/facts"), WithMetadataFilters(filters))
	if err != nil {
		t.Fatal(err)
	}

	filters[0] = types.MemoryMetadataFilterExpression{}
	key.Value = "region"
	values[0] = "drink"
	value.Value = []string{"snack"}
	right.Value = &types.MemoryRecordMetadataValueMemberStringValue{Value: "other"}
	if _, err := svc.SearchMemory(context.Background(), &memory.SearchRequest{Query: "q"}); err != nil {
		t.Fatal(err)
	}
	filter := api.retrieveIn.SearchCriteria.MetadataFilters[0]
	left, ok := filter.Left.(*types.MemoryRecordLeftExpressionMemberMetadataKey)
	if !ok || left.Value != "category" {
		t.Errorf("copied filter left = %#v, want metadata key category", filter.Left)
	}
	copiedRight, ok := filter.Right.(*types.MemoryRecordRightExpressionMemberMetadataValue)
	if !ok {
		t.Fatalf("copied filter right = %#v, want metadata value", filter.Right)
	}
	copiedValue, ok := copiedRight.Value.(*types.MemoryRecordMetadataValueMemberStringListValue)
	if !ok || len(copiedValue.Value) != 1 || copiedValue.Value[0] != "food" {
		t.Errorf("copied filter value = %#v, want string list [food]", copiedRight.Value)
	}
}
