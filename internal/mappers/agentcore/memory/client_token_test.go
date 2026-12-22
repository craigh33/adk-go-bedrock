package memory

import (
	"strings"
	"testing"

	"github.com/google/uuid"
)

func TestEventClientToken(t *testing.T) {
	t.Parallel()

	sess := testSession{appName: "app", userID: "user", id: "session"}
	const id = "8F1F50F6-091B-4EAB-826F-B498280EEB57"
	if got := EventClientToken("mem", "actor", sess, id); got != id {
		t.Errorf("EventClientToken() = %q, want %q", got, id)
	}

	const eventID = "event:1"
	token := EventClientToken("mem", "actor", sess, eventID)
	if len(token) != len(id) || uuid.Validate(token) != nil {
		t.Fatalf("EventClientToken() = %q, want a hyphenated UUID", token)
	}
	if got := EventClientToken("mem", "actor", sess, eventID); got != token {
		t.Errorf("retry token = %q, want %q", got, token)
	}

	for _, tc := range []struct {
		name, memoryID, actorID, app, user, sessionID, eventID string
	}{
		{"memory", "other", "actor", "app", "user", "session", eventID},
		{"actor", "mem", "other", "app", "user", "session", eventID},
		{"app", "mem", "actor", "other", "user", "session", eventID},
		{"user", "mem", "actor", "app", "other", "session", eventID},
		{"session", "mem", "actor", "app", "user", "other", eventID},
		{"event", "mem", "actor", "app", "user", "session", "event:2"},
		{"separator", "mem", "actor", "app", "user", "session:event", "1"},
		{"compact", "mem", "actor", "app", "user", "session", strings.ReplaceAll(id, "-", "")},
		{"malformed", "mem", "actor", "app", "user", "session", "X" + id[1:]},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			other := testSession{appName: tc.app, userID: tc.user, id: tc.sessionID}
			got := EventClientToken(tc.memoryID, tc.actorID, other, tc.eventID)
			if len(got) != len(id) || uuid.Validate(got) != nil {
				t.Errorf("EventClientToken() = %q, want a hyphenated UUID", got)
			}
			if got == token {
				t.Errorf("changing %s reused token %q", tc.name, token)
			}
		})
	}
}
