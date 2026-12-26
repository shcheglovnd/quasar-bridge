package assistant

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/skrashevich/quasar-bridge/internal/reply"
)

func TestMCPVoiceAuthorization(t *testing.T) {
	var calls atomic.Int64
	s := fixtureMCP(&calls)
	srv := httptest.NewServer(mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return s }, &mcp.StreamableHTTPOptions{Stateless: true}))
	defer srv.Close()

	cfg := DefaultConfig()
	cfg.Enabled = true
	cfg.Web, cfg.History, cfg.Time, cfg.Updates, cfg.Configuration = false, false, false, false, false
	cfg.MCPServers = []MCPServerConfig{{
		Name:            "obsidian",
		URL:             srv.URL,
		AllowedTools:    []string{"echo"},
		AllowedVoiceIDs: []string{"PersId-owner-1#OriginDeviceId-M007"},
	}}
	if err := cfg.Validate(); err != nil {
		t.Fatalf("config validation failed: %v", err)
	}

	toolsFactory := &Tools{Config: cfg}

	// 1. Unmatched voice -> MCP server skipped, zero tools exposed, status explains restriction.
	ts, close1 := toolsFactory.ForRequest(t.Context())
	if len(ts.Definitions()) != 0 {
		t.Fatalf("unmatched voice got %d tools, want 0", len(ts.Definitions()))
	}
	if status := ts.(interface{ ToolStatus() string }).ToolStatus(); !strings.Contains(status, "obsidian") || !strings.Contains(status, "голосу владельца") {
		t.Fatalf("unexpected ToolStatus for unmatched voice: %q", status)
	}
	close1()

	// 2. Different voice -> blocked.
	otherCtx := reply.WithVoiceIdentity(t.Context(), reply.VoiceIdentity{PersID: "PersId-other", Confidence: "High", Matched: true})
	ts2, close2 := toolsFactory.ForRequest(otherCtx)
	if len(ts2.Definitions()) != 0 {
		t.Fatalf("other voice got %d tools, want 0", len(ts2.Definitions()))
	}
	close2()

	// 3. Owner voice with Low confidence -> blocked by default High requirement.
	lowCtx := reply.WithVoiceIdentity(t.Context(), reply.VoiceIdentity{PersID: "PersId-owner-1", Confidence: "Low", Matched: true})
	ts3, close3 := toolsFactory.ForRequest(lowCtx)
	if len(ts3.Definitions()) != 0 {
		t.Fatalf("low-confidence owner got %d tools, want 0", len(ts3.Definitions()))
	}
	close3()

	// 4. Owner voice with High confidence -> allowed, tool callable, marks voiceRestrictedUsed.
	ownerCtx := reply.WithVoiceIdentity(t.Context(), reply.VoiceIdentity{PersID: "PersId-owner-1#OriginDeviceId-M007", Confidence: "High", Matched: true})
	ownerCtx, used := reply.WithVoiceRestrictedTracker(ownerCtx)
	ts4, close4 := toolsFactory.ForRequest(ownerCtx)
	defer close4()
	if len(ts4.Definitions()) != 1 {
		t.Fatalf("verified owner got %d tools, want 1", len(ts4.Definitions()))
	}
	if _, err := ts4.Call(ownerCtx, ts4.Definitions()[0].Function.Name, `{"value":"ok"}`); err != nil {
		t.Fatalf("owner tool call failed: %v", err)
	}
	if !used.Load() {
		t.Fatal("expected voiceRestrictedUsed flag to be set after calling voice-gated MCP tool")
	}

	// 5. CheckMCP still succeeds without voice context (CLI backend validation).
	statuses, err := CheckMCP(t.Context(), cfg.MCPServers)
	if err != nil || len(statuses) != 1 || statuses[0].Tools != 1 {
		t.Fatalf("CheckMCP = %+v, err = %v", statuses, err)
	}
}
