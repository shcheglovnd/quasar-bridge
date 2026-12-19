package llm

import (
	"context"
	"encoding/json/v2"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestGeminiGenerateContentWithGoogleSearchAndTools(t *testing.T) {
	var seenKey, seenAuth, seenPath string
	var seenReq map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenKey = r.Header.Get("x-goog-api-key")
		seenAuth = r.Header.Get("Authorization")
		seenPath = r.URL.Path
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(body, &seenReq); err != nil {
			t.Fatal(err)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"candidates": [{
				"finishReason": "STOP",
				"content": {
					"role": "model",
					"parts": [
						{"text": "hidden chain", "thought": true},
						{"toolCall": {"toolType": "GOOGLE_SEARCH_WEB", "id": "s1", "args": {"queries": ["news"]}}},
						{"toolResponse": {"toolType": "GOOGLE_SEARCH_WEB", "id": "s1", "response": {"ok": true}}},
						{"text": "Свежие новости готовы."}
					]
				}
			}]
		}`))
	}))
	defer server.Close()

	c := Client{
		BaseURL:     server.URL,
		Model:       "models/gemini-helium",
		APIKey:      "test-gemini-key",
		API:         "gemini",
		HostedTools: []string{"web_search"},
		HTTP:        server.Client(),
	}
	if c.AllowsToolPrefetch() {
		t.Fatal("gemini API must disable unsigned tool prefetch")
	}

	tools := []Tool{{
		Type: "function",
		Function: Function{
			Name:        "get_time",
			Description: "Current time",
			Parameters: map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"properties":           map[string]any{},
			},
		},
	}}
	msg, err := c.Chat(context.Background(), []Message{
		{Role: "system", Content: "Be brief."},
		{Role: "user", Content: "Какие новости?"},
	}, tools)
	if err != nil {
		t.Fatal(err)
	}
	if seenKey != "test-gemini-key" || seenAuth != "" {
		t.Fatalf("auth headers: x-goog-api-key=%q Authorization=%q", seenKey, seenAuth)
	}
	if seenPath != "/models/gemini-helium:generateContent" {
		t.Fatalf("unexpected path: %q", seenPath)
	}
	if msg.Content != "Свежие новости готовы." || len(msg.ToolCalls) != 0 {
		t.Fatalf("unexpected message: %+v", msg)
	}
	toolConfig, ok := seenReq["toolConfig"].(map[string]any)
	if !ok || toolConfig["includeServerSideToolInvocations"] != true {
		t.Fatalf("expected includeServerSideToolInvocations=true, got %#v", seenReq["toolConfig"])
	}
	rawTools, ok := seenReq["tools"].([]any)
	if !ok || len(rawTools) != 2 {
		t.Fatalf("expected functionDeclarations + google_search, got %#v", seenReq["tools"])
	}
	firstTool := rawTools[0].(map[string]any)
	decls := firstTool["functionDeclarations"].([]any)
	params := decls[0].(map[string]any)["parameters"].(map[string]any)
	if _, exists := params["additionalProperties"]; exists {
		t.Fatalf("additionalProperties must be stripped from Gemini schema: %#v", params)
	}
	if _, hasGS := rawTools[1].(map[string]any)["google_search"]; !hasGS {
		t.Fatalf("expected google_search hosted tool, got %#v", rawTools[1])
	}
	genCfg := seenReq["generationConfig"].(map[string]any)
	if _, hasThinking := genCfg["thinkingConfig"]; hasThinking {
		t.Fatalf("omitted reasoning_effort should omit thinkingConfig for auto reasoning: %#v", genCfg)
	}
}

func TestGeminiToolLoopPreservesThoughtSignatureAndWithoutHostedTools(t *testing.T) {
	calls := 0
	var secondReq map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		body, _ := io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		if calls == 1 {
			_, _ = w.Write([]byte(`{
				"candidates": [{
					"finishReason": "STOP",
					"content": {
						"role": "model",
						"parts": [{
							"thoughtSignature": "opaque-sig-123",
							"functionCall": {"id": "fc_1", "name": "get_time", "args": {"tz": "UTC"}}
						}]
					}
				}]
			}`))
			return
		}
		_ = json.Unmarshal(body, &secondReq)
		_, _ = w.Write([]byte(`{
			"candidates": [{
				"finishReason": "STOP",
				"content": {
					"role": "model",
					"parts": [{"text": "Сейчас 12:00 UTC."}]
				}
			}]
		}`))
	}))
	defer server.Close()

	c := Client{
		BaseURL:         server.URL,
		Model:           "gemini-helium",
		APIKey:          "key",
		API:             "gemini",
		ReasoningEffort: "low",
		HostedTools:     []string{"web_search"},
		HTTP:            server.Client(),
	}
	tools := []Tool{{
		Type:     "function",
		Function: Function{Name: "get_time", Description: "Time", Parameters: map[string]any{"type": "object"}},
	}}
	history := []Message{{Role: "user", Content: "Который час?"}}
	first, err := c.Chat(context.Background(), history, tools)
	if err != nil {
		t.Fatal(err)
	}
	if len(first.ToolCalls) != 1 || first.ToolCalls[0].ID != "fc_1" || first.ToolCalls[0].Function.Name != "get_time" {
		t.Fatalf("unexpected tool calls: %+v", first.ToolCalls)
	}
	history = append(history, first, Message{Role: "tool", ToolCallID: "fc_1", Content: `{"time":"12:00 UTC"}`})
	second, err := c.Chat(WithoutHostedTools(context.Background()), history, nil)
	if err != nil {
		t.Fatal(err)
	}
	if second.Content != "Сейчас 12:00 UTC." {
		t.Fatalf("unexpected final answer: %q", second.Content)
	}
	encoded, _ := json.Marshal(secondReq)
	if !strings.Contains(string(encoded), `"thoughtSignature":"opaque-sig-123"`) {
		t.Fatalf("thoughtSignature lost in tool round-trip: %s", encoded)
	}
	if _, hasTools := secondReq["tools"]; hasTools {
		t.Fatalf("WithoutHostedTools with nil tools should omit tools: %#v", secondReq["tools"])
	}
	tc := secondReq["generationConfig"].(map[string]any)["thinkingConfig"].(map[string]any)
	if tc["thinkingLevel"] != "LOW" {
		t.Fatalf("expected thinkingLevel LOW, got %#v", tc)
	}
}

func TestGeminiModelsCatalog(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/models" || r.Header.Get("x-goog-api-key") != "secret-key" || r.Header.Get("Authorization") != "" {
			t.Fatalf("unexpected request: path=%q key=%q auth=%q", r.URL.Path, r.Header.Get("x-goog-api-key"), r.Header.Get("Authorization"))
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"models": [
				{"name": "models/gemini-helium", "displayName": "Gemini Helium", "supportedGenerationMethods": ["generateContent"]},
				{"name": "models/text-embedding-004", "displayName": "Embedding", "supportedGenerationMethods": ["embedContent"]}
			]
		}`))
	}))
	defer server.Close()

	c := Client{BaseURL: server.URL, APIKey: "secret-key", API: "gemini", HTTP: server.Client()}
	models, err := c.Models(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(models) != 1 || models[0].ID != "gemini-helium" || models[0].Name != "Gemini Helium" {
		t.Fatalf("unexpected models: %+v", models)
	}
}
