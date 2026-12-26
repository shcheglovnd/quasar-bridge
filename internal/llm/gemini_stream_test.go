package llm

import (
	"encoding/json/v2"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestGeminiStreamGenerateContentSSE(t *testing.T) {
	var seenPath string
	var seenQuery string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenPath = r.URL.Path
		seenQuery = r.URL.RawQuery
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		chunks := []string{
			`{"candidates":[{"content":{"role":"model","parts":[{"text":"internal thought","thought":true,"thoughtSignature":"sig-1"}]}}]}`,
			`{"candidates":[{"content":{"role":"model","parts":[{"text":"Первое предложение готово. "}]}}]}`,
			`{"candidates":[{"content":{"role":"model","parts":[{"text":"Второе предложение тоже."}]}, "finishReason":"STOP"}]}`,
		}
		for _, c := range chunks {
			_, _ = fmt.Fprintf(w, "data: %s\n\n", c)
			if flusher != nil {
				flusher.Flush()
			}
		}
	}))
	defer srv.Close()

	c := &Client{
		BaseURL: srv.URL,
		Model:   "gemini-3.5-flash",
		API:     "gemini",
		APIKey:  "fixture-key",
	}

	var deltas []string
	ctx := WithStreamSink(t.Context(), func(delta string) {
		deltas = append(deltas, delta)
	})

	msg, err := c.Chat(ctx, []Message{{Role: "user", Content: "привет"}}, nil)
	if err != nil {
		t.Fatalf("Chat stream failed: %v", err)
	}
	if seenPath != "/models/gemini-3.5-flash:streamGenerateContent" || seenQuery != "alt=sse" {
		t.Fatalf("unexpected endpoint: %s?%s", seenPath, seenQuery)
	}
	if len(deltas) != 2 || deltas[0] != "Первое предложение готово. " || deltas[1] != "Второе предложение тоже." {
		t.Fatalf("unexpected deltas: %#v", deltas)
	}
	if msg.Content != "Первое предложение готово. Второе предложение тоже." {
		t.Fatalf("unexpected content: %q", msg.Content)
	}
	if len(msg.responseOutput) != 1 || !strings.Contains(string(msg.responseOutput[0]), "sig-1") {
		t.Fatalf("thoughtSignature lost in responseOutput: %s", msg.responseOutput)
	}
}

func TestGeminiStreamToolCallNoTextEmitted(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprintf(w, "data: %s\n\n", `{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"id":"call_1","name":"delegate_to_yandex","args":{}},"thoughtSignature":"sig-tool"}]},"finishReason":"STOP"}]}`)
	}))
	defer srv.Close()

	c := &Client{BaseURL: srv.URL, Model: "gemini-3.5-flash", API: "gemini", APIKey: "fixture-key"}
	emitted := false
	ctx := WithStreamSink(t.Context(), func(string) { emitted = true })
	msg, err := c.Chat(ctx, []Message{{Role: "user", Content: "включи музыку"}}, []Tool{{Type: "function", Function: Function{Name: "delegate_to_yandex"}}})
	if err != nil {
		t.Fatalf("Chat failed: %v", err)
	}
	if emitted {
		t.Fatal("tool-only response should not emit text deltas")
	}
	if len(msg.ToolCalls) != 1 || msg.ToolCalls[0].Function.Name != "delegate_to_yandex" {
		t.Fatalf("unexpected tool calls: %+v", msg.ToolCalls)
	}
}

func TestGeminiAudioInputAttachedOnlyOnUserTurn(t *testing.T) {
	var seenInlineCount int
	var seenMime string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.UnmarshalRead(r.Body, &body); err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		for _, c := range body["contents"].([]any) {
			for _, p := range c.(map[string]any)["parts"].([]any) {
				if id, ok := p.(map[string]any)["inlineData"].(map[string]any); ok {
					seenInlineCount++
					seenMime, _ = id["mimeType"].(string)
				}
			}
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"role":"model","parts":[{"text":"Понял по аудио."}]}}]}`))
	}))
	defer srv.Close()

	c := &Client{BaseURL: srv.URL, Model: "gemini-3.5-flash", API: "gemini", APIKey: "fixture-key"}
	ctx := WithAudioInput(t.Context(), "audio/ogg", []byte("OggS-fake-audio"))

	// Turn 1 (last message is user) -> audio attached.
	if _, err := c.Chat(ctx, []Message{{Role: "user", Content: "белки"}}, nil); err != nil {
		t.Fatal(err)
	}
	if seenInlineCount != 1 || seenMime != "audio/ogg" {
		t.Fatalf("user turn inlineData count=%d mime=%q, want 1 audio/ogg", seenInlineCount, seenMime)
	}

	// Tool follow-up round (last message is tool) -> audio NOT re-attached.
	seenInlineCount = 0
	if _, err := c.Chat(ctx, []Message{
		{Role: "user", Content: "задачи"},
		{Role: "assistant", ToolCalls: []ToolCall{{ID: "c1", Type: "function", Function: FunctionCall{Name: "list_tasks", Arguments: "{}"}}}},
		{Role: "tool", ToolCallID: "c1", Content: `{"tasks":[]}`},
	}, nil); err != nil {
		t.Fatal(err)
	}
	if seenInlineCount != 0 {
		t.Fatalf("tool follow-up should not re-attach audio, got %d", seenInlineCount)
	}
}
