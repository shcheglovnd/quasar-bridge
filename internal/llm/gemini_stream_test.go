package llm

import (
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
