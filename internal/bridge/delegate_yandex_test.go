package bridge_test

import (
	"context"
	"testing"

	"github.com/skrashevich/quasar-bridge/internal/assistant"
	"github.com/skrashevich/quasar-bridge/internal/bridge"
	"github.com/skrashevich/quasar-bridge/internal/dialogue"
	"github.com/skrashevich/quasar-bridge/internal/llm"
)

type stubDelegateChatter struct {
	reply    func([]llm.Message, []llm.Tool) (llm.Message, error)
	lastTool []string
}

func (s *stubDelegateChatter) Chat(_ context.Context, messages []llm.Message, tools []llm.Tool) (llm.Message, error) {
	s.lastTool = make([]string, 0, len(tools))
	for _, tool := range tools {
		s.lastTool = append(s.lastTool, tool.Function.Name)
	}
	return s.reply(messages, tools)
}

type emptyToolset struct{}

func (emptyToolset) Definitions() []llm.Tool                       { return nil }
func (emptyToolset) Call(context.Context, string, string) (any, error) { return nil, nil }

func TestDelegateToYandexHandoffAndNoFallbackLoop(t *testing.T) {
	chatter := &stubDelegateChatter{}
	agent := &assistant.Agent{
		Client:    chatter,
		Tools:     emptyToolset{},
		MaxRounds: 3,
		MaxCalls:  4,
	}
	store := dialogue.New(dialogue.DefaultConfig())
	engine := &bridge.Engine{
		Assistant: agent,
		Dialogue:  store,
	}
	ctx := dialogue.WithSpeaker(context.Background(), "speaker-1")

	// Turn 1: normal LLM answer stored in dialogue history
	chatter.reply = func(_ []llm.Message, tools []llm.Tool) (llm.Message, error) {
		return llm.Message{Role: "assistant", Content: "Небо голубое из-за рассеяния света."}, nil
	}
	res1, err := engine.ResolveDecision(ctx, "почему небо голубое", bridge.RouteDecision{Route: "llm", Source: "default"})
	if err != nil || res1.Route != "llm" {
		t.Fatalf("turn 1 failed: res=%+v err=%v", res1, err)
	}
	hasDelegate := false
	for _, name := range chatter.lastTool {
		if name == "delegate_to_yandex" {
			hasDelegate = true
		}
	}
	if !hasDelegate {
		t.Fatalf("expected delegate_to_yandex in ResolveDecision tools, got %v", chatter.lastTool)
	}

	// Turn 2: LLM delegates speaker-native command to Yandex
	chatter.reply = func(_ []llm.Message, _ []llm.Tool) (llm.Message, error) {
		return llm.Message{
			Role: "assistant",
			ToolCalls: []llm.ToolCall{{
				ID:       "call_1",
				Type:     "function",
				Function: llm.FunctionCall{Name: "delegate_to_yandex", Arguments: "{}"},
			}},
		}, nil
	}
	res2, err := engine.ResolveDecision(ctx, "включи мою волну", bridge.RouteDecision{Route: "llm", Source: "default"})
	if err != nil || res2.Route != "yandex" || res2.Answer != "" {
		t.Fatalf("expected yandex handoff, got res=%+v err=%v", res2, err)
	}

	// Turn 3: verify previous Gemini dialogue history was preserved after handoff
	var seenHistory int
	chatter.reply = func(messages []llm.Message, _ []llm.Tool) (llm.Message, error) {
		seenHistory = len(messages)
		return llm.Message{Role: "assistant", Content: "Простыми словами — воздух разбрасывает синий свет."}, nil
	}
	res3, err := engine.ResolveDecision(ctx, "объясни проще", bridge.RouteDecision{Route: "llm", Source: "default"})
	if err != nil || res3.Route != "llm" {
		t.Fatalf("turn 3 failed: res=%+v err=%v", res3, err)
	}
	// system + user1 + assistant1 + user3 = 4 messages
	if seenHistory != 4 {
		t.Fatalf("expected preserved dialogue history (4 messages), got %d", seenHistory)
	}

	// Fallback after Yandex refusal must NOT offer delegate_to_yandex
	chatter.reply = func(_ []llm.Message, _ []llm.Tool) (llm.Message, error) {
		return llm.Message{Role: "assistant", Content: "Ответ после отказа Алисы."}, nil
	}
	res4, err := engine.Fallback(ctx, "сложный вопрос")
	if err != nil || res4.Route != "llm" {
		t.Fatalf("fallback failed: res=%+v err=%v", res4, err)
	}
	for _, name := range chatter.lastTool {
		if name == "delegate_to_yandex" {
			t.Fatalf("Fallback must not offer delegate_to_yandex: %v", chatter.lastTool)
		}
	}
}
