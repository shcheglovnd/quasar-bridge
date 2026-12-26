package bridge

import (
	"context"
	"encoding/json/v2"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/skrashevich/quasar-bridge/internal/dialogue"
	"github.com/skrashevich/quasar-bridge/internal/llm"
)

func TestMatchSmartModel(t *testing.T) {
	cases := []struct {
		in          string
		wantMatched bool
		wantCleaned string
	}{
		{"Используй умную модель: объясни теорему Гёделя", true, "объясни теорему Гёделя"},
		{"Алиса, спроси у умной модели почему небо синее", true, "почему небо синее"},
		{"Подумай хорошо и скажи, стоит ли брать эту машину", true, "скажи, стоит ли брать эту машину"},
		{"Объясни квантовую запутанность, используй умную модель", true, "Объясни квантовую запутанность"},
		{"Перепроверь умной моделью", true, ""},
		{"Подумай получше", true, ""},
		{"Включи сильную модель, сравни Rust и Go", true, "сравни Rust и Go"},
		{"А можешь уточнить предыдущие вопросы в более умной модели", true, "А можешь уточнить предыдущие вопросы"},
		{"Проверь это через умную модель пожалуйста", true, "Проверь это пожалуйста"},
		{"Какая сегодня погода", false, "Какая сегодня погода"},
		{"Сколько варить яйца", false, "Сколько варить яйца"},
	}
	for _, tc := range cases {
		gotCleaned, gotMatched := matchSmartModel(tc.in)
		if gotMatched != tc.wantMatched || gotCleaned != tc.wantCleaned {
			t.Errorf("matchSmartModel(%q) = (%q, %v), want (%q, %v)", tc.in, gotCleaned, gotMatched, tc.wantCleaned, tc.wantMatched)
		}
	}
}

func TestSmartModelEndToEndGeminiOverride(t *testing.T) {
	type seenReq struct {
		path          string
		thinkingLevel string
		userText      string
	}
	var reqs []seenReq

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.UnmarshalRead(r.Body, &body); err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		gc, _ := body["generationConfig"].(map[string]any)
		tc, _ := gc["thinkingConfig"].(map[string]any)
		lv, _ := tc["thinkingLevel"].(string)
		contents, _ := body["contents"].([]any)
		last := contents[len(contents)-1].(map[string]any)
		parts := last["parts"].([]any)
		text, _ := parts[0].(map[string]any)["text"].(string)
		reqs = append(reqs, seenReq{path: r.URL.Path, thinkingLevel: lv, userText: text})

		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"role":"model","parts":[{"text":"Готово."}]}}]}`))
	}))
	defer srv.Close()

	client := &llm.Client{
		BaseURL:         srv.URL,
		Model:           "gemini-3.5-flash",
		API:             "gemini",
		APIKey:          "fixture-key",
		ReasoningEffort: "minimal",
	}
	e := &Engine{
		LLM:                  client,
		SmartModel:           "gemini-4-neon",
		SmartReasoningEffort: "low",
	}
	cfg := DefaultRoutingConfig()
	cfg.DefaultRoute = "llm"
	cfg.Classifier.Enabled = new(false)
	if err := e.SetRouting(cfg); err != nil {
		t.Fatal(err)
	}

	ctx := dialogue.WithSpeaker(t.Context(), "smart-speaker")

	// Normal turn uses default fast model (gemini-3.5-flash + MINIMAL).
	if _, err := e.Resolve(ctx, "Сколько дней в високосном году?"); err != nil {
		t.Fatal(err)
	}
	// Smart trigger overrides to gemini-4-neon + LOW and strips trigger prefix.
	d := e.Decide(ctx, "Используй умную модель: объясни парадокс Ферми")
	if d.Route != "llm" || d.Source != "smart_model" {
		t.Fatalf("smart model decision = %+v, want llm/smart_model", d)
	}
	if _, err := e.ResolveDecision(ctx, "Используй умную модель: объясни парадокс Ферми", d); err != nil {
		t.Fatal(err)
	}
	// Bare re-check trigger uses smart model and asks to re-check previous turn.
	if _, err := e.Resolve(ctx, "Перепроверь умной моделью"); err != nil {
		t.Fatal(err)
	}

	if len(reqs) != 3 {
		t.Fatalf("got %d requests, want 3", len(reqs))
	}
	if !strings.Contains(reqs[0].path, "/models/gemini-3.5-flash:generateContent") || reqs[0].thinkingLevel != "MINIMAL" {
		t.Fatalf("normal turn request = %+v", reqs[0])
	}
	if !strings.Contains(reqs[1].path, "/models/gemini-4-neon:generateContent") || reqs[1].thinkingLevel != "LOW" || reqs[1].userText != "объясни парадокс Ферми" {
		t.Fatalf("smart turn request = %+v", reqs[1])
	}
	if !strings.Contains(reqs[2].path, "/models/gemini-4-neon:generateContent") || reqs[2].thinkingLevel != "LOW" || !strings.Contains(reqs[2].userText, "предыдущий вопрос") {
		t.Fatalf("recheck turn request = %+v", reqs[2])
	}
}

// Verify smart model trigger doesn't fire when SmartModel is unset.
func TestSmartModelDisabledWhenUnconfigured(t *testing.T) {
	var seenOverride bool
	e := &Engine{
		LLM: completionFunc(func(ctx context.Context, _ []llm.Message, _ bool) (string, error) {
			_, seenOverride = llm.ModelOverrideFrom(ctx)
			return "Ответ.", nil
		}),
	}
	cfg := DefaultRoutingConfig()
	cfg.DefaultRoute = "llm"
	cfg.Classifier.Enabled = new(false)
	if err := e.SetRouting(cfg); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Resolve(t.Context(), "Подумай хорошо: что лучше"); err != nil {
		t.Fatal(err)
	}
	if seenOverride {
		t.Fatal("override should not be set when SmartModel is empty")
	}
}
