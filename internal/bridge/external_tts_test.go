package bridge

import (
	"bytes"
	"context"
	"encoding/binary"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/coder/websocket"
	app "github.com/skrashevich/quasar-go-genproto/proto/alice/library/client/protos"
	common "github.com/skrashevich/quasar-go-genproto/proto/alice/megamind/protos/common"
	request "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/events/alice_request"
	asr "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/events/asr_result"
	asrcommon "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/events/asr_result/common"
	header "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/events/common/event_header"
	client "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/protocol/client"
	server "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/protocol/server"

	"github.com/skrashevich/quasar-bridge/internal/llm"
	"github.com/skrashevich/quasar-bridge/internal/wire"
)

func TestExternalTTSStreamsOpusAndSkipsYandexTtsGenerate(t *testing.T) {
	var authHeader string
	ttsSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		authHeader = r.Header.Get("Authorization")
		w.Header().Set("Content-Type", "audio/ogg")
		_, _ = w.Write(speechFixture(77))
	}))
	defer ttsSrv.Close()

	e := &Engine{
		LLM: completionFunc(func(context.Context, []llm.Message, bool) (string, error) {
			return "Короткий ответ.", nil
		}),
	}
	cfg := DefaultRoutingConfig()
	cfg.DefaultRoute = "llm"
	cfg.Classifier.Enabled = new(false)
	if err := e.SetRouting(cfg); err != nil {
		t.Fatal(err)
	}

	yandexTTSCalls := 0
	downFrames := make(chan []byte, 32)
	n := NewNative(t.Context(), func(_ context.Context, _ websocket.MessageType, b []byte) error {
		if wire.Decode(b, wire.ClientToServer).Kind() == "TtsGenerate" {
			yandexTTSCalls++
		}
		return nil
	}, func(_ context.Context, _ websocket.MessageType, b []byte) error {
		downFrames <- append([]byte{}, b...)
		return nil
	}, e)
	n.ExternalTTS = &ExternalTTS{
		URL:         ttsSrv.URL,
		BearerToken: "secret-tts-token",
		Model:       "gemini-3.8-flash-lite-tts",
		Voice:       "Aoede",
		Timeout:     5 * time.Second,
		HTTP:        ttsSrv.Client(),
	}
	n.ExternalTTS.streamSeq.Store(50000)
	defer n.Close()

	reqMsg := &client.TClientMessage{Message: &client.TClientMessage_Event{Event: &client.TClientMessage_TEvent{
		Header: &header.TEventHeader{MessageId: "ext-tts-1"},
		Event: &client.TClientMessage_TEvent_TextInput{TextInput: &request.TAliceRequestProto{
			Application: &app.TClientInfoProto{DeviceId: new("dev-ext")},
			Request:     &request.TAliceRequestProto_TRequest{Event: &common.TEvent{Text: new("привет")}},
		}},
	}}}
	if err := n.Client(t.Context(), websocket.MessageBinary, aa(reqMsg)); err != nil {
		t.Fatal(err)
	}

	sawSpeak, sawAudio, sawClose := false, false, false
	deadline := time.After(2 * time.Second)
	for !sawClose {
		select {
		case raw := <-downFrames:
			if len(raw) >= 4 && string(raw[:4]) != "AAPI" {
				if bytes.Contains(raw[4:], []byte("OggS")) {
					sawAudio = true
	if a := stripSpeakerLangTag(`<speaker lang="en-US">Hello world!`); a != "Hello world!" {
		t.Fatalf("stripSpeakerLangTag = %q", a)
	}
	if a := stripSpeakerLangTag(`<speaker voice="zahar">Привет`); a != `<speaker voice="zahar">Привет` {
		t.Fatalf("stripSpeakerLangTag touched voice tag: %q", a)
	}
}
				continue
			}
			f := wire.Decode(raw, wire.ServerToClient)
			if f.Kind() == "TtsSpeak" {
				sawSpeak = true
			}
			if sc := f.Server.GetStreamControl(); sc != nil && sc.GetClose() != nil {
				sawClose = true
			}
		case <-deadline:
			t.Fatalf("timed out waiting for external TTS stream (speak=%v audio=%v close=%v)", sawSpeak, sawAudio, sawClose)
		}
	}
	if authHeader != "Bearer secret-tts-token" {
		t.Fatalf("unexpected Authorization header: %q", authHeader)
	}
	if yandexTTSCalls != 0 {
		t.Fatalf("expected 0 Yandex TtsGenerate calls when ExternalTTS succeeds, got %d", yandexTTSCalls)
	}
	if !sawSpeak || !sawAudio {
		t.Fatalf("missing TtsSpeak (%v) or OggS audio (%v)", sawSpeak, sawAudio)
	}
}

func TestExternalTTSFallsBackToYandexOnError(t *testing.T) {
	ttsSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "upstream down", http.StatusBadGateway)
	}))
	defer ttsSrv.Close()

	e := &Engine{
		LLM: completionFunc(func(context.Context, []llm.Message, bool) (string, error) {
			return "Резервный ответ.", nil
		}),
	}
	cfg := DefaultRoutingConfig()
	cfg.DefaultRoute = "llm"
	cfg.Classifier.Enabled = new(false)
	if err := e.SetRouting(cfg); err != nil {
		t.Fatal(err)
	}

	gotYandexTTS := make(chan string, 1)
	n := NewNative(t.Context(), func(_ context.Context, _ websocket.MessageType, b []byte) error {
		f := wire.Decode(b, wire.ClientToServer)
		if g := f.Client.GetEvent().GetTtsGenerate(); g != nil {
			gotYandexTTS <- g.GetText()
		}
		return nil
	}, func(context.Context, websocket.MessageType, []byte) error { return nil }, e)
	n.ExternalTTS = &ExternalTTS{URL: ttsSrv.URL, Timeout: 5 * time.Second, HTTP: ttsSrv.Client()}
	defer n.Close()

	reqMsg := &client.TClientMessage{Message: &client.TClientMessage_Event{Event: &client.TClientMessage_TEvent{
		Header: &header.TEventHeader{MessageId: "ext-tts-fb"},
		Event: &client.TClientMessage_TEvent_TextInput{TextInput: &request.TAliceRequestProto{
			Application: &app.TClientInfoProto{DeviceId: new("dev-ext-fb")},
			Request:     &request.TAliceRequestProto_TRequest{Event: &common.TEvent{Text: new("привет")}},
		}},
	}}}
	if err := n.Client(t.Context(), websocket.MessageBinary, aa(reqMsg)); err != nil {
		t.Fatal(err)
	}
	select {
	case txt := <-gotYandexTTS:
		if txt != "Резервный ответ." {
			t.Fatalf("fallback TTS text = %q", txt)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for Yandex SpeechKit fallback")
	}
}

func TestNativeAudioInputPassedToLLM(t *testing.T) {
	gotAudio := make(chan llm.AudioInput, 1)
	e := &Engine{
		LLM: completionFunc(func(ctx context.Context, _ []llm.Message, _ bool) (string, error) {
			if a, ok := llm.AudioInputFrom(ctx); ok {
				gotAudio <- a
			}
			return "Услышал.", nil
		}),
	}
	cfg := DefaultRoutingConfig()
	cfg.DefaultRoute = "llm"
	cfg.Classifier.Enabled = new(false)
	if err := e.SetRouting(cfg); err != nil {
		t.Fatal(err)
	}

	n := NewNative(t.Context(), func(context.Context, websocket.MessageType, []byte) error { return nil }, func(context.Context, websocket.MessageType, []byte) error { return nil }, e)
	n.AudioInput = true
	defer n.Close()

	voiceIn := &client.TClientMessage{Message: &client.TClientMessage_Event{Event: &client.TClientMessage_TEvent{
		Header: &header.TEventHeader{MessageId: "audio-in-1", StreamId: new(int64(7))},
		Event: &client.TClientMessage_TEvent_VoiceInput{VoiceInput: &request.TAliceRequestProto{
			Application: &app.TClientInfoProto{DeviceId: new("dev-audio")},
			Request:     &request.TAliceRequestProto_TRequest{Event: &common.TEvent{}},
		}},
	}}}
	if err := n.Client(t.Context(), websocket.MessageBinary, aa(voiceIn)); err != nil {
		t.Fatal(err)
	}
	oggChunk := append(binary.BigEndian.AppendUint32(nil, 7), speechFixture(7)...)
	if err := n.Client(t.Context(), websocket.MessageBinary, oggChunk); err != nil {
		t.Fatal(err)
	}
	asrFinal := &server.TServerMessage{Message: &server.TServerMessage_Event{Event: &server.TServerMessage_TEvent{
		Header: &header.TEventHeader{MessageId: newID(), RefMessageId: "audio-in-1"},
		Event: &server.TServerMessage_TEvent_AsrResult{AsrResult: &asr.TAsrResult{
			EndOfUtt:    new(true),
			Recognition: []*asrcommon.TAsrRecognition{{Normalized: new("белки")}},
		}},
	}}}
	if err := n.Server(t.Context(), websocket.MessageBinary, aa(asrFinal)); err != nil {
		t.Fatal(err)
	}

	select {
	case a := <-gotAudio:
		if a.MIMEType != "audio/ogg" || !bytes.HasPrefix(a.Data, []byte("OggS")) {
			t.Fatalf("unexpected audio input: mime=%q len=%d", a.MIMEType, len(a.Data))
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for audio input in LLM context")
	}
	if a := stripSpeakerLangTag(`<speaker lang="en-US">Hello world!`); a != "Hello world!" {
		t.Fatalf("stripSpeakerLangTag = %q", a)
	}
	if a := stripSpeakerLangTag(`<speaker voice="zahar">Привет`); a != `<speaker voice="zahar">Привет` {
		t.Fatalf("stripSpeakerLangTag touched voice tag: %q", a)
	}
}
