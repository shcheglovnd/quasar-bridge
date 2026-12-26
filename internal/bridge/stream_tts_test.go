package bridge

import (
	"context"
	"encoding/binary"
	"strings"
	"testing"
	"time"

	"github.com/coder/websocket"
	app "github.com/skrashevich/quasar-go-genproto/proto/alice/library/client/protos"
	common "github.com/skrashevich/quasar-go-genproto/proto/alice/megamind/protos/common"
	request "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/events/alice_request"
	header "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/events/common/event_header"
	stream "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/events/stream_control"
	tts "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/events/tts_speak"
	client "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/protocol/client"
	server "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/protocol/server"

	"github.com/skrashevich/quasar-bridge/internal/llm"
	"github.com/skrashevich/quasar-bridge/internal/wire"
)

func TestSentenceSplitter(t *testing.T) {
	var s sentenceSplitter
	// Should not split on Russian abbreviations like "г." or "т.е."
	if got := s.Push("В 2006 г. Плутон стал карликовой планетой, т.е. не планетой. "); len(got) != 1 || got[0] != "В 2006 г. Плутон стал карликовой планетой, т.е. не планетой." {
		t.Fatalf("unexpected abbreviation split: %#v", got)
	}
	if got := s.Push("Сейчас в системе восемь планет."); len(got) != 0 {
		t.Fatalf("should hold final sentence without trailing space: %#v", got)
	}
	if rem := s.Remaining(); rem != "Сейчас в системе восемь планет." {
		t.Fatalf("Remaining = %q", rem)
	}

	// Markup reply is held completely for non-streaming validation.
	var m sentenceSplitter
	if got := m.Push("<speaker voice=\"zahar\">Первое предложение. Второе предложение. "); len(got) != 0 {
		t.Fatalf("markup reply should be held, got %#v", got)
	}
}

func TestNativeStreamingTTSSynthesizesFirstSentenceBeforeLLMFinishes(t *testing.T) {
	releaseSecond := make(chan struct{})
	e := &Engine{
		LLM: completionFunc(func(ctx context.Context, _ []llm.Message, _ bool) (string, error) {
			sink := llm.StreamSinkFrom(ctx)
			if sink == nil {
				t.Error("expected stream sink in LLM context")
				return "Нет потока.", nil
			}
			first := "В Солнечной системе ровно восемь больших планет. "
			second := "Плутон считается карликовой планетой."
			sink(first)
			// Block until test verifies first sentence TTS has ALREADY started!
			select {
			case <-releaseSecond:
			case <-ctx.Done():
				return "", ctx.Err()
			}
			sink(second)
			return first + second, nil
		}),
	}
	cfg := DefaultRoutingConfig()
	cfg.DefaultRoute = "llm"
	cfg.Classifier.Enabled = new(false)
	if err := e.SetRouting(cfg); err != nil {
		t.Fatal(err)
	}

	ttsReqs := make(chan struct {
		id   string
		text string
	}, 4)
	downFrames := make(chan []byte, 64)

	n := NewNative(t.Context(), func(_ context.Context, _ websocket.MessageType, b []byte) error {
		f := wire.Decode(b, wire.ClientToServer)
		if g := f.Client.GetEvent().GetTtsGenerate(); g != nil {
			ttsReqs <- struct {
				id   string
				text string
			}{id: f.Client.GetEvent().GetHeader().GetMessageId(), text: g.GetText()}
		}
		return nil
	}, func(_ context.Context, _ websocket.MessageType, b []byte) error {
		downFrames <- append([]byte{}, b...)
		return nil
	}, e)
	defer n.Close()

	reqMsg := &client.TClientMessage{Message: &client.TClientMessage_Event{Event: &client.TClientMessage_TEvent{
		Header: &header.TEventHeader{MessageId: "stream-req-1"},
		Event: &client.TClientMessage_TEvent_TextInput{TextInput: &request.TAliceRequestProto{
			Application: &app.TClientInfoProto{DeviceId: new("dev-stream")},
			Request:     &request.TAliceRequestProto_TRequest{Event: &common.TEvent{Text: new("сколько планет")}},
		}},
	}}}
	if err := n.Client(t.Context(), websocket.MessageBinary, aa(reqMsg)); err != nil {
		t.Fatal(err)
	}

	// Sentence 1 TtsGenerate MUST arrive while LLM is still blocked on releaseSecond!
	var firstTTS struct {
		id   string
		text string
	}
	select {
	case firstTTS = <-ttsReqs:
	case <-time.After(2 * time.Second):
		t.Fatal("first sentence TtsGenerate did not fire before LLM finished")
	}
	if !strings.Contains(firstTTS.text, "восемь больших планет") {
		t.Fatalf("unexpected first TTS text: %q", firstTTS.text)
	}

	// Feed simulated SpeechKit Opus segment 1 (stream 101) and close it -> must NOT close speaker stream!
	feedOpusSegment := func(ttsID string, streamID uint32) {
		t.Helper()
		speak := &server.TServerMessage{Message: &server.TServerMessage_Event{Event: &server.TServerMessage_TEvent{
			Header: &header.TEventHeader{MessageId: newID(), RefMessageId: ttsID, StreamId: new(int64(streamID))},
			Event:  &server.TServerMessage_TEvent_TtsSpeak{TtsSpeak: &tts.TTtsSpeak{Format: "audio/opus"}},
		}}}
		if err := n.Server(t.Context(), websocket.MessageBinary, aa(speak)); err != nil {
			t.Fatal(err)
		}
		audio := append(binary.BigEndian.AppendUint32(nil, streamID), speechFixture(streamID)...)
		if err := n.Server(t.Context(), websocket.MessageBinary, audio); err != nil {
			t.Fatal(err)
		}
		closeMsg := &server.TServerMessage{Message: &server.TServerMessage_StreamControl{StreamControl: &stream.TStreamControl{
			MessageId: ttsID,
			StreamId:  int64(streamID),
			Action:    &stream.TStreamControl_Close{Close: &stream.TStreamControl_TActionClose{Reason: stream.TStreamControl_TActionClose_OK}},
		}}}
		if err := n.Server(t.Context(), websocket.MessageBinary, aa(closeMsg)); err != nil {
			t.Fatal(err)
		}
	}
	feedOpusSegment(firstTTS.id, 101)

	// Now unblock LLM so sentence 2 finishes!
	close(releaseSecond)

	var secondTTS struct {
		id   string
		text string
	}
	select {
	case secondTTS = <-ttsReqs:
	case <-time.After(2 * time.Second):
		t.Fatal("second sentence TtsGenerate did not fire")
	}
	if !strings.Contains(secondTTS.text, "Плутон") {
		t.Fatalf("unexpected second TTS text: %q", secondTTS.text)
	}
	feedOpusSegment(secondTTS.id, 102)

	// Verify speaker received exactly ONE TtsSpeak (stream 101) and ONE final StreamControl.Close on stream 101.
	ttsSpeakCount := 0
	finalCloseStream := int64(-1)
	sawIsLast := false
	deadline := time.After(2 * time.Second)
	for finalCloseStream == -1 {
		select {
		case raw := <-downFrames:
			if len(raw) < 4 || string(raw[:4]) != "AAPI" {
				continue
			}
			f := wire.Decode(raw, wire.ServerToClient)
			if f.Kind() == "TtsSpeak" {
				ttsSpeakCount++
			}
			if d := f.Server.GetEvent().GetDeferredAliceResponse(); d != nil && d.GetIsLast() {
				sawIsLast = true
			}
			if sc := f.Server.GetStreamControl(); sc != nil && sc.GetClose() != nil {
				finalCloseStream = sc.GetStreamId()
			}
		case <-deadline:
			t.Fatalf("timed out waiting for final StreamControl.Close (ttsSpeakCount=%d, sawIsLast=%v)", ttsSpeakCount, sawIsLast)
		}
	}
	if ttsSpeakCount != 1 {
		t.Fatalf("TtsSpeak count = %d, want 1 continuous stream", ttsSpeakCount)
	}
	if !sawIsLast {
		t.Fatal("missing final DeferredAliceResponse(IsLast=true)")
	}
	if finalCloseStream != 101 {
		t.Fatalf("final close stream = %d, want 101 (chained onto first stream)", finalCloseStream)
	}
}
