package bridge

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/coder/websocket"
	app "github.com/skrashevich/quasar-go-genproto/proto/alice/library/client/protos"
	common "github.com/skrashevich/quasar-go-genproto/proto/alice/megamind/protos/common"
	guest "github.com/skrashevich/quasar-go-genproto/proto/alice/megamind/protos/guest"
	enrollment "github.com/skrashevich/quasar-go-genproto/proto/alice/megamind/protos/guest/enrollment_headers"
	device "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/common/device_state"
	directive "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/directives"
	request "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/events/alice_request"
	response "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/events/alice_response"
	asr "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/events/asr_result"
	asrcommon "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/events/asr_result/common"
	header "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/events/common/event_header"
	client "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/protocol/client"
	server "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/protocol/server"
	deferred "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/streaming"
	reminders "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/data/scenario/reminders"
	timer "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/data/scenario/timer"
	"google.golang.org/protobuf/types/known/structpb"

	"github.com/skrashevich/quasar-bridge/internal/dialogue"
	"github.com/skrashevich/quasar-bridge/internal/llm"
	"github.com/skrashevich/quasar-bridge/internal/reply"
	"github.com/skrashevich/quasar-bridge/internal/sound"
	"github.com/skrashevich/quasar-bridge/internal/wire"
)

func TestAliceCloudTurnPreservedAndVisibleToNextLLM(t *testing.T) {
	var seen [][]llm.Message
	e := &Engine{
		LLM: completionFunc(func(_ context.Context, m []llm.Message, structured bool) (string, error) {
			if structured {
				return `{"route":"llm"}`, nil
			}
			cp := make([]llm.Message, len(m))
			copy(cp, m)
			seen = append(seen, cp)
			return "Я помню про оба таймера.", nil
		}),
	}
	cfg := DefaultRoutingConfig()
	cfg.DefaultRoute = "llm"
	cfg.Classifier.Enabled = new(false)
	if err := e.SetRouting(cfg); err != nil {
		t.Fatal(err)
	}

	ctx := dialogue.WithSpeaker(t.Context(), "kitchen")

	// Turn 1: Gemini turn.
	res, err := e.Resolve(ctx, "Сколько варить яйца всмятку?")
	if err != nil || res.Route != "llm" {
		t.Fatalf("turn 1 = %+v, err = %v", res, err)
	}

	// Turn 2: Native Alice turn via rule (timer), simulated end-to-end through Native.
	up := make(chan []byte, 8)
	n := NewNative(t.Context(), func(_ context.Context, _ websocket.MessageType, b []byte) error {
		up <- append([]byte{}, b...)
		return nil
	}, func(context.Context, websocket.MessageType, []byte) error { return nil }, e)
	defer n.Close()

	msgID := "timer-turn-1"
	input := &client.TClientMessage{Message: &client.TClientMessage_Event{Event: &client.TClientMessage_TEvent{
		Header: &header.TEventHeader{MessageId: msgID},
		Event: &client.TClientMessage_TEvent_TextInput{TextInput: &request.TAliceRequestProto{
			Application: &app.TClientInfoProto{DeviceId: new("dev-kitchen")},
			Request: &request.TAliceRequestProto_TRequest{
				Event: &common.TEvent{Text: new("поставь таймер на 1 минуту на яйца")},
			},
		}},
	}}}
	if err := n.Client(t.Context(), websocket.MessageBinary, aa(input)); err != nil {
		t.Fatal(err)
	}
	select {
	case b := <-up:
		if k := wire.Decode(b, wire.ClientToServer).Kind(); k != "TextInput" {
			t.Fatalf("expected TextInput upstream for yandex route, got %s", k)
		}
	case <-time.After(time.Second):
		t.Fatal("timed out waiting for yandex route")
	}

	// Alice replies via streaming AliceResponse (with timer directive) + DeferredAliceResponse.
	initial := &server.TServerMessage{Message: &server.TServerMessage_Event{Event: &server.TServerMessage_TEvent{
		Header: &header.TEventHeader{MessageId: newID(), RefMessageId: msgID},
		Event: &server.TServerMessage_TEvent_AliceResponse{AliceResponse: &response.TAliceResponseProto{
			Response: &response.TAliceResponseProto_TResponse{
				IsStreaming: true,
				Directives: []*directive.TDirective{
					{Type: "client_action", Name: "timer_set_directive"},
					{Type: "client_action", Name: "tts_play_placeholder"},
				},
			},
		}},
	}}}
	if err := n.Server(t.Context(), websocket.MessageBinary, aa(initial)); err != nil {
		t.Fatal(err)
	}
	part1 := &server.TServerMessage{Message: &server.TServerMessage_Event{Event: &server.TServerMessage_TEvent{
		Header: &header.TEventHeader{MessageId: newID(), RefMessageId: msgID},
		Event: &server.TServerMessage_TEvent_DeferredAliceResponse{DeferredAliceResponse: &deferred.TDeferedAliceResponseProto{
			IsLast: false,
			TDeferredResponse: &deferred.TDeferedAliceResponseProto_BaseResponse{
				BaseResponse: &deferred.TDeferedAliceResponseProto_TBaseResponse{Text: new("Поставила таймер ")},
			},
		}},
	}}}
	if err := n.Server(t.Context(), websocket.MessageBinary, aa(part1)); err != nil {
		t.Fatal(err)
	}
	part2 := &server.TServerMessage{Message: &server.TServerMessage_Event{Event: &server.TServerMessage_TEvent{
		Header: &header.TEventHeader{MessageId: newID(), RefMessageId: msgID},
		Event: &server.TServerMessage_TEvent_DeferredAliceResponse{DeferredAliceResponse: &deferred.TDeferedAliceResponseProto{
			IsLast: true,
			TDeferredResponse: &deferred.TDeferedAliceResponseProto_BaseResponse{
				BaseResponse: &deferred.TDeferedAliceResponseProto_TBaseResponse{Text: new("на одну минуту.")},
			},
		}},
	}}}
	if err := n.Server(t.Context(), websocket.MessageBinary, aa(part2)); err != nil {
		t.Fatal(err)
	}

	// Turn 3: Follow-up on the same speaker must NOT get locked to yandex, and
	// Gemini must receive Alice's recorded turn in dialogue history.
	devCtx := dialogue.WithSpeaker(t.Context(), "device:dev-kitchen")
	decision := e.Decide(devCtx, "а зачем?")
	if decision.Route != "llm" {
		t.Fatalf("followup after yandex turn routed to %+v, want llm", decision)
	}
	res3, err := e.ResolveDecision(devCtx, "а зачем?", decision)
	if err != nil || res3.Route != "llm" {
		t.Fatalf("turn 3 = %+v, err = %v", res3, err)
	}
	if len(seen) < 2 {
		t.Fatalf("expected 2 LLM calls, got %d", len(seen))
	}
	last := seen[len(seen)-1]
	foundUser := false
	foundAlice := false
	for _, msg := range last {
		if msg.Role == "user" && msg.Content == "поставь таймер на 1 минуту на яйца" {
			foundUser = true
		}
		if msg.Role == "assistant" && strings.Contains(msg.Content, "[Алиса]: Поставила таймер на одну минуту.") && strings.Contains(msg.Content, "timer_set_directive") {
			foundAlice = true
		}
	}
	if !foundUser || !foundAlice {
		t.Fatalf("Gemini missed Alice turn in history: %+v", last)
	}
}

func TestGeminiTurnPreservedAcrossYandexTurn(t *testing.T) {
	var seen [][]llm.Message
	e := &Engine{
		LLM: completionFunc(func(_ context.Context, m []llm.Message, _ bool) (string, error) {
			cp := make([]llm.Message, len(m))
			copy(cp, m)
			seen = append(seen, cp)
			return "Ответ Gemini.", nil
		}),
	}
	cfg := DefaultRoutingConfig()
	cfg.DefaultRoute = "llm"
	cfg.Classifier.Enabled = new(false)
	if err := e.SetRouting(cfg); err != nil {
		t.Fatal(err)
	}
	ctx := dialogue.WithSpeaker(t.Context(), "living-room")

	if _, err := e.Resolve(ctx, "Расскажи про группу Radiohead"); err != nil {
		t.Fatal(err)
	}
	prepared := e.Prepare(ctx)
	if res, err := e.Resolve(prepared, "какая погода сегодня"); err != nil || res.Route != "yandex" {
		t.Fatalf("yandex turn = %+v, err = %v", res, err)
	}
	e.RecordCloudTurn(prepared, "какая погода сегодня", "[Алиса]: Сейчас плюс двадцать два.")

	if _, err := e.Resolve(ctx, "Какой у них лучший альбом?"); err != nil {
		t.Fatal(err)
	}
	if len(seen) != 2 {
		t.Fatalf("LLM calls = %d, want 2", len(seen))
	}
	msgs := seen[1]
	// Expect: system, turn1 user, turn1 assistant, turn2 user (alice), turn2 assistant (alice), turn3 user.
	if len(msgs) != 6 {
		t.Fatalf("expected 6 messages (system + 2 turns + new user), got %d: %+v", len(msgs), msgs)
	}
	if msgs[1].Content != "Расскажи про группу Radiohead" || msgs[3].Content != "какая погода сегодня" || !strings.Contains(msgs[4].Content, "плюс двадцать два") {
		t.Fatalf("unexpected history order: %+v", msgs)
	}
}

func TestSpeakerContextFormattingAndInjection(t *testing.T) {
	rawTrack, err := structpb.NewStruct(map[string]any{
		"title":   "Paranoid Android",
		"artists": []any{map[string]any{"name": "Radiohead"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	playing := device.TDeviceState_TAudioPlayer_Playing
	state := &device.TDeviceState{
		DeviceId:      new("SECRET-DEVICE-ID-123"),
		SoundLevel:    new(uint32(5)),
		SoundMaxLevel: new(uint32(10)),
		DNDEnabled:    new(true),
		AudioPlayer: &device.TDeviceState_TAudioPlayer{
			PlayerState: &playing,
			OffsetMs:    new(int32(75000)),
			CurrentlyPlaying: &device.TDeviceState_TAudioPlayer_TCurrentlyPlaying{
				StreamId: new("secret-stream-hash"),
				Title:    new("Bohemian Rhapsody"),
				SubTitle: new("Queen"),
			},
		},
		Bluetooth: &device.TDeviceState_TBluetooth{
			CurrentConnections: []*device.TDeviceState_TBluetooth_TConnection{{Name: new("iPhone")}},
			CurrentlyPlaying:   &device.TDeviceState_TBluetooth_TCurrentlyPlaying{RawTrackInfo: rawTrack},
		},
		Timers: &device.TDeviceState_TTimers{
			ActiveTimers: []*device.TDeviceState_TTimers_TTimer{
				{
					Duration:         new(uint32(60)),
					Remaining:        new(uint32(42)),
					TimerDescription: &timer.TTimerDescription{Title: "яйца"},
				},
				{
					Duration:  new(uint32(120)),
					Remaining: new(uint32(95)),
					Paused:    new(true),
				},
			},
		},
		AlarmState: &device.TDeviceState_TAlarmState{
			ICalendar: new("BEGIN:VCALENDAR\nBEGIN:VEVENT\nDTSTART:20261220T073000\nSUMMARY:Подъём\nEND:VEVENT\nEND:VCALENDAR"),
		},
		DeviceReminders: &reminders.TDeviceRemindersState{
			List: []*reminders.TDeviceRemindersState_TItem{
				{Text: "выключить чайник", Epoch: "1797732000", TimeZone: "UTC"},
			},
		},
	}

	summary := formatDeviceStateContext(state)
	for _, want := range []string{
		"«Bohemian Rhapsody» — Queen",
		"позиция 1:15",
		"подключено iPhone",
		"«Paranoid Android» — Radiohead",
		"«яйца», на 1 мин, осталось 42 сек",
		"на 2 мин, на паузе, осталось 1 мин 35 сек",
		"07:30 («Подъём»)",
		"«выключить чайник»",
		"громкость 5/10",
		"не беспокоить вкл",
	} {
		if !strings.Contains(summary, want) {
			t.Errorf("summary missing %q:\n%s", want, summary)
		}
	}
	for _, forbidden := range []string{"SECRET-DEVICE-ID-123", "secret-stream-hash"} {
		if strings.Contains(summary, forbidden) {
			t.Errorf("summary leaked %q:\n%s", forbidden, summary)
		}
	}

	// Verify Native injects the compact context into Engine's system prompt without polluting dialogue.
	var gotSystem string
	done := make(chan struct{}, 1)
	e := &Engine{
		LLM: completionFunc(func(_ context.Context, m []llm.Message, _ bool) (string, error) {
			gotSystem = m[0].Content
			select {
			case done <- struct{}{}:
			default:
			}
			return "Сейчас играет Queen.", nil
		}),
	}
	cfg := DefaultRoutingConfig()
	cfg.DefaultRoute = "llm"
	cfg.Classifier.Enabled = new(false)
	if err := e.SetRouting(cfg); err != nil {
		t.Fatal(err)
	}

	n := NewNative(t.Context(), func(context.Context, websocket.MessageType, []byte) error { return nil }, func(context.Context, websocket.MessageType, []byte) error { return nil }, e)
	defer n.Close()

	reqMsg := &client.TClientMessage{Message: &client.TClientMessage_Event{Event: &client.TClientMessage_TEvent{
		Header: &header.TEventHeader{MessageId: newID()},
		Event: &client.TClientMessage_TEvent_TextInput{TextInput: &request.TAliceRequestProto{
			Application: &app.TClientInfoProto{DeviceId: new("dev-state-test")},
			Request: &request.TAliceRequestProto_TRequest{
				DeviceStateType: &request.TAliceRequestProto_TRequest_DeviceState{DeviceState: state},
				Event:           &common.TEvent{Text: new("расскажи про эту группу")},
			},
		}},
	}}}
	if err := n.Client(t.Context(), websocket.MessageBinary, aa(reqMsg)); err != nil {
		t.Fatal(err)
	}
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("timed out waiting for LLM call")
	}
	if !strings.Contains(gotSystem, "Текущее состояние колонки") || !strings.Contains(gotSystem, "Bohemian Rhapsody") || !strings.Contains(gotSystem, "«яйца»") {
		t.Fatalf("system prompt missing speaker context:\n%s", gotSystem)
	}
}

func TestMatchedUserDecodingAndInjection(t *testing.T) {
	if !dialogue.IsReset("давай начнём новый разговор") || !dialogue.IsReset("Давай сбрось контекст") {
		t.Fatal("IsReset failed to match 'давай ...' reset phrasing")
	}

	statusMatch := guest.TGuestOptions_Match
	confHigh := guest.TGuestOptions_High
	muReq := &request.TAliceRequestProto{
		Request: &request.TAliceRequestProto_TRequest{
			AdditionalOptions: &request.TAliceRequestProto_TRequest_TAdditionalOptions{
				GuestUserOptions: &guest.TGuestOptions{
					OAuthToken:      new("SUPER-SECRET-OAUTH-TOKEN"),
					YandexUID:       new("99999999"),
					PersId:          new("PersId-owner-42"),
					Status:          &statusMatch,
					MatchConfidence: &confHigh,
					RefMessageId:    new("voice-msg-1"),
					EnrollmentHeaders: &enrollment.TEnrollmentHeaders{
						Headers: []*enrollment.TEnrollmentHeader{
							{PersonId: "PersId-owner-42", UserType: enrollment.EUserType_OWNER},
						},
					},
				},
			},
			Event: &common.TEvent{
				BiometryClassification: &common.TBiometryClassification{
					Simple: []*common.TBiometryClassification_TClassificationSimple{
						{Tag: new("gender"), ClassName: new("male")},
						{Tag: new("children"), ClassName: new("adult")},
					},
				},
			},
		},
	}

	info := decodeMatchedUser(muReq)
	summary := info.Summary()
	for _, want := range []string{"OWNER (Match)", "pers_id=PersId-owner-42", "уверенность High", "gender:male", "children:adult"} {
		if !strings.Contains(summary, want) {
			t.Errorf("summary missing %q: %s", want, summary)
		}
	}
	for _, secret := range []string{"SUPER-SECRET-OAUTH-TOKEN", "99999999"} {
		if strings.Contains(summary, secret) {
			t.Errorf("summary leaked secret %q: %s", secret, summary)
		}
	}

	// End-to-end: VoiceInput -> MatchedUser -> AsrResult(EndOfUtt) injects voice match into LLM system prompt.
	var gotSystem string
	done := make(chan struct{}, 1)
	e := &Engine{
		LLM: completionFunc(func(_ context.Context, m []llm.Message, _ bool) (string, error) {
			gotSystem = m[0].Content
			select {
			case done <- struct{}{}:
			default:
			}
			return "Привет!", nil
		}),
	}
	cfg := DefaultRoutingConfig()
	cfg.DefaultRoute = "llm"
	cfg.Classifier.Enabled = new(false)
	if err := e.SetRouting(cfg); err != nil {
		t.Fatal(err)
	}

	n := NewNative(t.Context(), func(context.Context, websocket.MessageType, []byte) error { return nil }, func(context.Context, websocket.MessageType, []byte) error { return nil }, e)
	defer n.Close()

	voiceIn := &client.TClientMessage{Message: &client.TClientMessage_Event{Event: &client.TClientMessage_TEvent{
		Header: &header.TEventHeader{MessageId: "voice-msg-1"},
		Event: &client.TClientMessage_TEvent_VoiceInput{VoiceInput: &request.TAliceRequestProto{
			Application: &app.TClientInfoProto{DeviceId: new("dev-bio")},
			Request:     &request.TAliceRequestProto_TRequest{Event: &common.TEvent{}},
		}},
	}}}
	if err := n.Client(t.Context(), websocket.MessageBinary, aa(voiceIn)); err != nil {
		t.Fatal(err)
	}

	muFrame := &client.TClientMessage{Message: &client.TClientMessage_Event{Event: &client.TClientMessage_TEvent{
		Header: &header.TEventHeader{MessageId: newID(), RefMessageId: "voice-msg-1"},
		Event:  &client.TClientMessage_TEvent_MatchedUser{MatchedUser: muReq},
	}}}
	if err := n.Client(t.Context(), websocket.MessageBinary, aa(muFrame)); err != nil {
		t.Fatal(err)
	}

	asrFinal := &server.TServerMessage{Message: &server.TServerMessage_Event{Event: &server.TServerMessage_TEvent{
		Header: &header.TEventHeader{MessageId: newID(), RefMessageId: "voice-msg-1"},
		Event: &server.TServerMessage_TEvent_AsrResult{AsrResult: &asr.TAsrResult{
			EndOfUtt:    new(true),
			Recognition: []*asrcommon.TAsrRecognition{{Normalized: new("кто сейчас говорит")}},
		}},
	}}}
	if err := n.Server(t.Context(), websocket.MessageBinary, aa(asrFinal)); err != nil {
		t.Fatal(err)
	}

	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("timed out waiting for LLM call")
	}
	if !strings.Contains(gotSystem, "Говорящий (голос): OWNER (Match); pers_id=PersId-owner-42") {
		t.Fatalf("system prompt missing MatchedUser info:\n%s", gotSystem)
	}
}

func TestVoiceEnrollmentHoldsYandexRouting(t *testing.T) {
	llmCalls := 0
	e := &Engine{
		LLM: completionFunc(func(context.Context, []llm.Message, bool) (string, error) {
			llmCalls++
			return "Ответ Gemini.", nil
		}),
	}
	cfg := DefaultRoutingConfig()
	cfg.DefaultRoute = "llm"
	cfg.Classifier.Enabled = new(false)
	if err := e.SetRouting(cfg); err != nil {
		t.Fatal(err)
	}

	ctx := dialogue.WithSpeaker(t.Context(), "enroll-speaker")

	// Trigger phrase routes to Yandex and starts the passthrough window.
	d1 := e.Decide(ctx, "Меня зовут Коля")
	if d1.Route != "yandex" || d1.Source != "voice_enrollment" {
		t.Fatalf("enrollment trigger = %+v, want yandex/voice_enrollment", d1)
	}
	if res, err := e.ResolveDecision(ctx, "Меня зовут Коля", d1); err != nil || res.Route != "yandex" {
		t.Fatalf("resolve trigger = %+v, err = %v", res, err)
	}

	// Arbitrary follow-up phrases during voice enrollment stay on Yandex (not Gemini).
	for _, phrase := range []string{"Алиса, что ты умеешь", "Алиса, расскажи сказку", "Да, правильно"} {
		d := e.Decide(ctx, phrase)
		if d.Route != "yandex" || d.Source != "voice_enrollment" {
			t.Fatalf("enrollment phrase %q = %+v, want yandex/voice_enrollment", phrase, d)
		}
	}
	if llmCalls != 0 {
		t.Fatalf("expected 0 LLM calls during enrollment, got %d", llmCalls)
	}

	// Explicit reset exits the enrollment window immediately and resumes Gemini.
	if res, err := e.Resolve(ctx, "давай начнём новый разговор"); err != nil || res.Route != "llm" {
		t.Fatalf("reset during enrollment = %+v, err = %v", res, err)
	}
	if d := e.Decide(ctx, "кто написал Войну и мир"); d.Route != "llm" {
		t.Fatalf("after reset route = %+v, want llm", d)
	}
}

func TestMatchedUserPeakMergeAndOwnerDialogueIsolation(t *testing.T) {
	// Peak merge keeps High match even if trailing silence drops to Low or NoMatch.
	m := mergeMatchedUser(
		matchedUserInfo{Status: "Match", PersID: "PersId-owner-1", Confidence: "High", ConfidenceLevel10: 9, Traits: []string{"gender:male"}},
		matchedUserInfo{Status: "Match", PersID: "PersId-owner-1", Confidence: "Low", ConfidenceLevel10: 4, Traits: []string{"gender:male"}},
	)
	if m.Confidence != "High" || m.ConfidenceLevel10 != 9 {
		t.Fatalf("peak merge downgraded confidence: %+v", m)
	}
	m2 := mergeMatchedUser(m, matchedUserInfo{Status: "NoMatch", Traits: []string{"gender:male"}})
	if m2.Status != "Match" || m2.PersID != "PersId-owner-1" || m2.Confidence != "High" {
		t.Fatalf("trailing NoMatch erased verified Match: %+v", m2)
	}

	// Private owner MCP turn stays visible to owner but is hidden from unmatched/other speakers.
	var seen [][]llm.Message
	e := &Engine{
		LLM: completionFunc(func(ctx context.Context, msgs []llm.Message, _ bool) (string, error) {
			cp := make([]llm.Message, len(msgs))
			copy(cp, msgs)
			seen = append(seen, cp)
			if len(seen) == 1 {
				reply.MarkVoiceRestrictedUsed(ctx)
				return "Секретная заметка из Обсидиана.", nil
			}
			return "Обычный ответ.", nil
		}),
	}
	cfg := DefaultRoutingConfig()
	cfg.DefaultRoute = "llm"
	cfg.Classifier.Enabled = new(false)
	if err := e.SetRouting(cfg); err != nil {
		t.Fatal(err)
	}

	baseCtx := dialogue.WithSpeaker(t.Context(), "living-room")
	ownerCtx := reply.WithVoiceIdentity(baseCtx, reply.VoiceIdentity{PersID: "PersId-owner-1", Confidence: "High", Matched: true})

	// Turn 1 (owner uses voice-restricted MCP).
	if _, err := e.Resolve(ownerCtx, "что в моих заметках"); err != nil {
		t.Fatal(err)
	}
	// Turn 2 (owner speaks again -> sees Turn 1).
	if _, err := e.Resolve(ownerCtx, "подробнее"); err != nil {
		t.Fatal(err)
	}
	if len(seen[1]) != 4 || !strings.Contains(seen[1][2].Content, "Секретная заметка") {
		t.Fatalf("owner lost own MCP turn: %+v", seen[1])
	}
	// Turn 3 (guest / unmatched voice speaks -> Turn 1 is filtered out!).
	if _, err := e.Resolve(baseCtx, "повтори, что ты только что сказал"); err != nil {
		t.Fatal(err)
	}
	for _, msg := range seen[2] {
		if strings.Contains(msg.Content, "Секретная заметка") {
			t.Fatalf("guest saw owner-only MCP turn in dialogue history: %+v", seen[2])
		}
	}
}

func TestBareNavigationRespectsPlaybackDuringLLMDialogue(t *testing.T) {
	e := &Engine{
		LLM: completionFunc(func(context.Context, []llm.Message, bool) (string, error) {
			return "Первый ингредиент: творог. Скажи «следующий».", nil
		}),
	}
	cfg := DefaultRoutingConfig()
	cfg.DefaultRoute = "llm"
	cfg.Classifier.Enabled = new(false)
	cfg.Rules = append(cfg.Rules, RoutingRule{
		Name:  "yandex_controls",
		Route: "yandex",
		Match: RoutingMatch{Regex: `(?i)^\s*(?:следующ(?:ий|ая|ую)|дальше|назад)\s*$`},
	})
	if err := e.SetRouting(cfg); err != nil {
		t.Fatal(err)
	}

	ctx := dialogue.WithSpeaker(t.Context(), "kitchen-recipe")
	if _, err := e.Resolve(ctx, "Диктуй рецепт вафель по одному ингредиенту"); err != nil {
		t.Fatal(err)
	}

	// When music is paused/idle, bare "Следующий" / "Дальше" stays in Gemini dialogue.
	pausedCtx := sound.WithPlaybackState(ctx, sound.PlaybackState{Present: true, PlayerState: "Paused"})
	for _, phrase := range []string{"Следующий", "Дальше", "Назад"} {
		if d := e.Decide(pausedCtx, phrase); d.Route != "llm" || d.Source != "dialogue" {
			t.Fatalf("paused %q -> %+v, want llm/dialogue", phrase, d)
		}
	}

	// When music IS actively Playing, bare "Следующий" / "Дальше" goes to Yandex Music.
	playingCtx := sound.WithPlaybackState(ctx, sound.PlaybackState{Present: true, PlayerState: "Playing"})
	for _, phrase := range []string{"Следующий", "Дальше", "Назад"} {
		if d := e.Decide(playingCtx, phrase); d.Route != "yandex" {
			t.Fatalf("playing %q -> %+v, want yandex", phrase, d)
		}
	}
}
