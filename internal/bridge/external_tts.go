package bridge

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"strings"
	"sync/atomic"
	"time"

	"github.com/coder/websocket"
	header "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/events/common/event_header"
	stream "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/events/stream_control"
	ttsspeak "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/events/tts_speak"
	server "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/protocol/server"

	"github.com/skrashevich/quasar-bridge/internal/wire"
)

// ExternalTTSConfig configures an optional streaming Ogg/Opus TTS HTTP service
// (for example, a LAN Gemini TTS -> Ogg/Opus encoder).
type ExternalTTSConfig struct {
	Enabled        bool   `json:"enabled"`
	URL            string `json:"url,omitempty"`
	BearerTokenEnv string `json:"bearer_token_env,omitempty"`
	Model          string `json:"model,omitempty"`
	Voice          string `json:"voice,omitempty"`
	TimeoutMS      int    `json:"timeout_ms,omitempty"`
}

func (c ExternalTTSConfig) Validate() error {
	if !c.Enabled {
		return nil
	}
	u, err := url.Parse(strings.TrimSpace(c.URL))
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Hostname() == "" || u.User != nil || u.Fragment != "" {
		return errors.New("external_tts.url must be a valid HTTP or HTTPS URL")
	}
	if c.BearerTokenEnv != "" {
		if strings.TrimSpace(os.Getenv(c.BearerTokenEnv)) == "" {
			return errors.New("external_tts.bearer_token_env is not set")
		}
	}
	if c.TimeoutMS != 0 && (c.TimeoutMS < 1000 || c.TimeoutMS > 60000) {
		return errors.New("external_tts.timeout_ms must be between 1000 and 60000")
	}
	return nil
}

type ExternalTTS struct {
	URL         string
	BearerToken string
	Model       string
	Voice       string
	Timeout     time.Duration
	HTTP        *http.Client
	streamSeq   atomic.Uint32
}

func NewExternalTTS(cfg ExternalTTSConfig) *ExternalTTS {
	if !cfg.Enabled {
		return nil
	}
	timeout := time.Duration(cfg.TimeoutMS) * time.Millisecond
	if timeout <= 0 {
		timeout = 25 * time.Second
	}
	token := ""
	if cfg.BearerTokenEnv != "" {
		token = strings.TrimSpace(os.Getenv(cfg.BearerTokenEnv))
	}
	ext := &ExternalTTS{
		URL:         strings.TrimSpace(cfg.URL),
		BearerToken: token,
		Model:       strings.TrimSpace(cfg.Model),
		Voice:       strings.TrimSpace(cfg.Voice),
		Timeout:     timeout,
		HTTP:        &http.Client{},
	}
	ext.streamSeq.Store(50000)
	return ext
}

var speakerLangOnlyTag = regexp.MustCompile(`(?i)<speaker\s+lang\s*=\s*(?:"[^"]+"|'[^']+')\s*/?>`)

func stripSpeakerLangTag(text string) string {
	if !strings.Contains(text, "<speaker") {
		return text
	}
	return strings.TrimSpace(speakerLangOnlyTag.ReplaceAllString(text, ""))
}

func (e *ExternalTTS) nextStreamID() uint32 {
	return e.streamSeq.Add(1)
}

func (n *Native) synthesizeExternal(p *nativeRequest, ttsID, text string) {
	ext := n.ExternalTTS
	ctx, cancel := context.WithTimeout(p.ctx, ext.Timeout)
	defer cancel()

	t0 := time.Now()
	fallback := func(reason string, err error) {
		if p.ctx.Err() != nil {
			return
		}
		slog.Warn("external_tts_fallback", "request", requestTag(p.id), "reason", reason, "error", err)
		if ferr := n.synthesizeYandex(p, ttsID, text); ferr != nil {
			slog.Warn("external_tts_fallback_failed", "request", requestTag(p.id), "error", ferr)
			p.cancel()
		}
	}

	reqBody, err := json.Marshal(struct {
		Text  string `json:"text"`
		Model string `json:"model,omitempty"`
		Voice string `json:"voice,omitempty"`
	}{Text: text, Model: ext.Model, Voice: ext.Voice})
	if err != nil {
		fallback("marshal", err)
		return
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, ext.URL, bytes.NewReader(reqBody))
	if err != nil {
		fallback("request", err)
		return
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if ext.BearerToken != "" {
		httpReq.Header.Set("Authorization", "Bearer "+ext.BearerToken)
	}
	hc := ext.HTTP
	if hc == nil {
		hc = http.DefaultClient
	}
	resp, err := hc.Do(httpReq)
	if err != nil {
		fallback("transport", err)
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		fallback("status", fmt.Errorf("HTTP %d", resp.StatusCode))
		return
	}

	buf := make([]byte, 4096)
	var first []byte
	for len(first) == 0 {
		nr, rerr := resp.Body.Read(buf)
		if nr > 0 {
			first = append([]byte{}, buf[:nr]...)
			break
		}
		if rerr != nil {
			fallback("empty", rerr)
			return
		}
	}
	if !bytes.HasPrefix(first, []byte("OggS")) {
		fallback("format", errors.New("external TTS did not return Ogg/Opus"))
		return
	}

	streamID := ext.nextStreamID()
	speakMsg := &server.TServerMessage{Message: &server.TServerMessage_Event{Event: &server.TServerMessage_TEvent{
		Header: &header.TEventHeader{MessageId: newID(), RefMessageId: ttsID, StreamId: new(int64(streamID))},
		Event:  &server.TServerMessage_TEvent_TtsSpeak{TtsSpeak: &ttsspeak.TTtsSpeak{Format: "audio/opus"}},
	}}}
	speakBytes, err := (wire.Frame{Server: speakMsg, Prefix: []byte("AAPI")}).Marshal()
	if err != nil {
		fallback("marshal_speak", err)
		return
	}
	if err := n.Server(p.ctx, websocket.MessageBinary, speakBytes); err != nil {
		return
	}

	sendChunk := func(chunk []byte) error {
		frame := make([]byte, 4+len(chunk))
		binary.BigEndian.PutUint32(frame[:4], streamID)
		copy(frame[4:], chunk)
		return n.Server(p.ctx, websocket.MessageBinary, frame)
	}

	totalBytes := len(first)
	firstMS := time.Since(t0).Milliseconds()
	if err := sendChunk(first); err != nil {
		return
	}

	closeReason := stream.TStreamControl_TActionClose_OK
	for {
		nr, rerr := resp.Body.Read(buf)
		if nr > 0 {
			totalBytes += nr
			if err := sendChunk(buf[:nr]); err != nil {
				return
			}
		}
		if rerr != nil {
			if !errors.Is(rerr, io.EOF) {
				closeReason = stream.TStreamControl_TActionClose_EReason(1)
				if p.ctx.Err() == nil {
					slog.Warn("external_tts_stream_error", "request", requestTag(p.id), "error", rerr)
				}
			}
			break
		}
	}

	closeMsg := &server.TServerMessage{Message: &server.TServerMessage_StreamControl{StreamControl: &stream.TStreamControl{
		MessageId: ttsID,
		StreamId:  int64(streamID),
		Action:    &stream.TStreamControl_Close{Close: &stream.TStreamControl_TActionClose{Reason: closeReason}},
	}}}
	if closeBytes, err := (wire.Frame{Server: closeMsg, Prefix: []byte("AAPI")}).Marshal(); err == nil {
		_ = n.Server(p.ctx, websocket.MessageBinary, closeBytes)
	}
	slog.Info("external_tts_done", "request", requestTag(p.id), "first_ms", firstMS, "total_ms", time.Since(t0).Milliseconds(), "bytes", totalBytes)
}
