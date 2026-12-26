package bridge

import (
	"log/slog"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/skrashevich/quasar-bridge/internal/reply"
)

const (
	minStreamSentenceRunes    = 24
	minExternalTTSSentenceRunes = 220
)

var ruAbbrevEndings = []string{
	"т.е.", "т.д.", "т.п.", "и т.д.", "и т.п.", "т.к.",
	"г.", "гг.", "в.", "вв.", "ул.", "д.", "кв.", "стр.",
	"см.", "им.", "др.", "пр.", "руб.", "коп.", "тыс.", "млн.", "млрд.",
	"мин.", "сек.", "ч.", "км.", "м.", "см.", "мм.", "кг.", "г.",
}

type sentenceSplitter struct {
	minRunes  int
	buf       strings.Builder
	held      bool
	emitted   string
	chunkList []string
}

func (s *sentenceSplitter) Push(delta string) []string {
	if delta == "" {
		return nil
	}
	s.buf.WriteString(delta)
	cur := s.buf.String()
	// Hold back any reply containing markup (<speaker ...>, XML/tool tags) so
	// full validation and markup rendering happen on the complete answer.
	if s.held || strings.ContainsRune(cur, '<') {
		s.held = true
		return nil
	}
	minRunes := s.minRunes
	if minRunes <= 0 {
		minRunes = minStreamSentenceRunes
	}
	var out []string
	for {
		cut := findSentenceBoundary(cur, minRunes)
		if cut <= 0 {
			break
		}
		chunk := strings.TrimSpace(cur[:cut])
		cur = strings.TrimLeftFunc(cur[cut:], unicode.IsSpace)
		if chunk != "" {
			out = append(out, chunk)
			s.chunkList = append(s.chunkList, chunk)
			if s.emitted != "" {
				s.emitted += " "
			}
			s.emitted += chunk
		}
	}
	s.buf.Reset()
	s.buf.WriteString(cur)
	return out
}

func (s *sentenceSplitter) Remaining() string {
	return strings.TrimSpace(s.buf.String())
}

func findSentenceBoundary(text string, minRunes int) int {
	runes := []rune(text)
	if len(runes) < minRunes {
		return -1
	}
	byteIdx := 0
	for i, r := range runes {
		rLen := utf8.RuneLen(r)
		nextByte := byteIdx + rLen
		if i+1 >= minRunes {
			if r == '\n' && i+1 < len(runes) && runes[i+1] == '\n' {
				return nextByte + 1
			}
			if r == '.' || r == '!' || r == '?' || r == '…' {
				if i+1 < len(runes) && unicode.IsSpace(runes[i+1]) {
					cand := strings.TrimSpace(text[:nextByte])
					if !isAbbreviationEnding(cand) {
						return nextByte
					}
				}
			}
		}
		byteIdx = nextByte
	}
	return -1
}

func isAbbreviationEnding(s string) bool {
	if s == "" || !strings.HasSuffix(s, ".") {
		return false
	}
	lower := strings.ToLower(s)
	// Avoid splitting after numbered list prefixes like "1." or single-letter initials "А."
	runes := []rune(lower)
	if len(runes) >= 2 && unicode.IsDigit(runes[len(runes)-2]) {
		return true
	}
	if len(runes) == 2 || (len(runes) >= 3 && unicode.IsSpace(runes[len(runes)-3])) {
		return true
	}
	for _, abbrev := range ruAbbrevEndings {
		if strings.HasSuffix(lower, abbrev) {
			prefixLen := len(lower) - len(abbrev)
			if prefixLen == 0 {
				return true
			}
			prev, _ := utf8.DecodeLastRuneInString(lower[:prefixLen])
			if unicode.IsSpace(prev) || prev == '(' || prev == ',' {
				return true
			}
		}
	}
	return false
}

// streamTTS incrementally synthesizes complete sentences emitted by a streaming
// LLM into a single continuous Opus stream on the speaker.
type streamTTS struct {
	native       *Native
	p            *nativeRequest
	stopProgress func()

	mu           sync.Mutex
	splitter     sentenceSplitter
	closed       bool
	aborted      bool
	startedAt    time.Time
	firstAt      time.Time
	segments     int
	streamOpened bool
	fullDisplay  strings.Builder
	streamErr    error

	chunks chan string
	done   chan struct{}
}

func (n *Native) newStreamTTS(p *nativeRequest, stopProgress func()) *streamTTS {
	if stopProgress == nil {
		stopProgress = func() {}
	}
	minRunes := minStreamSentenceRunes
	if n.ExternalTTS != nil {
		minRunes = minExternalTTSSentenceRunes
	}
	st := &streamTTS{
		native:       n,
		p:            p,
		stopProgress: stopProgress,
		splitter:     sentenceSplitter{minRunes: minRunes},
		startedAt:    time.Now(),
		chunks:       make(chan string, 32),
		done:         make(chan struct{}),
	}
	go st.run()
	return st
}

// Push receives incremental answer text deltas from the streaming LLM.
func (st *streamTTS) Push(delta string) {
	st.mu.Lock()
	if st.closed || st.aborted {
		st.mu.Unlock()
		return
	}
	ready := st.splitter.Push(delta)
	st.mu.Unlock()
	for _, chunk := range ready {
		select {
		case st.chunks <- chunk:
		case <-st.p.ctx.Done():
			return
		}
	}
}

func (st *streamTTS) run() {
	defer close(st.done)
	for chunk := range st.chunks {
		if st.p.ctx.Err() != nil {
			return
		}
		if err := st.sendIntermediate(chunk); err != nil {
			st.mu.Lock()
			if st.streamErr == nil {
				st.streamErr = err
			}
			st.mu.Unlock()
			return
		}
	}
}

func (st *streamTTS) ensureStreamOpen() error {
	if st.streamOpened {
		return nil
	}
	st.stopProgress()

	n := st.native
	p := st.p

	n.serverMu.Lock()
	n.mu.Lock()
	if p.canceled || p.ctx.Err() != nil {
		n.mu.Unlock()
		n.serverMu.Unlock()
		return p.ctx.Err()
	}
	alreadyStreaming := p.streaming
	progressDone := p.progressAudioDone
	if !alreadyStreaming {
		p.local = true
		p.streaming = true
		p.listenOnStreamStart = true
		p.responseID = newID()
		n.takeCloudLocked(p, true)
	}
	n.mu.Unlock()
	n.serverMu.Unlock()

	if alreadyStreaming {
		if progressDone != nil {
			select {
			case <-p.ctx.Done():
				return p.ctx.Err()
			case <-progressDone:
			}
		}
	} else {
		if p.gated {
			if err := n.sendCancel(p.ctx, p.id); err != nil {
				return err
			}
		} else {
			if err := n.ack(p); err != nil {
				return err
			}
		}
		if err := n.sendDeferredStart(p); err != nil {
			return err
		}
	}
	st.streamOpened = true
	return nil
}

func (st *streamTTS) sendIntermediate(chunk string) error {
	voice := speechText(chunk)
	if voice == "" {
		return nil
	}
	if err := st.ensureStreamOpen(); err != nil {
		return err
	}

	n := st.native
	p := st.p
	segDone := make(chan struct{})

	n.mu.Lock()
	if p.canceled || p.ctx.Err() != nil {
		n.mu.Unlock()
		return p.ctx.Err()
	}
	p.ttsID = newID()
	p.audioMore = true
	p.audioSegDone = segDone
	n.tts[p.ttsID] = p
	n.mu.Unlock()

	if st.fullDisplay.Len() > 0 {
		st.fullDisplay.WriteByte(' ')
	}
	st.fullDisplay.WriteString(chunk)

	if err := n.deferredPart(p, st.fullDisplay.String(), voice, false); err != nil {
		return err
	}
	if err := n.synthesize(p, voice); err != nil {
		return err
	}

	st.mu.Lock()
	st.segments++
	if st.firstAt.IsZero() {
		st.firstAt = time.Now()
		slog.Info("native_stream_tts_first", "request", requestTag(p.id), "first_segment_ms", st.firstAt.Sub(st.startedAt).Milliseconds(), "chars", utf8.RuneCountInString(voice))
	}
	st.mu.Unlock()

	select {
	case <-p.ctx.Done():
		return p.ctx.Err()
	case <-segDone:
		return nil
	}
}

// Abort stops the background TTS worker without sending a final response.
func (st *streamTTS) Abort() {
	st.mu.Lock()
	st.aborted = true
	if !st.closed {
		st.closed = true
		close(st.chunks)
	}
	st.mu.Unlock()
	<-st.done
}

// Finish flushes any remaining tail text and closes the Opus stream if any
// segments were streamed. If nothing was streamed yet, handled is false and
// the caller should use the regular non-streaming reply path.
func (st *streamTTS) Finish(result Resolution) (handled bool, err error) {
	st.mu.Lock()
	if !st.closed {
		st.closed = true
		close(st.chunks)
	}
	rem := st.splitter.Remaining()
	held := st.splitter.held
	st.mu.Unlock()

	<-st.done

	if !st.streamOpened {
		return false, nil
	}
	if st.streamErr != nil {
		return true, st.streamErr
	}

	n := st.native
	p := st.p
	fullText := result.Answer
	tailVoice := ""
	if !held && rem != "" {
		tailVoice = speechText(rem)
	}

	silentPlayback := n.hasSilentPlayback(p)
	if silentPlayback || !reply.ListeningAllowed(p.ctx) {
		if err := n.revokeMediaListen(p); err != nil {
			return true, err
		}
	}

	if silentPlayback || tailVoice == "" {
		if err := n.finishSilentAudio(p); err != nil {
			return true, err
		}
		if err := n.deferredPart(p, fullText, "", true); err != nil {
			return true, err
		}
		slog.Info("native_stream_tts_finish", "request", requestTag(p.id), "segments", st.segments, "total_ms", time.Since(st.startedAt).Milliseconds())
		return true, nil
	}

	n.mu.Lock()
	if p.canceled || p.ctx.Err() != nil {
		n.mu.Unlock()
		return true, p.ctx.Err()
	}
	p.ttsID = newID()
	p.audioMore = false
	p.audioSegDone = nil
	n.tts[p.ttsID] = p
	n.mu.Unlock()

	if err := n.deferredPart(p, fullText, tailVoice, true); err != nil {
		return true, err
	}
	if err := n.synthesize(p, tailVoice); err != nil {
		return true, err
	}
	st.segments++
	slog.Info("native_stream_tts_finish", "request", requestTag(p.id), "segments", st.segments, "total_ms", time.Since(st.startedAt).Milliseconds())
	return true, nil
}
