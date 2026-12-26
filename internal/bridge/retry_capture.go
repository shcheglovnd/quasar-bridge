package bridge

import (
	"context"
	"slices"
	"strings"

	directive "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/directives"
	response "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/events/alice_response"
	server "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/protocol/server"
	deferred "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/streaming"
	"google.golang.org/protobuf/encoding/protowire"
)

func (n *Native) captureDelivered(p *nativeRequest, text string, final, action, local bool) {
	recorder, ok := n.resolver.(interface {
		RecordDelivered(context.Context, string, string, bool, bool)
	})
	if !ok {
		return
	}
	n.mu.Lock()
	if p.canceled || p.ctx.Err() != nil || p.local != local {
		n.mu.Unlock()
		return
	}
	question, ctx := p.text, p.ctx
	action = action || (p.route != "" && p.route != "llm" && p.route != "yandex")
	n.mu.Unlock()
	recorder.RecordDelivered(ctx, question, text, final, action)
}

func appendCloudDirectives(dst []string, dirs []*directive.TDirective) []string {
	for _, d := range dirs {
		name := strings.TrimSpace(d.GetName())
		if name == "" {
			continue
		}
		switch name {
		case "tts_play_placeholder", "draw_animation_directive", "draw_scled_animations", "divui_hide_view", "clear_queue", "invalidate_auto_listen":
			continue
		}
		if !slices.Contains(dst, name) {
			dst = append(dst, name)
		}
	}
	return dst
}

func formatAliceTurn(text string, directives []string) string {
	text = strings.TrimSpace(text)
	switch {
	case text != "" && len(directives) > 0:
		return "[Алиса]: " + text + " (действия: " + strings.Join(directives, ", ") + ")"
	case text != "":
		return "[Алиса]: " + text
	case len(directives) > 0:
		return "[Алиса выполнила: " + strings.Join(directives, ", ") + "]"
	default:
		return ""
	}
}

func (n *Native) captureCloudTurn(p *nativeRequest, text string, dirs []*directive.TDirective, final bool) {
	recorder, ok := n.resolver.(interface {
		RecordCloudTurn(context.Context, string, string)
	})
	if !ok {
		return
	}
	n.mu.Lock()
	if p.canceled || p.ctx.Err() != nil || p.local {
		n.mu.Unlock()
		return
	}
	if text != "" {
		if strings.HasPrefix(text, p.cloudAnswer) {
			p.cloudAnswer = text
		} else if !strings.HasSuffix(p.cloudAnswer, text) {
			p.cloudAnswer += text
		}
	}
	p.cloudDirectives = appendCloudDirectives(p.cloudDirectives, dirs)
	if !final {
		n.mu.Unlock()
		return
	}
	question, ctx := p.text, p.ctx
	answer := formatAliceTurn(p.cloudAnswer, p.cloudDirectives)
	n.mu.Unlock()
	if answer != "" {
		recorder.RecordCloudTurn(ctx, question, answer)
	}
}

func cloudResponseText(r *response.TAliceResponseProto) string {
	if text := r.GetVoiceResponse().GetOutputSpeech().GetText(); text != "" {
		return text
	}
	var text []string
	for _, c := range r.GetResponse().GetCards() {
		if c.GetText() != "" {
			text = append(text, c.GetText())
		}
	}
	return strings.Join(text, " ")
}
func (n *Native) captureCloud(p *nativeRequest, e *server.TServerMessage_TEvent) {
	if r := e.GetAliceResponse(); r != nil {
		text := cloudResponseText(r)
		final := !r.GetResponse().GetIsStreaming()
		n.captureDelivered(p, text, final, !canReplaceResponse(r), false)
		n.captureCloudTurn(p, text, r.GetResponse().GetDirectives(), final)
	}
	if r := e.GetDeferredAliceResponse(); r != nil {
		base := r.GetBaseResponse()
		if base == nil {
			return
		}
		text := base.GetText()
		if text == "" {
			text = deferredResponseSpeech(base)
		}
		action := false
		for _, d := range base.GetDirectives() {
			if d.GetType() != "client_action" || d.GetName() != "tts_play_placeholder" {
				action = true
			}
		}
		n.captureDelivered(p, text, r.GetIsLast(), action, false)
		n.captureCloudTurn(p, text, base.GetDirectives(), r.GetIsLast())
	}
}

// Older Station SDKs carry spoken deltas in reserved field 2 (Voice).
func deferredResponseSpeech(base *deferred.TDeferedAliceResponseProto_TBaseResponse) string {
	if base == nil {
		return ""
	}
	unknown := base.ProtoReflect().GetUnknown()
	for len(unknown) > 0 {
		num, typ, size := protowire.ConsumeTag(unknown)
		if size < 0 {
			break
		}
		unknown = unknown[size:]
		if num == 2 && typ == protowire.BytesType {
			value, n := protowire.ConsumeString(unknown)
			if n > 0 {
				return value
			}
			break
		}
		size = protowire.ConsumeFieldValue(num, typ, unknown)
		if size < 0 {
			break
		}
		unknown = unknown[size:]
	}
	return ""
}
