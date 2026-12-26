// Package reply carries delivery policy for the current speaker request.
package reply

import (
	"context"
	"errors"
	"strings"
	"sync/atomic"
)

// ErrDelegateToYandex signals that the LLM chose to hand the current live
// speaker request back to Yandex Alice instead of answering locally.
var ErrDelegateToYandex = errors.New("delegate request to Yandex Alice")

// VoiceIdentity carries the speaker's verified voiceprint metadata for the
// current utterance (used for per-MCP voice authorization and history privacy).
type VoiceIdentity struct {
	PersID     string
	Confidence string
	Matched    bool
}

// NormalizePersID strips any trailing "#OriginDeviceId-..." device serial
// suffix from a Yandex voiceprint PersId.
func NormalizePersID(persID string) string {
	persID = strings.TrimSpace(persID)
	if base, _, ok := strings.Cut(persID, "#"); ok {
		return strings.TrimSpace(base)
	}
	return persID
}

type policyKey struct{}
type yandexHandoffKey struct{}
type voiceIdentityKey struct{}
type voiceRestrictedUsedKey struct{}

// WithVoiceIdentity attaches the current utterance's voice biometry result.
func WithVoiceIdentity(ctx context.Context, id VoiceIdentity) context.Context {
	id.PersID = NormalizePersID(id.PersID)
	return context.WithValue(ctx, voiceIdentityKey{}, id)
}

func VoiceIdentityFrom(ctx context.Context) VoiceIdentity {
	id, _ := ctx.Value(voiceIdentityKey{}).(VoiceIdentity)
	return id
}

// WithVoiceRestrictedTracker attaches an atomic flag that assistant tools flip
// when a voice-restricted MCP tool is invoked during this request.
func WithVoiceRestrictedTracker(ctx context.Context) (context.Context, *atomic.Bool) {
	used := &atomic.Bool{}
	return context.WithValue(ctx, voiceRestrictedUsedKey{}, used), used
}

func MarkVoiceRestrictedUsed(ctx context.Context) {
	if used, ok := ctx.Value(voiceRestrictedUsedKey{}).(*atomic.Bool); ok && used != nil {
		used.Store(true)
	}
}

// WithYandexHandoff allows the assistant tool loop to hand off the current
// request to Yandex Alice when the user asks for native speaker capabilities.
func WithYandexHandoff(ctx context.Context) context.Context {
	return context.WithValue(ctx, yandexHandoffKey{}, true)
}

func YandexHandoffAllowed(ctx context.Context) bool {
	allowed, _ := ctx.Value(yandexHandoffKey{}).(bool)
	return allowed
}

type policy struct {
	suppressed atomic.Bool
	delivery   context.Context
	delivered  context.CancelFunc
}

// WithPolicy creates an independent policy for one request. Derived tool and
// resolver contexts share it, including when a later step returns an error.
func WithPolicy(ctx context.Context) context.Context {
	delivery, delivered := context.WithCancel(ctx)
	return context.WithValue(ctx, policyKey{}, &policy{delivery: delivery, delivered: delivered})
}

// SuppressListening retains spoken replies while preventing microphone reopen.
func SuppressListening(ctx context.Context) {
	if p, ok := ctx.Value(policyKey{}).(*policy); ok {
		p.suppressed.Store(true)
	}
}

func ListeningAllowed(ctx context.Context) bool {
	p, ok := ctx.Value(policyKey{}).(*policy)
	return !ok || !p.suppressed.Load()
}

// DeliveryContext outlives the model's tool context. It ends when the final
// speech stream has been forwarded, or the original speaker request ends (the
// native request has a 90-second timeout). CLI requests use their own context.
func DeliveryContext(ctx context.Context) context.Context {
	if p, ok := ctx.Value(policyKey{}).(*policy); ok {
		return p.delivery
	}
	return ctx
}

func Delivered(ctx context.Context) {
	if p, ok := ctx.Value(policyKey{}).(*policy); ok {
		p.delivered()
	}
}
