package bridge

import (
	"encoding/json/v2"
	"fmt"
	"slices"
	"strings"

	request "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/events/alice_request"
	"github.com/skrashevich/quasar-bridge/internal/reply"
)

// matchedUserInfo holds safe voice-biometry metadata decoded from MatchedUser
// (never retains OAuth tokens or raw credentials).
type matchedUserInfo struct {
	RefMessageID      string
	Status            string
	UserType          string
	PersID            string
	Origin            string
	Confidence        string
	ConfidenceLevel10 uint32
	IsOwnerEnrolled   bool
	TopScoreUser      string
	TopScore          float64
	HasTopScore       bool
	Traits            []string // e.g. "gender:male", "children:adult"
	PayloadKeys       []string // diagnostic: safe non-sensitive top-level keys if payload present
	UnknownBytes      int
}

func decodeMatchedUser(req *request.TAliceRequestProto) matchedUserInfo {
	if req == nil {
		return matchedUserInfo{}
	}
	info := matchedUserInfo{
		UnknownBytes: len(req.ProtoReflect().GetUnknown()),
	}
	r := req.GetRequest()
	if r == nil {
		return info
	}

	if guest := r.GetAdditionalOptions().GetGuestUserOptions(); guest != nil {
		info.RefMessageID = strings.TrimSpace(guest.GetRefMessageId())
		if guest.Status != nil {
			info.Status = guest.GetStatus().String()
		}
		if guest.GuestOrigin != nil {
			info.Origin = guest.GetGuestOrigin().String()
		}
		rawPersID := strings.TrimSpace(guest.GetPersId())
		info.PersID = reply.NormalizePersID(rawPersID)
		if guest.MatchConfidence != nil {
			info.Confidence = guest.GetMatchConfidence().String()
		}
		if guest.ConfidenceLevel10 != nil {
			info.ConfidenceLevel10 = guest.GetConfidenceLevel10()
		}
		if guest.IsOwnerEnrolled != nil {
			info.IsOwnerEnrolled = guest.GetIsOwnerEnrolled()
		}
		if headers := guest.GetEnrollmentHeaders(); headers != nil {
			for _, h := range headers.GetHeaders() {
				if info.PersID != "" && reply.NormalizePersID(h.GetPersonId()) == info.PersID {
					info.UserType = h.GetUserType().String()
					break
				}
			}
			if info.UserType == "" && len(headers.GetHeaders()) == 1 && info.Status == "Match" {
				info.UserType = headers.GetHeaders()[0].GetUserType().String()
			}
		}
	}

	if ev := r.GetEvent(); ev != nil {
		if scoring := ev.GetBiometryScoring(); scoring != nil {
			for _, s := range scoring.GetScores() {
				if !info.HasTopScore || s.GetScore() > info.TopScore {
					info.TopScoreUser = strings.TrimSpace(s.GetUserId())
					info.TopScore = s.GetScore()
					info.HasTopScore = true
				}
			}
			for _, swm := range scoring.GetScoresWithMode() {
				for _, s := range swm.GetScores() {
					if !info.HasTopScore || s.GetScore() > info.TopScore {
						info.TopScoreUser = strings.TrimSpace(s.GetUserId())
						info.TopScore = s.GetScore()
						info.HasTopScore = true
					}
				}
			}
		}

		if cls := ev.GetBiometryClassification(); cls != nil {
			for _, item := range cls.GetSimple() {
				tag := strings.TrimSpace(item.GetTag())
				name := strings.TrimSpace(item.GetClassName())
				if name == "" {
					continue
				}
				trait := name
				if tag != "" {
					trait = tag + ":" + name
				}
				if !slices.Contains(info.Traits, trait) {
					info.Traits = append(info.Traits, trait)
				}
			}
			if len(info.Traits) == 0 {
				bestByTag := map[string]struct {
					name  string
					score float64
				}{}
				var tagOrder []string
				for _, item := range cls.GetScores() {
					tag := strings.TrimSpace(item.GetTag())
					name := strings.TrimSpace(item.GetClassName())
					if name == "" {
						continue
					}
					prev, ok := bestByTag[tag]
					if !ok {
						tagOrder = append(tagOrder, tag)
					}
					if !ok || item.GetConfidence() > prev.score {
						bestByTag[tag] = struct {
							name  string
							score float64
						}{name: name, score: item.GetConfidence()}
					}
				}
				for _, tag := range tagOrder {
					best := bestByTag[tag]
					trait := best.name
					if tag != "" {
						trait = tag + ":" + best.name
					}
					if !slices.Contains(info.Traits, trait) {
						info.Traits = append(info.Traits, trait)
					}
				}
			}
		}

		// Some firmware builds carry on-device biometry metadata in Event.Payload / PayloadRaw.
		var payloadMap map[string]any
		if p := ev.GetPayload(); p != nil {
			payloadMap = p.AsMap()
		} else if raw := ev.GetPayloadRaw(); len(raw) > 0 && len(raw) <= 16384 {
			_ = json.Unmarshal(raw, &payloadMap)
		}
		if len(payloadMap) > 0 {
			mergeMatchedUserPayload(&info, payloadMap)
		}
	}

	return info
}

func isSensitiveKey(k string) bool {
	lk := strings.ToLower(k)
	for _, bad := range []string{"token", "oauth", "secret", "cookie", "password", "auth", "uid", "puid"} {
		if strings.Contains(lk, bad) {
			return true
		}
	}
	return false
}

func mergeMatchedUserPayload(info *matchedUserInfo, m map[string]any) {
	for k := range m {
		if !isSensitiveKey(k) && !slices.Contains(info.PayloadKeys, k) {
			info.PayloadKeys = append(info.PayloadKeys, k)
		}
	}
	slices.Sort(info.PayloadKeys)

	if info.PersID == "" {
		if v, ok := m["pers_id"].(string); ok {
			info.PersID = reply.NormalizePersID(v)
		}
	}
	if info.Status == "" {
		if v, ok := m["status"].(string); ok {
			info.Status = strings.TrimSpace(v)
		}
	}
	if info.UserType == "" {
		if v, ok := m["user_type"].(string); ok {
			info.UserType = strings.TrimSpace(v)
		}
	}
	if info.RefMessageID == "" {
		if v, ok := m["ref_message_id"].(string); ok {
			info.RefMessageID = strings.TrimSpace(v)
		}
	}
	if info.Confidence == "" {
		if v, ok := m["match_confidence"].(string); ok {
			info.Confidence = strings.TrimSpace(v)
		}
	}
}

func (m matchedUserInfo) Empty() bool {
	return m.Status == "" && m.UserType == "" && m.PersID == "" && !m.HasTopScore && len(m.Traits) == 0
}

func (m matchedUserInfo) Summary() string {
	var parts []string
	switch {
	case m.UserType != "" && m.Status != "":
		parts = append(parts, m.UserType+" ("+m.Status+")")
	case m.UserType != "":
		parts = append(parts, m.UserType)
	case m.Status != "":
		parts = append(parts, m.Status)
	}
	if m.PersID != "" {
		parts = append(parts, "pers_id="+m.PersID)
	}
	if m.Confidence != "" && m.Confidence != "Undefined" {
		parts = append(parts, "уверенность "+m.Confidence)
	} else if m.ConfidenceLevel10 > 0 {
		parts = append(parts, fmt.Sprintf("уверенность %d/10", m.ConfidenceLevel10))
	}
	if m.HasTopScore {
		if m.TopScoreUser != "" {
			parts = append(parts, fmt.Sprintf("score %s=%.2f", m.TopScoreUser, m.TopScore))
		} else {
			parts = append(parts, fmt.Sprintf("score=%.2f", m.TopScore))
		}
	}
	if len(m.Traits) > 0 {
		parts = append(parts, strings.Join(m.Traits, ", "))
	}
	return strings.Join(parts, "; ")
}

func confidenceRank(c string) int {
	switch strings.ToLower(strings.TrimSpace(c)) {
	case "high":
		return 2
	case "low":
		return 1
	default:
		return 0
	}
}

// mergeMatchedUser combines successive MatchedUser frames for the same
// utterance so trailing silence frames never downgrade a verified voice match.
func mergeMatchedUser(prev, next matchedUserInfo) matchedUserInfo {
	if next.Empty() {
		return prev
	}
	if prev.Empty() {
		return next
	}
	if next.Status == "Match" && next.PersID != "" {
		if prev.Status == "Match" && prev.PersID == next.PersID {
			merged := next
			if confidenceRank(prev.Confidence) > confidenceRank(next.Confidence) {
				merged.Confidence = prev.Confidence
			}
			if prev.ConfidenceLevel10 > next.ConfidenceLevel10 {
				merged.ConfidenceLevel10 = prev.ConfidenceLevel10
			}
			if merged.UserType == "" {
				merged.UserType = prev.UserType
			}
			if len(merged.Traits) == 0 {
				merged.Traits = prev.Traits
			}
			return merged
		}
		return next
	}
	// Next frame is NoMatch (e.g. trailing silence) while we already had a Match.
	if prev.Status == "Match" && prev.PersID != "" {
		merged := prev
		if len(next.Traits) > 0 {
			merged.Traits = next.Traits
		}
		return merged
	}
	return next
}

func (m matchedUserInfo) VoiceIdentity() reply.VoiceIdentity {
	if m.Status != "Match" || m.PersID == "" {
		return reply.VoiceIdentity{}
	}
	return reply.VoiceIdentity{
		PersID:     reply.NormalizePersID(m.PersID),
		Confidence: m.Confidence,
		Matched:    true,
	}
}

func (m matchedUserInfo) PromptLine() string {
	s := m.Summary()
	if s == "" {
		return ""
	}
	return "Говорящий (голос): " + s
}
