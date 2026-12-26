package bridge

import (
	"context"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"time"

	device "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/common/device_state"
	request "github.com/skrashevich/quasar-go-genproto/proto/alice/protos/api/alicekit/events/alice_request"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/types/known/structpb"
)

type speakerContextKey struct{}

// withSpeakerContext attaches a compact, privacy-safe summary of live speaker
// state (now playing, active timers, alarms, reminders, volume, DND) to ctx.
func withSpeakerContext(ctx context.Context, summary string) context.Context {
	summary = strings.TrimSpace(summary)
	if summary == "" {
		return ctx
	}
	return context.WithValue(ctx, speakerContextKey{}, summary)
}

func speakerContextFrom(ctx context.Context) string {
	s, _ := ctx.Value(speakerContextKey{}).(string)
	return s
}

func decodeDeviceState(req *request.TAliceRequestProto) *device.TDeviceState {
	if req == nil {
		return nil
	}
	r := req.GetRequest()
	if r == nil {
		return nil
	}
	if state := r.GetDeviceState(); state != nil {
		return state
	}
	raw := r.GetDeviceStateRaw()
	if len(raw) == 0 || len(raw) > 1<<20 {
		return nil
	}
	state := new(device.TDeviceState)
	if proto.Unmarshal(raw, state) != nil {
		return nil
	}
	return state
}

// speakerContextSummary extracts compact, human-readable speaker state from an
// AliceRequest without exposing device IDs, Wi-Fi metadata, or raw blobs.
func speakerContextSummary(req *request.TAliceRequestProto) string {
	return formatDeviceStateContext(decodeDeviceState(req))
}

func formatDeviceStateContext(state *device.TDeviceState) string {
	if state == nil {
		return ""
	}
	var lines []string

	if audio := formatAudioContext(state); audio != "" {
		lines = append(lines, audio)
	}
	if bt := formatBluetoothContext(state.GetBluetooth()); bt != "" {
		lines = append(lines, bt)
	}
	if timers := formatTimersContext(state.GetTimers()); timers != "" {
		lines = append(lines, timers)
	}
	if alarms := formatAlarmsContext(state); alarms != "" {
		lines = append(lines, alarms)
	}
	if reminders := formatRemindersContext(state); reminders != "" {
		lines = append(lines, reminders)
	}
	if status := formatSpeakerStatus(state); status != "" {
		lines = append(lines, status)
	}
	return strings.Join(lines, "\n")
}

func formatAudioContext(state *device.TDeviceState) string {
	if ap := state.GetAudioPlayer(); ap != nil {
		pstate := ap.GetPlayerState().String()
		cp := ap.GetCurrentlyPlaying()
		title := strings.TrimSpace(cp.GetTitle())
		subtitle := strings.TrimSpace(cp.GetSubTitle())
		if title == "" && subtitle == "" {
			title, subtitle = extractTrackInfo(state.GetMusic().GetCurrentlyPlaying().GetRawTrackInfo())
		}
		if title != "" || subtitle != "" || (pstate != "" && pstate != "Idle") {
			var parts []string
			if pstate != "" {
				parts = append(parts, pstate)
			}
			track := formatTrackTitle(title, subtitle)
			if track != "" {
				parts = append(parts, track)
			}
			if ap.OffsetMs != nil && ap.GetOffsetMs() > 0 {
				parts = append(parts, "позиция "+formatClockDuration(int(ap.GetOffsetMs()/1000)))
			}
			if len(parts) > 0 {
				return "Плеер: " + strings.Join(parts, ", ")
			}
		}
	}
	if music := state.GetMusic(); music != nil {
		title, artist := extractTrackInfo(music.GetCurrentlyPlaying().GetRawTrackInfo())
		if track := formatTrackTitle(title, artist); track != "" {
			return "Музыка: " + track
		}
	}
	return ""
}

func formatBluetoothContext(bt *device.TDeviceState_TBluetooth) string {
	if bt == nil {
		return ""
	}
	var names []string
	for _, c := range bt.GetCurrentConnections() {
		if name := strings.TrimSpace(c.GetName()); name != "" && !slices.Contains(names, name) {
			names = append(names, name)
		}
	}
	title, artist := extractTrackInfo(bt.GetCurrentlyPlaying().GetRawTrackInfo())
	track := formatTrackTitle(title, artist)
	if len(names) == 0 && track == "" {
		return ""
	}
	var parts []string
	if len(names) > 0 {
		parts = append(parts, "подключено "+strings.Join(names, ", "))
	}
	if track != "" {
		parts = append(parts, track)
	}
	return "Bluetooth: " + strings.Join(parts, "; ")
}

func formatTimersContext(timers *device.TDeviceState_TTimers) string {
	if timers == nil || len(timers.GetActiveTimers()) == 0 {
		return ""
	}
	var items []string
	for i, t := range timers.GetActiveTimers() {
		if i >= 8 {
			items = append(items, fmt.Sprintf("и ещё %d", len(timers.GetActiveTimers())-i))
			break
		}
		title := strings.TrimSpace(t.GetTimerDescription().GetTitle())
		var desc []string
		if title != "" {
			desc = append(desc, fmt.Sprintf("«%s»", title))
		}
		if d := t.GetDuration(); d > 0 {
			desc = append(desc, "на "+formatHumanDuration(int(d)))
		}
		if t.GetCurrentlyPlaying() {
			desc = append(desc, "сейчас звенит")
		} else if t.GetPaused() {
			desc = append(desc, "на паузе, осталось "+formatHumanDuration(int(t.GetRemaining())))
		} else {
			desc = append(desc, "осталось "+formatHumanDuration(int(t.GetRemaining())))
		}
		items = append(items, strings.Join(desc, ", "))
	}
	return "Активные таймеры: " + strings.Join(items, "; ")
}

func formatAlarmsContext(state *device.TDeviceState) string {
	as := state.GetAlarmState()
	ical := ""
	ringing := false
	if as != nil {
		ringing = as.GetCurrentlyPlaying()
		ical = as.GetICalendar()
	}
	if ical == "" {
		ical = state.GetAlarmsState()
	}
	var parts []string
	if ringing {
		parts = append(parts, "сейчас звенит")
	}
	if times := parseICalendarAlarms(ical, 5); len(times) > 0 {
		parts = append(parts, strings.Join(times, ", "))
	}
	if len(parts) == 0 {
		return ""
	}
	return "Будильники: " + strings.Join(parts, "; ")
}

func formatRemindersContext(state *device.TDeviceState) string {
	rem := state.GetDeviceReminders()
	if rem == nil || len(rem.GetList()) == 0 {
		return ""
	}
	var items []string
	for i, item := range rem.GetList() {
		if i >= 5 {
			items = append(items, fmt.Sprintf("и ещё %d", len(rem.GetList())-i))
			break
		}
		text := strings.TrimSpace(item.GetText())
		when := formatReminderTime(item.GetEpoch(), item.GetTimeZone())
		switch {
		case text != "" && when != "":
			items = append(items, fmt.Sprintf("«%s» (%s)", text, when))
		case text != "":
			items = append(items, fmt.Sprintf("«%s»", text))
		case when != "":
			items = append(items, when)
		}
	}
	if len(items) == 0 {
		return ""
	}
	return "Напоминания: " + strings.Join(items, "; ")
}

func formatSpeakerStatus(state *device.TDeviceState) string {
	var parts []string
	if state.SoundMuted != nil && state.GetSoundMuted() {
		parts = append(parts, "звук выключен")
	} else if state.SoundLevel != nil {
		if state.SoundMaxLevel != nil && state.GetSoundMaxLevel() > 0 {
			parts = append(parts, fmt.Sprintf("громкость %d/%d", state.GetSoundLevel(), state.GetSoundMaxLevel()))
		} else {
			parts = append(parts, fmt.Sprintf("громкость %d", state.GetSoundLevel()))
		}
	}
	if state.DNDEnabled != nil && state.GetDNDEnabled() {
		parts = append(parts, "не беспокоить вкл")
	}
	if len(parts) == 0 {
		return ""
	}
	return "Колонка: " + strings.Join(parts, ", ")
}

func extractTrackInfo(raw *structpb.Struct) (title, artist string) {
	if raw == nil {
		return "", ""
	}
	m := raw.AsMap()
	if v, ok := m["title"].(string); ok {
		title = strings.TrimSpace(v)
	}
	if v, ok := m["artist"].(string); ok && strings.TrimSpace(v) != "" {
		artist = strings.TrimSpace(v)
	} else if artists, ok := m["artists"].([]any); ok {
		var names []string
		for _, a := range artists {
			if am, ok := a.(map[string]any); ok {
				if name, ok := am["name"].(string); ok && strings.TrimSpace(name) != "" {
					names = append(names, strings.TrimSpace(name))
				}
			}
		}
		artist = strings.Join(names, ", ")
	}
	return title, artist
}

func formatTrackTitle(title, subtitle string) string {
	switch {
	case title != "" && subtitle != "":
		return fmt.Sprintf("«%s» — %s", title, subtitle)
	case title != "":
		return fmt.Sprintf("«%s»", title)
	case subtitle != "":
		return subtitle
	default:
		return ""
	}
}

func formatClockDuration(totalSeconds int) string {
	if totalSeconds < 0 {
		totalSeconds = 0
	}
	h := totalSeconds / 3600
	m := (totalSeconds % 3600) / 60
	s := totalSeconds % 60
	if h > 0 {
		return fmt.Sprintf("%d:%02d:%02d", h, m, s)
	}
	return fmt.Sprintf("%d:%02d", m, s)
}

func formatHumanDuration(totalSeconds int) string {
	if totalSeconds <= 0 {
		return "0 сек"
	}
	h := totalSeconds / 3600
	m := (totalSeconds % 3600) / 60
	s := totalSeconds % 60
	var parts []string
	if h > 0 {
		parts = append(parts, fmt.Sprintf("%d ч", h))
	}
	if m > 0 {
		parts = append(parts, fmt.Sprintf("%d мин", m))
	}
	if s > 0 || len(parts) == 0 {
		parts = append(parts, fmt.Sprintf("%d сек", s))
	}
	return strings.Join(parts, " ")
}

func formatReminderTime(epochStr, tz string) string {
	epochStr = strings.TrimSpace(epochStr)
	if epochStr == "" {
		return ""
	}
	sec, err := strconv.ParseInt(epochStr, 10, 64)
	if err != nil || sec <= 0 {
		return ""
	}
	loc := time.Local
	if tz = strings.TrimSpace(tz); tz != "" {
		if loaded, err := time.LoadLocation(tz); err == nil {
			loc = loaded
		}
	}
	return time.Unix(sec, 0).In(loc).Format("2006-01-02 15:04")
}

func parseICalendarAlarms(ical string, limit int) []string {
	if strings.TrimSpace(ical) == "" || limit <= 0 {
		return nil
	}
	var out []string
	inEvent := false
	var dtstart, summary string
	flush := func() {
		if dtstart == "" && summary == "" {
			return
		}
		label := dtstart
		if idx := strings.IndexByte(dtstart, 'T'); idx >= 0 && len(dtstart) >= idx+5 {
			hhmm := dtstart[idx+1 : idx+5]
			label = hhmm[:2] + ":" + hhmm[2:]
		}
		if summary != "" && label != "" {
			out = append(out, fmt.Sprintf("%s («%s»)", label, summary))
		} else if label != "" {
			out = append(out, label)
		} else {
			out = append(out, summary)
		}
		dtstart, summary = "", ""
	}
	for line := range strings.SplitSeq(ical, "\n") {
		line = strings.TrimSpace(line)
		switch {
		case line == "BEGIN:VEVENT":
			inEvent = true
			dtstart, summary = "", ""
		case line == "END:VEVENT":
			if inEvent {
				flush()
				inEvent = false
				if len(out) >= limit {
					return out
				}
			}
		case inEvent && strings.HasPrefix(line, "DTSTART"):
			if _, val, ok := strings.Cut(line, ":"); ok {
				dtstart = strings.TrimSpace(val)
			}
		case inEvent && strings.HasPrefix(line, "SUMMARY"):
			if _, val, ok := strings.Cut(line, ":"); ok {
				summary = strings.TrimSpace(val)
			}
		}
	}
	return out
}
