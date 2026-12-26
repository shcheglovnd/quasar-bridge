package bridge

import (
	"regexp"
	"strings"
)

// smartModelTrigger matches natural Russian voice phrases asking to use a
// smarter / deeper-thinking model, either at the start or end of an utterance.
var smartModelLead = regexp.MustCompile(`(?i)^\s*(?:алиса[\s,:]+)?(?:пожалуйста[\s,:]+)?(?:(?:используй|включи|переключись\s+на|возьми|позови)\s+(?:более\s+)?(?:умную|сильную|большую|продвинутую|мощную)\s+модель|(?:спроси|уточни)\s+(?:у\s+)?(?:более\s+)?(?:умной|сильной|большой|продвинутой|мощной)\s+модели|(?:спроси|уточни)\s+(?:более\s+)?(?:умную|сильную|большую|продвинутую|мощную)\s+модель|(?:ответь|переспроси|перепроверь|реши|подумай)\s+(?:более\s+)?(?:умной|сильной|большой|продвинутой|мощной)\s+моделью|(?:включи\s+умный\s+режим|в\s+умном\s+режиме)|(?:подумай\s+(?:хорошо|хорошенько|получше|внимательно|глубоко|серь[её]зно)|хорошенько\s+подумай|глубоко\s+проанализируй))(?:\s+и)?(?:[\s,:;.!?-]+|$)`)

var smartModelTrail = regexp.MustCompile(`(?i)(?:[\s,;:-]+)(?:(?:используй|включи)\s+(?:более\s+)?(?:умную|сильную|большую|продвинутую|мощную)\s+модель|(?:ответь|переспроси|перепроверь|спроси)\s+(?:более\s+)?(?:умной|сильной|большой|продвинутой|мощной)\s+моделью|(?:спроси\s+(?:у\s+)?(?:более\s+)?(?:умной|сильной|большой|продвинутой|мощной)\s+модели)|в\s+умном\s+режиме|подумай\s+(?:хорошо|хорошенько|получше|внимательно|глубоко|серь[её]зно)|хорошенько\s+подумай)[\s,.!?]*$`)

var smartModelInline = regexp.MustCompile(`(?i)(?:^|[\s,;:-]+)(?:(?:в|на|через|с|от|у)\s+(?:более\s+)?(?:умн(?:ой|ую)|сильн(?:ой|ую)|больш(?:ой|ую)|продвинут(?:ой|ую)|мощн(?:ой|ую))\s+модел[иьяю]|(?:более\s+)?(?:умн(?:ой|ую)|сильн(?:ой|ую)|больш(?:ой|ую)|продвинут(?:ой|ую)|мощн(?:ой|ую))\s+модел(?:ью|и|ь)|в\s+умном\s+режиме)(?:$|[\s,.!?;:-]+)`)

// matchSmartModel detects an explicit request for the configured smarter model
// and strips the trigger phrase from the prompt sent to the LLM.
func matchSmartModel(text string) (cleaned string, matched bool) {
	trimmed := strings.TrimSpace(text)
	if trimmed == "" {
		return "", false
	}
	if loc := smartModelLead.FindStringIndex(trimmed); loc != nil {
		rest := strings.TrimSpace(trimmed[loc[1]:])
		rest = strings.TrimLeft(rest, " ,:;.!?-")
		return strings.TrimSpace(rest), true
	}
	if loc := smartModelTrail.FindStringIndex(trimmed); loc != nil {
		head := strings.TrimSpace(trimmed[:loc[0]])
		head = strings.TrimRight(head, " ,:;-")
		return strings.TrimSpace(head), true
	}
	if loc := smartModelInline.FindStringIndex(trimmed); loc != nil {
		head := strings.TrimSpace(trimmed[:loc[0]])
		tail := strings.TrimSpace(trimmed[loc[1]:])
		combined := strings.TrimSpace(strings.TrimRight(head, " ,:;-") + " " + strings.TrimLeft(tail, " ,:;-"))
		return strings.TrimSpace(combined), true
	}
	return trimmed, false
}
