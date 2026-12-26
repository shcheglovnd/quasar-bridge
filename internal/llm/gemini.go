package llm

import (
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"net/url"
	"strings"
)

const DefaultGeminiBaseURL = "https://generativelanguage.googleapis.com/v1beta"

func (c *Client) gemini(ctx context.Context, messages []Message, structured bool, tools []Tool) (Message, error) {
	model := strings.TrimPrefix(strings.TrimSpace(c.Model), "models/")
	if model == "" || strings.ContainsAny(model, "/?#\\") {
		return Message{}, errors.New("invalid Gemini model name")
	}
	budget := c.MaxOutputTokens
	if budget == 0 {
		budget = 4096
	}
	if budget < 0 {
		return Message{}, errors.New("invalid LLM output token budget")
	}

	systemParts := make([]map[string]any, 0, 2)
	contents := make([]any, 0, len(messages))
	callNameByID := make(map[string]string)

	appendUserParts := func(parts []map[string]any) {
		if len(parts) == 0 {
			return
		}
		if len(contents) > 0 {
			if prev, ok := contents[len(contents)-1].(map[string]any); ok && prev["role"] == "user" {
				if existing, ok := prev["parts"].([]map[string]any); ok {
					prev["parts"] = append(existing, parts...)
					return
				}
			}
		}
		contents = append(contents, map[string]any{"role": "user", "parts": parts})
	}

	audioIn, hasAudioIn := AudioInputFrom(ctx)
	attachAudioIdx := -1
	if !structured && hasAudioIn && len(messages) > 0 && messages[len(messages)-1].Role == "user" {
		attachAudioIdx = len(messages) - 1
	}

	for msgIdx, message := range messages {
		switch message.Role {
		case "system":
			if message.Content != "" {
				systemParts = append(systemParts, map[string]any{"text": message.Content})
			}
		case "user":
			if msgIdx == attachAudioIdx {
				parts := []map[string]any{
					{"inlineData": map[string]any{
						"mimeType": audioIn.MIMEType,
						"data":     base64.StdEncoding.EncodeToString(audioIn.Data),
					}},
				}
				if message.Content != "" {
					parts = append(parts, map[string]any{
						"text": "Голосовое сообщение пользователя (ориентировочный транскрипт ASR, может ошибаться в ударениях или английских словах — ориентируйся прежде всего на аудио): " + message.Content,
					})
				}
				appendUserParts(parts)
			} else {
				appendUserParts([]map[string]any{{"text": message.Content}})
			}
		case "assistant":
			for _, call := range message.ToolCalls {
				if call.ID != "" && call.Function.Name != "" {
					callNameByID[call.ID] = call.Function.Name
				}
			}
			if len(message.responseOutput) > 0 {
				contents = append(contents, message.responseOutput[0])
				continue
			}
			parts := make([]map[string]any, 0, 1+len(message.ToolCalls))
			if message.Content != "" {
				parts = append(parts, map[string]any{"text": message.Content})
			}
			for _, call := range message.ToolCalls {
				var args any
				if strings.TrimSpace(call.Function.Arguments) != "" {
					if err := json.Unmarshal([]byte(call.Function.Arguments), &args); err != nil {
						args = map[string]any{}
					}
				}
				if _, ok := args.(map[string]any); !ok {
					args = map[string]any{}
				}
				fc := map[string]any{"name": call.Function.Name, "args": args}
				if call.ID != "" {
					fc["id"] = call.ID
				}
				parts = append(parts, map[string]any{"functionCall": fc})
			}
			if len(parts) > 0 {
				contents = append(contents, map[string]any{"role": "model", "parts": parts})
			}
		case "tool":
			name := callNameByID[message.ToolCallID]
			if name == "" {
				name = "tool"
			}
			var responseObj map[string]any
			if strings.TrimSpace(message.Content) != "" {
				_ = json.Unmarshal([]byte(message.Content), &responseObj)
			}
			if responseObj == nil {
				responseObj = map[string]any{"result": message.Content}
			}
			fr := map[string]any{"name": name, "response": responseObj}
			if message.ToolCallID != "" {
				fr["id"] = message.ToolCallID
			}
			appendUserParts([]map[string]any{{"functionResponse": fr}})
		default:
			if message.Content != "" {
				appendUserParts([]map[string]any{{"text": message.Content}})
			}
		}
	}

	genConfig := map[string]any{
		"maxOutputTokens": budget,
	}
	if structured {
		genConfig["responseMimeType"] = "application/json"
	}
	if tc, err := geminiThinkingConfig(c.ReasoningEffort); err != nil {
		return Message{}, err
	} else if tc != nil {
		genConfig["thinkingConfig"] = tc
	}

	request := map[string]any{
		"contents":         contents,
		"generationConfig": genConfig,
	}
	if len(systemParts) > 0 {
		request["systemInstruction"] = map[string]any{"parts": systemParts}
	}

	requestTools := make([]map[string]any, 0, 1+len(c.HostedTools))
	hasFnDecls := false
	if len(tools) > 0 {
		decls := make([]map[string]any, 0, len(tools))
		for _, tool := range tools {
			if tool.Type != "function" {
				return Message{}, errors.New("unsupported LLM function tool")
			}
			decl := map[string]any{
				"name":        tool.Function.Name,
				"description": tool.Function.Description,
			}
			if len(tool.Function.Parameters) > 0 {
				decl["parameters"] = sanitizeGeminiSchema(tool.Function.Parameters)
			}
			decls = append(decls, decl)
		}
		requestTools = append(requestTools, map[string]any{"functionDeclarations": decls})
		hasFnDecls = true
	}

	hasHostedTools := false
	if !structured && ctx.Value(withoutHostedToolsKey{}) != true {
		for _, tool := range c.HostedTools {
			switch tool {
			case "web_search":
				requestTools = append(requestTools, map[string]any{"google_search": map[string]any{}})
				hasHostedTools = true
			case "code_interpreter":
				requestTools = append(requestTools, map[string]any{"code_execution": map[string]any{}})
				hasHostedTools = true
			default:
				return Message{}, errors.New("unsupported LLM hosted tool")
			}
		}
	}
	if len(requestTools) > 0 {
		request["tools"] = requestTools
	}
	if hasFnDecls && hasHostedTools {
		request["toolConfig"] = map[string]any{"includeServerSideToolInvocations": true}
	}

	if !structured {
		if sink := StreamSinkFrom(ctx); sink != nil {
			path := "/models/" + url.PathEscape(model) + ":streamGenerateContent?alt=sse"
			return c.geminiStream(ctx, path, request, sink)
		}
	}

	path := "/models/" + url.PathEscape(model) + ":generateContent"
	data, err := c.post(ctx, path, request)
	if err != nil {
		return Message{}, err
	}
	return parseGeminiResponse(data)
}

func (c *Client) geminiStream(ctx context.Context, path string, request any, sink func(string)) (Message, error) {
	var text strings.Builder
	var rawParts []jsontext.Value
	var toolCalls []ToolCall
	var lastFinishReason string
	callIndex := 0

	err := c.postStream(ctx, path, request, func(chunk []byte) error {
		var resp struct {
			PromptFeedback struct {
				BlockReason string `json:"blockReason"`
			} `json:"promptFeedback"`
			Candidates []struct {
				FinishReason string `json:"finishReason"`
				Content      struct {
					Role  string           `json:"role"`
					Parts []jsontext.Value `json:"parts"`
				} `json:"content"`
			} `json:"candidates"`
		}
		if err := json.Unmarshal(chunk, &resp); err != nil {
			return errors.New("invalid LLM response")
		}
		if resp.PromptFeedback.BlockReason != "" {
			return errors.New("LLM refused the request")
		}
		if len(resp.Candidates) == 0 {
			return nil
		}
		cand := resp.Candidates[0]
		if cand.FinishReason != "" {
			lastFinishReason = cand.FinishReason
		}
		for _, rawPart := range cand.Content.Parts {
			cp := make(jsontext.Value, len(rawPart))
			copy(cp, rawPart)
			rawParts = append(rawParts, cp)

			var part struct {
				Text         string `json:"text"`
				Thought      bool   `json:"thought"`
				FunctionCall *struct {
					ID   string         `json:"id"`
					Name string         `json:"name"`
					Args jsontext.Value `json:"args"`
				} `json:"functionCall"`
			}
			if err := json.Unmarshal(rawPart, &part); err != nil {
				return errors.New("invalid LLM response")
			}
			if part.Thought {
				continue
			}
			if part.Text != "" {
				text.WriteString(part.Text)
				sink(part.Text)
			}
			if part.FunctionCall != nil {
				if strings.TrimSpace(part.FunctionCall.Name) == "" {
					return errors.New("invalid LLM function call")
				}
				args := "{}"
				if len(part.FunctionCall.Args) > 0 && string(part.FunctionCall.Args) != "null" {
					if !part.FunctionCall.Args.IsValid() {
						return errors.New("invalid LLM function call")
					}
					args = string(part.FunctionCall.Args)
				}
				callIndex++
				callID := cmp.Or(part.FunctionCall.ID, fmt.Sprintf("call_%d", callIndex))
				toolCalls = append(toolCalls, ToolCall{
					ID:       callID,
					Type:     "function",
					Function: FunctionCall{Name: part.FunctionCall.Name, Arguments: args},
				})
			}
		}
		return nil
	})
	if err != nil {
		return Message{}, err
	}
	switch lastFinishReason {
	case "SAFETY", "RECITATION", "PROHIBITED_CONTENT", "SPII", "BLOCKLIST":
		return Message{}, errors.New("LLM refused the request")
	case "MAX_TOKENS":
		return Message{}, errors.New("LLM answer exceeded token budget")
	case "MALFORMED_FUNCTION_CALL":
		return Message{}, errors.New("invalid LLM function call")
	}
	message := Message{
		Role:      "assistant",
		Content:   text.String(),
		ToolCalls: toolCalls,
	}
	if len(rawParts) > 0 {
		combined, err := json.Marshal(struct {
			Role  string           `json:"role"`
			Parts []jsontext.Value `json:"parts"`
		}{Role: "model", Parts: rawParts})
		if err == nil {
			message.responseOutput = []jsontext.Value{jsontext.Value(combined)}
		}
	}
	if strings.TrimSpace(message.Content) == "" && len(message.ToolCalls) == 0 {
		return Message{}, errors.New("LLM returned no answer")
	}
	return message, nil
}

func geminiThinkingConfig(effort string) (map[string]any, error) {
	switch effort {
	case "":
		return nil, nil
	case "none":
		return map[string]any{"thinkingBudget": 0}, nil
	case "minimal":
		return map[string]any{"thinkingLevel": "MINIMAL"}, nil
	case "low":
		return map[string]any{"thinkingLevel": "LOW"}, nil
	case "medium":
		return map[string]any{"thinkingLevel": "MEDIUM"}, nil
	case "high", "xhigh", "max":
		return map[string]any{"thinkingLevel": "HIGH"}, nil
	default:
		return nil, errors.New("invalid LLM reasoning effort")
	}
}

func sanitizeGeminiSchema(value any) any {
	switch typed := value.(type) {
	case map[string]any:
		out := make(map[string]any, len(typed))
		for k, v := range typed {
			if k == "additionalProperties" || k == "$schema" {
				continue
			}
			out[k] = sanitizeGeminiSchema(v)
		}
		if t, ok := out["type"].(string); ok && strings.EqualFold(t, "object") {
			if _, hasProps := out["properties"]; !hasProps {
				out["properties"] = map[string]any{}
			}
		}
		return out
	case map[string]string:
		out := make(map[string]any, len(typed))
		for k, v := range typed {
			if k == "additionalProperties" || k == "$schema" {
				continue
			}
			out[k] = v
		}
		return out
	case []any:
		out := make([]any, len(typed))
		for i, v := range typed {
			out[i] = sanitizeGeminiSchema(v)
		}
		return out
	default:
		return value
	}
}

func parseGeminiResponse(data []byte) (Message, error) {
	var response struct {
		PromptFeedback struct {
			BlockReason string `json:"blockReason"`
		} `json:"promptFeedback"`
		Candidates []struct {
			FinishReason string         `json:"finishReason"`
			Content      jsontext.Value `json:"content"`
		} `json:"candidates"`
	}
	if err := json.Unmarshal(data, &response); err != nil {
		return Message{}, errors.New("invalid LLM response")
	}
	if response.PromptFeedback.BlockReason != "" {
		return Message{}, errors.New("LLM refused the request")
	}
	if len(response.Candidates) == 0 {
		return Message{}, errors.New("LLM returned no answer")
	}
	cand := response.Candidates[0]
	switch cand.FinishReason {
	case "SAFETY", "RECITATION", "PROHIBITED_CONTENT", "SPII", "BLOCKLIST":
		return Message{}, errors.New("LLM refused the request")
	case "MAX_TOKENS":
		return Message{}, errors.New("LLM answer exceeded token budget")
	case "MALFORMED_FUNCTION_CALL":
		return Message{}, errors.New("invalid LLM function call")
	}
	var content struct {
		Role  string `json:"role"`
		Parts []struct {
			Text         string `json:"text"`
			Thought      bool   `json:"thought"`
			FunctionCall *struct {
				ID   string         `json:"id"`
				Name string         `json:"name"`
				Args jsontext.Value `json:"args"`
			} `json:"functionCall"`
		} `json:"parts"`
	}
	if len(cand.Content) > 0 {
		if err := json.Unmarshal(cand.Content, &content); err != nil {
			return Message{}, errors.New("invalid LLM response")
		}
	}
	message := Message{Role: "assistant"}
	if len(cand.Content) > 0 && string(cand.Content) != "null" {
		rawCopy := make(jsontext.Value, len(cand.Content))
		copy(rawCopy, cand.Content)
		message.responseOutput = []jsontext.Value{rawCopy}
	}
	var text strings.Builder
	for i, part := range content.Parts {
		if part.Thought {
			continue
		}
		if part.Text != "" {
			text.WriteString(part.Text)
		}
		if part.FunctionCall != nil {
			if strings.TrimSpace(part.FunctionCall.Name) == "" {
				return Message{}, errors.New("invalid LLM function call")
			}
			args := "{}"
			if len(part.FunctionCall.Args) > 0 && string(part.FunctionCall.Args) != "null" {
				if !part.FunctionCall.Args.IsValid() {
					return Message{}, errors.New("invalid LLM function call")
				}
				args = string(part.FunctionCall.Args)
			}
			callID := cmp.Or(part.FunctionCall.ID, fmt.Sprintf("call_%d", i+1))
			message.ToolCalls = append(message.ToolCalls, ToolCall{
				ID:       callID,
				Type:     "function",
				Function: FunctionCall{Name: part.FunctionCall.Name, Arguments: args},
			})
		}
	}
	message.Content = text.String()
	if strings.TrimSpace(message.Content) == "" && len(message.ToolCalls) == 0 {
		return Message{}, errors.New("LLM returned no answer")
	}
	return message, nil
}
