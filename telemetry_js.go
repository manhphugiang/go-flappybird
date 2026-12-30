//go:build js && wasm

package main

import (
	"encoding/json"
	"net/http"
	"strings"
	"syscall/js"
)

func currentUsername() string {
	ls := js.Global().Get("localStorage")
	if ls.IsUndefined() || ls.IsNull() {
		return "guest"
	}
	v := ls.Call("getItem", "flappy_user")
	if v.IsUndefined() || v.IsNull() || strings.TrimSpace(v.String()) == "" {
		return "guest"
	}
	return strings.TrimSpace(v.String())
}

func sendTelemetry(payload map[string]any) {
	b, err := json.Marshal(payload)
	if err != nil {
		return
	}
	go func() {
		resp, err := http.Post("/api/event", "application/json", strings.NewReader(string(b)))
		if err == nil {
			resp.Body.Close()
		}
	}()
}

func reportGameStart() {
	sendTelemetry(map[string]any{
		"type":     "start",
		"username": currentUsername(),
	})
}

func reportGameOver(score int) {
	sendTelemetry(map[string]any{
		"type":     "gameover",
		"username": currentUsername(),
		"score":    score,
	})
}

func publishState(g *Game) {
	obs := g.Observation()
	js.Global().Set("flappyState", map[string]any{
		"obs":   []any{obs[0], obs[1], obs[2], obs[3]},
		"state": int(g.state),
		"score": g.score,
		"tick":  g.tick,
	})
}

func consumeBotFlap(g *Game) bool {
	global := js.Global()
	fn := global.Get("flappyBotDecide")
	if fn.Type() == js.TypeFunction {
		obs := g.Observation()
		res := fn.Invoke(
			[]any{obs[0], obs[1], obs[2], obs[3]},
			int(g.state),
			g.score,
			g.tick,
		)
		if res.Type() == js.TypeBoolean && res.Bool() {
			return true
		}
	}
	v := global.Get("flappyBotFlap")
	if v.Type() == js.TypeBoolean && v.Bool() {
		global.Set("flappyBotFlap", false)
		return true
	}
	return false
}
