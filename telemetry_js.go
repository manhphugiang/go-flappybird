//go:build js && wasm

package main

import (
	"encoding/json"
	"math"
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

func reportLiveScore(score int) {
	sendTelemetry(map[string]any{
		"type":     "live",
		"username": currentUsername(),
		"score":    score,
	})
}

func reportGameOver(score int) {
	sendTelemetry(map[string]any{
		"type":     "gameover",
		"username": currentUsername(),
		"score":    score,
	})
}

type wasmLiveFrame struct {
	Y     float64      `json:"y"`
	A     float64      `json:"a"`
	W     float64      `json:"w"`
	G     float64      `json:"g"`
	Score int          `json:"s"`
	Best  int          `json:"b"`
	State int          `json:"st"`
	Pipes [][3]float64 `json:"p"`
	Cloud [][3]float64 `json:"c"`
}

func round1f(v float64) float64 { return math.Round(v*10) / 10 }
func round2f(v float64) float64 { return math.Round(v*100) / 100 }

func publishState(g *Game) {
	global := js.Global()
	obs := g.Observation()
	global.Set("flappyState", map[string]any{
		"obs":   []any{obs[0], obs[1], obs[2], obs[3], obs[4]},
		"state": int(g.state),
		"score": g.score,
		"tick":  g.tick,
	})

	// If the AI browser spectator installed window.flappyOnFrame, emit compact
	// vector state synchronously on every game tick (zero JPEG overhead).
	onFrame := global.Get("flappyOnFrame")
	if onFrame.Type() == js.TypeFunction {
		pipes := make([][3]float64, 0, len(g.pipes))
		for _, p := range g.pipes {
			pipes = append(pipes, [3]float64{round1f(p.x), round1f(p.gapY), pipeGap})
		}
		clouds := make([][3]float64, 0, len(g.clouds))
		for _, c := range g.clouds {
			clouds = append(clouds, [3]float64{round1f(c.x), round1f(c.y), round2f(c.scale)})
		}
		frame := wasmLiveFrame{
			Y:     round1f(g.birdY),
			A:     round2f(g.birdAngle),
			W:     round2f(g.wingPhase),
			G:     round1f(g.groundOffset),
			Score: g.score,
			Best:  g.bestScore,
			State: int(g.state),
			Pipes: pipes,
			Cloud: clouds,
		}
		if b, err := json.Marshal(frame); err == nil {
			onFrame.Invoke(string(b))
		}
	}
}

func consumeBotFlap(g *Game) bool {
	global := js.Global()
	fn := global.Get("flappyBotDecide")
	if fn.Type() == js.TypeFunction {
		obs := g.Observation()
		res := fn.Invoke(
			[]any{obs[0], obs[1], obs[2], obs[3], obs[4]},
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

func applySpectateFrame(g *Game) bool {
	global := js.Global()
	reset := global.Get("flappyResetLocal")
	if reset.Type() == js.TypeBoolean && reset.Bool() {
		global.Set("flappyResetLocal", false)
		g.resetToTitle()
	}

	mode := global.Get("flappySpectateMode")
	if mode.Type() != js.TypeBoolean || !mode.Bool() {
		return false
	}

	raw := global.Get("flappySpectateJSON")
	if raw.Type() == js.TypeString && raw.String() != "" {
		var f wasmLiveFrame
		if err := json.Unmarshal([]byte(raw.String()), &f); err == nil {
			g.birdY = f.Y
			g.birdAngle = f.A
			g.wingPhase = f.W
			g.groundOffset = f.G
			g.score = f.Score
			g.bestScore = f.Best
			g.state = gameState(f.State)

			pipes := make([]pipePair, 0, len(f.Pipes))
			for _, p := range f.Pipes {
				pipes = append(pipes, pipePair{x: p[0], gapY: p[1]})
			}
			g.pipes = pipes

			if len(f.Cloud) > 0 {
				clouds := make([]cloud, 0, len(f.Cloud))
				for _, c := range f.Cloud {
					clouds = append(clouds, cloud{x: c[0], y: c[1], scale: c[2]})
				}
				g.clouds = clouds
			}
		}
	}
	return true
}
