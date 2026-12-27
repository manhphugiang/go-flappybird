//go:build gym

package main

import (
	"bufio"
	"encoding/json"
	"math/rand"
	"os"
	"time"
)

type gymCmd struct {
	Cmd    string `json:"cmd"`    // "reset" or "step"
	Action int    `json:"action"` // 0 = noop, 1 = flap
}

type gymResp struct {
	Obs    [4]float64 `json:"obs"`
	Reward float64    `json:"reward"`
	Done   bool       `json:"done"`
	Score  int        `json:"score"`
}

func main() {
	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	g := NewGame(rng, nil)
	g.startPlay()

	scanner := bufio.NewScanner(os.Stdin)
	enc := json.NewEncoder(os.Stdout)

	for scanner.Scan() {
		var req gymCmd
		if err := json.Unmarshal(scanner.Bytes(), &req); err != nil {
			continue
		}
		if req.Cmd == "reset" {
			g = NewGame(rng, nil)
			g.startPlay()
			_ = enc.Encode(gymResp{
				Obs:   g.Observation(),
				Score: g.score,
			})
			continue
		}
		prevScore := g.score
		g.Step(req.Action == 1)
		done := g.state == stateGameOver
		reward := 0.05
		if g.score > prevScore {
			reward = 1.0
		}
		if done {
			reward = -1.0
		}
		_ = enc.Encode(gymResp{
			Obs:    g.Observation(),
			Reward: reward,
			Done:   done,
			Score:  g.score,
		})
	}
}
