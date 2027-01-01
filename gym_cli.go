//go:build gym

package main

import (
	"bufio"
	"encoding/json"
	"math"
	"math/rand"
	"os"
	"time"
)

type gymCmd struct {
	Cmd       string `json:"cmd"`                  // "reset" or "step"
	Action    int    `json:"action"`               // 0 = noop, 1 = flap
	FrameSkip int    `json:"frame_skip,omitempty"` // ticks per step (default 1)
	Seed      *int64 `json:"seed,omitempty"`       // optional RNG seed on reset
}

type gymResp struct {
	Obs    [5]float64 `json:"obs"`
	Reward float64    `json:"reward"`
	Done   bool       `json:"done"`
	Score  int        `json:"score"`
	Tick   int        `json:"tick"`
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
			if req.Seed != nil {
				rng = rand.New(rand.NewSource(*req.Seed))
			}
			g = NewGame(rng, nil)
			g.startPlay()
			_ = enc.Encode(gymResp{
				Obs:   g.Observation(),
				Score: g.score,
				Tick:  g.tick,
			})
			continue
		}

		skip := req.FrameSkip
		if skip < 1 {
			skip = 1
		}

		prevScore := g.score
		hitCeiling := false
		for i := 0; i < skip; i++ {
			g.Step(i == 0 && req.Action == 1)
			if g.birdY <= birdRadius+0.5 {
				hitCeiling = true
			}
			if g.state == stateGameOver {
				break
			}
		}

		obs := g.Observation()
		done := g.state == stateGameOver
		var reward float64
		if done {
			reward = -5.0
		} else {
			// Shape reward toward staying aligned with the next pipe gap (obs[3] = dy)
			// and away from ceiling pinning, with a strong bonus per passed pipe.
			gapAlign := 1.0 - math.Min(1.0, math.Abs(obs[3])*3.0)
			reward = 0.08 + 0.12*gapAlign
			if hitCeiling {
				reward -= 0.15
			}
			if g.score > prevScore {
				reward += 5.0 * float64(g.score-prevScore)
			}
		}

		_ = enc.Encode(gymResp{
			Obs:    obs,
			Reward: reward,
			Done:   done,
			Score:  g.score,
			Tick:   g.tick,
		})
	}
}
