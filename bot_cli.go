//go:build bot

package main

import (
	"context"
	"encoding/json"
	"log"
	"math"
	"math/rand"
	"net/url"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/redis/go-redis/v9"
)

const (
	weightsKey     = "flappy:dqn:latest:weights"
	liveFrameChan  = "flappy:live_frame"
	liveFrameCache = "flappy:live_frame:latest"
	eventsChan     = "flappy:events"
	leaderboardKey = "flappy:leaderboard"
	historyKey     = "flappy:history"
	usersKey       = "flappy:users"
)

type mlpLayer struct {
	W     [][]float64 `json:"w"`
	B     []float64   `json:"b"`
	LnW   []float64   `json:"ln_w,omitempty"`
	LnB   []float64   `json:"ln_b,omitempty"`
	ReLU  bool        `json:"relu,omitempty"`
	Act   string      `json:"act,omitempty"`
	Slope float64     `json:"slope,omitempty"`
}

type dqnWeights struct {
	FrameSkip  int        `json:"frame_skip"`
	AvgScore   float64    `json:"avg_score"`
	MaxScore   int        `json:"max_score"`
	PromotedAt float64    `json:"promoted_at"`
	RunID      string     `json:"run_id"`
	Layers     []mlpLayer `json:"layers"`
}

func (m *dqnWeights) decide(obs [5]float64) bool {
	if m == nil || len(m.Layers) == 0 {
		return obs[3] < -0.02
	}
	x := []float64{obs[0], obs[1], obs[2], obs[3], obs[4]}
	if len(m.Layers[0].W) == 0 || len(m.Layers[0].W[0]) != len(x) {
		return obs[3] < -0.02
	}
	for _, layer := range m.Layers {
		n := len(layer.B)
		out := make([]float64, n)
		for i, b := range layer.B {
			sum := b
			row := layer.W[i]
			for j, w := range row {
				sum += w * x[j]
			}
			out[i] = sum
		}
		if len(layer.LnW) == n && len(layer.LnB) == n {
			var mean float64
			for _, v := range out {
				mean += v
			}
			mean /= float64(n)
			var vr float64
			for _, v := range out {
				d := v - mean
				vr += d * d
			}
			invStd := 1.0 / math.Sqrt(vr/float64(n)+1e-5)
			for i := range out {
				out[i] = layer.LnW[i]*((out[i]-mean)*invStd) + layer.LnB[i]
			}
		}
		if layer.Act == "leaky_relu" {
			slope := layer.Slope
			if slope == 0 {
				slope = 0.01
			}
			for i := range out {
				if out[i] < 0 {
					out[i] *= slope
				}
			}
		} else if layer.ReLU || layer.Act == "relu" {
			for i := range out {
				if out[i] < 0 {
					out[i] = 0
				}
			}
		}
		x = out
	}
	if len(x) < 2 {
		return false
	}
	return x[1] > x[0]
}

type liveFrame struct {
	Y     float64      `json:"y"`
	A     float64      `json:"a"`
	W     float64      `json:"w"`
	G     float64      `json:"g"`
	Score int          `json:"s"`
	Best  int          `json:"b"`
	State int          `json:"st"`
	Avg   float64      `json:"avg"`
	Pipes [][2]float64 `json:"p"`
	Cloud [][3]float64 `json:"c"`
}

type botGameEvent struct {
	Type      string `json:"type"`
	Username  string `json:"username"`
	Score     int64  `json:"score"`
	Timestamp string `json:"ts,omitempty"`
}

func parseRedisAddr() string {
	if addr := strings.TrimSpace(os.Getenv("REDIS_ADDR")); addr != "" {
		return addr
	}
	if raw := strings.TrimSpace(os.Getenv("REDIS_URL")); raw != "" {
		if u, err := url.Parse(raw); err == nil && u.Host != "" {
			return u.Host
		}
	}
	return "flappy-bird-redis.flappy-bird.svc.cluster.local:6379"
}

func loadWeights(ctx context.Context, rdb *redis.Client) (*dqnWeights, error) {
	raw, err := rdb.Get(ctx, weightsKey).Bytes()
	if err != nil {
		return nil, err
	}
	var w dqnWeights
	if err := json.Unmarshal(raw, &w); err != nil {
		return nil, err
	}
	if w.FrameSkip < 1 {
		w.FrameSkip = 3
	}
	return &w, nil
}

func updateLeaderboardLive(ctx context.Context, rdb *redis.Client, username string, score int) {
	ev := botGameEvent{
		Type:      "live",
		Username:  username,
		Score:     int64(score),
		Timestamp: time.Now().UTC().Format("15:04:05"),
	}
	payload, _ := json.Marshal(ev)
	pipe := rdb.Pipeline()
	pipe.SAdd(ctx, usersKey, username)
	pipe.ZAddArgs(ctx, leaderboardKey, redis.ZAddArgs{
		GT:      true,
		Members: []redis.Z{{Score: float64(score), Member: username}},
	})
	pipe.Publish(ctx, eventsChan, string(payload))
	_, _ = pipe.Exec(ctx)
}

func recordBotGameOver(ctx context.Context, rdb *redis.Client, username string, score int) {
	ev := botGameEvent{
		Type:      "gameover",
		Username:  username,
		Score:     int64(score),
		Timestamp: time.Now().UTC().Format("15:04:05"),
	}
	payload, _ := json.Marshal(ev)
	pipe := rdb.Pipeline()
	pipe.SAdd(ctx, usersKey, username)
	pipe.ZAddArgs(ctx, leaderboardKey, redis.ZAddArgs{
		GT:      true,
		Members: []redis.Z{{Score: float64(score), Member: username}},
	})
	pipe.LPush(ctx, historyKey, string(payload))
	pipe.LTrim(ctx, historyKey, 0, 29)
	pipe.Publish(ctx, eventsChan, string(payload))
	_, _ = pipe.Exec(ctx)
}

func round1(v float64) float64 {
	return math.Round(v*10) / 10
}

func round2(v float64) float64 {
	return math.Round(v*100) / 100
}

func main() {
	username := strings.TrimSpace(os.Getenv("BOT_USERNAME"))
	if username == "" {
		username = "ai_dqn_bot"
	}
	redisAddr := parseRedisAddr()
	rdb := redis.NewClient(&redis.Options{
		Addr:         redisAddr,
		ReadTimeout:  3 * time.Second,
		WriteTimeout: 3 * time.Second,
	})

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	for {
		if err := rdb.Ping(ctx).Err(); err == nil {
			break
		}
		log.Printf("Waiting for Redis at %s...", redisAddr)
		select {
		case <-ctx.Done():
			return
		case <-time.After(2 * time.Second):
		}
	}

	var model *dqnWeights
	var lastPromoted float64
	if w, err := loadWeights(ctx, rdb); err == nil {
		model = w
		lastPromoted = w.PromotedAt
		log.Printf("Loaded DQN weights from Redis (layers=%d, frame_skip=%d, eval_avg=%.2f, eval_max=%d)",
			len(w.Layers), w.FrameSkip, w.AvgScore, w.MaxScore)
	} else {
		log.Printf("No DQN weights in Redis yet (%v); using heuristic until champion is exported", err)
	}

	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	g := NewGame(rng, nil)
	g.startPlay()

	playTicks := 0
	deadTicks := 0
	sessionBest := 0
	lastReload := time.Now()

	ticker := time.NewTicker(time.Second / 60)
	defer ticker.Stop()
	log.Printf("Starting pure-Go 60Hz Flappy Bot (%s) -> Redis %s", username, redisAddr)

	for {
		select {
		case <-ctx.Done():
			log.Printf("Shutting down flappy-bot (sessionBest=%d)", sessionBest)
			return
		case <-ticker.C:
			if time.Since(lastReload) >= 15*time.Second {
				lastReload = time.Now()
				if w, err := loadWeights(ctx, rdb); err == nil && (model == nil || w.PromotedAt != lastPromoted) {
					model = w
					lastPromoted = w.PromotedAt
					log.Printf("Hot-reloaded DQN weights (frame_skip=%d, eval_avg=%.2f, eval_max=%d)",
						w.FrameSkip, w.AvgScore, w.MaxScore)
				}
			}

			frameSkip := 4
			modelAvg := 0.0
			if model != nil {
				frameSkip = model.FrameSkip
				modelAvg = model.AvgScore
			}

			prevState := g.state
			prevScore := g.score
			flap := false

			switch g.state {
			case stateTitle:
				playTicks = 0
				deadTicks = 0
				flap = true
			case stateGameOver:
				playTicks = 0
				deadTicks++
				if deadTicks > 25 {
					deadTicks = 0
					flap = true
				}
			case statePlaying:
				deadTicks = 0
				if playTicks%frameSkip == 0 {
					flap = model.decide(g.Observation())
				}
				playTicks++
			}

			g.Step(flap)

			if g.score > prevScore {
				if g.score > sessionBest {
					sessionBest = g.score
				}
				if g.score == 1 || g.score%25 == 0 {
					updateLeaderboardLive(ctx, rdb, username, g.score)
					if g.score%100 == 0 {
						log.Printf("[%s] live streak score=%d (session_best=%d)!", username, g.score, sessionBest)
					}
				}
			}

			if prevState == statePlaying && g.state == stateGameOver {
				recordBotGameOver(ctx, rdb, username, g.score)
				log.Printf("[%s] game over: score=%d (session_best=%d)", username, g.score, sessionBest)
			}

			pipes := make([][2]float64, 0, len(g.pipes))
			for _, p := range g.pipes {
				pipes = append(pipes, [2]float64{round1(p.x), round1(p.gapY)})
			}
			clouds := make([][3]float64, 0, len(g.clouds))
			for _, c := range g.clouds {
				clouds = append(clouds, [3]float64{round1(c.x), round1(c.y), round2(c.scale)})
			}

			frame := liveFrame{
				Y:     round1(g.birdY),
				A:     round2(g.birdAngle),
				W:     round2(g.wingPhase),
				G:     round1(g.groundOffset),
				Score: g.score,
				Best:  sessionBest,
				State: int(g.state),
				Avg:   round1(modelAvg),
				Pipes: pipes,
				Cloud: clouds,
			}
			if b, err := json.Marshal(frame); err == nil {
				_ = rdb.Publish(ctx, liveFrameChan, string(b)).Err()
				if g.tick%10 == 0 {
					_ = rdb.Set(ctx, liveFrameCache, b, 15*time.Second).Err()
				}
			}
		}
	}
}
