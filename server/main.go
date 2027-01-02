package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"mime"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/gorilla/websocket"
	"github.com/redis/go-redis/v9"
)

type gameEvent struct {
	Type      string `json:"type"`
	Username  string `json:"username"`
	Score     int64  `json:"score"`
	Timestamp string `json:"ts,omitempty"`
}

type leaderEntry struct {
	Username string `json:"username"`
	Score    int64  `json:"score"`
}

type statePayload struct {
	Leaderboard []leaderEntry `json:"leaderboard"`
	History     []gameEvent   `json:"history"`
	TotalUsers  int64         `json:"totalUsers"`
}

var (
	reqIndex      atomic.Int64
	reqWasm       atomic.Int64
	reqOther      atomic.Int64
	gamesStart    atomic.Int64
	gamesOver     atomic.Int64
	highScore     atomic.Int64
	rlTransitions atomic.Int64
)

type store struct {
	rdb *redis.Client

	// In-memory fallback if REDIS_ADDR is not configured
	mu          sync.RWMutex
	users       map[string]struct{}
	leaderboard map[string]int64
	history     []gameEvent
	subs        map[chan []byte]struct{}
	aiFrame     []byte
}

func newStore() *store {
	s := &store{
		users:       make(map[string]struct{}),
		leaderboard: make(map[string]int64),
		subs:        make(map[chan []byte]struct{}),
	}
	if addr := strings.TrimSpace(os.Getenv("REDIS_ADDR")); addr != "" {
		rdb := redis.NewClient(&redis.Options{Addr: addr})
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		if err := rdb.Ping(ctx).Err(); err != nil {
			log.Printf("Redis ping %s failed (%v); using in-memory store", addr, err)
		} else {
			log.Printf("Connected to Redis at %s", addr)
			s.rdb = rdb
		}
	}
	return s
}

func sanitizeUser(u string) string {
	u = strings.TrimSpace(u)
	if u == "" {
		return "guest"
	}
	if len(u) > 24 {
		u = u[:24]
	}
	return u
}

func (s *store) login(ctx context.Context, username string) error {
	u := sanitizeUser(username)
	if s.rdb != nil {
		pipe := s.rdb.Pipeline()
		pipe.SAdd(ctx, "flappy:users", u)
		pipe.HSet(ctx, "flappy:user:"+u, "last_seen", time.Now().UTC().Format(time.RFC3339))
		_, err := pipe.Exec(ctx)
		return err
	}
	s.mu.Lock()
	s.users[u] = struct{}{}
	s.mu.Unlock()
	return nil
}

func (s *store) recordLiveScore(ctx context.Context, username string, score int64) {
	u := sanitizeUser(username)
	ev := gameEvent{
		Type:      "live",
		Username:  u,
		Score:     score,
		Timestamp: time.Now().UTC().Format("15:04:05"),
	}
	payload, _ := json.Marshal(ev)

	if s.rdb != nil {
		pipe := s.rdb.Pipeline()
		pipe.SAdd(ctx, "flappy:users", u)
		pipe.ZAddArgs(ctx, "flappy:leaderboard", redis.ZAddArgs{
			GT:      true,
			Members: []redis.Z{{Score: float64(score), Member: u}},
		})
		pipe.Publish(ctx, "flappy:events", string(payload))
		_, _ = pipe.Exec(ctx)
		return
	}

	s.mu.Lock()
	s.users[u] = struct{}{}
	if score > s.leaderboard[u] {
		s.leaderboard[u] = score
	}
	for ch := range s.subs {
		select {
		case ch <- payload:
		default:
		}
	}
	s.mu.Unlock()
}

func (s *store) recordGameOver(ctx context.Context, username string, score int64) {
	u := sanitizeUser(username)
	ev := gameEvent{
		Type:      "gameover",
		Username:  u,
		Score:     score,
		Timestamp: time.Now().UTC().Format("15:04:05"),
	}
	payload, _ := json.Marshal(ev)

	if s.rdb != nil {
		pipe := s.rdb.Pipeline()
		pipe.SAdd(ctx, "flappy:users", u)
		pipe.ZAddArgs(ctx, "flappy:leaderboard", redis.ZAddArgs{
			GT:      true,
			Members: []redis.Z{{Score: float64(score), Member: u}},
		})
		pipe.LPush(ctx, "flappy:history", string(payload))
		pipe.LTrim(ctx, "flappy:history", 0, 29)
		pipe.Publish(ctx, "flappy:events", string(payload))
		_, _ = pipe.Exec(ctx)
		return
	}

	s.mu.Lock()
	s.users[u] = struct{}{}
	if score > s.leaderboard[u] {
		s.leaderboard[u] = score
	}
	s.history = append([]gameEvent{ev}, s.history...)
	if len(s.history) > 30 {
		s.history = s.history[:30]
	}
	for ch := range s.subs {
		select {
		case ch <- payload:
		default:
		}
	}
	s.mu.Unlock()
}

func (s *store) getState(ctx context.Context) statePayload {
	out := statePayload{
		Leaderboard: []leaderEntry{},
		History:     []gameEvent{},
	}
	if s.rdb != nil {
		zs, err := s.rdb.ZRevRangeWithScores(ctx, "flappy:leaderboard", 0, 9).Result()
		if err == nil {
			for _, z := range zs {
				out.Leaderboard = append(out.Leaderboard, leaderEntry{
					Username: fmt.Sprint(z.Member),
					Score:    int64(z.Score),
				})
			}
		}
		rawHist, err := s.rdb.LRange(ctx, "flappy:history", 0, 14).Result()
		if err == nil {
			for _, item := range rawHist {
				var ev gameEvent
				if json.Unmarshal([]byte(item), &ev) == nil {
					out.History = append(out.History, ev)
				}
			}
		}
		out.TotalUsers, _ = s.rdb.SCard(ctx, "flappy:users").Result()
		return out
	}

	s.mu.RLock()
	defer s.mu.RUnlock()
	for u, sc := range s.leaderboard {
		out.Leaderboard = append(out.Leaderboard, leaderEntry{Username: u, Score: sc})
	}
	// Simple sort descending
	for i := 0; i < len(out.Leaderboard); i++ {
		for j := i + 1; j < len(out.Leaderboard); j++ {
			if out.Leaderboard[j].Score > out.Leaderboard[i].Score {
				out.Leaderboard[i], out.Leaderboard[j] = out.Leaderboard[j], out.Leaderboard[i]
			}
		}
	}
	if len(out.Leaderboard) > 10 {
		out.Leaderboard = out.Leaderboard[:10]
	}
	limit := min(15, len(s.history))
	out.History = append(out.History, s.history[:limit]...)
	out.TotalUsers = int64(len(s.users))
	return out
}

func (s *store) userCount(ctx context.Context) int64 {
	if s.rdb != nil {
		n, _ := s.rdb.SCard(ctx, "flappy:users").Result()
		return n
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return int64(len(s.users))
}

func (s *store) setAIFrame(ctx context.Context, frame []byte) {
	if s.rdb != nil {
		_ = s.rdb.Set(ctx, "flappy:ai_frame", frame, 15*time.Second).Err()
		return
	}
	s.mu.Lock()
	s.aiFrame = append([]byte(nil), frame...)
	s.mu.Unlock()
}

func (s *store) getAIFrame(ctx context.Context) []byte {
	if s.rdb != nil {
		b, err := s.rdb.Get(ctx, "flappy:ai_frame").Bytes()
		if err == nil {
			return b
		}
		return nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.aiFrame
}

func main() {
	_ = mime.AddExtensionType(".wasm", "application/wasm")

	staticDir := os.Getenv("STATIC_DIR")
	if staticDir == "" {
		staticDir = "./static"
	}
	port := os.Getenv("PORT")
	if port == "" {
		port = "8080"
	}

	st := newStore()
	wasmETag := computeFileETag(filepath.Join(staticDir, "flappy.wasm"))
	fs := http.FileServer(http.Dir(staticDir))
	mux := http.NewServeMux()

	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
	})

	mux.HandleFunc("/api/login", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		var req struct {
			Username string `json:"username"`
		}
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 512)).Decode(&req); err != nil {
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		u := sanitizeUser(req.Username)
		_ = st.login(r.Context(), u)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]string{"username": u})
	})

	mux.HandleFunc("/api/state", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(st.getState(r.Context()))
	})

	mux.HandleFunc("/api/stream", func(w http.ResponseWriter, r *http.Request) {
		flusher, ok := w.(http.Flusher)
		if !ok {
			http.Error(w, "streaming unsupported", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")

		// Send initial snapshot
		initBytes, _ := json.Marshal(st.getState(r.Context()))
		fmt.Fprintf(w, "event: state\ndata: %s\n\n", initBytes)
		flusher.Flush()

		if st.rdb != nil {
			pubsub := st.rdb.Subscribe(r.Context(), "flappy:events")
			defer pubsub.Close()
			ch := pubsub.Channel()
			ticker := time.NewTicker(15 * time.Second)
			defer ticker.Stop()
			for {
				select {
				case <-r.Context().Done():
					return
				case msg, ok := <-ch:
					if !ok {
						return
					}
					stateBytes, _ := json.Marshal(st.getState(r.Context()))
					fmt.Fprintf(w, "event: update\ndata: %s\n\n", msg.Payload)
					fmt.Fprintf(w, "event: state\ndata: %s\n\n", stateBytes)
					flusher.Flush()
				case <-ticker.C:
					fmt.Fprintf(w, ": keepalive\n\n")
					flusher.Flush()
				}
			}
		}

		ch := make(chan []byte, 16)
		st.mu.Lock()
		st.subs[ch] = struct{}{}
		st.mu.Unlock()
		defer func() {
			st.mu.Lock()
			delete(st.subs, ch)
			st.mu.Unlock()
		}()
		for {
			select {
			case <-r.Context().Done():
				return
			case msg := <-ch:
				stateBytes, _ := json.Marshal(st.getState(r.Context()))
				fmt.Fprintf(w, "event: update\ndata: %s\n\n", msg)
				fmt.Fprintf(w, "event: state\ndata: %s\n\n", stateBytes)
				flusher.Flush()
			}
		}
	})

	mux.HandleFunc("/api/event", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		var ev gameEvent
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1024)).Decode(&ev); err != nil {
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		switch ev.Type {
		case "start":
			gamesStart.Add(1)
		case "live":
			for {
				cur := highScore.Load()
				if ev.Score <= cur || highScore.CompareAndSwap(cur, ev.Score) {
					break
				}
			}
			st.recordLiveScore(r.Context(), ev.Username, ev.Score)
		case "gameover":
			gamesOver.Add(1)
			for {
				cur := highScore.Load()
				if ev.Score <= cur || highScore.CompareAndSwap(cur, ev.Score) {
					break
				}
			}
			st.recordGameOver(r.Context(), ev.Username, ev.Score)
		}
		w.WriteHeader(http.StatusNoContent)
	})

	mux.HandleFunc("/api/ai-frame", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 512*1024))
		if err != nil || len(body) == 0 {
			http.Error(w, "bad frame", http.StatusBadRequest)
			return
		}
		st.setAIFrame(r.Context(), body)
		w.WriteHeader(http.StatusNoContent)
	})

	mux.HandleFunc("/api/ai-exp", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		var batch []json.RawMessage
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 256*1024)).Decode(&batch); err != nil {
			http.Error(w, "bad batch", http.StatusBadRequest)
			return
		}
		if len(batch) > 0 {
			rlTransitions.Add(int64(len(batch)))
			if st.rdb != nil {
				vals := make([]any, 0, len(batch))
				for _, item := range batch {
					vals = append(vals, string(item))
				}
				pipe := st.rdb.Pipeline()
				pipe.RPush(r.Context(), "flappy:rl:transitions", vals...)
				pipe.LTrim(r.Context(), "flappy:rl:transitions", -50000, -1)
				_, _ = pipe.Exec(r.Context())
			}
		}
		w.WriteHeader(http.StatusNoContent)
	})

	wsUpgrader := websocket.Upgrader{
		CheckOrigin: func(r *http.Request) bool { return true },
	}

	mux.HandleFunc("/api/ai-ws", func(w http.ResponseWriter, r *http.Request) {
		conn, err := wsUpgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()
		var n int64
		for {
			_, msg, err := conn.ReadMessage()
			if err != nil {
				return
			}
			if st.rdb != nil && len(msg) > 0 {
				_ = st.rdb.Publish(r.Context(), "flappy:live_frame", string(msg)).Err()
				n++
				if n%10 == 0 {
					_ = st.rdb.Set(r.Context(), "flappy:live_frame:latest", msg, 15*time.Second).Err()
				}
			}
		}
	})

	mux.HandleFunc("/api/ai-live", func(w http.ResponseWriter, r *http.Request) {
		flusher, ok := w.(http.Flusher)
		if !ok {
			http.Error(w, "streaming unsupported", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")
		w.Header().Set("X-Accel-Buffering", "no")

		if st.rdb == nil {
			http.Error(w, "redis unavailable", http.StatusServiceUnavailable)
			return
		}
		if latest, err := st.rdb.Get(r.Context(), "flappy:live_frame:latest").Result(); err == nil && latest != "" {
			fmt.Fprintf(w, "event: frame\ndata: %s\n\n", latest)
			flusher.Flush()
		}

		pubsub := st.rdb.Subscribe(r.Context(), "flappy:live_frame")
		defer pubsub.Close()
		ch := pubsub.Channel(redis.WithChannelSize(256))
		keepalive := time.NewTicker(15 * time.Second)
		defer keepalive.Stop()

		for {
			select {
			case <-r.Context().Done():
				return
			case msg, ok := <-ch:
				if !ok {
					return
				}
				fmt.Fprintf(w, "event: frame\ndata: %s\n\n", msg.Payload)
				flusher.Flush()
			case <-keepalive.C:
				fmt.Fprintf(w, ": keepalive\n\n")
				flusher.Flush()
			}
		}
	})

	mux.HandleFunc("/api/ai-stream", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "multipart/x-mixed-replace; boundary=frame")
		w.Header().Set("Cache-Control", "no-cache")
		flusher, _ := w.(http.Flusher)
		ticker := time.NewTicker(100 * time.Millisecond)
		defer ticker.Stop()

		for {
			select {
			case <-r.Context().Done():
				return
			case <-ticker.C:
				frame := st.getAIFrame(r.Context())
				if len(frame) == 0 {
					continue
				}
				fmt.Fprintf(w, "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n", len(frame))
				_, _ = w.Write(frame)
				_, _ = w.Write([]byte("\r\n"))
				if flusher != nil {
					flusher.Flush()
				}
			}
		}
	})

	mux.HandleFunc("/metrics", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		fmt.Fprintf(w, "# HELP flappy_http_requests_total Total HTTP requests by path.\n")
		fmt.Fprintf(w, "# TYPE flappy_http_requests_total counter\n")
		fmt.Fprintf(w, "flappy_http_requests_total{path=\"/\"} %d\n", reqIndex.Load())
		fmt.Fprintf(w, "flappy_http_requests_total{path=\"/flappy.wasm\"} %d\n", reqWasm.Load())
		fmt.Fprintf(w, "flappy_http_requests_total{path=\"other\"} %d\n", reqOther.Load())
		fmt.Fprintf(w, "# HELP flappy_games_started_total Total Flappy Bird runs started.\n")
		fmt.Fprintf(w, "# TYPE flappy_games_started_total counter\n")
		fmt.Fprintf(w, "flappy_games_started_total %d\n", gamesStart.Load())
		fmt.Fprintf(w, "# HELP flappy_games_finished_total Total Flappy Bird runs finished.\n")
		fmt.Fprintf(w, "# TYPE flappy_games_finished_total counter\n")
		fmt.Fprintf(w, "flappy_games_finished_total %d\n", gamesOver.Load())
		fmt.Fprintf(w, "# HELP flappy_high_score Highest score recorded on this pod.\n")
		fmt.Fprintf(w, "# TYPE flappy_high_score gauge\n")
		fmt.Fprintf(w, "flappy_high_score %d\n", highScore.Load())
		fmt.Fprintf(w, "# HELP flappy_registered_users Total unique players in Redis.\n")
		fmt.Fprintf(w, "# TYPE flappy_registered_users gauge\n")
		fmt.Fprintf(w, "flappy_registered_users %d\n", st.userCount(r.Context()))
		fmt.Fprintf(w, "# HELP flappy_rl_transitions_ingested_total Live online RL transitions received from Chromium actors.\n")
		fmt.Fprintf(w, "# TYPE flappy_rl_transitions_ingested_total counter\n")
		fmt.Fprintf(w, "flappy_rl_transitions_ingested_total %d\n", rlTransitions.Load())
	})

	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/", "/index.html":
			reqIndex.Add(1)
		case "/flappy.wasm":
			reqWasm.Add(1)
			if wasmETag != "" {
				w.Header().Set("ETag", wasmETag)
			}
			if strings.Contains(r.Header.Get("Accept-Encoding"), "gzip") {
				gzPath := filepath.Join(staticDir, "flappy.wasm.gz")
				if _, err := os.Stat(gzPath); err == nil {
					w.Header().Set("Content-Type", "application/wasm")
					w.Header().Set("Content-Encoding", "gzip")
					w.Header().Set("Vary", "Accept-Encoding")
					http.ServeFile(w, r, gzPath)
					return
				}
			}
		default:
			reqOther.Add(1)
		}
		fs.ServeHTTP(w, r)
	})

	log.Printf("Flappy Bird server listening on :%s (static=%s, wasm_etag=%s)", port, staticDir, wasmETag)
	log.Fatal(http.ListenAndServe(":"+port, mux))
}

func computeFileETag(path string) string {
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return ""
	}
	return fmt.Sprintf("\"%s\"", hex.EncodeToString(h.Sum(nil))[:16])
}
