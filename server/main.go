package main

import (
	"encoding/json"
	"fmt"
	"log"
	"mime"
	"net/http"
	"os"
	"sync/atomic"
)

type gameEvent struct {
	Type  string `json:"type"`
	Score int64  `json:"score"`
}

var (
	reqIndex   atomic.Int64
	reqWasm    atomic.Int64
	reqOther   atomic.Int64
	gamesStart atomic.Int64
	gamesOver  atomic.Int64
	highScore  atomic.Int64
)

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

	fs := http.FileServer(http.Dir(staticDir))
	mux := http.NewServeMux()

	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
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
		case "gameover":
			gamesOver.Add(1)
			for {
				cur := highScore.Load()
				if ev.Score <= cur || highScore.CompareAndSwap(cur, ev.Score) {
					break
				}
			}
		}
		w.WriteHeader(http.StatusNoContent)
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
	})

	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/", "/index.html":
			reqIndex.Add(1)
		case "/flappy.wasm":
			reqWasm.Add(1)
		default:
			reqOther.Add(1)
		}
		fs.ServeHTTP(w, r)
	})

	log.Printf("Flappy Bird server listening on :%s (static=%s)", port, staticDir)
	log.Fatal(http.ListenAndServe(":"+port, mux))
}
