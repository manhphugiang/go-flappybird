//go:build js && wasm

package main

import (
	"fmt"
	"net/http"
	"strings"
)

func reportGameStart() {
	go func() {
		resp, err := http.Post("/api/event", "application/json", strings.NewReader(`{"type":"start"}`))
		if err == nil {
			resp.Body.Close()
		}
	}()
}

func reportGameOver(score int) {
	go func() {
		body := fmt.Sprintf(`{"type":"gameover","score":%d}`, score)
		resp, err := http.Post("/api/event", "application/json", strings.NewReader(body))
		if err == nil {
			resp.Body.Close()
		}
	}()
}
