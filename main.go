//go:build !gym && !bot

package main

import (
	"log"
	"math/rand"
	"time"

	"github.com/hajimehoshi/ebiten/v2"
)

func main() {
	ebiten.SetWindowSize(screenWidth, screenHeight)
	ebiten.SetWindowTitle("Flappy Bird - Ebitengine")
	ebiten.SetWindowResizingMode(ebiten.WindowResizingModeEnabled)

	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	sound := newSynthSound()
	game := NewGame(rng, sound)

	if err := ebiten.RunGame(game); err != nil {
		log.Fatal(err)
	}
}
