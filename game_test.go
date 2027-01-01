package main

import (
	"math/rand"
	"testing"
)

type spySound struct {
	flaps  int
	scores int
	hits   int
}

func (s *spySound) PlayFlap()  { s.flaps++ }
func (s *spySound) PlayScore() { s.scores++ }
func (s *spySound) PlayHit()   { s.hits++ }

func TestStartAndFlapPhysics(t *testing.T) {
	sound := &spySound{}
	g := NewGame(rand.New(rand.NewSource(1)), sound)

	if g.state != stateTitle {
		t.Fatalf("expected initial stateTitle, got %v", g.state)
	}

	// Flap from title starts playing.
	g.Step(true)
	if g.state != statePlaying {
		t.Fatalf("expected statePlaying after flap, got %v", g.state)
	}
	if sound.flaps != 1 {
		t.Fatalf("expected 1 flap sound, got %d", sound.flaps)
	}

	yAfterStart := g.birdY
	// Bird initially rises from the flap impulse.
	for range 5 {
		g.Step(false)
	}
	if g.birdY >= yAfterStart {
		t.Fatalf("expected bird to rise after flap: start=%v, now=%v", yAfterStart, g.birdY)
	}

	// Without further flapping, gravity eventually pulls the bird below its start height.
	for range 45 {
		g.Step(false)
	}
	if g.birdY <= yAfterStart {
		t.Fatalf("expected bird to fall under gravity: start=%v, now=%v", yAfterStart, g.birdY)
	}
}

func TestScoringWhenPassingPipe(t *testing.T) {
	sound := &spySound{}
	g := NewGame(rand.New(rand.NewSource(1)), sound)
	g.state = statePlaying
	g.birdY = 250
	g.birdVel = 0
	// Place a pipe just ahead of the bird with its gap centered at birdY.
	g.pipes = []pipePair{
		{x: birdX - pipeWidth/2 + 1, gapY: 250},
	}

	g.Step(false)
	if g.score != 1 || g.bestScore != 1 {
		t.Fatalf("expected score=1 and bestScore=1, got score=%d best=%d", g.score, g.bestScore)
	}
	if sound.scores != 1 {
		t.Fatalf("expected 1 score sound, got %d", sound.scores)
	}
}

func TestPipeCollisionAndRestart(t *testing.T) {
	sound := &spySound{}
	g := NewGame(rand.New(rand.NewSource(1)), sound)
	g.state = statePlaying
	g.birdY = 80
	g.birdVel = 0
	// Place a pipe overlapping the bird, with the gap far below.
	g.pipes = []pipePair{
		{x: birdX - pipeWidth/2, gapY: 400},
	}

	g.Step(false)
	if g.state != stateGameOver {
		t.Fatalf("expected stateGameOver on pipe collision, got %v", g.state)
	}
	if sound.hits != 1 {
		t.Fatalf("expected 1 hit sound, got %d", sound.hits)
	}

	// Flap immediately during cooldown should not restart.
	g.Step(true)
	if g.state != stateGameOver {
		t.Fatalf("expected stateGameOver during restart cooldown, got %v", g.state)
	}

	// Advance past cooldown, then flap to restart.
	for range 25 {
		g.Step(false)
	}
	g.Step(true)
	if g.state != statePlaying {
		t.Fatalf("expected statePlaying after restart flap, got %v", g.state)
	}
	if g.score != 0 {
		t.Fatalf("expected score reset to 0 on restart, got %d", g.score)
	}
}

func TestGroundCollision(t *testing.T) {
	sound := &spySound{}
	g := NewGame(rand.New(rand.NewSource(1)), sound)
	g.state = statePlaying
	g.birdY = float64(screenHeight-groundHeight) - birdRadius + 1
	g.birdVel = 2

	g.Step(false)
	if g.state != stateGameOver {
		t.Fatalf("expected stateGameOver on ground collision, got %v", g.state)
	}
}

func TestMovingPipesFromStart(t *testing.T) {
	g := NewGame(rand.New(rand.NewSource(7)), nil)
	g.state = statePlaying
	g.score = 0
	g.pipes = nil
	g.spawnPipe(300)
	if g.pipes[0].velY == 0 {
		t.Fatalf("expected moving pipe right from score 0, got velY=0")
	}
	baseSpeed := g.pipes[0].velY
	if baseSpeed < 0 {
		baseSpeed = -baseSpeed
	}
	startGapY := g.pipes[0].gapY
	g.birdY = startGapY
	g.birdVel = 0
	g.Step(false)
	if g.pipes[0].gapY == startGapY {
		t.Fatalf("expected moving pipe gapY to change on Step")
	}

	g.score = 100
	g.pipes = nil
	g.spawnPipe(300)
	highSpeed := g.pipes[0].velY
	if highSpeed < 0 {
		highSpeed = -highSpeed
	}
	if highSpeed <= baseSpeed {
		t.Fatalf("expected pipe speed to ramp with score: score0=%v score100=%v", baseSpeed, highSpeed)
	}
}
