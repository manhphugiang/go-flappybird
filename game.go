package main

import (
	"math"
	"math/rand"

	"github.com/hajimehoshi/ebiten/v2"
	"github.com/hajimehoshi/ebiten/v2/inpututil"
)

const (
	screenWidth  = 400
	screenHeight = 640
	groundHeight = 84

	birdX      = 104.0
	birdRadius = 15.0

	gravity      = 0.42
	flapVelocity = -6.2
	maxFallSpeed = 10.5

	pipeWidth                = 64.0
	pipeGap                  = 148.0
	pipeSpeed                = 2.6
	pipeSpacing              = 260.0
	movingPipeScoreThreshold = 0
)

type gameState int

const (
	stateTitle gameState = iota
	statePlaying
	stateGameOver
)

type pipePair struct {
	x      float64
	gapY   float64 // center Y of the gap
	velY   float64 // vertical speed (active at score >= 50)
	passed bool
}

type cloud struct {
	x     float64
	y     float64
	scale float64
	speed float64
}

// SoundPlayer abstracts sound playback so game logic stays testable without audio hardware.
type SoundPlayer interface {
	PlayFlap()
	PlayScore()
	PlayHit()
}

// Game implements ebiten.Game for Flappy Bird.
type Game struct {
	state        gameState
	birdY        float64
	birdVel      float64
	birdAngle    float64
	wingPhase    float64
	groundOffset float64

	pipes  []pipePair
	clouds []cloud

	score         int
	bestScore     int
	gameOverTimer int
	tick          int

	rng      *rand.Rand
	sound    SoundPlayer
	renderer *renderer
}

// NewGame initializes a new Flappy Bird game instance.
func NewGame(rng *rand.Rand, sound SoundPlayer) *Game {
	if rng == nil {
		rng = rand.New(rand.NewSource(42))
	}
	g := &Game{
		rng:   rng,
		sound: sound,
	}
	g.initClouds()
	g.resetToTitle()
	return g
}

func (g *Game) initClouds() {
	g.clouds = []cloud{
		{x: 60, y: 95, scale: 1.0, speed: 0.35},
		{x: 210, y: 65, scale: 0.8, speed: 0.25},
		{x: 340, y: 130, scale: 1.15, speed: 0.42},
	}
}

func (g *Game) resetToTitle() {
	g.state = stateTitle
	g.birdY = float64(screenHeight-groundHeight) * 0.46
	g.birdVel = 0
	g.birdAngle = 0
	g.pipes = nil
	g.score = 0
	g.gameOverTimer = 0
}

func (g *Game) startPlay() {
	g.state = statePlaying
	g.birdY = float64(screenHeight-groundHeight) * 0.46
	g.birdVel = flapVelocity
	g.birdAngle = -0.45
	g.pipes = nil
	g.score = 0
	g.gameOverTimer = 0
	g.spawnPipe(float64(screenWidth) + 80)
	if g.sound != nil {
		g.sound.PlayFlap()
	}
	reportGameStart()
}

func (g *Game) spawnPipe(x float64) {
	playableHeight := float64(screenHeight - groundHeight)
	minGapY := pipeGap/2 + 64
	maxGapY := playableHeight - pipeGap/2 - 64
	gapY := minGapY + g.rng.Float64()*(maxGapY-minGapY)
	velY := 0.0
	if g.score >= movingPipeScoreThreshold {
		speed := 0.9 + math.Min(0.9, float64(g.score-movingPipeScoreThreshold)*0.006)
		if g.rng.Intn(2) == 0 {
			velY = -speed
		} else {
			velY = speed
		}
	}
	g.pipes = append(g.pipes, pipePair{
		x:    x,
		gapY: gapY,
		velY: velY,
	})
}

func flapTriggered() bool {
	if inpututil.IsKeyJustPressed(ebiten.KeySpace) ||
		inpututil.IsKeyJustPressed(ebiten.KeyArrowUp) ||
		inpututil.IsKeyJustPressed(ebiten.KeyW) {
		return true
	}
	if inpututil.IsMouseButtonJustPressed(ebiten.MouseButtonLeft) {
		return true
	}
	if len(inpututil.AppendJustPressedTouchIDs(nil)) > 0 {
		return true
	}
	return false
}

// Update advances the game state by one tick (1/60s).
func (g *Game) Update() error {
	if applySpectateFrame(g) {
		return nil
	}
	g.Step(flapTriggered() || consumeBotFlap(g))
	publishState(g)
	return nil
}

// Step advances the game simulation by one tick given whether a flap input occurred.
func (g *Game) Step(flap bool) {
	g.tick++

	for i := range g.clouds {
		g.clouds[i].x -= g.clouds[i].speed
		if g.clouds[i].x < -90 {
			g.clouds[i].x = screenWidth + 70
		}
	}

	switch g.state {
	case stateTitle:
		g.groundOffset = math.Mod(g.groundOffset+pipeSpeed, 24)
		g.wingPhase += 0.22
		g.birdY = float64(screenHeight-groundHeight)*0.46 + math.Sin(float64(g.tick)*0.08)*8
		g.birdAngle = 0
		if flap {
			g.startPlay()
		}

	case statePlaying:
		g.groundOffset = math.Mod(g.groundOffset+pipeSpeed, 24)
		g.wingPhase += 0.30

		if flap {
			g.birdVel = flapVelocity
			if g.sound != nil {
				g.sound.PlayFlap()
			}
		} else {
			g.birdVel += gravity
			if g.birdVel > maxFallSpeed {
				g.birdVel = maxFallSpeed
			}
		}
		g.birdY += g.birdVel

		// Smoothly tilt bird nose up on flap and down on fall.
		targetAngle := math.Max(-0.48, math.Min(math.Pi/2.2, g.birdVel*0.09))
		g.birdAngle += (targetAngle - g.birdAngle) * 0.25

		// Prevent flying above the top of the screen.
		if g.birdY < birdRadius {
			g.birdY = birdRadius
			g.birdVel = 0
		}

		// Move pipes (horizontally + vertically when score >= 50) and spawn new ones.
		playableHeight := float64(screenHeight - groundHeight)
		minGapY := pipeGap/2 + 64
		maxGapY := playableHeight - pipeGap/2 - 64
		for i := range g.pipes {
			g.pipes[i].x -= pipeSpeed
			if g.pipes[i].velY != 0 {
				g.pipes[i].gapY += g.pipes[i].velY
				if g.pipes[i].gapY < minGapY {
					g.pipes[i].gapY = minGapY
					g.pipes[i].velY = -g.pipes[i].velY
				} else if g.pipes[i].gapY > maxGapY {
					g.pipes[i].gapY = maxGapY
					g.pipes[i].velY = -g.pipes[i].velY
				}
			}
			if !g.pipes[i].passed && g.pipes[i].x+pipeWidth/2 < birdX {
				g.pipes[i].passed = true
				g.score++
				if g.score > g.bestScore {
					g.bestScore = g.score
				}
				if g.score == 1 || g.score%25 == 0 {
					reportLiveScore(g.score)
				}
				if g.sound != nil {
					g.sound.PlayScore()
				}
			}
		}

		// Remove off-screen pipes.
		if len(g.pipes) > 0 && g.pipes[0].x+pipeWidth < -10 {
			g.pipes = g.pipes[1:]
		}

		// Spawn next pipe when the rightmost pipe has moved far enough left.
		if len(g.pipes) == 0 || (float64(screenWidth)-g.pipes[len(g.pipes)-1].x) >= pipeSpacing {
			spawnX := float64(screenWidth) + 20
			if len(g.pipes) > 0 {
				spawnX = g.pipes[len(g.pipes)-1].x + pipeSpacing
			}
			g.spawnPipe(spawnX)
		}

		if g.checkCollision() {
			g.state = stateGameOver
			g.gameOverTimer = 0
			if g.sound != nil {
				g.sound.PlayHit()
			}
			reportGameOver(g.score)
		}

	case stateGameOver:
		g.gameOverTimer++
		groundY := float64(screenHeight - groundHeight)
		if g.birdY+birdRadius < groundY {
			g.birdVel = math.Min(maxFallSpeed, g.birdVel+gravity)
			g.birdY = math.Min(groundY-birdRadius, g.birdY+g.birdVel)
			g.birdAngle = math.Min(math.Pi/2, g.birdAngle+0.12)
		}
		// Small cooldown before accepting restart input.
		if g.gameOverTimer > 20 && flap {
			g.startPlay()
		}
	}
}

func (g *Game) checkCollision() bool {
	groundY := float64(screenHeight - groundHeight)
	if g.birdY+birdRadius >= groundY {
		g.birdY = groundY - birdRadius
		return true
	}

	// Slightly forgiving hitbox radius compared to visual radius.
	hitR := birdRadius - 2.5
	for _, p := range g.pipes {
		topPipeBottom := p.gapY - pipeGap/2
		bottomPipeTop := p.gapY + pipeGap/2

		if circleIntersectsRect(birdX, g.birdY, hitR, p.x, 0, pipeWidth, topPipeBottom) {
			return true
		}
		if circleIntersectsRect(birdX, g.birdY, hitR, p.x, bottomPipeTop, pipeWidth, groundY-bottomPipeTop) {
			return true
		}
	}
	return false
}

func circleIntersectsRect(cx, cy, r, rx, ry, rw, rh float64) bool {
	closestX := math.Max(rx, math.Min(cx, rx+rw))
	closestY := math.Max(ry, math.Min(cy, ry+rh))
	dx := cx - closestX
	dy := cy - closestY
	return dx*dx+dy*dy < r*r
}

// Layout returns the logical screen dimensions.
func (g *Game) Layout(outsideWidth, outsideHeight int) (int, int) {
	return screenWidth, screenHeight
}

// Observation returns normalized [birdY, birdVel, dx, dy, pipeVelY] for RL agents.
func (g *Game) Observation() [5]float64 {
	playableH := float64(screenHeight - groundHeight)
	dx := 1.0
	dy := 0.0
	pipeVelY := 0.0
	for _, p := range g.pipes {
		if p.x+pipeWidth >= birdX-birdRadius {
			dx = (p.x + pipeWidth - birdX) / float64(screenWidth)
			dy = (p.gapY - g.birdY) / playableH
			pipeVelY = p.velY / 2.0
			break
		}
	}
	return [5]float64{
		g.birdY / playableH,
		g.birdVel / maxFallSpeed,
		dx,
		dy,
		pipeVelY,
	}
}
