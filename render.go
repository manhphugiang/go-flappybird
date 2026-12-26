package main

import (
	"bytes"
	"fmt"
	"image/color"
	"math"

	"github.com/hajimehoshi/ebiten/v2"
	"github.com/hajimehoshi/ebiten/v2/text/v2"
	"github.com/hajimehoshi/ebiten/v2/vector"
	"golang.org/x/image/font/gofont/gobold"
)

var (
	colSkyTop       = color.RGBA{112, 197, 206, 255}
	colSkyHorizon   = color.RGBA{168, 228, 232, 255}
	colCityFar      = color.RGBA{140, 208, 212, 255}
	colCityWindow   = color.RGBA{176, 228, 230, 255}
	colCloud        = color.RGBA{248, 252, 255, 235}
	colPipeBody     = color.RGBA{115, 191, 46, 255}
	colPipeLight    = color.RGBA{156, 224, 86, 255}
	colPipeDark     = color.RGBA{83, 148, 28, 255}
	colPipeBorder   = color.RGBA{46, 72, 24, 255}
	colGroundTop    = color.RGBA{115, 191, 46, 255}
	colGroundStripe = color.RGBA{156, 224, 86, 255}
	colGroundDirt   = color.RGBA{222, 216, 149, 255}
	colGroundDark   = color.RGBA{204, 194, 120, 255}
	colBirdBody     = color.RGBA{247, 208, 44, 255}
	colBirdBelly    = color.RGBA{252, 238, 152, 255}
	colBirdWing     = color.RGBA{255, 250, 224, 255}
	colBirdBeak     = color.RGBA{240, 108, 36, 255}
	colBirdOutline  = color.RGBA{64, 48, 24, 255}
	colCardBg       = color.RGBA{222, 216, 149, 255}
	colCardBorder   = color.RGBA{84, 56, 32, 255}
	colShadow       = color.RGBA{0, 0, 0, 140}
)

type renderer struct {
	fontSource *text.GoTextFaceSource
	scoreFace  *text.GoTextFace
	titleFace  *text.GoTextFace
	subFace    *text.GoTextFace
	birdImg    *ebiten.Image
}

func newRenderer() *renderer {
	src, err := text.NewGoTextFaceSource(bytes.NewReader(gobold.TTF))
	if err != nil {
		panic(err)
	}
	return &renderer{
		fontSource: src,
		scoreFace:  &text.GoTextFace{Source: src, Size: 42},
		titleFace:  &text.GoTextFace{Source: src, Size: 34},
		subFace:    &text.GoTextFace{Source: src, Size: 16},
		birdImg:    ebiten.NewImage(48, 48),
	}
}

// Draw renders the entire game frame.
func (g *Game) Draw(screen *ebiten.Image) {
	if g.renderer == nil {
		g.renderer = newRenderer()
	}
	g.renderer.drawSky(screen)
	g.renderer.drawClouds(screen, g.clouds)
	g.renderer.drawCityscape(screen)
	g.renderer.drawPipes(screen, g.pipes)
	g.renderer.drawGround(screen, g.groundOffset)
	g.renderer.drawBird(screen, birdX, g.birdY, g.birdAngle, g.wingPhase)

	switch g.state {
	case stateTitle:
		g.renderer.drawTitleOverlay(screen, g.bestScore)
	case statePlaying:
		g.renderer.drawScore(screen, g.score)
	case stateGameOver:
		g.renderer.drawScore(screen, g.score)
		g.renderer.drawGameOverOverlay(screen, g.score, g.bestScore)
	}
}

func (r *renderer) drawSky(screen *ebiten.Image) {
	screen.Fill(colSkyTop)
	vector.FillRect(screen, 0, float32(screenHeight-groundHeight-140), screenWidth, 140, colSkyHorizon, false)
}

func (r *renderer) drawClouds(screen *ebiten.Image, clouds []cloud) {
	for _, c := range clouds {
		cx := float32(c.x)
		cy := float32(c.y)
		s := float32(c.scale)
		vector.FillCircle(screen, cx, cy, 18*s, colCloud, true)
		vector.FillCircle(screen, cx-16*s, cy+5*s, 14*s, colCloud, true)
		vector.FillCircle(screen, cx+17*s, cy+4*s, 15*s, colCloud, true)
		vector.FillRect(screen, cx-18*s, cy+2*s, 36*s, 16*s, colCloud, false)
	}
}

func (r *renderer) drawCityscape(screen *ebiten.Image) {
	groundY := float32(screenHeight - groundHeight)
	buildings := []struct {
		x, w, h float32
	}{
		{0, 36, 72}, {38, 28, 54}, {68, 42, 88}, {112, 30, 62},
		{144, 46, 96}, {192, 32, 58}, {226, 40, 80}, {268, 34, 66},
		{304, 44, 90}, {350, 50, 64},
	}
	for _, b := range buildings {
		by := groundY - b.h
		vector.FillRect(screen, b.x, by, b.w, b.h, colCityFar, false)
		for wy := by + 8; wy < groundY-12; wy += 14 {
			for wx := b.x + 6; wx < b.x+b.w-8; wx += 10 {
				vector.FillRect(screen, wx, wy, 5, 7, colCityWindow, false)
			}
		}
	}
}

func (r *renderer) drawPipes(screen *ebiten.Image, pipes []pipePair) {
	groundY := float32(screenHeight - groundHeight)
	for _, p := range pipes {
		x := float32(p.x)
		w := float32(pipeWidth)
		topH := float32(p.gapY - pipeGap/2)
		botY := float32(p.gapY + pipeGap/2)
		botH := groundY - botY

		if topH > 0 {
			r.drawSinglePipe(screen, x, 0, w, topH, true)
		}
		if botH > 0 {
			r.drawSinglePipe(screen, x, botY, w, botH, false)
		}
	}
}

func (r *renderer) drawSinglePipe(screen *ebiten.Image, x, y, w, h float32, isTop bool) {
	// Main pipe shaft.
	vector.FillRect(screen, x, y, w, h, colPipeBody, false)
	vector.FillRect(screen, x+6, y, 10, h, colPipeLight, false)
	vector.FillRect(screen, x+w-14, y, 10, h, colPipeDark, false)
	vector.StrokeRect(screen, x, y, w, h, 2, colPipeBorder, false)

	// Pipe lip/cap.
	const capH = float32(26)
	const capOverhang = float32(5)
	capX := x - capOverhang
	capW := w + capOverhang*2
	capY := y
	if isTop {
		capY = y + h - capH
	}
	vector.FillRect(screen, capX, capY, capW, capH, colPipeBody, false)
	vector.FillRect(screen, capX+7, capY+2, 10, capH-4, colPipeLight, false)
	vector.FillRect(screen, capX+capW-15, capY+2, 10, capH-4, colPipeDark, false)
	vector.StrokeRect(screen, capX, capY, capW, capH, 2, colPipeBorder, false)
}

func (r *renderer) drawGround(screen *ebiten.Image, offset float64) {
	groundY := float32(screenHeight - groundHeight)
	// Dirt base.
	vector.FillRect(screen, 0, groundY, screenWidth, groundHeight, colGroundDirt, false)
	vector.FillRect(screen, 0, groundY+20, screenWidth, 6, colGroundDark, false)

	// Top grass strip.
	vector.FillRect(screen, 0, groundY, screenWidth, 18, colGroundTop, false)
	for x := -float32(offset); x < screenWidth+24; x += 24 {
		vector.FillRect(screen, x, groundY+2, 12, 14, colGroundStripe, false)
	}
	vector.FillRect(screen, 0, groundY, screenWidth, 3, colPipeBorder, false)
	vector.FillRect(screen, 0, groundY+18, screenWidth, 2, colPipeBorder, false)
}

func (r *renderer) drawBird(screen *ebiten.Image, x, y, angle, wingPhase float64) {
	r.birdImg.Clear()
	const cx, cy = float32(24), float32(24)

	// Outer outline + body.
	vector.FillCircle(r.birdImg, cx, cy, float32(birdRadius+1.5), colBirdOutline, true)
	vector.FillCircle(r.birdImg, cx, cy, float32(birdRadius), colBirdBody, true)
	vector.FillCircle(r.birdImg, cx-2, cy+4, float32(birdRadius-4), colBirdBelly, true)

	// Eye.
	vector.FillCircle(r.birdImg, cx+6, cy-4, 5.5, color.White, true)
	vector.FillCircle(r.birdImg, cx+7.5, cy-4, 2.3, colBirdOutline, true)

	// Beak.
	vector.FillRect(r.birdImg, cx+10, cy-1, 11, 5, colBirdBeak, false)
	vector.FillRect(r.birdImg, cx+10, cy+4, 9, 4, color.RGBA{214, 78, 22, 255}, false)

	// Animated wing.
	wingOffset := float32(math.Sin(wingPhase) * 4)
	vector.FillCircle(r.birdImg, cx-5, cy+1+wingOffset, 6.5, colBirdOutline, true)
	vector.FillCircle(r.birdImg, cx-5, cy+1+wingOffset, 5, colBirdWing, true)

	op := &ebiten.DrawImageOptions{}
	op.GeoM.Translate(-24, -24)
	op.GeoM.Rotate(angle)
	op.GeoM.Translate(x, y)
	screen.DrawImage(r.birdImg, op)
}

func (r *renderer) drawCenteredText(screen *ebiten.Image, msg string, face *text.GoTextFace, cx, cy float64, clr color.Color) {
	// Drop shadow.
	shadowOp := &text.DrawOptions{}
	shadowOp.GeoM.Translate(cx+2, cy+2)
	shadowOp.PrimaryAlign = text.AlignCenter
	shadowOp.SecondaryAlign = text.AlignCenter
	shadowOp.ColorScale.ScaleWithColor(colShadow)
	text.Draw(screen, msg, face, shadowOp)

	op := &text.DrawOptions{}
	op.GeoM.Translate(cx, cy)
	op.PrimaryAlign = text.AlignCenter
	op.SecondaryAlign = text.AlignCenter
	op.ColorScale.ScaleWithColor(clr)
	text.Draw(screen, msg, face, op)
}

func (r *renderer) drawScore(screen *ebiten.Image, score int) {
	r.drawCenteredText(screen, fmt.Sprintf("%d", score), r.scoreFace, screenWidth/2, 64, color.White)
}

func (r *renderer) drawTitleOverlay(screen *ebiten.Image, best int) {
	r.drawCenteredText(screen, "FLAPPY BIRD", r.titleFace, screenWidth/2, 136, color.White)
	r.drawCenteredText(screen, "Press SPACE or Click to Flap", r.subFace, screenWidth/2, 360, color.White)
	if best > 0 {
		r.drawCenteredText(screen, fmt.Sprintf("Best Score: %d", best), r.subFace, screenWidth/2, 396, color.RGBA{255, 240, 150, 255})
	}
}

func (r *renderer) drawGameOverOverlay(screen *ebiten.Image, score, best int) {
	const cardW = float32(280)
	const cardH = float32(160)
	cardX := float32(screenWidth)/2 - cardW/2
	cardY := float32(200)

	r.drawCenteredText(screen, "GAME OVER", r.titleFace, screenWidth/2, 152, color.RGBA{255, 236, 179, 255})

	// Scoreboard card.
	vector.FillRect(screen, cardX+4, cardY+4, cardW, cardH, colShadow, false)
	vector.FillRect(screen, cardX, cardY, cardW, cardH, colCardBg, false)
	vector.StrokeRect(screen, cardX, cardY, cardW, cardH, 3, colCardBorder, false)

	// Medal on the left of the card.
	medalColor := color.RGBA{180, 172, 130, 255}
	medalLabel := "NONE"
	switch {
	case score >= 40:
		medalColor = color.RGBA{225, 242, 255, 255}
		medalLabel = "PLATINUM"
	case score >= 20:
		medalColor = color.RGBA{255, 215, 64, 255}
		medalLabel = "GOLD"
	case score >= 10:
		medalColor = color.RGBA{214, 220, 228, 255}
		medalLabel = "SILVER"
	case score >= 5:
		medalColor = color.RGBA{205, 127, 50, 255}
		medalLabel = "BRONZE"
	}
	vector.FillCircle(screen, cardX+64, cardY+78, 26, colCardBorder, true)
	vector.FillCircle(screen, cardX+64, cardY+78, 23, medalColor, true)
	r.drawCenteredText(screen, medalLabel, &text.GoTextFace{Source: r.fontSource, Size: 11}, float64(cardX+64), float64(cardY+120), colCardBorder)

	// Score & Best on the right.
	r.drawCenteredText(screen, "SCORE", r.subFace, float64(cardX+196), float64(cardY+38), colCardBorder)
	r.drawCenteredText(screen, fmt.Sprintf("%d", score), r.titleFace, float64(cardX+196), float64(cardY+68), color.White)
	r.drawCenteredText(screen, "BEST", r.subFace, float64(cardX+196), float64(cardY+104), colCardBorder)
	r.drawCenteredText(screen, fmt.Sprintf("%d", best), r.subFace, float64(cardX+196), float64(cardY+132), color.White)

	r.drawCenteredText(screen, "Press SPACE or Click to Restart", r.subFace, screenWidth/2, 404, color.White)
}
