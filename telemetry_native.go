//go:build !js

package main

func reportGameStart() {}

func reportLiveScore(score int) {}

func reportGameOver(score int) {}

func publishState(g *Game) {}

func consumeBotFlap(g *Game) bool { return false }

func applySpectateFrame(g *Game) bool { return false }
