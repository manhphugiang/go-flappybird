//go:build !js

package main

func reportGameStart() {}

func reportGameOver(score int) {}

func publishState(g *Game) {}

func consumeBotFlap(g *Game) bool { return false }
