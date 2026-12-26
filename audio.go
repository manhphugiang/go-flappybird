package main

import (
	"encoding/binary"
	"math"

	"github.com/hajimehoshi/ebiten/v2/audio"
)

const sampleRate = 44100

type synthSound struct {
	ctx       *audio.Context
	flapPCM   []byte
	scorePCM  []byte
	hitPCM    []byte
}

func newSynthSound() *synthSound {
	ctx := audio.NewContext(sampleRate)
	return &synthSound{
		ctx:      ctx,
		flapPCM:  generateSweepPCM(280, 560, 0.08, 0.18),
		scorePCM: generateTwoTonePCM(880, 1174.66, 0.06, 0.09, 0.18),
		hitPCM:   generateSweepPCM(220, 75, 0.16, 0.25),
	}
}

func (s *synthSound) PlayFlap() {
	s.play(s.flapPCM)
}

func (s *synthSound) PlayScore() {
	s.play(s.scorePCM)
}

func (s *synthSound) PlayHit() {
	s.play(s.hitPCM)
}

func (s *synthSound) play(pcm []byte) {
	if s == nil || s.ctx == nil || len(pcm) == 0 {
		return
	}
	p := s.ctx.NewPlayerFromBytes(pcm)
	p.Play()
}

func generateSweepPCM(startFreq, endFreq, durationSec, volume float64) []byte {
	n := int(float64(sampleRate) * durationSec)
	buf := make([]byte, n*4) // 2 channels, 16-bit signed LE
	phase := 0.0
	for i := range n {
		t := float64(i) / float64(n)
		freq := startFreq + (endFreq-startFreq)*t
		phase += 2 * math.Pi * freq / float64(sampleRate)
		env := 1.0 - t
		sample := int16(math.Sin(phase) * volume * env * 32767)
		offset := i * 4
		binary.LittleEndian.PutUint16(buf[offset:], uint16(sample))
		binary.LittleEndian.PutUint16(buf[offset+2:], uint16(sample))
	}
	return buf
}

func generateTwoTonePCM(f1, f2, d1, d2, volume float64) []byte {
	p1 := generateSweepPCM(f1, f1, d1, volume)
	p2 := generateSweepPCM(f2, f2, d2, volume)
	return append(p1, p2...)
}
