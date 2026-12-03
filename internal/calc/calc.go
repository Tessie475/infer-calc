// Package calc holds the formulas. No network calls, so everything is testable.
package calc

import "math"

const GB = 1e9

type Model struct {
	WeightsBytes float64
	Layers       int
	KVHeads      int
	HeadDim      int
}

type Settings struct {
	GPU          GPU
	ContextLen   int
	GPUUtil      float64
	WorkingGB    float64
	KVBytes      float64
	Users        int
	PricePerHour float64
}

type Result struct {
	WeightsGB         float64
	UsableGB          float64
	KVBudgetGB        float64
	Fits              bool
	DecodeTokensSec   float64
	KVBytesPerToken   float64
	KVBytesPerReq     float64
	MaxRequestsPerGPU int
	GPUsNeeded        int
	CostPerHour       float64
}

// WeightsBytes is parameters × bytes per weight.
func WeightsBytes(params int64, bytesPerWeight float64) float64 {
	return float64(params) * bytesPerWeight
}

// DecodeTokensPerSec is bandwidth ÷ model size: each token reads every weight once.
func DecodeTokensPerSec(weightsBytes, bandwidthGBs float64) float64 {
	return bandwidthGBs * GB / weightsBytes
}

// KVBytesPerToken is 2 (key and value) × layers × KV heads × head size × bytes.
func KVBytesPerToken(layers, kvHeads, headDim int, kvBytes float64) float64 {
	return 2 * float64(layers) * float64(kvHeads) * float64(headDim) * kvBytes
}

func Estimate(m Model, s Settings) Result {
	var r Result
	r.WeightsGB = m.WeightsBytes / GB
	r.UsableGB = s.GPU.CapacityGB * s.GPUUtil
	r.KVBudgetGB = r.UsableGB - r.WeightsGB - s.WorkingGB
	r.DecodeTokensSec = DecodeTokensPerSec(m.WeightsBytes, s.GPU.BandwidthGBs)

	r.KVBytesPerToken = KVBytesPerToken(m.Layers, m.KVHeads, m.HeadDim, s.KVBytes)
	r.KVBytesPerReq = r.KVBytesPerToken * float64(s.ContextLen)

	if r.KVBudgetGB > 0 && r.KVBytesPerReq > 0 {
		r.MaxRequestsPerGPU = int(math.Floor(r.KVBudgetGB * GB / r.KVBytesPerReq))
	}
	r.Fits = r.MaxRequestsPerGPU >= 1

	if r.Fits && s.Users > 0 {
		r.GPUsNeeded = int(math.Ceil(float64(s.Users) / float64(r.MaxRequestsPerGPU)))
		r.CostPerHour = float64(r.GPUsNeeded) * s.PricePerHour
	}
	return r
}
