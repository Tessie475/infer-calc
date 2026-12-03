package calc

import "testing"

var (
	llama8B = Model{WeightsBytes: WeightsBytes(8_030_261_248, 2), Layers: 32, KVHeads: 8, HeadDim: 128}
	qwen7B  = Model{WeightsBytes: 15_231_233_024, Layers: 28, KVHeads: 4, HeadDim: 128}
)

func settings(gpu string, users int) Settings {
	return Settings{GPU: GPUs[gpu], ContextLen: 4096, GPUUtil: 0.9, WorkingGB: 1, KVBytes: 2, Users: users}
}

func TestEstimate(t *testing.T) {
	tests := []struct {
		name       string
		model      Model
		s          Settings
		wantGB     [2]float64
		wantTokSec [2]float64
		wantKVTok  float64
		wantFits   bool
		wantPerGPU int
		wantGPUs   int
	}{
		{
			name: "Llama 3.1 8B on H100", model: llama8B, s: settings("h100", 0),
			wantGB: [2]float64{15.9, 16.2}, wantTokSec: [2]float64{200, 215},
			wantKVTok: 131_072, wantFits: true, wantPerGPU: 102,
		},
		{
			name: "Qwen2.5 7B for 50 users on L4", model: qwen7B, s: settings("l4", 50),
			wantGB: [2]float64{15.2, 15.3}, wantTokSec: [2]float64{19, 20.5},
			wantKVTok: 57_344, wantFits: true, wantPerGPU: 22, wantGPUs: 3,
		},
		{
			name: "Llama 3.1 8B BF16 on T4 doesn't fit", model: llama8B, s: settings("t4", 10),
			wantGB: [2]float64{15.9, 16.2}, wantTokSec: [2]float64{19, 21},
			wantKVTok: 131_072, wantFits: false, wantPerGPU: 0, wantGPUs: 0,
		},
		{
			name:   "Llama 3.1 8B 4-bit on T4 fits",
			model:  Model{WeightsBytes: WeightsBytes(8_030_261_248, 0.5), Layers: 32, KVHeads: 8, HeadDim: 128},
			s:      settings("t4", 0),
			wantGB: [2]float64{4.0, 4.1}, wantTokSec: [2]float64{78, 81},
			wantKVTok: 131_072, wantFits: true, wantPerGPU: 17,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := Estimate(tt.model, tt.s)
			if r.WeightsGB < tt.wantGB[0] || r.WeightsGB > tt.wantGB[1] {
				t.Errorf("weights = %.2f GB, want %v", r.WeightsGB, tt.wantGB)
			}
			if r.DecodeTokensSec < tt.wantTokSec[0] || r.DecodeTokensSec > tt.wantTokSec[1] {
				t.Errorf("decode = %.1f tokens/s, want %v", r.DecodeTokensSec, tt.wantTokSec)
			}
			if r.KVBytesPerToken != tt.wantKVTok {
				t.Errorf("KV per token = %.0f, want %.0f", r.KVBytesPerToken, tt.wantKVTok)
			}
			if r.Fits != tt.wantFits {
				t.Errorf("fits = %v, want %v", r.Fits, tt.wantFits)
			}
			if r.MaxRequestsPerGPU != tt.wantPerGPU {
				t.Errorf("requests per GPU = %d, want %d", r.MaxRequestsPerGPU, tt.wantPerGPU)
			}
			if r.GPUsNeeded != tt.wantGPUs {
				t.Errorf("GPUs needed = %d, want %d", r.GPUsNeeded, tt.wantGPUs)
			}
		})
	}
}
