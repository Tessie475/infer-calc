package calc

type GPU struct {
	Name         string
	CapacityGB   float64
	BandwidthGBs float64
	TFLOPS       float64 // BF16/FP16, dense
}

// Approximate figures from NVIDIA's datasheets.
var GPUs = map[string]GPU{
	"t4":   {Name: "NVIDIA T4", CapacityGB: 16, BandwidthGBs: 320, TFLOPS: 65},
	"l4":   {Name: "NVIDIA L4", CapacityGB: 24, BandwidthGBs: 300, TFLOPS: 121},
	"a100": {Name: "NVIDIA A100 80GB", CapacityGB: 80, BandwidthGBs: 2039, TFLOPS: 312},
	"h100": {Name: "NVIDIA H100 SXM", CapacityGB: 80, BandwidthGBs: 3350, TFLOPS: 989},
}

var BytesPerWeight = map[string]float64{
	"fp32": 4,
	"bf16": 2,
	"fp16": 2,
	"fp8":  1,
	"int8": 1,
	"int4": 0.5,
	"int2": 0.25,
}
