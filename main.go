// infer-calc sizes a Hugging Face model on a GPU before you pay for one.
//
//	infer-calc Qwen/Qwen2.5-7B-Instruct --gpu l4 --users 50
package main

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"sort"
	"strings"

	"github.com/Tessie475/infer-calc/internal/calc"
	"github.com/Tessie475/infer-calc/internal/hf"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "infer-calc:", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	fs := flag.NewFlagSet("infer-calc", flag.ContinueOnError)
	gpuName := fs.String("gpu", "h100", "GPU to size for: "+strings.Join(gpuKeys(), ", "))
	dtype := fs.String("dtype", "", "pretend the weights are in this format: fp32, bf16, fp16, fp8, int8, int4 (default: the model's own files)")
	kvDtype := fs.String("kv-dtype", "bf16", "format of the KV cache")
	context := fs.Int("context", 4096, "tokens per request to plan for (prompt + answer)")
	util := fs.Float64("gpu-util", 0.9, "share of GPU memory the server may use (vLLM's default)")
	working := fs.Float64("working-gb", 1, "GB set aside as the working area for the maths")
	users := fs.Int("users", 0, "people sending requests at the same time; prints how many GPUs you need")
	price := fs.Float64("price", 0, "dollars per GPU per hour; prints the cost (check your cloud's pricing page)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: infer-calc <huggingface-model-id> [flags]")
		fs.PrintDefaults()
	}

	// Pull the model id out first so flags can go before or after it.
	var model string
	var rest []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if !strings.HasPrefix(a, "-") && model == "" {
			model = a
			continue
		}
		rest = append(rest, a)
		if strings.HasPrefix(a, "-") && !strings.Contains(a, "=") && i+1 < len(args) {
			rest = append(rest, args[i+1])
			i++
		}
	}
	if err := fs.Parse(rest); err != nil {
		return err
	}
	if model == "" {
		fs.Usage()
		return errors.New("give a model id, for example Qwen/Qwen2.5-7B-Instruct")
	}

	gpu, ok := calc.GPUs[strings.ToLower(*gpuName)]
	if !ok {
		return fmt.Errorf("unknown GPU %q; choose one of: %s", *gpuName, strings.Join(gpuKeys(), ", "))
	}
	kvBytes, ok := calc.BytesPerWeight[strings.ToLower(*kvDtype)]
	if !ok {
		return fmt.Errorf("unknown --kv-dtype %q", *kvDtype)
	}

	cfg, err := hf.FetchConfig(model)
	if err != nil {
		return err
	}

	params, byFormat, err := hf.Params(model)
	if err != nil {
		return err
	}

	var weights float64
	var source, format string
	if *dtype != "" {
		b, ok := calc.BytesPerWeight[strings.ToLower(*dtype)]
		if !ok {
			return fmt.Errorf("unknown --dtype %q", *dtype)
		}
		weights = calc.WeightsBytes(params, b)
		format = strings.ToUpper(*dtype)
		source = fmt.Sprintf("%s weights × %g bytes", billions(params), b)
	} else {
		format = cfg.TorchDtype
		size, err := hf.FetchTotalSize(model)
		switch {
		case err == nil:
			weights = float64(size)
			source = "total_size in model.safetensors.index.json"
		case errors.Is(err, hf.ErrNotFound):
			for f, n := range byFormat {
				weights += float64(n) * hf.BytesForFormat(f)
			}
			source = "parameter count × bytes per weight"
		default:
			return err
		}
	}

	m := calc.Model{
		WeightsBytes: weights,
		Layers:       cfg.Layers,
		KVHeads:      cfg.KVHeads,
		HeadDim:      cfg.HeadDim,
	}
	s := calc.Settings{
		GPU:          gpu,
		ContextLen:   *context,
		GPUUtil:      *util,
		WorkingGB:    *working,
		KVBytes:      kvBytes,
		Users:        *users,
		PricePerHour: *price,
	}
	r := calc.Estimate(m, s)
	report(model, params, format, source, m, s, r)
	return nil
}

func report(model string, params int64, format, source string, m calc.Model, s calc.Settings, r calc.Result) {
	g := s.GPU
	fmt.Printf("\n%s on %s (%g GB, %s GB/s)\n\n", model, g.Name, g.CapacityGB, commas(int64(g.BandwidthGBs)))

	fmt.Println("Model")
	row("Weights", fmt.Sprintf("%s (%s)", billions(params), format), "")
	row("Size", fmt.Sprintf("%.2f GB", r.WeightsGB), source)

	fmt.Println("\nFit")
	row("Server may use", fmt.Sprintf("%.2f GB", r.UsableGB), fmt.Sprintf("%g GB × %g", g.CapacityGB, s.GPUUtil))
	row("Left for KV cache", fmt.Sprintf("%.2f GB", r.KVBudgetGB), fmt.Sprintf("%.2f − %.2f weights − %g working area", r.UsableGB, r.WeightsGB, s.WorkingGB))
	if r.Fits {
		row("Fits?", "yes", "")
	} else {
		row("Fits?", "NO", "not enough room for the weights plus one request")
	}

	fmt.Println("\nSpeed for one user")
	row("Decode ceiling", fmt.Sprintf("%.0f tokens/s", r.DecodeTokensSec), fmt.Sprintf("%s GB/s ÷ %.2f GB", commas(int64(g.BandwidthGBs)), r.WeightsGB))

	fmt.Println("\nKV cache")
	row("Per token", fmt.Sprintf("%s bytes", commas(int64(r.KVBytesPerToken))),
		fmt.Sprintf("2 × %d layers × %d KV heads × %d head size × %g bytes", m.Layers, m.KVHeads, m.HeadDim, s.KVBytes))
	row("Per request", fmt.Sprintf("%.1f MB", r.KVBytesPerReq/1e6), fmt.Sprintf("× %s tokens", commas(int64(s.ContextLen))))
	row("Requests at once", fmt.Sprintf("%d per GPU", r.MaxRequestsPerGPU), fmt.Sprintf("%.2f GB ÷ %.1f MB, rounded down", r.KVBudgetGB, r.KVBytesPerReq/1e6))

	if s.Users > 0 {
		fmt.Printf("\nPlan for %d users at once\n", s.Users)
		if !r.Fits {
			row("GPUs needed", "-", "the model doesn't fit on one GPU; it must be split across several")
		} else {
			row("GPUs needed", fmt.Sprintf("%d × %s", r.GPUsNeeded, g.Name), fmt.Sprintf("%d ÷ %d, rounded up", s.Users, r.MaxRequestsPerGPU))
			if s.PricePerHour > 0 {
				row("Cost", fmt.Sprintf("$%.2f an hour", r.CostPerHour), fmt.Sprintf("%d × $%.2f", r.GPUsNeeded, s.PricePerHour))
				row("", fmt.Sprintf("$%s a month", commas(int64(r.CostPerHour*730))), "× 730 hours")
			}
		}
	}
	fmt.Println()
}

func row(label, value, working string) {
	if working != "" {
		working = "(" + working + ")"
	}
	fmt.Printf("  %-18s %-24s %s\n", label, value, working)
}

func billions(n int64) string { return fmt.Sprintf("%.2f billion", float64(n)/1e9) }

func commas(n int64) string {
	s := fmt.Sprint(n)
	for i := len(s) - 3; i > 0; i -= 3 {
		s = s[:i] + "," + s[i:]
	}
	return s
}

func gpuKeys() []string {
	var k []string
	for name := range calc.GPUs {
		k = append(k, name)
	}
	sort.Strings(k)
	return k
}
