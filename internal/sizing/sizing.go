// Package sizing turns a model id and deployment choices into an estimate.
// The command line, the local web server and the browser (WebAssembly) all use it.
package sizing

import (
	"errors"
	"fmt"
	"strings"
	"sync"

	"github.com/Tessie475/infer-calc/internal/calc"
	"github.com/Tessie475/infer-calc/internal/hf"
)

type Info struct {
	ID     string
	Params int64
	Format string
	Source string
	Model  calc.Model
}

type Query struct {
	Model   string  `json:"model"`
	GPU     string  `json:"gpu"`
	Dtype   string  `json:"dtype"`
	KVDtype string  `json:"kvDtype"`
	Context int     `json:"context"`
	Users   int     `json:"users"`
	Price   float64 `json:"price"`
}

type Estimate struct {
	Model    string        `json:"model"`
	Params   int64         `json:"params"`
	Format   string        `json:"format"`
	Source   string        `json:"source"`
	Layers   int           `json:"layers"`
	KVHeads  int           `json:"kvHeads"`
	HeadDim  int           `json:"headDim"`
	GPU      calc.GPU      `json:"gpu"`
	Settings calc.Settings `json:"settings"`
	Result   calc.Result   `json:"result"`
}

type fetched struct {
	cfg       hf.Config
	params    int64
	byFormat  map[string]int64
	totalSize int64
}

// Cached so the web page doesn't re-download on every slider move.
var cache sync.Map

func fetch(id string) (fetched, error) {
	if f, ok := cache.Load(id); ok {
		return f.(fetched), nil
	}
	var f fetched
	var err error
	if f.cfg, err = hf.FetchConfig(id); err != nil {
		return f, err
	}
	if f.params, f.byFormat, err = hf.Params(id); err != nil {
		return f, err
	}
	f.totalSize, err = hf.FetchTotalSize(id)
	if err != nil && !errors.Is(err, hf.ErrNotFound) {
		return f, err
	}
	cache.Store(id, f)
	return f, nil
}

// Lookup returns the model's size and shape. dtype "" means the model's own files.
func Lookup(id, dtype string) (Info, error) {
	f, err := fetch(id)
	if err != nil {
		return Info{}, err
	}
	info := Info{ID: id, Params: f.params, Format: f.cfg.TorchDtype}
	var weights float64
	switch {
	case dtype != "":
		b, ok := calc.BytesPerWeight[strings.ToLower(dtype)]
		if !ok {
			return info, fmt.Errorf("unknown format %q", dtype)
		}
		weights = calc.WeightsBytes(f.params, b)
		info.Format = strings.ToUpper(dtype)
		info.Source = fmt.Sprintf("%.2f billion weights × %g bytes", float64(f.params)/1e9, b)
	case f.totalSize > 0:
		weights = float64(f.totalSize)
		info.Source = "total_size in model.safetensors.index.json"
	default:
		for name, n := range f.byFormat {
			weights += float64(n) * hf.BytesForFormat(name)
		}
		info.Source = "parameter count × bytes per weight"
	}
	info.Model = calc.Model{
		WeightsBytes: weights,
		Layers:       f.cfg.Layers,
		KVHeads:      f.cfg.KVHeads,
		HeadDim:      f.cfg.HeadDim,
	}
	return info, nil
}

// Run is what the web page calls: look the model up, then estimate.
func Run(q Query) (Estimate, error) {
	model := strings.TrimSpace(q.Model)
	if model == "" {
		return Estimate{}, errors.New("enter a Hugging Face model id")
	}
	gpu, ok := calc.GPUs[strings.ToLower(q.GPU)]
	if !ok {
		return Estimate{}, fmt.Errorf("unknown GPU %q", q.GPU)
	}
	if q.KVDtype == "" {
		q.KVDtype = "bf16"
	}
	kvBytes, ok := calc.BytesPerWeight[strings.ToLower(q.KVDtype)]
	if !ok {
		return Estimate{}, fmt.Errorf("unknown KV cache format %q", q.KVDtype)
	}
	if q.Context <= 0 {
		q.Context = 4096
	}
	info, err := Lookup(model, q.Dtype)
	if err != nil {
		return Estimate{}, err
	}
	s := calc.Settings{
		GPU: gpu, ContextLen: q.Context, GPUUtil: 0.9, WorkingGB: 1,
		KVBytes: kvBytes, Users: max(q.Users, 0), PricePerHour: max(q.Price, 0),
	}
	return Estimate{
		Model: info.ID, Params: info.Params, Format: info.Format, Source: info.Source,
		Layers: info.Model.Layers, KVHeads: info.Model.KVHeads, HeadDim: info.Model.HeadDim,
		GPU: gpu, Settings: s, Result: calc.Estimate(info.Model, s),
	}, nil
}
