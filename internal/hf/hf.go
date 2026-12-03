// Package hf reads the small files that describe a model from Hugging Face.
package hf

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

type Config struct {
	Layers     int      `json:"num_hidden_layers"`
	Heads      int      `json:"num_attention_heads"`
	KVHeads    int      `json:"num_key_value_heads"`
	HiddenSize int      `json:"hidden_size"`
	HeadDim    int      `json:"head_dim"`
	TorchDtype string   `json:"torch_dtype"`
	LayerTypes []string `json:"layer_types"`
	TextConfig *Config  `json:"text_config"`

	KVLayers int `json:"-"` // layers that keep a KV cache (set by FetchConfig)
}

// ModelInfo is what the Hugging Face API says about a repo.
type ModelInfo struct {
	Safetensors struct {
		Parameters map[string]int64 `json:"parameters"`
		Total      int64            `json:"total"`
	} `json:"safetensors"`
	GGUF struct {
		Total int64 `json:"total"`
	} `json:"gguf"`
	Tags []string `json:"tags"`
}

// BaseModel reads tags like "base_model:quantized:Qwen/Qwen3.8-27B".
func (m ModelInfo) BaseModel() string {
	for _, t := range m.Tags {
		if rest, ok := strings.CutPrefix(t, "base_model:"); ok {
			if i := strings.LastIndex(rest, ":"); i >= 0 {
				rest = rest[i+1:]
			}
			return rest
		}
	}
	return ""
}

var ErrNotFound = errors.New("not found")

var ErrGated = errors.New("model not found or gated: check the id, and for gated models (like Llama) accept the licence on huggingface.co and set HF_TOKEN")

// Get downloads a URL. http.go sets it for the command line; wasm/main.go sets it for the browser.
var Get func(url string) ([]byte, error)

func getJSON(url string, v any) error {
	body, err := Get(url)
	if err != nil {
		return err
	}
	return json.Unmarshal(body, v)
}

func FetchConfig(model string) (Config, error) {
	var c Config
	err := getJSON("https://huggingface.co/"+model+"/resolve/main/config.json", &c)
	if err != nil {
		return c, fmt.Errorf("config.json: %w", err)
	}
	if c.Layers == 0 && c.TextConfig != nil {
		c = *c.TextConfig
	}
	if c.KVHeads == 0 {
		c.KVHeads = c.Heads
	}
	if c.HeadDim == 0 && c.Heads > 0 {
		c.HeadDim = c.HiddenSize / c.Heads
	}
	c.KVLayers = c.Layers
	if len(c.LayerTypes) > 0 {
		// Hybrid models: linear-attention layers keep a small fixed state, not a growing KV cache.
		c.KVLayers = 0
		for _, t := range c.LayerTypes {
			if strings.Contains(t, "attention") && !strings.Contains(t, "linear") {
				c.KVLayers++
			}
		}
	}
	return c, nil
}

func FetchTotalSize(model string) (int64, error) {
	var idx struct {
		Metadata struct {
			TotalSize int64 `json:"total_size"`
		} `json:"metadata"`
	}
	err := getJSON("https://huggingface.co/"+model+"/resolve/main/model.safetensors.index.json", &idx)
	if err != nil {
		return 0, err
	}
	return idx.Metadata.TotalSize, nil
}

func FetchInfo(model string) (ModelInfo, error) {
	var m ModelInfo
	if err := getJSON("https://huggingface.co/api/models/"+model, &m); err != nil {
		return m, fmt.Errorf("model info: %w", err)
	}
	return m, nil
}

// StatusError turns an HTTP status code into one of the errors above.
func StatusError(url string, status int) error {
	switch status {
	case 200:
		return nil
	case 401, 403:
		return ErrGated
	case 404:
		return ErrNotFound
	}
	return fmt.Errorf("%s: HTTP %d", url, status)
}

func BytesForFormat(name string) float64 {
	switch name {
	case "F64", "I64":
		return 8
	case "F32", "I32", "U32":
		return 4
	case "BF16", "F16", "I16":
		return 2
	case "F8_E4M3", "F8_E5M2", "I8", "U8":
		return 1
	}
	return 2
}
