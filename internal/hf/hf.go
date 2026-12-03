// Package hf downloads the small files that describe a model from Hugging Face.
package hf

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"time"
)

type Config struct {
	Layers     int     `json:"num_hidden_layers"`
	Heads      int     `json:"num_attention_heads"`
	KVHeads    int     `json:"num_key_value_heads"`
	HiddenSize int     `json:"hidden_size"`
	HeadDim    int     `json:"head_dim"`
	TorchDtype string  `json:"torch_dtype"`
	TextConfig *Config `json:"text_config"`
}

var ErrNotFound = errors.New("not found")

var ErrGated = errors.New("this model is gated: accept its licence on huggingface.co, then set HF_TOKEN")

var client = &http.Client{Timeout: 30 * time.Second}

func getJSON(url string, v any) error {
	req, err := http.NewRequest("GET", url, nil)
	if err != nil {
		return err
	}
	if tok := os.Getenv("HF_TOKEN"); tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	switch resp.StatusCode {
	case 200:
		return json.NewDecoder(resp.Body).Decode(v)
	case 401, 403:
		return ErrGated
	case 404:
		return ErrNotFound
	default:
		return fmt.Errorf("%s: HTTP %d", url, resp.StatusCode)
	}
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

func Params(model string) (total int64, byFormat map[string]int64, err error) {
	var info struct {
		Safetensors struct {
			Parameters map[string]int64 `json:"parameters"`
			Total      int64            `json:"total"`
		} `json:"safetensors"`
	}
	if err := getJSON("https://huggingface.co/api/models/"+model, &info); err != nil {
		return 0, nil, fmt.Errorf("model info: %w", err)
	}
	if info.Safetensors.Total == 0 {
		return 0, nil, errors.New("Hugging Face has no parameter count for this model (it may not use safetensors)")
	}
	return info.Safetensors.Total, info.Safetensors.Parameters, nil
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
