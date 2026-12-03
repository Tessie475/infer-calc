package sizing

import (
	"strings"
	"testing"

	"github.com/Tessie475/infer-calc/internal/hf"
)

// Fake Hugging Face replies, so the tests run without a network.
var files = map[string]string{
	"https://huggingface.co/api/models/org/dense":                                `{"safetensors":{"parameters":{"BF16":7615616512},"total":7615616512}}`,
	"https://huggingface.co/org/dense/resolve/main/config.json":                  `{"num_hidden_layers":28,"num_attention_heads":28,"num_key_value_heads":4,"hidden_size":3584,"torch_dtype":"bfloat16"}`,
	"https://huggingface.co/org/dense/resolve/main/model.safetensors.index.json": `{"metadata":{"total_size":15231233024}}`,
	"https://huggingface.co/api/models/org/model-GGUF":                           `{"gguf":{"total":26895998464},"tags":["gguf","base_model:quantized:org/hybrid"]}`,
	"https://huggingface.co/org/hybrid/resolve/main/config.json":                 `{"text_config":{"num_hidden_layers":4,"num_attention_heads":24,"num_key_value_heads":4,"head_dim":256,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"]}}`,
	"https://huggingface.co/api/models/org/project":                              `{"tags":["lora"]}`,
}

func init() {
	hf.Get = func(url string) ([]byte, error) {
		if body, ok := files[url]; ok {
			return []byte(body), nil
		}
		return nil, hf.ErrNotFound
	}
}

func TestLookup(t *testing.T) {
	dense, err := Lookup("org/dense", "")
	if err != nil {
		t.Fatal(err)
	}
	if dense.Model.WeightsBytes != 15231233024 || dense.Model.Layers != 28 || dense.Model.HeadDim != 128 {
		t.Errorf("dense model read wrong: %+v", dense.Model)
	}

	gguf, err := Lookup("org/model-GGUF", "")
	if err != nil {
		t.Fatal(err)
	}
	if gguf.Format != "INT4" || gguf.Model.WeightsBytes != 26895998464*0.5 {
		t.Errorf("GGUF should default to 4-bit, got %s %.0f", gguf.Format, gguf.Model.WeightsBytes)
	}
	if gguf.Model.Layers != 1 || gguf.TotalLayers != 4 {
		t.Errorf("hybrid model: want 1 of 4 layers with a KV cache, got %d of %d", gguf.Model.Layers, gguf.TotalLayers)
	}

	_, err = Lookup("org/project", "")
	if err == nil || !strings.Contains(err.Error(), "isn't a single model") {
		t.Errorf("repo with no config.json: want a clear error, got %v", err)
	}
}
