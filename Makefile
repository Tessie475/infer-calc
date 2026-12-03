test:
	go test ./...

build:
	go build -o infer-calc .

# The GitHub Pages site: the web page plus the Go code compiled to WebAssembly.
site:
	mkdir -p dist
	cp web/index.html dist/
	cp "$$(go env GOROOT)/lib/wasm/wasm_exec.js" dist/
	GOOS=js GOARCH=wasm go build -ldflags="-s -w" -o dist/calc.wasm ./wasm

.PHONY: test build site
