//go:build js && wasm

// The browser build: the same Go formulas, run inside the visitor's browser.
//
//	GOOS=js GOARCH=wasm go build -o calc.wasm ./wasm
package main

import (
	"encoding/json"
	"errors"
	"syscall/js"

	"github.com/Tessie475/infer-calc/internal/calc"
	"github.com/Tessie475/infer-calc/internal/hf"
	"github.com/Tessie475/infer-calc/internal/sizing"
)

func main() {
	hf.Get = fetch
	js.Global().Set("inferCalcGPUs", js.FuncOf(func(js.Value, []js.Value) any {
		b, _ := json.Marshal(calc.GPUs)
		return string(b)
	}))
	js.Global().Set("inferCalcEstimate", js.FuncOf(func(_ js.Value, args []js.Value) any {
		query := args[0].String()
		return promise(func() (string, error) {
			var q sizing.Query
			if err := json.Unmarshal([]byte(query), &q); err != nil {
				return "", err
			}
			est, err := sizing.Run(q)
			if err != nil {
				return "", err
			}
			b, err := json.Marshal(est)
			return string(b), err
		})
	}))
	select {} // keep the Go program running so the page can keep calling it
}

// promise runs work in the background and hands JavaScript a Promise for the result.
func promise(work func() (string, error)) js.Value {
	var executor js.Func
	executor = js.FuncOf(func(_ js.Value, args []js.Value) any {
		resolve, reject := args[0], args[1]
		go func() {
			defer executor.Release()
			v, err := work()
			if err != nil {
				reject.Invoke(js.Global().Get("Error").New(err.Error()))
				return
			}
			resolve.Invoke(v)
		}()
		return nil
	})
	return js.Global().Get("Promise").New(executor)
}

// fetch downloads a URL with the browser's own fetch and waits for the answer.
func fetch(url string) ([]byte, error) {
	type result struct {
		body []byte
		err  error
	}
	ch := make(chan result, 1)
	send := func(r result) {
		select {
		case ch <- r:
		default:
		}
	}
	var status int
	var onResponse, onText, onError js.Func
	onError = js.FuncOf(func(_ js.Value, args []js.Value) any {
		send(result{err: errors.New("could not reach Hugging Face: " + args[0].Call("toString").String())})
		return nil
	})
	onText = js.FuncOf(func(_ js.Value, args []js.Value) any {
		if err := hf.StatusError(url, status); err != nil {
			send(result{err: err})
		} else {
			send(result{body: []byte(args[0].String())})
		}
		return nil
	})
	onResponse = js.FuncOf(func(_ js.Value, args []js.Value) any {
		status = args[0].Get("status").Int()
		args[0].Call("text").Call("then", onText).Call("catch", onError)
		return nil
	})
	js.Global().Call("fetch", url).Call("then", onResponse).Call("catch", onError)

	r := <-ch
	onResponse.Release()
	onText.Release()
	onError.Release()
	return r.body, r.err
}
