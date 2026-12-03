package main

import (
	_ "embed"
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"strconv"

	"github.com/Tessie475/infer-calc/internal/calc"
	"github.com/Tessie475/infer-calc/internal/sizing"
)

//go:embed web/index.html
var indexHTML []byte

func serve(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	port := fs.Int("port", 8080, "port to listen on")
	if err := fs.Parse(args); err != nil {
		return err
	}

	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Write(indexHTML)
	})
	mux.HandleFunc("GET /api/gpus", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, calc.GPUs)
	})
	mux.HandleFunc("GET /api/estimate", func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query()
		context, _ := strconv.Atoi(q.Get("context"))
		users, _ := strconv.Atoi(q.Get("users"))
		price, _ := strconv.ParseFloat(q.Get("price"), 64)
		est, err := sizing.Run(sizing.Query{
			Model: q.Get("model"), GPU: q.Get("gpu"), Dtype: q.Get("dtype"), KVDtype: q.Get("kvDtype"),
			Context: context, Users: users, Price: price,
		})
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
			return
		}
		writeJSON(w, http.StatusOK, est)
	})

	addr := fmt.Sprintf("localhost:%d", *port)
	fmt.Printf("infer-calc is running on http://%s\n", addr)
	return http.ListenAndServe(addr, mux)
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}
