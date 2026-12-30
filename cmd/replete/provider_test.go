package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	anyllm "github.com/mozilla-ai/any-llm-go"
)

func TestCustomEndpoint(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/local/v1/chat/completions" || r.Header.Get("Authorization") != "Bearer fixture" {
			t.Error("wrong API path or key")
		}
		var body struct{ Model string }
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil || body.Model != "team/chat" {
			t.Error("configured model did not reach the endpoint")
		}
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`))
	}))
	defer server.Close()

	dir := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", dir)
	t.Setenv("OPENROUTER_API_KEY", "router")
	t.Setenv("REPLETE_API_KEY", "fixture")
	if err := os.Mkdir(filepath.Join(dir, "replete"), 0700); err != nil {
		t.Fatal(err)
	}
	cfg := `{"base_url":"` + server.URL + `/local/v1/","model":"team/chat"}`
	if err := os.WriteFile(filepath.Join(dir, "replete", "config.json"), []byte(cfg), 0600); err != nil {
		t.Fatal(err)
	}
	root := newRootCmd()
	if err := root.PersistentPreRunE(root, nil); err != nil {
		t.Fatal(err)
	}
	if flagBaseURL != server.URL+"/local/v1/" {
		t.Fatal("missing config URL")
	}
	client, err := newProvider()
	if err != nil {
		t.Fatal(err)
	}
	result, err := client.Completion(t.Context(), anyllm.CompletionParams{
		Model:    flagModel,
		Messages: []anyllm.Message{{Role: anyllm.RoleUser, Content: "help"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Choices) != 1 || result.Choices[0].Message.Content != "ok" {
		t.Fatal("unexpected response")
	}
}

func TestEndpointKeyIsolation(t *testing.T) {
	root := newRootCmd()
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("OPENROUTER_API_KEY", "router")
	t.Setenv("REPLETE_API_KEY", "")
	if _, err := newProvider(); err != nil {
		t.Fatal(err)
	}
	if err := root.ParseFlags([]string{"--base-url", "http://localhost:8000/v1"}); err != nil {
		t.Fatal(err)
	}
	if err := root.PersistentPreRunE(root, nil); err != nil {
		t.Fatal(err)
	}
	if _, err := newProvider(); err == nil {
		t.Fatal("custom endpoint must not inherit the OpenRouter key")
	}
}
