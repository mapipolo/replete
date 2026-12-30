package config

import (
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

//go:embed config.default.json
var defaultConfigJSON []byte

// Config holds user-configurable settings.
type Config struct {
	Hotkey        string      `json:"hotkey"`
	Model         string      `json:"model"`
	BaseURL       string      `json:"base_url,omitempty"`
	ThrottleLimit int         `json:"throttle_limit,omitempty"`
	Depth         *int        `json:"depth,omitempty"`
	FzfSeparator  string      `json:"fzf_separator"`
	FzfOptions    []string    `json:"fzf_options"`
	BatOptions    []string    `json:"bat_options"`
	Help          *HelpConfig `json:"help,omitempty"`
}

// HelpConfig holds the ordered precedence of help forms to try when fetching a
// command's help text. Each entry is one of the recognized forms ("--help",
// "-h", "help", "man"); replete tries them in order and uses the first that
// works. Parsed controls the LLM-fed crawl flow; Instant controls the live
// fallback picker.
type HelpConfig struct {
	Parsed  []string `json:"parsed"`
	Instant []string `json:"instant"`
}

// Path returns the XDG-compliant path to the user's config file.
func Path() string {
	configDir := os.Getenv("XDG_CONFIG_HOME")
	if configDir == "" {
		home, _ := os.UserHomeDir()
		configDir = filepath.Join(home, ".config")
	}
	return filepath.Join(configDir, "replete", "config.json")
}

// Read loads the user config from disk. If the file does not exist, returns
// the built-in defaults.
func Read() (*Config, error) {
	data, err := os.ReadFile(Path())
	if errors.Is(err, os.ErrNotExist) {
		return Default(), nil
	}
	if err != nil {
		return nil, err
	}
	var cfg Config
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("parsing %s: %w", Path(), err)
	}
	return &cfg, nil
}

// Default returns the built-in default config.
func Default() *Config {
	var cfg Config
	_ = json.Unmarshal(defaultConfigJSON, &cfg)
	return &cfg
}

// Ensure copies the default config to the XDG location if it doesn't already
// exist, then reads and returns the config. Status messages go to stderr.
func Ensure() (*Config, error) {
	path := Path()
	if _, err := os.Stat(path); errors.Is(err, os.ErrNotExist) {
		if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
			return nil, err
		}
		if err := os.WriteFile(path, defaultConfigJSON, 0644); err != nil {
			return nil, err
		}
		fmt.Fprintf(os.Stderr, "  Created %s\n", path)
	}
	return Read()
}

// Hotkey returns the effective hotkey, checking the REPLETE_HOTKEY env var
// first, then falling back to the config file value.
func Hotkey(cfg *Config) string {
	if key := os.Getenv("REPLETE_HOTKEY"); key != "" {
		return key
	}
	return cfg.Hotkey
}

// Model returns the LLM model used for help parsing, falling back to the
// built-in default if the config omits it.
func Model(cfg *Config) string {
	if cfg.Model == "" {
		return Default().Model
	}
	return cfg.Model
}

// FzfSeparator returns the separator string used between the token name and
// description in fzf output, falling back to the built-in default if not set.
func FzfSeparator(cfg *Config) string {
	if cfg.FzfSeparator == "" {
		return Default().FzfSeparator
	}
	return cfg.FzfSeparator
}

// FzfOptions returns the extra arguments passed to fzf by the interactive
// picker, falling back to the built-in defaults if the config omits them.
func FzfOptions(cfg *Config) []string {
	if len(cfg.FzfOptions) == 0 {
		return Default().FzfOptions
	}
	return cfg.FzfOptions
}

// BatOptions returns the extra arguments passed to bat by the interactive
// picker, falling back to the built-in defaults if the config omits them.
func BatOptions(cfg *Config) []string {
	if len(cfg.BatOptions) == 0 {
		return Default().BatOptions
	}
	return cfg.BatOptions
}

// ThrottleLimit returns the max number of parallel LLM calls, falling back to
// the built-in default if the config omits it (0 is not a valid value).
func ThrottleLimit(cfg *Config) int {
	if cfg.ThrottleLimit == 0 {
		return Default().ThrottleLimit
	}
	return cfg.ThrottleLimit
}

// HelpParsed returns the ordered help-form precedence for the LLM crawl flow,
// falling back to the built-in default if the config omits it.
func HelpParsed(cfg *Config) []string {
	if cfg.Help == nil || len(cfg.Help.Parsed) == 0 {
		return Default().Help.Parsed
	}
	return cfg.Help.Parsed
}

// HelpInstant returns the ordered help-form precedence for the live fallback
// picker, falling back to the built-in default if the config omits it.
func HelpInstant(cfg *Config) []string {
	if cfg.Help == nil || len(cfg.Help.Instant) == 0 {
		return Default().Help.Instant
	}
	return cfg.Help.Instant
}

// Depth returns the default subcommand crawl depth, falling back to the
// built-in default if the config omits it. -1 means unlimited, 0 means
// top-level only — both are valid, so nil signals "not set".
func Depth(cfg *Config) int {
	if cfg.Depth == nil {
		return *Default().Depth
	}
	return *cfg.Depth
}
