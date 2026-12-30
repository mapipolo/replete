package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	anyllm "github.com/mozilla-ai/any-llm-go"
	"github.com/mozilla-ai/any-llm-go/providers/openai"
	"github.com/spf13/cobra"

	"replete/internal/complete"
	"replete/internal/config"
	"replete/internal/db"
	"replete/internal/parser"
	"replete/internal/shell"
)

// version is set at build time via -ldflags="-X main.version=x.y.z".
var version = "dev"

// Global flags shared across commands that need LLM access.
var (
	flagModel    string
	flagBaseURL  string
	flagThrottle int
	flagDepth    int
	flagVerbose  bool

	// helpFormsParsed holds the resolved help-form precedence for the crawl
	// flow, populated from config in the root PersistentPreRunE.
	helpFormsParsed []string
)

const (
	cGreen  = "\033[32m"
	cYellow = "\033[33m"
	cBold   = "\033[1m"
	cDim    = "\033[2m"
	cReset  = "\033[0m"
)

// display provides thread-safe, colored progress output to stderr.
type display struct {
	mu sync.Mutex
}

func (d *display) parsing(command string, helpLines int) {
	d.mu.Lock()
	defer d.mu.Unlock()
	fmt.Fprintf(os.Stderr, "  %sParsing%s '%s%s%s' %s(%d lines)%s\n",
		cGreen, cReset, cBold, command, cReset, cDim, helpLines, cReset)
}

func (d *display) saved(command string, resultCount int) {
	d.mu.Lock()
	defer d.mu.Unlock()
	fmt.Fprintf(os.Stderr, "  %sSaving%s  '%s%s%s' %s(%d results)%s\n",
		cGreen, cReset, cBold, command, cReset, cDim, resultCount, cReset)
}

func (d *display) found(command string, subcommands []string) {
	d.mu.Lock()
	defer d.mu.Unlock()
	fmt.Fprintf(os.Stderr, "    %sFound%s %d subcommand(s): %s%s%s\n",
		cYellow, cReset, len(subcommands), cBold, strings.Join(subcommands, cReset+", "+cBold), cReset)
}

func main() {
	if err := newRootCmd().Execute(); err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}

func newRootCmd() *cobra.Command {
	root := &cobra.Command{
		Use:   "replete",
		Short: "Universal CLI help and completion powered by AI",
		Long: `replete crawls the --help trees of your CLI tools, uses an LLM to build a
structured local database of their commands, flags, and options, and wires that
database into your shell to provide context-aware tab completion and searchable
help — with no LLM calls at completion time.

By default, parsing uses OpenRouter and OPENROUTER_API_KEY. For a trusted
OpenAI-compatible server, set base_url and model in replete/config.json or
pass --base-url and --model. Command flags take precedence. Set REPLETE_API_KEY
for that server. Use a placeholder only for servers that require no key.

Example for a local server:
  REPLETE_API_KEY=local replete --base-url http://localhost:8000/v1 --model team/chat parse git`,
		Version:           version,
		SilenceUsage:      true,
		SilenceErrors:     true,
		CompletionOptions: cobra.CompletionOptions{DisableDefaultCmd: true},
	}

	root.SetVersionTemplate("replete {{.Version}}\n")

	pf := root.PersistentFlags()
	pf.StringVar(&flagModel, "model", "", "LLM model ID (defaults to the config file value)")
	pf.StringVar(&flagBaseURL, "base-url", "", "OpenAI-compatible API root including the API prefix (config: base_url, key: REPLETE_API_KEY)")
	pf.IntVar(&flagThrottle, "throttle-limit", 5, "max parallel LLM calls")
	pf.IntVar(&flagDepth, "depth", 5, "max subcommand depth (-1 = unlimited, 0 = top level only)")
	pf.BoolVar(&flagVerbose, "verbose", false, "emit extra detail to stderr")

	// When flags aren't given explicitly, fall back to config file values.
	root.PersistentPreRunE = func(cmd *cobra.Command, args []string) error {
		cfg, err := config.Read()
		if err != nil {
			return err
		}
		if !pf.Changed("model") {
			flagModel = config.Model(cfg)
		}
		if !pf.Changed("base-url") {
			flagBaseURL = cfg.BaseURL
		}
		if !pf.Changed("throttle-limit") {
			flagThrottle = config.ThrottleLimit(cfg)
		}
		if !pf.Changed("depth") {
			flagDepth = config.Depth(cfg)
		}
		helpFormsParsed = config.HelpParsed(cfg)
		return nil
	}

	root.AddCommand(
		newAddCmd(),
		newCompleteCmd(),
		newDBCmd(),
		newInitCmd(),
		newListCmd(),
		newParseCmd(),
		newPickCmd(),
		newRemoveCmd(),
	)

	return root
}

func newProvider() (parser.LLMClient, error) {
	baseURL, keyEnv := "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"
	if flagBaseURL != "" {
		// A custom server should never receive the user's OpenRouter key.
		baseURL, keyEnv = flagBaseURL, "REPLETE_API_KEY"
	}
	apiKey := os.Getenv(keyEnv)
	if apiKey == "" {
		return nil, fmt.Errorf("%s not set; export it to use replete", keyEnv)
	}
	return openai.New(
		anyllm.WithAPIKey(apiKey),
		anyllm.WithBaseURL(baseURL),
	)
}

func newCrawler(client parser.LLMClient, d *display) *parser.Crawler {
	c := &parser.Crawler{
		Client:    client,
		Model:     flagModel,
		Sem:       make(chan struct{}, flagThrottle),
		HelpForms: helpFormsParsed,
	}
	if d != nil {
		c.OnParsing = d.parsing
		c.OnSaved = d.saved
		c.OnFound = d.found
	}
	return c
}

func newAddCmd() *cobra.Command {
	var flagReplace bool

	c := &cobra.Command{
		Use:   "add <command>",
		Short: "Parse help tree for a command, add to the database, and register completions",
		Long: `Parse help tree for a command and add it to the database.

By default, when an entry already exists, only the specific subcommand path
being added is updated — existing sibling subcommands are preserved. Use
--replace to overwrite the entire root entry instead.`,
		Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			client, err := newProvider()
			if err != nil {
				return err
			}
			ctx := cmd.Context()
			parts := strings.Fields(args[0])
			primaryCmd := parts[0]

			ver := parser.GetVersion(ctx, primaryCmd)
			verStr := ""
			if ver != "" {
				verStr = " v" + ver
			}
			fmt.Fprintf(os.Stderr, "  %sDiscovering%s help for %s%s%s%s\n",
				cGreen, cReset, cBold, primaryCmd, cReset, verStr)
			fmt.Fprintf(os.Stderr, "  %sUsing%s %s for parsing\n",
				cGreen, cReset, flagModel)

			d := &display{}
			cr := newCrawler(client, d)
			tokens, rootUsage, err := cr.BuildTree(ctx, args[0], flagDepth)
			if err != nil {
				return err
			}

			database, err := db.Read()
			if err != nil {
				return err
			}

			now := time.Now().UTC()
			if entry, ok := database.Apps[primaryCmd]; ok {
				// Additive by default: splice only the targeted subcommand path.
				// --replace overwrites the whole root entry.
				if !flagReplace && len(parts) > 1 {
					subPath := parts[1:]
					if leaf := tokenAtPath(tokens, subPath); leaf != nil {
						entry.Tokens = spliceToken(entry.Tokens, subPath, *leaf)
					}
					entry.UpdatedAt = now
				} else {
					entry.Version = ver
					entry.UpdatedAt = now
					entry.Usage = rootUsage
					entry.Tokens = tokens
				}
			} else {
				database.Apps[primaryCmd] = &db.AppEntry{
					Version:   ver,
					AddedAt:   now,
					UpdatedAt: now,
					Usage:     rootUsage,
					Tokens:    tokens,
				}
			}

			if err := db.Write(database); err != nil {
				return err
			}

			fmt.Fprintf(os.Stderr, "  %sAdded%s %s%s%s%s → %s%s%s\n",
				cGreen, cReset, cBold, primaryCmd, cReset, verStr, cDim, db.Path(), cReset)

			counts := parser.CountByType(tokens)
			fmt.Fprintf(os.Stderr, "  %sStats%s  %d commands, %d flags, %d options, %d arguments\n",
				cGreen, cReset, counts.Command, counts.Flag, counts.Option, counts.Argument)

			if m := cr.ResolvedModel(); m != "" {
				fmt.Fprintf(os.Stderr, "  %sModel%s %s\n", cGreen, cReset, m)
			}

			return nil
		},
	}

	c.Flags().BoolVar(&flagReplace, "replace", false, "replace the entire root entry instead of merging the subcommand")
	return c
}

// tokenAtPath walks the token tree following path and returns the token at the
// leaf, or nil if any step is missing.
func tokenAtPath(tokens []parser.Token, path []string) *parser.Token {
	if len(path) == 0 {
		return nil
	}
	for i := range tokens {
		if tokens[i].Name == path[0] {
			if len(path) == 1 {
				return &tokens[i]
			}
			return tokenAtPath(tokens[i].Tokens, path[1:])
		}
	}
	return nil
}

// spliceToken replaces the token at path within tokens with replacement. If no
// token at that path exists it is appended at the leaf level. tokens is
// modified in place (slice elements are structs so the slice header is
// returned to handle the append case at the top level).
func spliceToken(tokens []parser.Token, path []string, replacement parser.Token) []parser.Token {
	if len(path) == 0 {
		return tokens
	}
	for i := range tokens {
		if tokens[i].Name == path[0] {
			if len(path) == 1 {
				tokens[i] = replacement
			} else {
				tokens[i].Tokens = spliceToken(tokens[i].Tokens, path[1:], replacement)
			}
			return tokens
		}
	}
	// Not found at this level.
	if len(path) == 1 {
		return append(tokens, replacement)
	}
	return tokens
}

// removeToken deletes the token at path within tokens. Returns the modified
// slice and true if the token was found and removed.
func removeToken(tokens []parser.Token, path []string) ([]parser.Token, bool) {
	if len(path) == 0 {
		return tokens, false
	}
	for i := range tokens {
		if tokens[i].Name == path[0] {
			if len(path) == 1 {
				return append(tokens[:i], tokens[i+1:]...), true
			}
			sub, found := removeToken(tokens[i].Tokens, path[1:])
			tokens[i].Tokens = sub
			return tokens, found
		}
	}
	return tokens, false
}

func newRemoveCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "remove <command>",
		Short: "Remove a command or subcommand from the database",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			parts := strings.Fields(args[0])
			primaryCmd := parts[0]

			database, err := db.Read()
			if err != nil {
				return err
			}

			if _, ok := database.Apps[primaryCmd]; !ok {
				return fmt.Errorf("%q is not in the database", primaryCmd)
			}

			if len(parts) == 1 {
				delete(database.Apps, primaryCmd)
				fmt.Fprintf(os.Stderr, "  %sRemoved%s %s%s%s\n",
					cGreen, cReset, cBold, primaryCmd, cReset)
			} else {
				subPath := parts[1:]
				entry := database.Apps[primaryCmd]
				newTokens, found := removeToken(entry.Tokens, subPath)
				if !found {
					return fmt.Errorf("%q not found under %s", strings.Join(subPath, " "), primaryCmd)
				}
				entry.Tokens = newTokens
				entry.UpdatedAt = time.Now().UTC()
				fmt.Fprintf(os.Stderr, "  %sRemoved%s %s%s %s%s\n",
					cGreen, cReset, cBold, primaryCmd, strings.Join(subPath, " "), cReset)
			}

			return db.Write(database)
		},
	}
}

func newCompleteCmd() *cobra.Command {
	var (
		cursorPos int
		raw       bool
	)

	c := &cobra.Command{
		Use:   "complete <line>",
		Short: "Return completions for a command-line string",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			database, err := db.Read()
			if err != nil {
				return err
			}

			tokens := complete.Complete(args[0], cursorPos, database)
			if tokens == nil {
				os.Exit(1)
			}

			if raw {
				cfg, err := config.Read()
				if err != nil {
					return err
				}
				complete.WriteRaw(os.Stdout, tokens, config.FzfSeparator(cfg))
			} else {
				enc := json.NewEncoder(os.Stdout)
				enc.SetIndent("", "  ")
				return enc.Encode(tokens)
			}
			return nil
		},
	}

	c.Flags().IntVar(&cursorPos, "cursor-position", -1, "cursor position within the line (-1 = end of line)")
	c.Flags().BoolVar(&raw, "raw", false, "output tab-separated text for fzf instead of JSON")
	return c
}

func newDBCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "db",
		Short: "Print the path to the database file",
		Args:  cobra.NoArgs,
		Run: func(cmd *cobra.Command, args []string) {
			fmt.Println(db.Path())
		},
	}
}

func newInitCmd() *cobra.Command {
	c := &cobra.Command{
		Use:   "init",
		Short: "Output shell integration script (add to your shell rc file)",
		Long: `Output a shell integration script that binds replete's interactive help picker
to a hotkey. Auto-detects your shell from $SHELL, or use --zsh/--bash/--fish/--pwsh
to override.

  # zsh / bash — add to .zshrc / .bashrc:
  eval "$(replete init)"

  # fish — add to config.fish:
  replete init | source

  # PowerShell — add to $PROFILE:
  Invoke-Expression (& replete init)

The hotkey defaults to alt-h and can be changed via the REPLETE_HOTKEY
environment variable or in ~/.config/replete/config.json.

The bash integration requires bash 4 or later. macOS ships bash 3.2;
install a newer version with: brew install bash`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			// Ensure config exists (copies default if needed; messages to stderr).
			cfg, err := config.Ensure()
			if err != nil {
				return err
			}
			hotkey := config.Hotkey(cfg)

			switch detectShell(cmd) {
			case "zsh":
				return shell.WriteZsh(os.Stdout, hotkey)
			case "bash":
				return shell.WriteBash(os.Stdout, hotkey)
			case "fish":
				return shell.WriteFish(os.Stdout, hotkey)
			case "pwsh":
				return shell.WritePwsh(os.Stdout, hotkey)
			default:
				return fmt.Errorf("unsupported shell %q; use --zsh, --bash, --fish, or --pwsh", detectShell(cmd))
			}
		},
	}

	c.Flags().Bool("zsh", false, "emit zsh integration script")
	c.Flags().Bool("bash", false, "emit bash integration script")
	c.Flags().Bool("fish", false, "emit fish integration script")
	c.Flags().Bool("pwsh", false, "emit PowerShell integration script")

	return c
}

func detectShell(cmd *cobra.Command) string {
	if v, _ := cmd.Flags().GetBool("zsh"); v {
		return "zsh"
	}
	if v, _ := cmd.Flags().GetBool("bash"); v {
		return "bash"
	}
	if v, _ := cmd.Flags().GetBool("fish"); v {
		return "fish"
	}
	if v, _ := cmd.Flags().GetBool("pwsh"); v {
		return "pwsh"
	}
	return filepath.Base(os.Getenv("SHELL"))
}

func newListCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "list",
		Short: "List all commands with help in the database",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			database, err := db.Read()
			if err != nil {
				return err
			}
			if len(database.Apps) == 0 {
				fmt.Println("(no apps in database)")
				return nil
			}
			fmt.Printf("%-16s %-12s %s\n", "APP", "VERSION", "UPDATED")
			fmt.Printf("%-16s %-12s %s\n", "---", "-------", "-------")
			for name, entry := range database.Apps {
				fmt.Printf("%-16s %-12s %s\n", name, entry.Version, entry.UpdatedAt.Format("2006-01-02 15:04"))
			}
			return nil
		},
	}
}

func newParseCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "parse <command>",
		Short: "Parse help for a command and print the result (does not store)",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			client, err := newProvider()
			if err != nil {
				return err
			}
			c := newCrawler(client, nil)

			tokens, _, _, err := c.Crawl(cmd.Context(), args[0], 0)
			if err != nil {
				return err
			}

			enc := json.NewEncoder(os.Stdout)
			enc.SetIndent("", "  ")
			return enc.Encode(tokens)
		},
	}
}

func newPickCmd() *cobra.Command {
	var cursorPos int
	var noPlaceholder bool

	c := &cobra.Command{
		Use:   "pick <line>",
		Short: "Interactively pick completions with fzf and print the resulting command line",
		Long: `pick drives an interactive fzf picker over the completions for a command
line. Tab drills into a subcommand's help, Enter accepts the highlighted item,
and Esc cancels. The resulting command line is printed to stdout (empty if the
user cancelled or there was nothing to complete).

This is the command the shell integration hotkey invokes. It exits with code 2
when the command has no help tree in the database, so the shell integration
can fall back to its native help binding instead.`,
		Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			database, err := db.Read()
			if err != nil {
				return err
			}

			cfg, err := config.Read()
			if err != nil {
				return err
			}

			spec := complete.ParseCmdline(args[0], cursorPos)
			if !spec.Exit {
				if _, ok := database.Apps[spec.PrimaryCommand]; !ok {
					// No DB entry: show raw help through bat+fzf and extract a token.
					opts := complete.PickOptions{
						Separator:     config.FzfSeparator(cfg),
						FzfOptions:    config.FzfOptions(cfg),
						BatOptions:    config.BatOptions(cfg),
						HelpForms:     config.HelpInstant(cfg),
						NoPlaceholder: noPlaceholder,
					}
					result, err := complete.FallbackPick(cmd.Context(), args[0], cursorPos, opts)
					if err != nil {
						os.Exit(2) // help unavailable → shell falls back to run-help
					}
					if result != "" {
						fmt.Println(result)
					}
					return nil // cancelled or no token found → exit 0, shell does nothing
				}
			}

			if flagVerbose {
				fmt.Fprintf(os.Stderr, "[replete] parsed spec: primary=%q searchPath=%v exit=%v\n",
					spec.PrimaryCommand, spec.SearchPath, spec.Exit)
				if entry, ok := database.Apps[spec.PrimaryCommand]; ok {
					fmt.Fprintf(os.Stderr, "[replete] db entry usage: %q\n", entry.Usage)
				} else {
					fmt.Fprintf(os.Stderr, "[replete] db entry: not found\n")
				}
				fmt.Fprintf(os.Stderr, "[replete] fzf_options: %v\n", config.FzfOptions(cfg))
			}

			result, err := complete.Pick(args[0], cursorPos, database, complete.PickOptions{
				Separator:     config.FzfSeparator(cfg),
				FzfOptions:    config.FzfOptions(cfg),
				BatOptions:    config.BatOptions(cfg),
				NoPlaceholder: noPlaceholder,
			})
			if err != nil {
				return err
			}
			if result != "" {
				fmt.Println(result)
			}
			return nil
		},
	}

	c.Flags().IntVar(&cursorPos, "cursor-position", -1, "cursor position within the line (-1 = end of line)")
	c.Flags().BoolVar(&noPlaceholder, "no-placeholder", false, "omit argument placeholders (for shells without region-select support)")
	return c
}
