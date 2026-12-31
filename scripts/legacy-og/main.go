// Command legacy-og generates OG card images for legacy Markdown posts using
// isite's own Hugo OG image renderer, without fetching GitHub issues.
package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/kemingy/isite/pkg/models"
	"github.com/kemingy/isite/pkg/ssg"
)

func frontmatterField(text, key string) (string, error) {
	if !strings.HasPrefix(text, "+++\n") {
		return "", fmt.Errorf("missing TOML frontmatter opening")
	}
	rest := text[len("+++\n"):]
	end := strings.Index(rest, "\n+++")
	if end < 0 {
		return "", fmt.Errorf("unclosed frontmatter")
	}
	for _, line := range strings.Split(rest[:end], "\n") {
		k, v, ok := strings.Cut(strings.TrimSpace(line), "=")
		if ok && strings.TrimSpace(k) == key {
			return strconv.Unquote(strings.TrimSpace(v))
		}
	}
	return "", nil
}

func main() {
	contentDir := flag.String("content", "content/blogs", "directory with legacy Markdown posts")
	outDir := flag.String("out", "static/images/og", "output directory for OG SVG images")
	siteTitle := flag.String("site-title", "Cyanide", "site title shown on the card")
	author := flag.String("author", "kemingy", "author name shown on the card")
	flag.Parse()

	files, err := filepath.Glob(filepath.Join(*contentDir, "*.md"))
	if err != nil {
		panic(err)
	}
	var (
		issues []models.Issue
		slugs  []string
		seen   = map[string]bool{}
	)
	for _, f := range files {
		name := filepath.Base(f)
		// Skip section index and isite-generated issue posts (they already get OG cards from isite).
		if name == "_index.md" || strings.HasPrefix(name, "issue-") {
			continue
		}
		raw, err := os.ReadFile(f)
		if err != nil {
			panic(err)
		}
		title, err := frontmatterField(string(raw), "title")
		if err != nil {
			panic(fmt.Errorf("%s: %w", name, err))
		}
		slug, err := frontmatterField(string(raw), "slug")
		if err != nil {
			panic(fmt.Errorf("%s: %w", name, err))
		}
		if title == "" || slug == "" {
			panic(fmt.Errorf("%s: legacy post must have non-empty title and slug in frontmatter", name))
		}
		if seen[slug] {
			panic(fmt.Errorf("duplicate legacy slug %q", slug))
		}
		seen[slug] = true
		issues = append(issues, models.Issue{
			Number: len(issues) + 1, // temporary index; renamed to <slug>.svg below
			Title:  title,
			User:   models.User{Login: *author},
		})
		slugs = append(slugs, slug)
	}

	if len(issues) == 0 {
		panic(fmt.Sprintf("no legacy posts found in %s", *contentDir))
	}

	// isite renders cards via its exported Hugo generator into a scratch dir; we keep
	// only the OG SVGs and discard its PaperMod scaffolding and sample post files.
	tmp, err := os.MkdirTemp("", "isite-legacy-og-")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(tmp)

	h := ssg.NewHugo(&models.Command{Title: *siteTitle, BaseURL: "https://blog.mapotofu.org/"}, nil)
	if err := h.Generate(issues, tmp); err != nil {
		panic(err)
	}

	if err := os.MkdirAll(*outDir, 0755); err != nil {
		panic(err)
	}
	for i, slug := range slugs {
		src := filepath.Join(tmp, "static", "images", "og", fmt.Sprintf("issue-%d.svg", i+1))
		data, err := os.ReadFile(src)
		if err != nil {
			panic(err)
		}
		dst := filepath.Join(*outDir, slug+".svg")
		if err := os.WriteFile(dst, data, 0644); err != nil {
			panic(err)
		}
	}
	fmt.Printf("generated %d legacy OG cards in %s\n", len(slugs), *outDir)
}
