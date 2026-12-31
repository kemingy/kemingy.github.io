# Cyanide

![pages](https://github.com/kemingy/kemingy.github.io/workflows/pages/badge.svg)

Personal blog at <https://blog.mapotofu.org/>, built with [Hugo](https://gohugo.io/) using a custom local theme (`layouts/`).

## Content sources

- Legacy posts live in `content/blogs/`. Each post keeps an explicit `slug` in its frontmatter so its URL and Atom `<id>` stay identical to the old Zola site. Their OG card images are generated at build time into `static/images/og/<slug>.svg` by `scripts/gen-legacy-og.py` (`make og`, also run by `make build` and CI), which calls `isite generate --input` via the isite CLI to render OG cards — no Go toolchain or fallback OG image needed. Post pages use `images/og/<slug>.svg` for `og:image` and `twitter:image`; non-article pages only emit `og:image` when a cover is set.
- New posts come from GitHub issues via [isite](https://github.com/kemingy/isite). CI runs `scripts/sync-isite.sh` and merges isite's generated posts (`content/blogs/issue-*.md`), post/comment data (`data/`), and OG images (`static/images/og/`). These generated files are gitignored.

By default issues are read from this repository (`kemingy/kemingy.github.io`) and restricted to issues authored by `ISITE_CREATOR` (`kemingy`), so issues opened by other people are never published. Override with environment variables (or edit the workflow `env` block):

```bash
ISITE_STATE=all ISITE_LABEL=blog make isite
```

With `ISITE_STATE=open` (default), closing an issue removes it from the site and feed; use `ISITE_STATE=all` if closing an issue should keep it published.

## Local development

Requires Python 3, Hugo extended (`v0.173.2`, matching the isite README), and the `isite` binary (`v0.5.1`) on `PATH` (or set `ISITE_BIN=/path/to/isite`):

```bash
make og             # generate isite-style OG SVG cards for legacy posts into static/images/og/
make build          # generate legacy OG cards + build tracked legacy content
make isite          # fetch issues via isite and merge them locally
make serve          # hugo server
```
