# Cyanide

![pages](https://github.com/kemingy/kemingy.github.io/workflows/pages/badge.svg)

Personal blog at <https://blog.mapotofu.org/>, built with [Hugo](https://gohugo.io/) using a custom local theme (`layouts/`).

## Content sources

- Legacy posts live in `content/blogs/`. Each post keeps an explicit `slug` in its frontmatter so its URL and Atom `<id>` stay identical to the old Zola site.
- New posts come from GitHub issues via [isite](https://github.com/kemingy/isite). CI runs `scripts/sync-isite.sh` and merges isite's generated posts (`content/blogs/issue-*.md`), post/comment data (`data/`), and OG images (`static/images/og/`). These generated files are gitignored.

By default issues are read from this repository (`kemingy/kemingy.github.io`) and restricted to issues authored by `ISITE_CREATOR` (`kemingy`), so issues opened by other people are never published. Override with environment variables (or edit the workflow `env` block):

```bash
ISITE_STATE=all ISITE_LABEL=blog make isite
```

With `ISITE_STATE=open` (default), closing an issue removes it from the site and feed; use `ISITE_STATE=all` if closing an issue should keep it published.

## Local development

Requires Hugo extended (`v0.165.0`, matching the isite README) and the `isite` binary (`v0.4.2`) on `PATH` for fetching issues:

```bash
make build          # build tracked legacy content only
make isite          # fetch issues via isite and merge them locally
make serve          # hugo server
```
