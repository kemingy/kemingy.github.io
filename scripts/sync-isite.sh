#!/usr/bin/env bash
# Fetch GitHub issues via isite and merge them into the Hugo content/data/static trees.
# Only isite's generated posts, post/comment JSON data, and OG images are copied; isite's
# own hugo.toml, PaperMod theme, layouts, and about/search pages are intentionally ignored.
set -euo pipefail

ISITE_BIN="${ISITE_BIN:-isite}"
ISITE_USER="${ISITE_USER:-kemingy}"
ISITE_REPO="${ISITE_REPO:-kemingy.github.io}"
ISITE_CREATOR="${ISITE_CREATOR:-$ISITE_USER}"
ISITE_STATE="${ISITE_STATE:-open}"
ISITE_LABEL="${ISITE_LABEL:-}"
ISITE_OUTPUT="${ISITE_OUTPUT:-output/isite}"
BASE_URL="${BASE_URL:-https://blog.mapotofu.org/}"

args=(
  generate
  --user "$ISITE_USER"
  --repo "$ISITE_REPO"
  --creator "$ISITE_CREATOR"
  --state "$ISITE_STATE"
  --engine hugo
  --base-url "$BASE_URL"
  --output "$ISITE_OUTPUT"
)
if [[ -n "$ISITE_LABEL" ]]; then
  args+=(--label "$ISITE_LABEL")
fi

# isite only writes/overwrites files and never removes stale outputs (e.g. closed issues).
case "$ISITE_OUTPUT" in
  ""|"/"|"."|".."|*..*)
    echo "Refusing unsafe ISITE_OUTPUT: '$ISITE_OUTPUT'" >&2
    exit 1
    ;;
esac
rm -rf "$ISITE_OUTPUT"

"$ISITE_BIN" "${args[@]}"

mkdir -p content/blogs data/posts data/comments static/images/og
rm -f content/blogs/issue-*.md data/posts/issue-*.json data/comments/issue-*.json static/images/og/issue-*.svg

# Pin each issue post's slug to its filename (issue-N) so editing an issue title
# never changes its permalink or Atom entry <id>. isite's default slug otherwise
# comes from the issue title.
for f in "$ISITE_OUTPUT"/content/posts/*.md; do
  [ -e "$f" ] || continue
  name=$(basename "$f" .md)
  awk -v s="$name" 'NR==1 { print; print "slug = \"" s "\""; next } { print }' "$f" > "content/blogs/$name.md"
done
if [ -d "$ISITE_OUTPUT/data/posts" ] && compgen -G "$ISITE_OUTPUT/data/posts/*.json" > /dev/null; then
  cp "$ISITE_OUTPUT/data/posts/"*.json data/posts/
fi
if [ -d "$ISITE_OUTPUT/data/comments" ] && compgen -G "$ISITE_OUTPUT/data/comments/*.json" > /dev/null; then
  cp "$ISITE_OUTPUT/data/comments/"*.json data/comments/
fi
if [ -d "$ISITE_OUTPUT/static/images/og" ] && compgen -G "$ISITE_OUTPUT/static/images/og/*.svg" > /dev/null; then
  cp "$ISITE_OUTPUT/static/images/og/"*.svg static/images/og/
fi
