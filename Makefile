ISITE_BIN ?= isite

og:
	ISITE_BIN="$(ISITE_BIN)" python3 scripts/gen-legacy-og.py

build: og
	hugo

serve: og
	hugo server

isite:
	./scripts/sync-isite.sh

clean:
	rm -rf public output data/posts data/comments static/images/og .hugo_build.lock
	rm -f content/blogs/issue-*.md
	@rmdir data static/images 2>/dev/null || true
