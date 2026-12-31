og:
	go -C scripts/legacy-og run . -content "$(CURDIR)/content/blogs" -out "$(CURDIR)/static/images/og" -site-title "Cyanide" -author "kemingy"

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
