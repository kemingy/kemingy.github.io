build:
	hugo

serve:
	hugo server

isite:
	./scripts/sync-isite.sh

clean:
	rm -rf public output data/posts data/comments .hugo_build.lock
	rm -f content/blogs/issue-*.md static/images/og/issue-*.svg
	@rmdir data static/images/og 2>/dev/null || true
