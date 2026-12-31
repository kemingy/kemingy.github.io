#!/usr/bin/env python3
"""Generate OG cards for legacy posts by calling isite generate --input via CLI."""
import json
import os
import pathlib
import re
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
BLOG_DIR = ROOT / "content" / "blogs"
OUT_DIR = ROOT / "static" / "images" / "og"
SITE_TITLE = "Cyanide"
AUTHOR = "kemingy"
ISITE_BIN = os.environ.get("ISITE_BIN", "isite")


def read_string_field(frontmatter: str, key: str) -> str:
    m = re.search(rf'^{re.escape(key)}\s*=\s*(".*")$', frontmatter, re.MULTILINE)
    if not m:
        raise ValueError(f"missing or non-string {key} in frontmatter")
    return json.loads(m.group(1))


def main() -> None:
    posts = []
    for path in sorted(BLOG_DIR.glob("*.md")):
        if path.name == "_index.md" or path.name.startswith("issue-"):
            continue
        parts = path.read_text(encoding="utf-8").split("+++", 2)
        if len(parts) < 3:
            raise ValueError(f"invalid frontmatter in {path}")
        title = read_string_field(parts[1], "title")
        slug = read_string_field(parts[1], "slug")
        posts.append({"number": len(posts) + 1, "title": title, "slug": slug})

    if not posts:
        raise RuntimeError(f"no legacy posts found in {BLOG_DIR}")

    with tempfile.TemporaryDirectory(prefix="isite-legacy-og-") as tmp:
        tmp_path = pathlib.Path(tmp)
        input_json = tmp_path / "issues.json"
        output_dir = tmp_path / "isite-out"
        # models.Issue JSON field names: number, title, user.login
        payload = [
            {
                "number": p["number"],
                "title": p["title"],
                "body": "",
                "user": {"login": AUTHOR},
            }
            for p in posts
        ]
        input_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        subprocess.run(
            [
                ISITE_BIN,
                "generate",
                "--input",
                str(input_json),
                "--engine",
                "hugo",
                "--title",
                SITE_TITLE,
                "--base-url",
                "https://blog.mapotofu.org/",
                "--output",
                str(output_dir),
            ],
            check=True,
        )

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        src_og_dir = output_dir / "static" / "images" / "og"
        for p in posts:
            src = src_og_dir / f"issue-{p['number']}.svg"
            if not src.is_file():
                raise RuntimeError(f"isite did not produce {src}")
            (OUT_DIR / f"{p['slug']}.svg").write_bytes(src.read_bytes())

    print(f"generated {len(posts)} legacy OG cards via isite in {OUT_DIR}")


if __name__ == "__main__":
    main()
