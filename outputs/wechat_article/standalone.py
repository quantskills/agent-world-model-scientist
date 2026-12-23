"""Recreate the original copyable article with embedded images offline."""
import base64
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTICLE = HERE / "wechat_article_pro_copyable.html"


def embed(match):
    image = HERE / match.group(0).decode("ascii")
    encoded = base64.b64encode(image.read_bytes())
    return b"data:image/" + match.group(1) + b";base64," + encoded


if __name__ == "__main__":
    result = re.sub(rb"images_pro/[a-zA-Z0-9_-]+\.(png|gif)(?=[\"'])", embed, ARTICLE.read_bytes())
    out = HERE / "wechat_article_standalone.html"
    with out.open("xb") as stream:
        stream.write(result)
    print(out)
