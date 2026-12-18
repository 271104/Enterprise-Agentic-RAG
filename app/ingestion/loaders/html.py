import re

import logfire
from bs4 import BeautifulSoup

# Elements that start a new paragraph. Inline elements (a, code, b, span, ...) stay inside
# the surrounding sentence instead of being split onto lines of their own.
_BLOCK_TAGS = [
    "address", "article", "aside", "blockquote", "dd", "details", "div", "dl", "dt",
    "figcaption", "figure", "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "header",
    "hr", "li", "main", "nav", "ol", "p", "pre", "section", "summary", "table", "tr", "ul",
]  # fmt: skip
# Private-use characters: unlike \x1c-\x1f they are not matched by the regex \s class.
_PARAGRAPH_MARK = "\ue000"  # placeholder for a paragraph break
_LINE_MARK = "\ue001"  # placeholder for a line break that must survive whitespace folding


def parse_html(file_path: str) -> str:
    """
    Parse HTML into readable text for RAG, separating block elements with blank lines
    so the chunker can split on real paragraph boundaries.
    """
    with logfire.span("📄 HTML Parsing", filename=file_path):
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()

            soup = BeautifulSoup(content, "html.parser")

            # 1. Remove junk (scripts, styles, metadata)
            for tag in soup(["script", "style", "meta", "noscript", "template"]):
                tag.decompose()

            # 2. Keep line structure inside preformatted blocks and explicit line breaks
            for pre in soup.find_all("pre"):
                pre_text = pre.get_text().replace("\n", _LINE_MARK)
                pre.replace_with(soup.new_string(f"{_PARAGRAPH_MARK}{pre_text}{_PARAGRAPH_MARK}"))
            for br in soup.find_all("br"):
                br.replace_with(soup.new_string(_LINE_MARK))

            # 3. Mark block boundaries, then fold all other whitespace to single spaces
            for tag in soup.find_all(_BLOCK_TAGS):
                tag.insert_before(_PARAGRAPH_MARK)
                tag.insert_after(_PARAGRAPH_MARK)
            text = re.sub(r"\s+", " ", soup.get_text())

            paragraphs = []
            for block in text.split(_PARAGRAPH_MARK):
                lines = [line.strip() for line in block.split(_LINE_MARK)]
                paragraph = "\n".join(line for line in lines if line)
                if paragraph:
                    paragraphs.append(paragraph)
            return "\n\n".join(paragraphs)
        except Exception as e:
            logfire.error(f"❌ HTML Parse Failed: {e}")
            raise e
