"""Unit tests for astroviper.distributed_applications.reports.pdf_flow (headless matplotlib)."""

import io
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.image
import numpy as np
import pytest

from astroviper.distributed_applications.reports.pdf_flow import PdfFlow
from tests.utils.figures import drawn_texts, text_problems

PAGE = np.array([8.5, 11.0])  # inches
MARGIN = 0.6


def _flow(tmp_path):
    return PdfFlow(str(tmp_path / "x.pdf"), "x_report.pdf", "The title")


def _texts(pages):
    """The texts of each page without its foot. No text of a page has small letters, is cut,
    stands in the margins or runs into another one."""
    texts = []
    for number, page in enumerate(pages, 1):
        *of_page, name, page_number = (text.get_text() for text in page.texts)
        assert (name, page_number) == ("x_report.pdf", f"page {number}")
        texts.append(of_page)
        assert min(text.get_fontsize() for text in page.texts) >= 7
        page.set_dpi(300)  # letters as wide as in the file, which has no dots
        problems = text_problems(page)
        assert [text for text in problems if "has letters of" not in text] == []
        for text, corners in drawn_texts(page)[0][:-2]:
            assert (corners / 72 > MARGIN - 0.02).all(), text.get_text()
            assert (corners / 72 < PAGE - MARGIN + 0.02).all(), text.get_text()
    return texts


def test_a_table_goes_over_several_pages(tmp_path, pdf_pages):
    """The header stands on each page, and so does the name of a group that goes on there. No
    cell is lost."""
    n_rows = 130
    long = "A text of many words, which needs more than one line in its column: " * 3
    names = ["group", "row", "number (mJy)", "explanation"]
    groups = [{0: "first group", 100: "second group"}.get(i, "") for i in range(n_rows)]
    columns = [
        (names[0], groups, False, True),
        (names[1], [f"row_{i}" for i in range(n_rows)], False, False),
        (names[2], [f"{i}.25" for i in range(n_rows)], True, False),
        (names[3], ["short" if i % 9 else long for i in range(n_rows)], False, False),
    ]
    flow = _flow(tmp_path)
    flow.text("The first text.", 9)
    flow.table(columns, groups=True, caption="The caption.")
    flow.close()
    texts = _texts(pdf_pages)
    assert len(texts) > 2
    assert texts[0].pop(0) == "The first text."
    assert texts[-1].pop() == "The caption."
    for i, of_page in enumerate(texts):
        header, cells = of_page[:4], of_page[4:]
        assert header == names
        first_row = next(int(text[4:]) for text in cells if text.startswith("row_"))
        assert cells[0] == ("second group" if first_row >= 100 else "first group")
        assert first_row > 0 or i == 0
    all_texts = [text for of_page in texts for text in of_page]
    for texts_of_cells in (columns[1][1], columns[2][1]):
        assert [text for text in all_texts if text in texts_of_cells] == texts_of_cells
    words = " ".join(all_texts).split()
    assert words.count("needs") == 3 * len(range(0, n_rows, 9))
    # The numbers stand below each other.
    numbers = [
        corners[:, 0].max()
        for text, corners in drawn_texts(pdf_pages[1])[0]
        if text.get_text().endswith(".25")
    ]
    assert len(numbers) > 20 and np.ptp(numbers) < 1


def test_columns_without_room_follow_in_another_table(tmp_path, pdf_pages):
    """Each table has the index, and no column is lost."""
    quantities = [f"quantity_{i} (mJy per beam)" for i in range(20)]
    columns = [("source", ["one", "two"], False, True)] + [
        (name, [f"{i}.125", f"{i}.375"], True, False)
        for i, name in enumerate(quantities)
    ]
    flow = _flow(tmp_path)
    flow.table(columns)
    flow.close()
    (texts,) = _texts(pdf_pages)
    assert texts.count("source") == texts.count("one") == texts.count("two") > 1
    assert {f"quantity_{i}" for i in range(20)} <= set(" ".join(texts).split())
    assert {f"{i}.375" for i in range(20)} <= set(texts)


def test_long_words_and_rows_stay_on_the_page(tmp_path, pdf_pages):
    """A path is broken where the line ends, and a row that is higher than a page goes on on
    the next page."""
    path = "/data/" + "a_long_name_of_a_directory/" * 6
    flow = _flow(tmp_path)
    flow.table(
        [
            ("name", ["path", "list"], False, True),
            ("value", [path, "word " * 5000], False, False),
            ("other", ["of the first row " * 4, "of the second row"], False, False),
        ]
    )
    flow.close()
    texts = [text for of_page in _texts(pdf_pages) for text in of_page]
    assert len(pdf_pages) > 2
    assert path in "".join(texts)
    assert " ".join(texts).split().count("word") == 5000


def test_lines_of_a_program(tmp_path, pdf_pages):
    """They keep their spaces. A line that is wider than the page is broken."""
    lines = ["    short  line", "", "a line of 140 letters ".ljust(140, "x")]
    flow = _flow(tmp_path)
    flow.monospace("\n".join([*lines, "words " * 60]))
    flow.close()
    (texts,) = _texts(pdf_pages)
    assert texts[:2] == lines[:2]
    assert "".join("".join(texts[2:-3]).split()) == "".join(lines[2].split())
    assert " ".join(texts[-3:]).split() == ["words"] * 60


def _picture(height):
    """A PNG picture of 7 inches by ``height`` inches with 50 dots per inch."""
    file = io.BytesIO()
    matplotlib.image.imsave(file, np.zeros((round(50 * height), 350)), format="png")
    return file.getvalue()


@pytest.mark.parametrize(
    "height, page, shown",
    [
        (5.0, 1, 5.0),
        (7.0, 1, 6.72 - 0.08 - 10 / 72 - 0.08),  # a little smaller, to fit
        (8.0, 2, 8.0),
        (12.0, 2, 9.8 - 0.08 - 10 / 72 - 0.08),  # larger than a page
    ],
)
def test_size_of_a_picture(tmp_path, pdf_pages, height, page, shown):
    """A picture and its caption are on one page. After a picture of 3 inches the first page
    has 6.72 inches."""
    flow = _flow(tmp_path)
    flow.image(_picture(3.0), 50)
    flow.image(_picture(height), 50, caption="The caption.")
    flow.close()
    assert len(pdf_pages) == page
    texts = _texts(pdf_pages)
    assert texts[-1] == ["The caption."]
    box = pdf_pages[-1].axes[-1].get_position()
    assert box.height * PAGE[1] == pytest.approx(shown, abs=0.01)
    assert box.width * PAGE[0] == pytest.approx(7 * shown / height, abs=0.01)
    caption = pdf_pages[-1].texts[0].get_position()[1]
    assert MARGIN / PAGE[1] < caption < box.y0


def _objects(content):
    """The objects of a PDF file and its trailer, found as a program finds them: from the end
    of the file, by the tables of the places of the objects."""
    objects, newest_trailer = {}, None
    start = int(re.search(rb"startxref\s+(\d+)\s+%%EOF\s*$", content)[1])
    while start is not None:
        assert content.startswith(b"xref\n", start)
        place = start + 5
        while not content.startswith(b"trailer", place):
            end = content.index(b"\n", place)
            first, count = map(int, content[place:end].split())
            for i in range(count):
                entry = content[end + 1 + 20 * i : end + 1 + 20 * (i + 1)]
                if entry[17:18] == b"n":
                    at, number = int(entry[:10]), first + i
                    assert content.startswith(b"%d 0 obj" % number, at)
                    text = content[at : content.index(b"endobj", at)]
                    objects.setdefault(number, text)
            place = end + 1 + 20 * count
        trailer = content[place : content.index(b"startxref", place)]
        newest_trailer = newest_trailer or trailer
        previous = re.search(rb"/Prev (\d+)", trailer)
        start = int(previous[1]) if previous else None
    return objects, newest_trailer


def _outline(content):
    """The entries of the outline: title, number of the page, entries below it."""
    objects, trailer = _objects(content)

    def linked(name, text):
        link = re.search(rb"/%s (\d+) 0 R" % name, text)
        return objects[int(link[1])] if link else None

    catalogue = linked(b"Root", trailer)
    kids = re.search(rb"/Kids \[(.*?)\]", linked(b"Pages", catalogue), re.S)[1]
    pages = re.findall(rb"(\d+) 0 R", kids)

    def below(text):
        entries, entry = [], linked(b"First", text)
        while entry:
            title = bytes.fromhex(re.search(rb"/Title <(\w+)>", entry)[1].decode())
            page = pages.index(re.search(rb"/Dest \[(\d+) 0 R", entry)[1])
            entries.append((title.decode("utf-16"), page + 1, below(entry)))
            entry = linked(b"Next", entry)
        return entries

    outline = linked(b"Outlines", catalogue)
    return below(outline), int(re.search(rb"/Count (\d+)", outline)[1])


def test_the_headings_are_the_outline_of_the_file(tmp_path, pdf_pages):
    """A program finds them as the format tells. A heading stands on the page of the item after
    it, and one without a level is no entry."""
    flow = _flow(tmp_path)
    flow.heading("The title", 16)
    flow.heading("Noise \N{MINUS SIGN} (3 \N{MULTIPLICATION SIGN} \\)", 13, 1)
    flow.text("text", 9)
    flow.image(_picture(8.0), 50)
    flow.heading("Second", 13, 1)
    flow.heading("First below", 11, 2)
    flow.text("On the second page. " * 30, 9)
    flow.heading("Second below", 11, 2)
    flow.leave_out("A fold")
    flow.leave_out("Another fold")
    flow.heading("Third", 13, 1)
    flow.text("the end", 9)
    flow.close()
    first, second = _texts(pdf_pages)
    assert first[0] == "The title" and first[-1] == "text"
    assert second[:2] == ["Second", "First below"]
    assert second[-3:-1] == [
        "Only in the report as html: A fold; Another fold.",
        "Third",
    ]
    content = (tmp_path / "x.pdf").read_bytes()
    entries, n_entries = _outline(content)
    assert entries == [
        ("Noise \N{MINUS SIGN} (3 \N{MULTIPLICATION SIGN} \\)", 1, []),
        ("Second", 2, [("First below", 2, []), ("Second below", 2, [])]),
        ("Third", 2, []),
    ]
    assert n_entries == 5
    assert b"/Title (The title)" in content


def test_a_file_without_sections_has_no_outline(tmp_path, pdf_pages):
    flow = _flow(tmp_path)
    flow.heading("The title", 16)
    flow.close()
    assert _texts(pdf_pages) == [["The title"]]
    content = (tmp_path / "x.pdf").read_bytes()
    _objects(content)
    assert b"/Outlines" not in content
