from scripts import check_pdf_cells as check

TABLE = (
    "\\begin{xltabular}{\\linewidth}{lX}\n\\toprule\nDate & Text \\\\\n\\midrule\n"
    "2026-12-10 & The rule says that the loss follows the traces and their style if the "
    "lower bound is above \\Limit{} points, and \\texttt{undecided} otherwise. \\\\\n"
    "short & cell \\\\\n\\bottomrule\n\\end{xltabular}\n"
)
VALUES = {"Limit": "2"}


def test_a_cell_whose_end_is_in_the_pdf_text_passes():
    pdf = (
        "Date Text 2026-12-10 The rule says that the loss fol-\nlows the traces and their "
        "style if the lower bound is above 2 points, and undecided otherwise."
    )
    assert check.missing(TABLE, pdf, VALUES) == ([], 1)


def test_a_clipped_cell_is_reported_and_short_cells_are_skipped():
    pdf = "2026-12-10 The rule says that the loss follows the traces and their style if the lower"
    absent, checked = check.missing(TABLE, pdf, VALUES)
    assert checked == 1 and len(absent) == 1 and absent[0].endswith("otherwise.")


def test_ligatures_and_hyphenation_do_not_matter():
    assert check.alnum("ﬁne-tun- ing") == "finetuning"
