import pytest

from eval.verifier import extract_answer, grade, last_boxed


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"so \boxed{\frac{1}{2}}.", r"\frac{1}{2}"),
        (r"\boxed{\left\{1, 2\right\}}", r"\left\{1, 2\right\}"),
        (r"first \boxed{1} then \boxed{2}", "2"),
        (r"\boxed{3} and an unfinished \boxed{4", "3"),
        (r"\boxed{}", ""),
        ("no box here", None),
        ("", None),
    ],
)
def test_last_boxed(text, expected):
    assert last_boxed(text) == expected


@pytest.mark.parametrize(
    ("text", "strict", "lenient"),
    [
        (r"<think>\boxed{1}</think> answer \boxed{2}", "2", "2"),
        (r"<think>\boxed{1}</think> no box", None, "1"),
        (r"<think>maybe \boxed{1}", None, "1"),
        (r"reasoning </think> \boxed{5}", "5", "5"),
        (r"plain \boxed{7}", "7", "7"),
    ],
)
def test_extraction_rule(text, strict, lenient):
    assert extract_answer(text) == strict
    assert extract_answer(text, lenient=True) == lenient


@pytest.mark.parametrize(
    ("gold", "answer"),
    [
        (r"\frac{1}{2}", "0.5"),
        (r"\frac{1}{2}", r"\dfrac{1}{2}"),
        (r"\frac{1}{2}", r"\tfrac12"),
        (r"50\%", "0.5"),
        (r"90^\circ", "90"),
        ("5", r"5 \text{ cm}"),
        (r"\$5", "5"),
        ("[0,1)", "[0, 1)"),
        (r"\{1,2,3\}", r"\{3,2,1\}"),
        (r"\begin{pmatrix}1\\2\end{pmatrix}", r"\begin{pmatrix} 1 \\ 2 \end{pmatrix}"),
        ("5", "x=5"),
        ("x=5", "5"),
        (r"\text{(C)}", "C"),
        (r"\infty", r"\infty"),
        (r"\text{Evelyn}", r"\text{Evelyn}"),
        ("1,000", "1000"),
        (r"3\sqrt{2}", r"\sqrt{18}"),
        (r"\left(3, \frac{\pi}{2}\right)", r"(3,\pi/2)"),
    ],
)
def test_equivalent_answers_are_correct(gold, answer):
    assert grade(gold, answer) == "correct"


@pytest.mark.parametrize(
    ("gold", "answer"),
    [
        ("[0,1)", "[0,1]"),
        ("(1,2)", "(2,1)"),
        ("C", "D"),
        (r"\infty", r"-\infty"),
        ("5", r"\text{NaN}"),
        ("5", ""),
        ("2", "1,2"),
        (r"\text{Evelyn}", r"\text{Bob}"),
        ("-3", "3"),
        ("0.333", r"\frac13"),
    ],
)
def test_different_answers_are_wrong(gold, answer):
    assert grade(gold, answer) == "wrong"


def test_unparsable_gold_is_reported_separately():
    assert grade("", "5") == "unparsable_gold"
