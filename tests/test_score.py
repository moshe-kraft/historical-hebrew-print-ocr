"""python -m pytest tests"""
import pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from column_order import fix_order
from score import score_page, summarize

RIGHT = "ועדיין לא בשלה כל צרכה ודאי אי לא מתריעין תו לא גדלי קמ\"ל דלאו מילתא היא אע\"ג דאקון גדלי טפי וכן פירשו התוס' " * 3
LEFT = "ואם מתפלל מועיל להם דאקנתא לאו מילתא ולהאי לישנא יבשו לא לגריעותא קאמר דשוב אין לה תקנה ואין תפלה מועיל לה מעתה " * 3


def rate(ref, hyp, key="CER_letters"):
    return summarize([score_page(ref, hyp)])[key]


def test_exact_copy():
    assert rate(RIGHT, RIGHT) == 0


def test_marks_quotes_and_line_breaks_do_not_count():
    assert rate('רש"י ותוס\'', "```\nרַשִׁ״י\nותוס׳\n```") == 0


def test_one_wrong_letter():
    assert abs(rate("אבגדה", "אבגדח") - 0.2) < 1e-9


def test_missing_page_is_a_full_error():
    assert rate(RIGHT, "") == 1


def test_swapped_columns():
    swapped = LEFT + RIGHT
    assert rate(RIGHT + LEFT, swapped) > 0.5 and rate(RIGHT + LEFT, swapped, "BoW_F1") == 1
    text, done = fix_order(RIGHT + LEFT, swapped)
    assert done and rate(RIGHT + LEFT, text) == 0


def test_right_order_is_left_alone():
    assert fix_order(RIGHT + LEFT, RIGHT + LEFT) == (RIGHT + LEFT, False)
