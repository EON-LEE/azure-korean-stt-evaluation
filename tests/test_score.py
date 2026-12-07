import unicodedata

from kstt.score import edit_distance, normalize, paired_bootstrap


def test_strict_normalization():
    assert normalize("Hello, 세계!  OK?") == "hello세계ok"
    assert normalize("어, 그래서 음... 10% 갔어요.") == "어그래서음10갔어요"
    assert normalize(unicodedata.normalize("NFD", "한국어")) == "한국어"


def test_lenient_drops_whole_filler_tokens_only():
    assert normalize("어, 그래서 음... 갔어요. 흠", lenient=True) == "그래서갔어요"
    assert normalize("어머 음식 아이 으악", lenient=True) == "어머음식아이으악"


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3


def test_paired_bootstrap_sign():
    same = paired_bootstrap([1, 2, 3], [1, 2, 3], [10, 10, 10])
    assert same["delta"] == 0 and same["p"] == 1.0
    worse = paired_bootstrap([0] * 50, [2] * 50, [10] * 50)
    assert worse["delta"] == 0.2 and worse["lo"] > 0 and worse["p"] < 0.05
