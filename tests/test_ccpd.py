import pytest

from cn_alpr.plate_rules import validate_plate
from training.ccpd import (
    CCPD_ADS,
    CCPD_ALPHABETS,
    CCPD_PROVINCES,
    decode_ccpd_number,
    parse_ccpd_filename,
    yolo_label_line,
)

SAMPLE = "025-95_113-154&383_386&473-386&473_177&454_154&383_363&402-0_0_22_27_27_33_16-37-15.jpg"


def test_parse_sample_filename():
    rec = parse_ccpd_filename(SAMPLE)
    assert rec.text == "皖AY339S"
    assert rec.bbox == (154, 383, 386, 473)
    # 文件顺序 BR, BL, TL, TR -> 转成 TL, TR, BR, BL
    assert rec.quad_tl_tr_br_bl == [(154, 383), (363, 402), (386, 473), (177, 454)]
    assert validate_plate(rec.text).valid


def test_decode_green_8_char():
    indices = [0, 0] + [CCPD_ADS.index("D"), CCPD_ADS.index("1"), CCPD_ADS.index("2"), CCPD_ADS.index("3"), CCPD_ADS.index("4"), CCPD_ADS.index("5")]
    text = decode_ccpd_number(indices)
    assert text == "皖AD12345"
    assert validate_plate(text).valid and validate_plate(text).kind == "new_energy"


def test_decode_rejects_sentinel_o():
    idx = [CCPD_PROVINCES.index("O"), 0, 0, 0, 0, 0, 0]
    with pytest.raises(ValueError):
        decode_ccpd_number(idx)


def test_bad_filename():
    with pytest.raises(ValueError):
        parse_ccpd_filename("not-a-ccpd-file.jpg")
    with pytest.raises(ValueError):
        parse_ccpd_filename("1-2-3-4-5-6.jpg")


def test_yolo_label_line():
    line = yolo_label_line((100, 50, 300, 150), 640, 480, class_id=0)
    parts = line.split()
    assert parts[0] == "0"
    assert abs(float(parts[1]) - 200 / 640) < 1e-5
    assert abs(float(parts[2]) - 100 / 480) < 1e-5
    assert abs(float(parts[3]) - 200 / 640) < 1e-5
    assert abs(float(parts[4]) - 100 / 480) < 1e-5
