from cn_alpr.plate_rules import normalize_text, postprocess_plate, validate_plate


def test_valid_standard_plates():
    for text in ["京A12345", "沪B8K9L2", "粤Z1234港", "京A1234警", "京A1234学"]:
        v = validate_plate(text)
        assert v.valid, (text, v)
        assert v.text == text


def test_valid_new_energy_and_embassy():
    v = validate_plate("京AD12345")
    assert v.valid and v.kind == "new_energy" and v.text == "京AD12345"
    v = validate_plate("京A12345D")
    assert v.valid and v.kind == "new_energy"
    v = validate_plate("使123456")
    assert v.valid and v.kind == "embassy"


def test_invalid_plates():
    assert not validate_plate("").valid
    assert not validate_plate("京A1234").valid  # 长度 6
    assert not validate_plate("京A123456").valid  # 8 位但缺少 D/F，不是新能源车牌
    assert not validate_plate("AB12345").valid  # 首字符不是省份
    assert not validate_plate("京I12345").valid  # I 不是合法字母
    assert validate_plate("京A1234X").valid  # X 是合法字母
    assert not validate_plate("1234567").valid
    assert not validate_plate("京A12#45").valid
    assert not validate_plate("京A1234使").valid  # 使/领只能作使馆牌前缀


def test_normalize_fullwidth_and_confusions():
    assert normalize_text("京ａ１２３４５") == "京A12345"
    assert normalize_text("京A1234O") == "京A12340"
    assert normalize_text("京A1234I") == "京A12341"
    assert normalize_text(" 京A-12345 ") == "京A12345"


def test_postprocess_accept_and_reject():
    accepted, text, v, reason = postprocess_plate("京A12345", 0.95, min_confidence=0.8)
    assert accepted and text == "京A12345" and v.kind == "standard" and reason == "ok"

    accepted, text, v, reason = postprocess_plate("京A12345", 0.5, min_confidence=0.8)
    assert not accepted and reason == "low_confidence" and text == "京A12345"

    accepted, text, v, reason = postprocess_plate("ABC1234", 0.99, min_confidence=0.8)
    assert not accepted and reason == "invalid_province"

    accepted, text, v, reason = postprocess_plate("京AD12345", 0.99, min_confidence=0.8, accept_green=False)
    assert not accepted and reason == "green_disabled"
