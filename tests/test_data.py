from defect_autolabel.data import count_by_type, get_split, list_samples, load_mask


def test_list_samples(fake_mvtec):
    train = list_samples(fake_mvtec, "toy", "train")
    test = list_samples(fake_mvtec, "toy", "test")
    assert len(train) == 6 and all(s.label == 0 for s in train)
    assert len(test) == 30
    assert all((s.mask_path is None) == (s.label == 0) for s in test)


def test_split_is_stratified_disjoint_and_saved(fake_mvtec, tmp_path):
    split = get_split(fake_mvtec, "toy", splits_dir=tmp_path / "splits")
    val, test = count_by_type(split["val"]), count_by_type(split["test"])
    assert val == {"dent": 3, "good": 3, "scratch": 3}  # 30% of 10 per type
    assert test == {"dent": 7, "good": 7, "scratch": 7}
    assert not {s.path for s in split["val"]} & {s.path for s in split["test"]}
    # loading again returns exactly the same split
    again = get_split(fake_mvtec, "toy", splits_dir=tmp_path / "splits")
    assert [s.path for s in again["val"]] == [s.path for s in split["val"]]


def test_load_mask(fake_mvtec):
    s = next(s for s in list_samples(fake_mvtec, "toy", "test") if s.label == 1)
    m = load_mask(fake_mvtec / s.mask_path, (32, 32))
    assert m.dtype == bool and m.sum() == 100
    assert not load_mask(None, (32, 32)).any()
