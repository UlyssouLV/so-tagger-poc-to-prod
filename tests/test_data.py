"""Tests of the data preparation on a small synthetic CSV."""
import pandas as pd
import pytest

from so_tagger.data import build_dataset, load_raw, to_primary_tag


def _rows():
    """(post_id, tag_name, tag_id, tag_position, title): 'python' x6, 'java' x4, 'c#' x2."""
    rows = []
    post_id = 0
    for tag, count in [("python", 6), ("java", 4), ("c#", 2)]:
        for i in range(count):
            post_id += 1
            title = f"{tag} question {i}"
            rows.append((post_id, tag, 1, 0, title))
            rows.append((post_id, "secondary-tag", 2, 1, title))  # never a primary tag
    return rows


@pytest.fixture
def csv_path(tmp_path):
    columns = ["post_id", "tag_name", "tag_id", "tag_position", "title"]
    path = tmp_path / "posts.csv"
    pd.DataFrame(_rows(), columns=columns).to_csv(path, index=False)
    return path


def test_load_raw_missing_column_raises(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"post_id": [1], "title": ["x"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="tag_name"):
        load_raw(path)


def test_to_primary_tag_keeps_only_position_zero(csv_path):
    primary = to_primary_tag(load_raw(csv_path), top_k=10)
    assert len(primary) == 12
    assert "secondary-tag" not in set(primary["tag_name"])
    assert primary["post_id"].is_unique


def test_to_primary_tag_keeps_top_k(csv_path):
    primary = to_primary_tag(load_raw(csv_path), top_k=2)
    assert set(primary["tag_name"]) == {"python", "java"}


def test_to_primary_tag_deduplicates_and_drops_empty_titles():
    df = pd.DataFrame(
        {
            "post_id": [1, 1, 2, 3],
            "tag_name": ["php", "php", "php", "php"],
            "tag_position": [0, 0, 0, 0],
            "title": ["  same post  ", "same post", "   ", None],
        }
    )
    primary = to_primary_tag(df, top_k=5)
    assert primary["title"].tolist() == ["same post"]


def test_build_dataset_split_is_stratified_and_reproducible(csv_path):
    first = build_dataset(csv_path, top_k=2, test_size=0.5, random_state=0)
    second = build_dataset(csv_path, top_k=2, test_size=0.5, random_state=0)
    assert first == second
    assert first.labels == ["java", "python"]
    assert len(first.X_train) + len(first.X_test) == 10
    assert sorted(first.y_test) == ["java", "java", "python", "python", "python"]
