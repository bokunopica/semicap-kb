from semicap_kb.retrieval.fusion import rrf_fuse
from semicap_kb.retrieval.types import Hit


def hit(i: int, text: str | None = None, source: str = "dense") -> Hit:
    return Hit(id=f"id{i}", content=text or f"content {i}", source=source)


def test_rrf_prefers_items_ranked_by_both_routes():
    dense = [hit(1), hit(2), hit(3)]
    keyword = [hit(2, source="keyword"), hit(4, source="keyword"), hit(1, source="keyword")]
    fused = rrf_fuse({"dense": dense, "keyword": keyword}, {"dense": 1.0, "keyword": 1.0}, k=60)
    # item 2: 1/62 + 1/61 ; item 1: 1/61 + 1/63
    assert fused[0].content == "content 2"
    assert fused[1].content == "content 1"
    assert fused[0].scores["routes"] == ["dense", "keyword"]
    assert len(fused) == 4


def test_rrf_merges_identical_content():
    dense = [hit(1), hit(2, text="same text")]
    keyword = [hit(9, text="same  text", source="keyword")]
    fused = rrf_fuse({"dense": dense, "keyword": keyword}, {"dense": 1.0, "keyword": 1.0}, k=60)
    same = [h for h in fused if "same" in h.content]
    assert len(same) == 1
    assert same[0].source == "dense+keyword"
    assert same[0].score == 1 / 62 + 1 / 61


def test_rrf_weights_change_order():
    dense = [hit(1), hit(2)]
    keyword = [hit(3, source="keyword")]
    w_kw = rrf_fuse({"dense": dense, "keyword": keyword}, {"dense": 0.1, "keyword": 1.0}, k=60)
    w_dense = rrf_fuse({"dense": dense, "keyword": keyword}, {"dense": 1.0, "keyword": 0.1}, k=60)
    assert w_kw[0].content == "content 3"
    assert w_dense[0].content == "content 1"


def test_rrf_skips_zero_weight_route():
    fused = rrf_fuse(
        {"dense": [hit(1)], "kg": [hit(2, text="kg block", source="kg")]},
        {"dense": 1.0, "kg": 0.0},
        k=60,
    )
    assert [h.content for h in fused] == ["content 1"]


def test_rrf_is_deterministic_on_ties():
    a = rrf_fuse({"dense": [hit(1), hit(2)]}, {"dense": 1.0}, k=60)
    b = rrf_fuse({"dense": [hit(1), hit(2)]}, {"dense": 1.0}, k=60)
    assert [h.id for h in a] == [h.id for h in b] == ["id1", "id2"]
