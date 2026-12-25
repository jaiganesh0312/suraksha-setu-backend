from evals.experiments import fuse, lexical


def test_fusion_rewards_agreement_and_preserves_dense_ties():
    assert fuse(["a", "b"], ["c", "b"]) == ["b", "a", "c"]
    assert fuse(["a", "a", "b"], []) == ["a", "b"]


def test_synonyms_are_optional_and_query_is_parameterized():
    class Capture:
        def execute(self, sql, args):
            self.args = args
            return []

    db = Capture()
    scope = ("FAMILY", "1.0")
    for enabled in (False, True):
        lexical(db, "Setu Family patient share abroad?", scope, enabled)
        query = db.args[0]
        assert ("outside" in query and "payment" in query) == enabled
        assert "family" not in query
        assert db.args[1:3] == scope
