import json
import pathlib

import numpy as np
import pytest

from eval.scoring import score
from localchart import rag
from localchart.flatten import to_chunk

CHUNKS = [
    {"id": "Patient/1", "type": "Patient", "text": "Patient: A B, female, born 1970-01-01"},
    {"id": "MedicationRequest/on", "type": "MedicationRequest", "text": "Medication: Lisinopril (status: active, prescribed 2024-01-01)"},
    {"id": "MedicationRequest/off", "type": "MedicationRequest", "text": "Medication: Ibuprofen (status: stopped, prescribed 2019-01-01)"},
]


class FakeEmbedder:
    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 2))


@pytest.fixture
def index(monkeypatch):
    monkeypatch.setattr(rag, "_emb", FakeEmbedder())
    return rag.PatientIndex(CHUNKS)


def ids(chunks):
    return {c["id"] for c in chunks}


@pytest.mark.parametrize("q", ["What medications is the patient currently taking?", "Is the patient taking warfarin?",
                               "List active medications"])
def test_current_questions_drop_stopped_records(index, q):
    assert "MedicationRequest/on" in ids(index.search_v2(q))
    assert "MedicationRequest/off" not in ids(index.search_v2(q))


@pytest.mark.parametrize("q", ["What medications did the patient stop taking?", "List inactive medications",
                               "What medications is the patient no longer taking?", "Medication history?"])
def test_past_questions_keep_stopped_records(index, q):
    assert "MedicationRequest/off" in ids(index.search_v2(q))


def test_filter_unchanged_for_every_eval_question():
    """The published results used the old substring rule; the new rule must agree on all eval questions."""
    old = ("active", "current", "currently", "taking", " now")
    for q in json.loads(pathlib.Path("eval/questions.json").read_text()):
        text = q["question"]
        assert rag.wants_active_only(text) == any(w in f" {text.lower()} " for w in old), text


def test_citation_checks():
    r = rag.check_citations("- Lisinopril [MedicationRequest/on]\n- Aspirin [MedicationRequest/zzz]\n- Uncited",
                            ids(CHUNKS), ids(CHUNKS))
    assert r["invalid_not_in_record"] == ["MedicationRequest/zzz"] and len(r["uncited_bullets"]) == 1


def test_wrong_record_is_flagged():
    by_id = {c["id"]: c for c in CHUNKS}
    assert rag.check_support("- Lisinopril [MedicationRequest/on]", by_id) == []
    assert len(rag.check_support("- Warfarin [MedicationRequest/on]", by_id)) == 1


def test_scoring_does_not_credit_stopped_records():
    by_id = {c["id"]: c for c in CHUNKS}
    s = score({"truth": [{"id": "MedicationRequest/on", "name": "Lisinopril"}]},
              "- Lisinopril [MedicationRequest/on]\n- Ibuprofen [MedicationRequest/off]", by_id)
    assert (s["tp"], s["cited"], s["supported"]) == (1, 2, 1)


def test_flatten_condition():
    c = to_chunk({"resourceType": "Condition", "id": "9", "code": {"text": "Asthma"}, "onsetDateTime": "2010-01-01T00:00:00Z",
                  "clinicalStatus": {"coding": [{"code": "active"}]}})
    assert c["id"] == "Condition/9" and c["text"] == "Condition: Asthma (status: active, onset 2010-01-01)"
