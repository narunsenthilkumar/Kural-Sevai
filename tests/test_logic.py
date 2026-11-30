"""Unit tests for the complaint logic (no network, no key needed)."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
import logic


def test_tamil_script_streetlight():
    r = logic.understand("என் தெருவுல street light வேலை செய்யல")
    assert r["understood"] is True
    assert r["problem"] == "streetlight"
    assert r["problem_tamil"] == "தெரு விளக்கு"


def test_whisper_mishearing_streetlight_still_understood():
    # Whisper base hears விளக்கு (lla) as விலக்கு (la) and merges the
    # words — the demo's first turn depends on this matching.
    r = logic.understand("என் தெருவில் தெருவிலக்கு வேலை செய்யவில்லை")
    assert r["understood"] is True
    assert r["problem"] == "streetlight"
    r2 = logic.understand("என் தெருவில் தெரு விளக்கு வேலை செய்யவில்லை")
    assert r2["understood"] is True
    assert r2["problem"] == "streetlight"


def test_confirm_accepts_whisper_short_yes():
    # A short "ஆமாம்" comes back from Whisper as "அம்ம்" — that must
    # still confirm, or the ticket never files.
    draft = {"problem": "streetlight", "problem_tamil": "தெரு விளக்கு",
             "place": "தெரு"}
    assert logic.confirm_reply("அம்ம்", draft)["filed"] is True
    assert logic.confirm_reply("ஆமா", draft)["filed"] is True
    assert logic.confirm_reply("ஆமாம்", draft)["filed"] is True
    assert logic.confirm_reply("இல்ல", draft)["cancelled"] is True


def test_tanglish_water():
    r = logic.understand("En theruvula thanneer varala")
    assert r["understood"] is True
    assert r["problem"] == "water"


def test_english_garbage():
    r = logic.understand("garbage is not collected on my street")
    assert r["understood"] is True
    assert r["problem"] == "garbage"


def test_place_is_not_a_generic_word():
    r = logic.understand("En theruvula street light velai seiyala")
    assert r["place"] == "தெரு"
    r2 = logic.understand("Anna Nagar la thanneer varala")
    assert r2["place"] == "Anna Nagar"


def test_road_and_drainage():
    assert logic.understand("salaiyula periya kuzhi")[  "problem"] == "road"
    assert logic.understand("saakkadai adachu")[  "problem"] == "drainage"


def test_unknown_is_not_understood():
    r = logic.understand("vanakkam eppadi irukkeenga")
    assert r["understood"] is False


def test_empty_is_not_heard():
    assert logic.understand("")["spoken"] == logic.NOT_HEARD


def test_confirm_yes_and_no():
    draft = {"problem": "water", "problem_tamil": "தண்ணீர்", "place": "தெரு"}
    assert logic.confirm_reply("aamaam", draft)["filed"] is True
    assert logic.confirm_reply("ஆமாம்", draft)["filed"] is True
    c = logic.confirm_reply("illa", draft)
    assert c["filed"] is False and c["cancelled"] is True
    n = logic.confirm_reply("enna theriyum", draft)
    assert n["filed"] is False and n["cancelled"] is False


def test_full_ticket_flow():
    with tempfile.TemporaryDirectory() as d:
        db = os.path.join(d, "t.db")
        con = logic.init_db(db)
        draft = logic.understand("En theruvula street light velai seiyala")
        assert draft["understood"] is True
        filed = logic.file_complaint(con, draft)
        assert filed["ticket"] == "KS-2026-1042"
        assert "KS-2026-1042" in filed["spoken"]
        st = logic.get_status(con, "KS-2026-1042")
        assert st["status"] == "Received"
        assert st["status_tamil"] == "பெறப்பட்டது"
        assert logic.get_status(con, "KS-2026-9999") is None
        # second ticket increments
        filed2 = logic.file_complaint(
            con, logic.understand("thanneer varala"))
        assert filed2["ticket"] == "KS-2026-1043"
        # reopen resets status
        con.execute("UPDATE complaints SET status='Resolved' WHERE ticket=?",
                    ("KS-2026-1042",))
        ro = logic.reopen(con, "KS-2026-1042")
        assert ro is not None
        assert logic.get_status(con, "KS-2026-1042")["status"] == "Received"
        assert logic.reopen(con, "KS-2026-9999") is None
        con.close()


def test_officials_are_public_helplines_only():
    for o in logic.list_officials():
        assert o["name"] and o["role"] and o["phone"]
