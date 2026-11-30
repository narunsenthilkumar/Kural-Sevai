"""Complaint understanding + storage for Kural Sevai v3.

Tamil keyword matching works on Tamil-script transcripts from the local
Whisper model, and on Tanglish (Tamil words in Latin letters) when the
model hears English loanwords. Whisper sometimes confuses Tamil letters
(ள vs ல — "விளக்கு" comes out as "விலக்கு"), so the common mishearings
are listed as keywords too. No network, no AI key needed for this module.
"""
import re
import sqlite3

WELCOME = "வணக்கம், குரல் சேவை. உங்கள் புகாரைத் தமிழில் சொல்லுங்கள்."
NOT_HEARD = "ஒன்றும் கேட்கவில்லை. மீண்டும் சொல்லுங்கள்."
NOT_UNDERSTOOD = ("சரியாகப் புரியவில்லை. பிரச்சினையை மீண்டும் சொல்லுங்கள் — "
                  "தெரு விளக்கு, தண்ணீர், குப்பை, சாலை, சாக்கடை.")
MODELS_MISSING = ("குரல் மாடல் இன்னும் download ஆகவில்லை. "
                  "setup_models.py-ஐ ஒரு முறை run பண்ணுங்கள்.")
NO_TICKET_STATUS = ("இன்னும் எந்தப் புகாரும் பதிவு செய்யவில்லை. "
                    "முதலில் மைக்கில் புகாரைச் சொல்லுங்கள், பிறகு அதன் நிலையைக் கேட்கலாம்.")
NO_TICKET_REOPEN = ("திரும்பத் திறக்க எந்தப் புகாரும் இல்லை. "
                    "முதலில் ஒரு புகாரைப் பதிவு செய்யுங்கள், "
                    "அது சரியாகவில்லை என்றால் பிறகு திரும்பத் திறக்கலாம்.")

PROBLEMS = [
    ("streetlight", "தெரு விளக்கு",
     ["street light", "streetlight", "தெரு விளக்கு", "theru vilakku",
      "vilakku", "விளக்கு", "மின் விளக்கு", "min vilakku",
      # Whisper often hears விளக்கு (lla) as விலக்கு (la) — same sound,
      # different letter. Both must match, or the demo's first turn fails.
      "தெரு விலக்கு", "விலக்கு", "தெருவிலக்கு"]),
    ("water", "தண்ணீர்",
     ["தண்ணீர்", "தண்ணி", "thanneer", "thanni", "water", "குடிநீர்", "kudineer",
      "pipe", "குழாய்"]),
    ("garbage", "குப்பை",
     ["குப்பை", "kuppai", "garbage", "waste", "kachada", "குப்பைக் கூளம்"]),
    ("road", "சாலை",
     ["சாலை", "saalai", "road", "குழி", "kuzhi", "pothole", "gundu",
      "சாலை குண்டு"]),
    ("drainage", "சாக்கடை",
     ["சாக்கடை", "saakkadai", "saagadai", "drainage", "drain",
      "கழிவுநீர்", "sewer"]),
]

YES_WORDS = ["aamaam", "ஆமாம்", "aamaa", "yes", "sari", "சரி", "seri",
             "சரி", "ok", "confirm", "செய்யுங்கள்", "podunga",
             # Whisper hears a short "ஆமாம்" as "அம்ம்" / "ஆமா" — one-word
             # clips are its weakest case. Match those too, or the demo's
             # confirm turn fails even though the user said yes.
             "ஆமா", "அம்ம்", "amm", "aam"]
NO_WORDS = ["illa", "இல்லை", "illai", "no", "venam", "வேண்டாம்",
            "cancel", "rattu", "ரத்து", "இல்ல"]

STATUS_TAMIL = {
    "Received": "பெறப்பட்டது",
    "Assigned": "ஒதுக்கப்பட்டது",
    "Resolved": "சரி செய்யப்பட்டது",
}

OFFICIALS = [
    {"name": "சென்னை மாநகராட்சி உதவி எண்", "role": "புகார் பதிவு — அனைத்து பிரச்சினைகள்",
     "phone": "1913"},
    {"name": "முதல்வர் உதவி எண்", "role": "தமிழ்நாடு அரசு — பொது புகார்கள்",
     "phone": "1100"},
    {"name": "மின் வாரியம் (TANGEDCO)", "role": "தெரு விளக்கு, மின் பிரச்சினை",
     "phone": "1913"},
    {"name": "குடிநீர் வாரியம் (Metro Water)", "role": "தண்ணீர், சாக்கடை",
     "phone": "1913"},
]


def _norm(text):
    return " ".join((text or "").lower().split())


def _find_problem(text):
    for key, tamil, words in PROBLEMS:
        for w in words:
            if w.lower() in text:
                return key, tamil
    return None, None


GENERIC_WORDS = {"theruvula", "theru", "en", "engal", "engala", "indha",
                 "andha", "intha", "antha", "enoda", "ennai", "unga", "ungal"}


def _find_place(text):
    m = re.search(r"([\w\u0b80-\u0bff]+)\s*(nagar|நகர்)", text)
    if m and m.group(1).strip().lower() not in GENERIC_WORDS:
        return m.group(1).strip().title() + " Nagar"
    m = re.search(r"([\w\u0b80-\u0bff]+)\s*(salai|சாலை|street|road)", text)
    if m and m.group(1).strip().lower() not in GENERIC_WORDS:
        return m.group(1).strip().title()
    if "theruvula" in text or "theru" in text or "தெரு" in text:
        return "தெரு"
    return ""


def understand(text):
    """Turn a transcript into a complaint draft (or not-understood)."""
    clean = _norm(text)
    if not clean:
        return {"understood": False, "spoken": NOT_HEARD}
    key, tamil = _find_problem(clean)
    if not key:
        return {"understood": False, "spoken": NOT_UNDERSTOOD}
    place = _find_place(clean)
    where = place if place else "உங்கள் தெரு"
    return {
        "understood": True,
        "problem": key,
        "problem_tamil": tamil,
        "place": place,
        "spoken": f"புரிஞ்சுது. {tamil} பிரச்சினை, {where} — சரியா? "
                  f"‘ஆமாம்’ என்று சொல்லுங்கள்.",
    }


def _has_any(text, words):
    return any(w.lower() in text for w in words)


def confirm_reply(text, draft):
    """Yes -> file, No -> cancel, anything else -> ask again."""
    clean = _norm(text)
    if _has_any(clean, NO_WORDS):
        return {"filed": False, "cancelled": True,
                "spoken": "சரி, புகாரை ரத்து செய்துவிட்டேன்."}
    if _has_any(clean, YES_WORDS):
        return {"filed": True, "cancelled": False}
    return {"filed": False, "cancelled": False,
            "spoken": "புரியவில்லை. புகாரைப் பதிவு செய்ய ‘ஆமாம்’ என்று "
                      "சொல்லுங்கள், வேண்டாம் என்றால் ‘இல்லை’ என்று சொல்லுங்கள்."}


# ---- storage (SQLite, standard library) ----

def init_db(db_path):
    con = sqlite3.connect(db_path)
    con.execute(
        "CREATE TABLE IF NOT EXISTS complaints ("
        " ticket TEXT PRIMARY KEY, problem TEXT, problem_tamil TEXT,"
        " place TEXT, status TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
    )
    con.commit()
    return con


def next_ticket(con):
    n = con.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]
    return f"KS-2026-{1042 + n}"


def file_complaint(con, draft):
    ticket = next_ticket(con)
    con.execute(
        "INSERT INTO complaints (ticket, problem, problem_tamil, place, status)"
        " VALUES (?, ?, ?, ?, 'Received')",
        (ticket, draft["problem"], draft["problem_tamil"],
         draft.get("place", "")),
    )
    con.commit()
    return {
        "filed": True,
        "ticket": ticket,
        "spoken": f"புகார் பதிவாச்சு. டிக்கெட் எண் {ticket}. "
                  f"நிலையைக் கேட்கலாம்.",
    }


def get_status(con, ticket):
    row = con.execute(
        "SELECT problem_tamil, place, status FROM complaints WHERE ticket=?",
        (ticket,),
    ).fetchone()
    if not row:
        return None
    problem_tamil, place, status = row
    return {
        "ticket": ticket,
        "problem_tamil": problem_tamil,
        "place": place,
        "status": status,
        "status_tamil": STATUS_TAMIL.get(status, status),
        "spoken": f"டிக்கெட் {ticket}: {problem_tamil} — "
                  f"நிலை: {STATUS_TAMIL.get(status, status)}.",
    }


def reopen(con, ticket):
    row = con.execute(
        "SELECT problem_tamil FROM complaints WHERE ticket=?", (ticket,)
    ).fetchone()
    if not row:
        return None
    con.execute(
        "UPDATE complaints SET status='Received' WHERE ticket=?", (ticket,)
    )
    con.commit()
    return {
        "ticket": ticket,
        "spoken": f"டிக்கெட் {ticket} திரும்பத் திறந்தாச்சு. "
                  f"நிலை: பெறப்பட்டது.",
    }


def list_officials():
    return OFFICIALS
