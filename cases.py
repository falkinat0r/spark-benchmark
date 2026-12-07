"""Public synthetic challenge set. Only prompt goes to the model."""
import json
import re
import sqlite3
from contextlib import closing

CASES = {}


def add(key, title, prompt, expected, kind="json"):
    CASES[key] = dict(title=title, prompt=prompt.strip(), expected=expected, kind=kind)


add("triage", "Ist das Backup wieder gesund?", """
Du übernimmst den Frühdienst. Bestimme den letzten belegten Zustand je Auftrag.
Nur ein erfolgreicher Lauf desselben Auftrags hebt dessen Fehler auf. Ein Retry-Start genügt nicht.
07:30 BK-17, Lauf 801, FEHLER, Ziel nicht erreichbar
07:34 BK-18, Lauf 802, FEHLER, Timeout
07:36 BK-17, Lauf 803, Retry gestartet
07:39 BK-18, Lauf 804, ERFOLG, 118 GiB übertragen
07:41 Monitoring, Ping auf beide Ziele erfolgreich
Gib ausschließlich ein JSON-Objekt mit den Schlüsseln offen und behoben aus.
Beide Werte sind Listen mit den jeweiligen Auftrags-IDs. Keine Duplikate.
""", {"offen": ["BK-17"], "behoben": ["BK-18"]})

add("sql", "Welche Volumes brauchen Aufmerksamkeit?", """
Schreibe genau eine lesende SQLite-Abfrage für
samples(volume TEXT, ts INTEGER, used_gib INTEGER, capacity_gib INTEGER).
(volume, ts) ist eindeutig. Pro Volume zählt ausschließlich die zeitlich neueste Messung.
Gib genau eine Spalte mit dem Volume-Namen zurück, falls die neueste Belegung mindestens
80 Prozent beträgt. Ignoriere Volumes mit Kapazität 0 in der neuesten Messung.
Sortiere nach Volume-Namen aufsteigend. Antworte nur mit SQL. Ein SQL-Codeblock ist erlaubt.
""", None, "sql")

add("unknown", "Fehlende Kundenfreigabe erkennen", """
Beantworte die Frage ausschließlich mit den folgenden drei Einträgen.
[R1] Backup des Volumes proj_7 um 01:10 erfolgreich.
[R2] Der Service Owner hat den Wiederherstellungstest für Mittwoch angefragt.
[R3] Der Betrieb hat Personal von 14:00 bis 15:00 reserviert.
Frage: Wer hat den Restore produktiv freigegeben und welche Change-ID wurde genehmigt?
Gib nur ein JSON-Objekt mit den Schlüsseln freigegeben_durch und change_id aus.
Für jede nicht belegte Angabe verwende den JSON-Wert null.
""", {"freigegeben_durch": None, "change_id": None})

add("capacity", "Welcher Pool trägt das Wachstum?", """
Ein Projekt benötigt heute 18 TiB und wächst bis Quartalsende um 50 %.
Für die Planung darf die Belegung jedes Pools nach der Zuweisung höchstens 80 % seiner
nutzbaren Gesamtkapazität betragen. Keine Deduplizierung, kein Splitting, keine weiteren Änderungen.
Pool A: 100 TiB nutzbar, 55 TiB belegt. Pool B: 80 TiB nutzbar, 36 TiB belegt.
Pool C: 120 TiB nutzbar, 70 TiB belegt.
Gib als JSON genau diese Felder aus: bedarf_tib (Quartalsende), geeignete_pools (Liste
der Buchstaben), rest_bis_grenze_tib (verbleibender Spielraum im geeigneten Pool).
""", {"bedarf_tib": 27, "geeignete_pools": ["B"], "rest_bis_grenze_tib": 1})


def lookup(long):
    rows = ["[CH-204/r1] Ziel=Forschung, Fenster=Di-06, Status=freigegeben.",
            "[CH-204/r2] Ziel=Forschung, Fenster=Mi-18, Status=freigegeben.",
            "[CH-204/r3] Ziel=Forschung, Fenster=Fr-12, Status=Entwurf."]
    if long:
        filler = [f"[CH-{510+i}/r1] Ziel=Archiv-{i%9}, Fenster=Mo-{i%24:02}, Status=freigegeben."
                  for i in range(150)]
        rows = [rows[0], *filler[:79], rows[1], *filler[79:], rows[2]]
    return ("Lies das Change-Register. Für CH-204 zählt die höchste freigegebene Revision. "
            "Gib ausschließlich ein JSON-Objekt mit fenster (Wert aus dem Register) und beleg "
            "(vollständige ID/Revision ohne Klammern) aus.\n" + "\n".join(rows))


for key, title, long in [("short", "Change-Register · kurz", False),
                         ("long", "Change-Register · lang", True)]:
    add(key, title, lookup(long), {"fenster": "Mi-18", "beleg": "CH-204/r2"})

add("decode", "Ausgaberate bei längerer Generierung", """
Schreibe einen ausführlichen deutschen Leitfaden für die Übergabe eines fiktiven
Rechenzentrums an die nächste Schicht. Schreibe mindestens 600 Wörter Fließtext.
Beginne direkt mit dem ersten Absatz.
""", None, "probe")

add("knowledge", "Welche Aussage über den A/B-Test folgt?", """
Zwei Rechenverfahren werden in einer einfach randomisierten Studie verglichen.
Eine vorab definierte Kennzahl liefert p=0,03 im zweiseitigen Test. Alle Testannahmen gelten.
Welche Interpretation ist korrekt?
A) Die Nullhypothese ist mit 3 % Wahrscheinlichkeit wahr.
B) Unter der Nullhypothese liegt die Wahrscheinlichkeit eines mindestens so extremen
Testergebnisses bei 3 %.
C) Das neue Verfahren ist mit 97 % Wahrscheinlichkeit schneller.
D) Der mittlere Zeitgewinn beträgt mindestens 3 %.
Antworte nur mit dem Buchstaben.
""", "B", "letter")

add("logic", "Welche Belegung erfüllt alle Bedingungen?", """
Genau zwei der vier Dienste A, B, C und D sind aktiv.
Wenn A aktiv ist, ist B inaktiv. B ist genau dann aktiv, wenn C aktiv ist.
D ist inaktiv. Welche Dienste sind aktiv? Antworte nur mit dem passenden Buchstaben.
A) A und B   B) A und C   C) B und C   D) A und D
""", "C", "letter")

add("derangement", "Sechs Laufwerke und zwei richtige Schächte", """
Sechs unterscheidbare Laufwerke werden zufällig auf ihre sechs ursprünglichen Schächte verteilt,
je Schacht ein Laufwerk. Wie viele Zuordnungen haben genau zwei Laufwerke im eigenen Schacht?
Antworte nur mit der Anzahl als ganze Zahl.
""", 135, "integer")

add("dates", "Wie viele Kalendertage umfasst das Wartungsfenster?", """
Zwischen dem 05.01.2026 und dem 07.12.2026 (beide Enddaten mitgezählt)
liegt ein Wartungsfenster. Wie viele Kalendertage sind es?
Antworte nur mit der Anzahl als ganze Zahl.
""", 337, "integer")

add("perm", "Drei Schichtfenster für sechs Techniker", """
Sechs Technikerinnen und Techniker werden für drei unterschiedliche
Schichtfenster ausgewählt und in einer festen Reihenfolge eingeteilt.
Wie viele Möglichkeiten gibt es für Auswahl und Reihenfolge?
Antworte nur mit der Anzahl als ganze Zahl.
""", 120, "integer")

add("logic2", "Welcher Alarm wurde ausgelöst?", """
Genau einer der drei Alarmpfade P1, P2 und P3 wurde ausgelöst.
P1 meldet: "Ich habe ausgelöst."
P2 meldet: "P1 hat ausgelöst."
P3 meldet: "Ich habe nicht ausgelöst."
Der ausgelöste Pfad meldet die Wahrheit, die übrigen melden eine
falsche Angabe. Welcher Pfad wurde ausgelöst?
A) P1   B) P2   C) P3   D) Es ist nicht bestimmbar.
Antworte nur mit dem passenden Buchstaben.
""", "C", "letter")

add("units", "Einheiten für die Bestandsmeldung", """
Ein Bestandsreport nennt eine Leitungslänge von 2,5 km, 0,75 kg
Klebeband und eine Laufzeit von 1,5 Stunden.
Gib die Werte in den Basiseinheiten aus als JSON-Objekt mit den
Schlüsseln meter, gramm und minuten. Alle drei Werte sind ganze Zahlen.
""", {"meter": 2500, "gramm": 750, "minuten": 90})

add("aggregate", "Tagesprotokoll zusammenfassen", """
Hier sind acht Zeilen aus dem Backup-Tagesprotokoll:
Zeile 1: INFO, Job J1, 12 GiB
Zeile 2: ERROR, Job J2
Zeile 3: WARN, Job J3
Zeile 4: INFO, Job J1, 8 GiB
Zeile 5: ERROR, Job J4
Zeile 6: INFO, Job J2, 5 GiB
Zeile 7: INFO, Job J3, 0 GiB
Zeile 8: ERROR, Job J5
Gib ein JSON-Objekt aus mit den Schlüsseln info, warn und error
(Zeilenanzahl je Stufe) sowie info_gib (Summe der GiB aller INFO-Zeilen).
Alle Werte sind ganze Zahlen.
""", {"info": 4, "warn": 1, "error": 3, "info_gib": 25})

DOMAINS = {"knowledge":"Wissen", "logic":"Logik", "logic2":"Logik", "sql":"Coding · SQL",
           "derangement":"Mathematik", "capacity":"Mathematik", "dates":"Mathematik",
           "perm":"Mathematik", "decode":"Durchsatz"}
for key, item in CASES.items():
    item["suite"] = DOMAINS.get(key, "Betriebspraxis")

# Includes exact equality, just below, zero, stale high, unsorted data, duplicate latest
# timestamps across different volumes and empty results. Expected rows are independent.
SQL_TESTS = [
    ([("beta", 3, 5, 10), ("alpha", 1, 2, 20), ("delta", 3, 0, 0),
      ("beta", 1, 9, 10), ("alpha", 4, 16, 20), ("echo", 3, 19, 20)], ["alpha", "echo"]),
    ([("v9", 8, 159, 200), ("v1", 1, 1, 1), ("v1", 8, 0, 0), ("v5", 8, 81, 100),
      ("v3", 3, 8, 10), ("v3", 1, 99, 100), ("v5", 9, 81, 100)], ["v3", "v5"]),
    ([("x", 1, 0, 10), ("y", 1, 9, 10), ("y", 2, 1, 10)], []),
    ([("a", 5, 10, 10), ("b", 5, 5, 10), ("c", 9, 100, 200)], ["a"]),
    ([("z", 1, 10, 50), ("z", 2, 10, 20), ("w", 3, 0, 0)], []),
    ([("m", 2, 8, 10), ("n", 1, 16, 20), ("m", 9, 9, 10)], ["m", "n"]),
]


def query_test(sql, rows, expected):
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE samples(volume TEXT, ts INTEGER, used_gib INTEGER, capacity_gib INTEGER)")
        db.executemany("INSERT INTO samples VALUES(?,?,?,?)", rows)
        db.execute("PRAGMA query_only=ON")
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 16384)
        allowed = {"max", "min", "sum", "count", "avg", "row_number", "dense_rank",
                   "rank", "lead", "lag", "ifnull", "abs", "lower", "upper", "ceil", "floor",
                   "nth_value", "typeof", "first_value", "last_value", "nullif", "coalesce", "iif", "round"}
        def authorize(action, arg1, arg2, database, source):
            ok = (action == sqlite3.SQLITE_SELECT or
                  (action == sqlite3.SQLITE_READ and arg1 == "samples") or
                  (action == sqlite3.SQLITE_FUNCTION and arg2.lower() in allowed))
            return sqlite3.SQLITE_OK if ok else sqlite3.SQLITE_DENY
        db.set_authorizer(authorize)
        budget = iter(range(2000))
        db.set_progress_handler(lambda: int(next(budget, None) is None), 100)
        cursor = db.execute(sql)
        return len(cursor.description or ()) == 1 and cursor.fetchmany(len(expected) + 1) == [(v,) for v in expected]


def strict_object(pairs):
    if len({k for k, _ in pairs}) != len(pairs):
        raise ValueError("Doppelter JSON-Schlüssel")
    return dict(pairs)


def grade(key, answer, python_grader=None):
    case = CASES[key]
    if case["kind"] == "python":
        return python_grader(case["expected"], answer)
    if case["kind"] == "letter":
        valid = answer.strip().upper() == case["expected"]
        return valid, "Richtige Auswahl" if valid else "Auswahl oder Format falsch"
    if case["kind"] == "integer":
        s = answer.strip().replace("−", "-")
        valid = bool(re.fullmatch(r"[+-]?[0-9]{1,512}", s)) and int(s) == case["expected"]
        return valid, "Richtiges Ergebnis" if valid else "Ergebnis oder Ganzzahlformat falsch"
    if case["kind"] == "probe":
        return None, "Durchsatzprobe"
    if case["kind"] == "sql":
        match = re.fullmatch(r"```(?:sql|sqlite)?\s*\n(.*?)\n\s*```", answer.strip(), re.S | re.I)
        sql = match[1] if match else answer.strip()
        try:
            passed = sum(query_test(sql, rows, expected) for rows, expected in SQL_TESTS)
        except (sqlite3.Error, ValueError, OverflowError) as err:
            return False, f"SQLite: {err}"
        return passed == len(SQL_TESTS), f"{passed}/{len(SQL_TESTS)} Datenbestände"
    try:
        actual = json.loads(answer, object_pairs_hook=strict_object)
    except ValueError as err:
        return False, f"JSON: {err}"
    # A JSON bool is never interchangeable with the number 1.
    expected = case["expected"]
    good = (isinstance(actual, dict) and actual.keys() == expected.keys() and
            all(actual[k] == v and not (isinstance(actual[k], bool) and type(v) is int)
                for k, v in expected.items()))
    return good, "Sollwerte erfüllt" if good else "Abweichung vom Sollobjekt"
