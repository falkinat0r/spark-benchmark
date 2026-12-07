# Zwei Qwen-Modelle auf einer DGX Spark

**Leitfrage für den Workshop:** Welches Modell löst dieselben Aufgaben korrekt, wie lange wartet der Anwender und wie viele Tokens braucht es dafür?

Verglichen werden `qwen4:35b-a3b` und `qwen3.8:27b` auf **einer** Spark, lokal über Ollama mit einer gleichzeitigen Anfrage. Der HTML-Bericht zeigt die Ergebnisse zunächst als A und B. Die Zuordnung wird erst beim Aufklappen sichtbar. Die Prompts, Temperatur, Kontextgröße und Ausgabelimits sind je Vergleichspaar gleich.

## Schnellstart für die Live-Demo

Auf der Spark mit Python 3.11 oder neuer und dem Python-Standardmodul `sqlite3`. Ollama muss lokal erreichbar sein. V0.40.21 führt Qwen4 in den Release Notes. Beide Modelle vor dem Termin laden. Die llama.cpp-Varianten der Tags sind in der Registry mit rund 37 GB und 18 GB angegeben. [Ollama-Release](https://github.com/ollama/ollama/releases/tag/v0.40.21) · [Qwen4](https://ollama.com/library/qwen4:35b-a3b) · [Qwen3.8](https://ollama.com/library/qwen3.8:27b)

```bash
unzip spark-qwen-benchmark.zip
cd spark-qwen-benchmark
ollama pull qwen4:35b-a3b
ollama pull qwen3.8:27b
ollama ps
python3 bench.py --profile live --out results/live-01
```

Danach `results/live-01/report.html` lokal im Browser öffnen. Die HTML-Datei lässt sich allein auf den Präsentationsrechner kopieren. Warm-ups und Modellwechsel brauchen zusätzliche Zeit. Vor dem Workshop einmal auf der eigenen Spark proben. Bei einem zweiten Lauf einen neuen Ausgabeordner angeben oder `--out` weglassen.

| Profil | Je Modell und Runde | Zweck |
|---|---|---|
| `live` | 4 bewertete Aufgaben und 1 Decode-Probe, standardmäßig 1 Runde | Deutscher A/B-Vergleich für das Publikum |
| `reference` | 9 bewertete Aufgaben und 1 Decode-Probe, standardmäßig 4 Runden | Dieselben Live-Aufgaben plus Backup-Triage, Freigabe, Kapazitätsplanung und kurzer/langer Kontext |
| `standard` | Standardmäßig 24 × 3 Originalaufgaben und 1 Decode-Probe, 1 Runde | Englische, reproduzierbare Stichprobe für Wissen, Python und Mathematik |
| `ops-live` | 2 Aufgaben ohne Decode-Probe, 1 Runde | Kurze ursprüngliche Fassung mit Backup-Log und SQL |

Die Standardstichprobe ergibt **146 gemessene Anfragen** für beide Modelle zusammen, davon 144 fachlich bewertete. Ein zweiter Durchgang mit `--rounds 2` kehrt die Modellreihenfolge um. Der erste Durchgang zählt für die Qualitäts- und Tokenbilanz. Weitere Runden gehen in die Medianwerte je Aufgabe ein.

## Referenzlauf mit veröffentlichten Aufgaben

| Bereich | Auswahl aus dem Testsplit | Bewertung |
|---|---|---|
| Wissen und fachliche Schlussfolgerungen | MMLU-Pro, nach Fachgebiet geschichtet | Genau ein Antwortbuchstabe, zero-shot, Anteil richtig beim ersten Versuch |
| Coding | HumanEval, reproduzierbar gezogene Python-Funktionen | Erster vollständiger Funktionsvorschlag mit den Originaltests geprüft, empirisches pass@1 |
| Mathematik und Reasoning | MATH-500, nach Schwierigkeitsstufe geschichtet. Nur Aufgaben mit ganzzahliger Referenzantwort und ohne Asymptote-Markierung im Prompt. | Exakter vorzeichenbehafteter Ganzzahlwert. Der Prompt verlangt nur die Endantwort. |
| Durchsatz | Eigener langer deutscher Textauftrag | Maximal 128 Ausgabetokens. Gemessene Tokenzahl und Abschlussgrund stehen in den Rohdaten. |

Originalfragen bleiben in ihrer englischen Fassung. Der MMLU-Pro-Lauf und die Teilmengen haben ein eigenes Prompt- und Auswertungsprotokoll. Veröffentliche Ergebnisse als **„lokale Stichprobe, n je Suite, zero-shot, Thinking-Einstellung“**. Der Mathematikwert beschreibt die ausgewählten Aufgaben mit ganzzahligem Ergebnis. Der Codingwert beschreibt Funktionsimplementierungen. SWE-bench Verified prüft dagegen die Bearbeitung realer Repository-Issues und erfordert für einen Modellvergleich auch die Festlegung von Agent, Werkzeugen und Testumgebung. GPQA Diamond und FrontierMath wären eigenständige Erweiterungen. [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) · [HumanEval](https://github.com/openai/human-eval) · [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) · [SWE-bench](https://www.swebench.com/) · [GPQA](https://github.com/idavidrein/gpqa) · [FrontierMath](https://epoch.ai/frontiermath)

**Einmalig mit Internet vorbereiten.** Für den Import der beiden Parquet-Dateien genügt PyArrow. Das kann auch auf einem separaten Rechner geschehen. Das JSON-Aufgabenpaket anschließend unverändert auf die Spark kopieren. Für den HumanEval-Grader benötigt die Spark einen laufenden Docker-Daemon und ein lokales arm64-kompatibles Python-Image.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install pyarrow
.venv/bin/python prepare.py --per-suite 24 --seed 42 --out standard-suite.json
docker pull python:3.12-slim
python3 bench.py --profile standard --suite standard-suite.json --budget 2048 --out results/standard-off
```

`prepare.py` liest drei auf Commits fixierte Quelldateien. Es protokolliert Quell-Hashes, IDs und Seed, zieht ohne Zurücklegen und wechselt zwischen den Kategorien. MMLU-Pro wird annähernd gleichmäßig nach Fachgebiet und MATH-500 nach Level besetzt. Die Stichprobengewichtung kann sich von der Verteilung des gesamten Datensatzes unterscheiden. Die Auswahl wird vor der ersten Inferenz eingefroren. Im späteren Lauf werden keine Testdaten nachgeladen. Derselbe Suite-Hash gehört auf jede Vergleichsfolie. Wer Quelldateien bereits lokal hat, kann sie mit `prepare.py --source-dir VERZEICHNIS` unter den in `prepare.py` ausgewiesenen Basisnamen in den Unterordnern `mmlu/`, `human/` und `math/` verwenden.

**Zweiter Lauf mit Thinking.** Für den direkten Vergleich denselben Seed, dasselbe Aufgabenpaket und dieselbe Obergrenze verwenden.

```bash
python3 bench.py --profile standard --suite standard-suite.json --budget 2048 \
  --thinking default --out results/standard-default
```

`off` fordert mit `think=false` keine Thinking-Ausgabe an. `default` verwendet den jeweiligen Modellstandard. Das resultierende Reasoning-Budget kann modellabhängig sein. Erreicht ein Modell häufig das gewählte Ausgabelimit, zeigt der Bericht die Anzahl der Abbrüche an. Dann ist der Score eine Aussage über die Leistung unter diesem Limit. Der höchste vom Runner akzeptierte Wert ist 3072. [Ollama Thinking](https://docs.ollama.com/capabilities/thinking)

## Was genau wird gemessen?

| Metrik | Definition und Nutzung |
|---|---|
| TTFT in Sekunden | Vom lokalen HTTP-Request bis zum ersten empfangenen Streaming-Chunk mit nichtleerem Inhalt in `message.thinking` oder `message.content`. Leerzeichen zählen. Das ist eine clientseitige Näherung für den ersten Token. Ein Chunk kann mehrere Tokens enthalten. |
| Erster sichtbarer Text | Zeit bis zum ersten lesbaren Zeichen der finalen Antwort. Thinking und reine Leerzeichen werden übersprungen. |
| Fertig | Zeit bis zum Abschlussobjekt. Gerade bei unterschiedlicher Antwortlänge aussagekräftig. |
| Output-Tokens/s | `eval_count / (eval_duration / 10⁹)`. Separater 128-Token-Auftrag für einen länger laufenden Decode. Bei frühem Ende tatsächliche Länge vergleichen. |
| Input-Tokens/s | `(prompt_eval_count − prompt_eval_cached_count) / (prompt_eval_duration / 10⁹)`. Nur ausgeben, wenn Cache-Zähler und Dauer auswertbar sind. Zusätzlich die erste sichtbare Antwort im kurzen und im langen Change-Register vergleichen. |
| Token-Effizienz | **Alle Output-Tokens der bewerteten Erstversuche / Anzahl gelöster Aufgaben**. Auch Tokens falscher oder gekappter Antworten gehen ein. Daneben Input plus Output pro Lösung und Trefferquote. Bei null Treffern, fehlenden Zählern oder technisch unvollständiger Bilanz bleibt die Quote offen. |
| Eingabedokumente | Dokumenttext zählt, sobald er Bestandteil der gesendeten Nachricht ist. Der lange Change-Register-Fall simuliert dies. Die Suite misst weder PDF-Upload noch OCR oder Retrieval. |
| Thinking-Tokens | Alle Tokenbilanzen verwenden die Zähler des Servers. Der Runner zählt keine sichtbaren Wörter als Tokens und schätzt keine separate Zahl unsichtbarer Reasoning-Tokens. |

[Ollama Chat-API und Einheiten](https://docs.ollama.com/api/chat)

**Messbedingungen.** Der Runner nutzt identische Aufgabenreihenfolgen, 8192 Tokens Kontext, Temperatur 0, Seed 42 und frische Chats. In jeder Runde wird jedes Modell einmal gesondert geladen und gewärmt. Anschließend wird es entladen. Der Betriebssystem-Dateicache darf warm bleiben. Warm-ups und Ladezeit stehen im Manifest. Für Referenzaussagen konkurrierende Inferenzjobs pausieren, `ollama ps` auf CPU/GPU-Verteilung prüfen und DGX-OS-Build, Powerprofil und weitere Last mit `--note` angeben. Die gewählten Vergleichsmodelle werden zu Beginn entladen. Ein fremdes residentes Modell führt zum Abbruch. Die Prozessansicht ist eine Momentaufnahme. Auf der Spark teilen sich CPU und GPU physischen Speicher. [Ollama Prozessdaten](https://docs.ollama.com/api/ps) · [NVIDIA zu Unified Memory](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html)

**Coding.** Die Inferenzzeit endet vor der Bewertung. SQL läuft gegen drei In-Memory-Datenbestände mit Funktionsfreigabeliste. HumanEval führt die generierte Funktion pro Aufgabe in einem neuen Container ohne Netzwerk und Host-Mounts mit begrenzter CPU, Laufzeit und RAM aus. Das lokale Docker-Image wird beim Start auf eine Image-ID festgelegt. Eine Kontrollaufgabe prüft den Grader vor der Inferenz. Die Originaltests werden dem Modell nicht geschickt. Ein Treffer belegt, dass die bereitgestellten Tests bestanden wurden. Öffentlich bekannte Aufgaben können in Trainingsdaten enthalten sein.

## Kosten pro Million Tokens

**Cloudvergleich zum Vorführen.** Preise von Alibaba Cloud Model Studio am 7. Dezember 2026 für Singapur, International, On-Demand und regulären Input ohne Cache-Rabatt. Die Output-Preise berücksichtigen laut Anbieter bei Thinking auch den Reasoning-Anteil.

| API-Modell | USD / Mio. Input | USD / Mio. Output |
|---|---:|---:|
| qwen4-35b-a3b | 0,06 | 0,36 |
| qwen3.8-27b | 0,50 | 3,00 |

[Preisliste und Regionen](https://www.alibabacloud.com/help/en/model-studio/model-pricing)

**Lokale Spark-Kosten.** Für aktive Inferenz berechnet der Runner zwei kalkulatorische Werte in Euro. Trage euren Strompreis ein und miss die mittlere Leistungsaufnahme der gesamten Spark an der Steckdose. Für den Input eignen sich längere Prompts mit minimaler Ausgabe, für den Output kurze Prompts mit langer Ausgabe. Messfenster über mehrere Anfragen mitteln, Warm-up vorher abschließen und gleichzeitige Last ausschließen. Diese beiden Lastfälle nähern die Phasenleistung an. Bei einer einzigen gemittelten Leistungsangabe darf derselbe Wert für beide Phasen als ausdrücklich dokumentierte Annahme verwendet werden. Keine TDP oder Netzteil-Nennleistung als Messwert ausgeben.

```bash
cp kosten.vorlage.json kosten.json
# Werte in kosten.json eintragen. JSON-Zahlen verwenden einen Dezimalpunkt.
python3 report.py results/standard-off --costs kosten.json
```

Das erzeugt `report-kosten.html` und `summary-kosten.json` neben dem ursprünglichen Bericht. Alternativ `--costs kosten.json` direkt an `bench.py` übergeben. Leere Felder (`null`) erzeugen offene Werte. Nur für eine Umlage der Hardware beide Felder `hardware_eur` und `productive_lifetime_hours` befüllen.

**Rechnung je Phase und Modell**

1. Strom je aktiver Stunde = mittlere Phasenleistung in Watt / 1000 × €/kWh.
2. Optional Hardware je produktiver Stunde = Anschaffungskosten / produktive Stunden über die gesamte Nutzungsdauer.
3. €/Mio. Tokens = (Summe der Phasensekunden / 3600) × (Strom je Stunde + optional Hardware je Stunde) × 1.000.000 / Summe der jeweiligen Tokens.

Input nutzt die summierten Prefill-Dauern und alle gemeldeten Prompt-Tokens. Der resultierende Preis gilt für den beobachteten Cache-Mix. Output nutzt die summierten Decode-Dauern und generierten Tokens. Die Kostenbasis sind alle bewerteten Erstversuche inklusive fachlicher Fehler. Die Rate berücksichtigt weder Ladezeit, Leerlaufstrom, sonstigen Overhead noch Personal und Steuern. Für einen Standortvergleich Währung, Auslastung und Umfang ausdrücklich angeben.

## Moderationskarte für rund acht Minuten

| Minuten | Aktion | Frage ans Publikum |
|---|---|---|
| 0–2 | Wissensfrage zum A/B-Test und Logikfrage zeigen. Antworten verdeckt als A und B vergleichen. | „Was lässt sich aus einem p-Wert von 0,03 tatsächlich schließen?“ |
| 2–4 | SQL-Output öffnen. Den Grenzfall „aktuelle Belegung exakt 80 %“ und veraltete Alarmwerte ansprechen. | „Würdet ihr diese Abfrage in eurem Dashboard verwenden?“ |
| 4–5 | Laufwerksaufgabe auflösen. Zwei korrekte Schächte lassen sich auf 15 Arten wählen, für die übrigen vier gibt es 9 Anordnungen ohne Treffer. | „Weshalb zählt 15 × 24 zu viele Möglichkeiten?“ |
| 5–7 | Vorab gerechneten Standardbericht öffnen. Je Bereich Trefferquote, TTFT, sichtbaren Text, Output-Tokens je Lösung und Decode-tok/s gegenüberstellen. | „Würdet ihr für den Coding-Assistenten dasselbe Modell wählen wie für kurze Wissensfragen?“ |
| 7–8 | Modellnamen aufdecken, lokale Messkosten und externe API-Tarife mit Einheit und Region zeigen. | „Welche Nutzung und Auslastung unterstellt unser Kostenvergleich?“ |

Die Zeitfenster sind Moderationsvorschläge. Die Laufzeit auf deiner Spark ist offen. Die vier Live-Fachaufgaben veranschaulichen die Auswertung. Für die Schlussfolie die größere Stichprobe verwenden, Anzahl Aufgaben je Bereich nennen und kleine Abstände entsprechend vorsichtig interpretieren.

## Dateien eines Laufs

- `report.html` enthält Projektion, A/B-Antworten, Erstversuchs-Auswertung, Latenzen, Durchsatz und Kosten.
- `summary.json` enthält die aggregierten Erstversuche pro Kategorie und Modell einschließlich Token- und Kostenkennzahlen.
- `metrics.csv` und `raw.jsonl` enthalten Status, Abschlussgrund, Tokenzähler und Zeiten je Anfrage. JSONL enthält zusätzlich die sichtbare Antwort.
- `manifest.json` enthält Parameter, Modell-Digests, Quantisierung, Template-Hashes, Hostinformationen, Code-Hashes, Quellen der Aufgabenauswahl, Messreihenfolge und ggf. Docker-Image-ID. Technische Fehler und unvollständige Läufe sind im Bericht gekennzeichnet.
# spark-benchmark
