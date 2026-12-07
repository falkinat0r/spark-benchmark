# Drei Qwen-Modelle auf einer DGX Spark

**Leitfrage für den Workshop:** Welches Modell löst dieselben Aufgaben korrekt, wie lange wartet der Anwender und wie viele Tokens braucht es dafür?

Verglichen werden `qwen4:35b-a3b`, `qwen3.8:27b` und `qwen3.6:27b` auf **einer** Spark, lokal über Ollama mit einer gleichzeitigen Anfrage. Der HTML-Bericht ist nach dem ADVANCED UNIBYTE Styleguide 2026 gestaltet (Farbwerte exakt aus dem Farbfeld, Wortmarke zu 100 % schwarz, Schrift „AU Facit“ mit System-Fallback) und benennt alle drei Modelle in jeder Tabelle direkt. Die Prompts, Temperatur, Kontextgröße und Ausgabelimits sind je Vergleichspaar gleich.

# Benchmark-Pack – ein Startbefehl

Das Repo enthält drei Mess-Suiten. Ein Befehl öffnet das Menü:

```bash
python3 benchpack.py
```

| Menü | Suite | Startet | Detail-Doku |
|---|---|---|---|
| 1 | Qwen-Modellvergleich (Ollama, eine DGX Spark) | `bench.py` | Abschnitt *Schnellstart* |
| 2 | Game-Bench „AU-Astro-Defender“ (Ollama) | `game_bench.py` | Abschnitt *Zweites Test-Skript* |
| 3 | DGX-Bench: Leistung + Qualität (vLLM, 1–n DGX) | `dgx_bench/dgx_bench.py` | `dgx_bench/README.md` |

Nach der Auswahl kann optional eine Argumente-Zeile ergänzt werden (z. B. `--rounds 1 --out results/x`); Enter übernimmt die Standards. Der Exit-Code des gewählten Runners wird 1:1 weitergereicht. Fehlt ein Paket, zeigt der Launcher einen Hinweis, startet aber auf Bestätigung trotzdem. Für tmux oder eigene Skripte gibt es einen nicht-interaktiven Modus, der Suite und Argumente direkt weiterreicht: `python3 benchpack.py 3 --ohne-fragen …` (auch die Aliase `qwen`, `game`, `dgx`). Jede Suite lässt sich selbstverständlich auch weiterhin direkt ausführen, wie in den folgenden Abschnitten beschrieben.

## Schnellstart für die Live-Demo

Auf der Spark mit Python 3.11 oder neuer und dem Python-Standardmodul `sqlite3`. Ollama muss lokal erreichbar sein. V0.40.21 führt Qwen4 in den Release Notes. Alle drei Modelle vor dem Termin laden. Die llama.cpp-Varianten der Tags sind in der Registry mit rund 37 GB (`qwen4:35b-a3b`) sowie rund 18 GB (`qwen3.8:27b`, `qwen3.6:27b`) angegeben. Ollama führt die lokalen Modelle über seinen internen GGML/llama.cpp-Stack aus; die `ollama ps`-Ausgabe im Bericht kann diesen Backend nennen. [Ollama-Release](https://github.com/ollama/ollama/releases/tag/v0.40.21) · [Qwen4](https://ollama.com/library/qwen4:35b-a3b) · [Qwen3.8](https://ollama.com/library/qwen3.8:27b) · [Qwen3.6](https://ollama.com/library/qwen3.6:27b)

```bash
unzip spark-qwen-benchmark.zip
cd spark-qwen-benchmark
ollama pull qwen3.6:27b
ollama pull qwen3.8:27b
ollama pull qwen4:35b-a3b
ollama ps
python3 bench.py --profile live --out results/live-01
```

Danach `results/live-01/report.html` lokal im Browser öffnen. Die HTML-Datei lässt sich allein auf den Präsentationsrechner kopieren. Warm-ups und Modellwechsel brauchen zusätzliche Zeit. Vor dem Workshop einmal auf der eigenen Spark proben. Bei einem zweiten Lauf einen neuen Ausgabeordner angeben oder `--out` weglassen. `live` misst standardmäßig 3 Runden und bildet Mittel- und Medianwerte; für einen kurzen Bühnendurchlauf `--rounds 1` angeben. Standardmäßig vergleichen alle drei Modelle; `--models TAG [TAG …]` wählt eine Teilmenge mit mindestens zwei verschiedenen Tags – auch Tags außerhalb der drei Standardmodelle.

| Profil | Je Modell und Runde | Zweck |
|---|---|---|
| `live` | 4 bewertete Aufgaben und 1 Decode-Probe, standardmäßig 3 Runden | Deutscher Modellvergleich für das Publikum; Ø- und Medianwerte über die Runden |
| `reference` | 14 bewertete Aufgaben und 1 Decode-Probe, standardmäßig 4 Runden | Dieselben Live-Aufgaben plus Backup-Triage, Freigabe, Kapazitätsplanung, kurzer/langer Kontext, Kalendertage, Schichtfenster, Einheiten und Protokollsumme |
| `standard` | Standardmäßig 24 × 3 Originalaufgaben und 1 Decode-Probe, 1 Runde | Englische, reproduzierbare Stichprobe für Wissen, Python und Mathematik |
| `ops-live` | 2 Aufgaben ohne Decode-Probe, 1 Runde | Kurze ursprüngliche Fassung mit Backup-Log und SQL |

Die Standardstichprobe ergibt **219 gemessene Anfragen** für alle drei Modelle zusammen, davon 216 fachlich bewertete. Jede Runde wiederholt alle Aufgaben in frischen Chats; die Modellreihenfolge wechselt zwischen den Runden, damit sich Reihenfolge und Drift nicht vermischen. Alle Runden gehen in die Mittel- und Medianwerte ein, die Qualitäts- und Tokenbilanz summiert alle Versuche. Wer mehrere Durchgänge einer englischen Stichprobe möchte, setzt `--rounds`.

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
| Token-Effizienz | **Alle Output-Tokens der bewerteten Versuche über alle Runden / Anzahl gelöster Aufgaben**. Auch Tokens falscher oder gekappter Antworten gehen ein. Daneben Input plus Output pro Lösung und Trefferquote. Bei null Treffern, fehlenden Zählern oder technisch unvollständiger Bilanz bleibt die Quote offen. |
| Eingabedokumente | Dokumenttext zählt, sobald er Bestandteil der gesendeten Nachricht ist. Der lange Change-Register-Fall simuliert dies. Die Suite misst weder PDF-Upload noch OCR oder Retrieval. |
| Thinking-Tokens | Alle Tokenbilanzen verwenden die Zähler des Servers. Der Runner zählt keine sichtbaren Wörter als Tokens und schätzt keine separate Zahl unsichtbarer Reasoning-Tokens. |
| Runden | Jede Runde wiederholt alle Aufgaben in frischen Chats; die Modelle werden je Runde getrennt geladen und entladen, die Reihenfolge wechselt. Der Bericht zeigt Mittel- und Medianwerte über alle Runden. |

[Ollama Chat-API und Einheiten](https://docs.ollama.com/api/chat)

**Messbedingungen.** Der Runner nutzt identische Aufgabenreihenfolgen, 8192 Tokens Kontext, Temperatur 0, Seed 42 und frische Chats. In jeder Runde wird jedes Modell einmal gesondert geladen und gewärmt. Anschließend wird es entladen. Der Betriebssystem-Dateicache darf warm bleiben. Warm-ups und Ladezeit stehen im Manifest. Ollama führt die lokalen Modelle über den internen GGML/llama.cpp-Stack aus; es wird keine externe API verwendet. Für Referenzaussagen konkurrierende Inferenzjobs pausieren, `ollama ps` auf CPU/GPU-Verteilung prüfen und DGX-OS-Build, Powerprofil und weitere Last mit `--note` angeben. Die gewählten Vergleichsmodelle werden zu Beginn entladen. Ein fremdes residentes Modell führt zum Abbruch. Die Prozessansicht ist eine Momentaufnahme. Auf der Spark teilen sich CPU und GPU physischen Speicher. [Ollama Prozessdaten](https://docs.ollama.com/api/ps) · [NVIDIA zu Unified Memory](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html)

**Coding.** Die Inferenzzeit endet vor der Bewertung. SQL läuft gegen sechs In-Memory-Datenbestände mit Funktionsfreigabeliste und umfasst u. a. gleiche Zeitstempel über Volumes, exakt 80 % Belegung und eine neuere Messung mit Kapazität 0. HumanEval führt die generierte Funktion pro Aufgabe in einem neuen Container ohne Netzwerk und Host-Mounts mit begrenzter CPU, Laufzeit und RAM aus. Das lokale Docker-Image wird beim Start auf eine Image-ID festgelegt. Eine Kontrollaufgabe prüft den Grader vor der Inferenz. Die Originaltests werden dem Modell nicht geschickt. Ein Treffer belegt, dass die bereitgestellten Tests bestanden wurden. Öffentlich bekannte Aufgaben können in Trainingsdaten enthalten sein.

## Kosten pro Million Tokens

**Cloudvergleich zum Vorführen.** Preise von Alibaba Cloud Model Studio am 7. Dezember 2026 für Singapur, International, On-Demand und regulären Input ohne Cache-Rabatt. Die Output-Preise berücksichtigen laut Anbieter bei Thinking auch den Reasoning-Anteil.

| API-Modell | USD / Mio. Input | USD / Mio. Output |
|---|---:|---:|
| qwen3.6-27b | 0,60 | 3,60 |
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

Input nutzt die summierten Prefill-Dauern und alle gemeldeten Prompt-Tokens. Der resultierende Preis gilt für den beobachteten Cache-Mix. Output nutzt die summierten Decode-Dauern und generierten Tokens. Die Kostenbasis sind alle bewerteten Versuche über alle Runden inklusive fachlicher Fehler. Die Rate berücksichtigt weder Ladezeit, Leerlaufstrom, sonstigen Overhead noch Personal und Steuern. Für einen Standortvergleich Währung, Auslastung und Umfang ausdrücklich angeben.

## Moderationskarte für rund acht Minuten

| Minuten | Aktion | Frage ans Publikum |
|---|---|---|
| 0–2 | Wissensfrage zum A/B-Test und Logikfrage zeigen. Antworten benannt nach Modell vergleichen. | „Was lässt sich aus einem p-Wert von 0,03 tatsächlich schließen?“ |
| 2–4 | SQL-Output öffnen. Den Grenzfall „aktuelle Belegung exakt 80 %“ und veraltete Alarmwerte ansprechen. | „Würdet ihr diese Abfrage in eurem Dashboard verwenden?“ |
| 4–5 | Laufwerksaufgabe auflösen. Zwei korrekte Schächte lassen sich auf 15 Arten wählen, für die übrigen vier gibt es 9 Anordnungen ohne Treffer. | „Weshalb zählt 15 × 24 zu viele Möglichkeiten?“ |
| 5–7 | Vorab gerechneten Standardbericht öffnen. Je Bereich Trefferquote, Ø- und Medianwerte, Output-Tokens je Lösung und Decode-tok/s gegenüberstellen. | „Würdet ihr für den Coding-Assistenten dasselbe Modell wählen wie für kurze Wissensfragen?“ |
| 7–8 | Messumgebung und Modell-Details aufdecken (Digest, Quantisierung, GGML-Backend), lokale Messkosten und externe API-Tarife mit Einheit und Region zeigen. | „Welche Nutzung und Auslastung unterstellt unser Kostenvergleich?“ |

Die Zeitfenster sind Moderationsvorschläge. Die Laufzeit auf deiner Spark ist offen. Die vier Live-Fachaufgaben veranschaulichen die Auswertung. Für die Schlussfolie die größere Stichprobe verwenden, Anzahl Aufgaben je Bereich und Anzahl Runden nennen und kleine Abstände entsprechend vorsichtig interpretieren.

## Dateien eines Laufs

- `report.html` enthält Projektion, Antworten je Modell, Auswertung über alle Runden, Latenzen als Mittel- und Medianwerte, die Paarungs-Tabelle „Wer war schneller?“, Durchsatz und Kosten – gestaltet nach dem ADVANCED UNIBYTE Styleguide 2026.
- `summary.json` enthält die Aggregation je Kategorie und Modell über alle Runden einschließlich Token- und Kostenkennzahlen.
- `metrics.csv` und `raw.jsonl` enthalten Status, Abschlussgrund, Tokenzähler und Zeiten je Anfrage. JSONL enthält zusätzlich die sichtbare Antwort.
- `manifest.json` enthält Parameter, Modell-Digests, Quantisierung, Template-Hashes, Hostinformationen, Code-Hashes, Quellen der Aufgabenauswahl, Messreihenfolge und ggf. Docker-Image-ID. Technische Fehler und unvollständige Läufe sind im Bericht gekennzeichnet.
## Zweites Test-Skript: Coding-Aufgabe „AU-Astro-Defender“

`game_bench.py` ist eine eigenständige zweite Messung: Jedes Modell erhält dieselbe Aufgabe – ein spielbares Spiel in **einer einzigen HTML-Datei** („AU-Astro-Defender“, Pfeiltasten + Leertaste, Asteroiden, Punkte, drei Leben, Neustart-Knopf, dunkler Weltraum-Look, keine externen Bibliotheken) – und liefert das Ergebnis je Runde in einem frischen Chat. Der Runner löst die HTML-Datei aus dem Codeblock heraus, legt sie unter `games/<modell>/runde-N.html` ab und misst dieselben Grundlagen wie `bench.py`.

```bash
python3 game_bench.py --out results/game-01
```

Danach `results/game-01/report.html` öffnen; die erzeugten Spiele sind dort direkt per Link „Spiel öffnen“ erreichbar. Der Bericht vergleicht je Modell über alle Runden: **Gesamtzeit, Erster Text/TTFT, Decode-Rate (Token/s), Input- und Output-Tokens, Token-Summe, Codezeilen** plus eine automatische Anforderungs-Checkliste (Canvas, Animation, Steuerung, Leben, Neustart, keine externen Bibliotheken) – gestaltet im selben ADVANCED UNIBYTE Style wie `report.html`. Jede Runde ist ein frischer Chat; Temperatur 0, Seed 42, ohne Thinking, gemeinsames Ausgabelimit (Standard 6144 Output-Tokens; bei 4096 liefen einzelne Modelle in der Praxis ins Limit). Für den kurzen Bühnendurchlauf `--rounds 1`, Teilmenge der Modelle über `--models TAG [TAG …]`.

| Ausgabe | Inhalt |
|---|---|
| `report.html` | Vergleichsseite: Mittelwerte, alle Runden, Checkliste, Ergebnis- und Links zu den Spielen |
| `raw.jsonl` | Je Messung Status, Tokenzähler, Zeiten, Codezeilen, Checklisten-Ergebnis |
| `manifest.json` | Ollama-Version, Modell-Tags, Parameter, Zeitstempel, Quell-Hash |
| `games/<modell>/runde-N.html` | Die vom Modell erzeugte, direkt im Browser spielbare Datei |

Die Checkliste prüft nur, ob der Code die geforderten Bausteine enthält; sie ersetzt nicht das eigene Ausprobieren der Spiele im Browser. Ein `length`-Abschluss (Ausgabelimit) wird im Bericht gekennzeichnet, da das Spiel dann unvollständig sein kann.

# spark-benchmark
