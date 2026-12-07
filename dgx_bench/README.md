# DGX-Spark-Benchmark – Anleitung

Misst auf **einer** DGX Spark oder einem **Cluster aus mehreren** DGX Spark (Pipeline- oder
Tensor-Parallel):

- **Leistung:** Durchsatz, Latenz und Energieeffizienz unter vLLM – zwei Lastprofile × vier
  Concurrency-Stufen je Modell und Knotenstufe.
- **Qualität:** Coding-Fähigkeit je Modell mit LiveCodeBench, HumanEval+/MBPP+ und einem
  Tool-Calling-Szenario.
- **Auswertung:** Markdown-Report und Grafiken aus beliebig vielen Läufen, inklusive direktem
  Vergleich Tensor- gegen Pipeline-Parallel.

Leistungsmatrix:

| Workload | Eingabe | Ausgabe | Concurrency | Prompts je Stufe (c1/c8/c16/c32) |
|---|---|---|---|---|
| chatbot | 512 | 256 | 1, 8, 16, 32 | 20 / 48 / 64 / 128 |
| coding | 4096 | 1024 | 1, 8, 16, 32 | 8 / 24 / 48 / 64 |

Erfasst je Messung: Durchsatz (Prefill, Ausgabe, gesamt, Anfragen/s), TTFT/TPOT/ITL/E2E
(Mittel, P50, P90, P99), Leistungsaufnahme (nvidia-smi, GPU-Anteil), Tokens/Watt,
RoCE-Verkehr (CX7-Zähler), KV-Pool laut vLLM, FP4-Kernelpfad, Ladezeit.

## Dateien

| Datei | Zweck |
|---|---|
| `dgx_bench.py` | Hauptprogramm mit Schritt-für-Schritt-Assistent – das einzige, das du startest |
| `quality.py` | Qualitätssuiten; wird von `dgx_bench.py` je Modell aufgerufen |
| `report.py` | erzeugt `benchmark_report.md`; über den Menüpunkt *Auswertung* |
| `plots.py` | erzeugt die Grafiken; über den Menüpunkt *Auswertung* |
| `auswertung.py` | gemeinsame Ladefunktionen von Report und Grafiken, damit beide dieselben Zeilen zeigen |
| `models.json` | Beispiel-Konfiguration: Modelle, Messmatrix, Standardwerte |
| `requirements.txt` | Python-Pakete für den Head-Rechner |

## Voraussetzungen

**Auf jeder DGX:**
- Docker ist ohne `sudo` nutzbar (`sudo usermod -aG docker $USER`, danach neu anmelden).
- Das vLLM-Image ist vorhanden (Standard `vllm-node:latest`). Fehlt es auf einem Worker,
  bietet das Skript an, es vom Head zu übertragen.
- Genug Platz im HuggingFace-Cache für die Modelle.

**Zusätzlich bei mehreren DGX:**
- Alle DGX sind über ConnectX-7 (RoCE) verbunden und über das Management-Netz per SSH erreichbar.
- Der HuggingFace-Cache liegt auf **allen** Knoten unter **demselben Pfad** (z. B.
  `/home/nvidia/.cache/huggingface`) – am einfachsten mit demselben Benutzer auf allen DGX.
- Die Spark-NCCL-Bibliothek liegt auf allen Knoten (Standard
  `/home/nvidia/nccl_spark_cluster/build/lib/libnccl.so.2`, gebaut mit
  `spark_cluster_setup.sh --run-setup`). Ohne sie bietet das Skript einen Rückfall auf
  TCP-Sockets an – das ist langsamer und mit RoCE-Messungen nicht vergleichbar.
- `rsync` auf allen Knoten. Passwortloses SSH vom Head zu den Workern richtet das Skript bei
  Bedarf selbst ein (`ssh-copy-id`).

**Auf dem Head-Rechner** (der DGX, auf der das Skript läuft): Python-Pakete aus
`requirements.txt`. DGX OS verweigert `pip install` ins System-Python (PEP 668), daher in einer
virtuellen Umgebung:

```bash
python3 -m venv ~/dgxbench-venv
source ~/dgxbench-venv/bin/activate
pip install -r requirements.txt
```

Danach das Skript immer mit aktivierter Umgebung starten. Fehlende Pakete erkennt das Skript
selbst und bietet die Installation an. Für die Qualitätsmessung braucht der Head außerdem
Zugriff auf `huggingface.co`, um die Datensätze einmalig zu laden.

## Start

Das Skript läuft immer auf der DGX, die zum **Head** werden soll. Bei langen Läufen in `tmux`
oder `screen` starten, sonst endet der Lauf mit der SSH-Verbindung:

```bash
tmux new -s bench
python3 dgx_bench.py
```

**Zuerst: Hugging-Face-Token.** Gleich nach dem Start fragt das Skript nach dem Token. Er
wird gebraucht, um gesperrte (gated) Modelle zu laden, z. B. Soofi-S oder Llama. Für
öffentliche Modelle genügt Enter.

| Situation | Was passiert |
|---|---|
| Noch kein Token gespeichert | Eingabe (unsichtbar). Das Skript prüft ihn bei huggingface.co, zeigt den Benutzernamen und speichert ihn in `~/.dgxbench_hf.env` (Rechte 0600). Steht `HF_TOKEN` schon in der Umgebung, wird angeboten, ihn zu übernehmen. |
| Token gespeichert | Anzeige gekürzt (`hf_…a1b2`) mit Prüfergebnis, dann `1` weiterverwenden, `2` neuen eingeben oder `3` löschen und ohne Token weiter. |
| Token ungültig | Hinweis und neue Eingabe. Ohne Internetzugang wird er gespeichert und nur nicht geprüft. |

Den Token erzeugst du unter <https://huggingface.co/settings/tokens> (Typ *Read*). Bei
gesperrten Modellen muss außerdem auf der Modellseite der Zugang beantragt und freigegeben
sein. Bei mehreren DGX kopiert das Skript die Datei per SFTP auf jeden Worker (gleicher Name im
Home-Verzeichnis, 0600). Die Container erhalten den Token über `docker --env-file`. Er steht
nie in einer Kommandozeile, in einer Sitzungsdatei oder in einem Log. Läufe mit
`--ohne-fragen` (Hintergrund) verwenden die gespeicherte Datei.

Danach das Startmenü:

1. **Leistungsmessung** – Durchsatz, Latenz, Energie (Abschnitt *Ablauf und Eingaben*)
2. **Qualitätsmessung** – Coding-Suiten (Abschnitt *Qualitätsmessung*)
3. **Letzte Sitzung laden** – alle früheren Eingaben sind vorbelegt (erscheint ab dem zweiten Start)
4. **Auswertung erstellen** – Report und Grafiken (Abschnitt *Auswertung*)
5. **Aufräumen** – Container und Ray auf allen Knoten stoppen
6. **Beenden**

Bei jeder Frage steht der Vorschlag in eckigen Klammern – Enter übernimmt ihn.

## Ablauf und Eingaben (Leistungsmessung)

Die Qualitätsmessung durchläuft dieselben Schritte; nur Schritt 6 und der Plan unterscheiden
sich (siehe *Qualitätsmessung*).

**Schritt 1 – Betriebsart.** `1` für eine DGX, `2` für mehrere DGX.

**Schritt 2 – Knoten des Clusters** (nur bei mehreren DGX):

| Frage | Eingabe |
|---|---|
| Management-IP dieses Rechners (Head) | IP im Management-Netz, über die die Worker den Head erreichen. Das Skript zeigt die gefundenen Adressen an. |
| Wie viele weitere DGX? | Anzahl der Worker (bei 3 DGX insgesamt: `2`) |
| Management-IP / SSH-Benutzer / SSH-Port | je Worker |
| SSH-Passwort | Passwort des Workers – oder Enter, wenn SSH-Schlüssel eingerichtet sind. Passwörter werden **nie** gespeichert. |
| Zusammenarbeit | `1` Pipeline-Parallel (Standard, robust) oder `2` Tensor-Parallel |

**Schritt 3 – Pfade und Zugang:**

| Frage | Eingabe |
|---|---|
| Pfad zur models.json | Standard: die `models.json` neben dem Skript |
| HuggingFace-Cache | Ort der Modelle, bei Clustern auf allen Knoten gleich |
| vLLM-Container-Image | Standard aus `models.json` (`_defaults.image`) |
| Spark-NCCL-Verzeichnis | nur bei Clustern |

**Schritt 4 – Verbindung und Vorabprüfung.** Das Skript verbindet sich mit allen Knoten und
zeigt je Knoten Hostname, Management-Interface, RoCE-Ports, freien RAM und Plattenplatz. Es
prüft Docker, Cache-Rechte, rsync, NCCL und passwortloses SSH und kopiert den HF-Token auf die
Worker. Probleme werden als
`FEHLER` (Abbruch) oder `HINWEIS` (Lauf möglich) gemeldet; für fehlende SSH-Schlüssel und
fehlendes NCCL wird eine Lösung angeboten.

**Schritt 5 – Modelle auswählen.** Tabelle aller Modelle aus der `models.json` mit den
Knotenstufen, auf denen sie gemessen werden. Eingabe: `aktiv` (alle mit `"enabled": true`),
`alle` oder Nummern wie `1,3,5-7`. Modelle, die nicht auf die vorhandenen DGX passen, werden
später mit Begründung übersprungen.

**Schritt 6 – Messmatrix.** Komplette Matrix (Standard) oder eigene Auswahl von Workloads und
Concurrency-Stufen. Bei Clustern zusätzlich: **ganze Leiter** (1, 2, 3 Knoten – zeigt die
Skalierung) oder nur die größte Knotenzahl.

**Schritt 7 – Plan und Speicherbilanz.** Das Skript lädt nur die `config.json` jedes Modells
(wenige kB) und rechnet je Stufe: Gewichte pro Knoten, KV-Pool, Q- und KV-Köpfe. Stufen, die
nicht in den Speicher passen, bei denen nicht einmal eine Sequenz voller Länge in den KV-Pool
passt oder die bei Tensor-Parallel nicht teilbar sind, werden als
`ÜBERSPRUNGEN` mit Grund angezeigt. `KNAPP` heißt: Der KV-Pool reicht nicht für alle
Sequenzen in voller Länge – vLLM bedient dann weniger Anfragen gleichzeitig, die Messung
läuft trotzdem. Angezeigt wird auch, wie viel noch geladen werden muss und wie viel Platz der
Head frei hat. Für jedes Modell, das noch nicht lokal liegt, prüft es den Zugriff bei
huggingface.co und warnt bei gesperrten oder nicht existierenden Repositories, bevor
stundenlang gerechnet wird. Danach Prüfung der Container-Images auf allen nötigen Knoten. Mit `n` geht es
zurück zur Modellauswahl.

**Schritt 8 – Laufeinstellungen:**

| Frage | Bedeutung |
|---|---|
| Lauf-ID | Name des Laufs, steckt in allen Dateinamen |
| Ausgabeverzeichnis | Standard `ergebnisse/` neben dem Skript |
| Probe-Generierung | Nach jedem Serverstart eine kurze Code-Anfrage; die Antwort steht im Log und in der CSV. Erkennt Modelle, die vollen Durchsatz und Zeichensalat liefern. |
| Tool-Call-Parser prüfen | Startet vLLM mit `--enable-auto-tool-choice --tool-call-parser <tool_parser>` und schickt eine Werkzeug-Anfrage. `LEER` heißt zuerst: Parser falsch, nicht Modell schwach. Ein **ungültiger** Parsername verhindert den Serverstart. |
| Wartezeit Serverstart | Standard 3600 s; große Modelle laden lange |
| Startversuche | Wiederholungen nur bei erkannten Ray-Störungen, nie bei Modellfehlern |

Die Eingaben werden als `ergebnisse/sitzung_<lauf-id>.json` und `letzte_sitzung.json`
gespeichert (ohne Passwörter).

**Schritt 9 – Start:**
1. **Vordergrund** – Ausgabe direkt im Terminal (in tmux/screen).
2. **Hintergrund als systemd-Unit** – übersteht das Schließen des Terminals. Nur möglich, wenn
   alle Worker per SSH-Schlüssel erreichbar sind. Das Skript zeigt die Befehle zum Verfolgen
   (`tail -f`, `journalctl --user -u ...`) an. Damit der Lauf das Abmelden übersteht, einmalig:
   `sudo loginctl enable-linger $USER`.
3. **Nur speichern** – später starten mit `python3 dgx_bench.py --sitzung <datei>`.

Ohne jede Rückfrage (z. B. für eigene Skripte; nur mit SSH-Schlüsseln):

```bash
python3 dgx_bench.py --sitzung ergebnisse/sitzung_<lauf-id>.json --ohne-fragen
```

## Was während des Laufs passiert

Je Modell: freien Platz prüfen (Modellgröße plus 20 GiB Reserve), Checkpoint einmal auf den
Head laden, per rsync über RoCE auf die benötigten Worker kopieren und dort verifizieren →
Container auf allen Knoten starten → je Knotenstufe Ray dimensionieren, vLLM starten, Probe,
Messmatrix → aufräumen. Scheitert ein Modell – auch mitten in der Leiter –, werden alle noch
nicht gemessenen Zellen als `FAILED` mit Grund verbucht und der Lauf geht mit dem nächsten
weiter. `Strg+C` räumt auf und schreibt die bis dahin gemessenen Werte.

Checkpoints werden nicht automatisch gelöscht. Reicht der Platz nicht, scheitert das Modell mit
einer klaren Meldung; alte Modelle unter `<HF-Cache>/hub/models--*` von Hand entfernen.

## Qualitätsmessung

Menüpunkt **2**. Jedes Modell wird **einmal** gemessen, auf der kleinsten Knotenstufe, auf der
es mit der nötigen Kontextlänge läuft – die Qualität hängt nicht von der Knotenzahl ab. Für
das Tool-Calling startet vLLM automatisch mit `--enable-auto-tool-choice --tool-call-parser
<tool_parser>`.

| Suite | Was gemessen wird | Aufgaben |
|---|---|---|
| LiveCodeBench | Pass@1 auf Wettbewerbsaufgaben (`release_v6`), nur Aufgaben ab einem Datum | Standard 80 |
| HumanEval+ / MBPP+ | Pass@1 mit den strengeren EvalPlus-Tests | 164 / 378 |
| Tool-Calling | Hop-Depth: wie viele von 6 aufeinanderfolgenden Werkzeugaufrufen korrekt sind | Standard 20 Versuche |

**Schritt 6 – Qualitäts-Einstellungen** (statt der Messmatrix):

| Frage | Standard | Bedeutung |
|---|---|---|
| Welche Suiten? | alle | `1` LiveCodeBench, `2` HumanEval+/MBPP+, `3` Tool-Calling, kombinierbar wie `1,3` |
| LCB: Anzahl Aufgaben | 80 | 80 ergibt etwa ±6 Prozentpunkte |
| LCB: Aufgaben ab Datum | 2025-01-01 | Schutz gegen Kontamination (siehe unten) |
| LCB: max. Ausgabe-Tokens | 20480 | Denkmodelle brauchen viel; mit 8192 wurden im alten Lauf 97 % abgeschnitten |
| EvalPlus: max. Ausgabe-Tokens | 8192 | |
| Tool-Calling: Versuche | 20 | bei 5 Versuchen ist die Streuung größer als die Modellunterschiede |
| Kontextlänge des Servers | 32768 | muss Ausgabe-Tokens plus Aufgabe fassen; das Skript lässt nichts Kleineres zu |
| Gleichzeitige Anfragen | 16 | mehr treibt langsame Modelle in den Timeout |
| Timeout je Anfrage | 10800 s | ein Timeout zählt als „nicht gelöst“ |

Im **Plan** steht je Modell die gewählte Stufe und welche Suiten laufen. Modelle ohne
`tool_parser` in der `models.json` lassen das Tool-Calling aus. Vor dem Start prüft das Skript
die Python-Pakete und lädt die Datensätze einmalig in den HuggingFace-Cache – fehlt der
Internetzugang, merkst du es hier und nicht erst nach dem ersten Modell.

**Dauer:** LiveCodeBench mit Denkmodellen ist der teuerste Teil; bei großen Modellen auf
mehreren Knoten sind mehrere Stunden je Modell normal. Für einen schnellen ersten Durchgang
nur Suite `2,3` wählen.

**Sicherheit:** Der vom Modell erzeugte Code läuft auf dem Head in einem eigenen Prozess mit
4 GiB Speicher-, Zeit- und Prozesslimit in einem Temp-Verzeichnis – wie bei EvalPlus üblich,
aber **ohne Netzwerk-Isolation**.

**Endstand.** Am Ende druckt das Skript je Modell Pass@1 und Hop-Depth mit zwei Warnzeichen:

| Zeichen | Bedeutung |
|---|---|
| `⚠ n/m` | nur n von m Antworten kamen an (Timeout, Verbindung). Der Wert ist eine **Untergrenze**. |
| `✂ x %` | x % der Antworten endeten am Token-Limit (ab 10 % angezeigt) – ebenfalls Untergrenze. |

Ein Wert ohne Zeichen ist eine Messung. Eine Null immer hinterfragen: Werkzeugfehler,
Konfigurationsfehler (falscher Parser!) oder wirklich das Modell.

**Kontamination:** LiveCodeBench `release_v6` endet im Frühjahr 2025 (das genaue Datum steht im
Report). Für neuere Modelle schließt der Datumsfilter Kontamination nicht aus; die Rangfolge
bleibt aussagekräftig, der Absolutwert nicht.

Ergebnis je Modell: `results/quality_<modell>_<lauf-id>.csv`, Protokoll in
`raw/<lauf-id>/quality_<modell>.log`.

## Auswertung

Menüpunkt **4**. Das Skript listet alle Läufe im Ergebnisverzeichnis (Leistung und Qualität)
und fragt, welche zusammen ausgewertet werden sollen. Es entstehen:

- `ergebnisse/benchmark_report.md` – Aufbau, Gesamtübersicht, Skalierung, TP gegen PP,
  Qualität (mit ⚠ und Abschneide-Raten neben jedem Wert), Download und Verteilung,
  Auffälligkeiten aus den Ablaufprotokollen, alle nicht gültigen Messungen mit Grund.
- `ergebnisse/grafiken/` – bis zu neun PNGs: Token-Generation, Durchsatz über die Concurrency,
  Latenz-Perzentile, Speicher je Knoten, Skalierung, Tokens/Watt, TP gegen PP, Qualität,
  Qualität gegen Geschwindigkeit.

Liegt eine Zelle mehrfach vor (Nachmessung), gewinnt die jüngste. Wurden PP **und** TP gemessen,
zeigen die Modelltabellen PP; der direkte Vergleich steht in einem eigenen Abschnitt und
vergleicht nur Zellen, die in beiden Modi gemessen wurden. Direkt aufrufbar ist es auch:

```bash
python3 report.py --home ergebnisse --lauf lauf_A,lauf_B --modus tp
python3 plots.py  --home ergebnisse --lauf lauf_A,lauf_B --modus tp
```

## Ergebnisse

```
ergebnisse/
├── results/dgxbench_<lauf-id>.csv              eine Zeile je Messung (alle Spalten)
├── results/<modell>_<n>nodes_<quant>_<id>.csv  Langformat: eine Zeile je Metrik
├── results/quality_<modell>_<lauf-id>.csv      Qualitätswerte je Modell
├── raw/<lauf-id>/                              vLLM-Serve-Logs, Bench-JSONs, Proben, run_meta.json
├── logs/<modell>_ablauf.log                    Entscheidungen und Fehler je Modell
├── transfer_log.csv                            Download- und Kopierzeiten je Knoten
├── benchmark_report.md                         nach „Auswertung erstellen“
└── grafiken/                                   nach „Auswertung erstellen“
```

Nur Zeilen mit `status = OK` sind Messwerte. Andere Status: `SKIPPED` (Stufe nicht
ausführbar, Grund in `error`), `FAILED` (Download oder Serverstart gescheitert),
`INCOMPLETE` (Engine während der Messung gestorben – Zahlen sind kein Leistungswert),
`NO_REQUESTS` (keine Anfrage beantwortet). Am Ende druckt das Skript eine Übersicht und die
Skalierung jeder Stufe gegenüber der kleinsten.

`power_*` und `tokens_per_watt` beziehen sich auf die Summe der GPU-Leistung aller beteiligten
Knoten laut nvidia-smi – nicht auf die Leistung an der Steckdose.

## models.json anpassen

**Globale Abschnitte:**

| Schlüssel | Bedeutung |
|---|---|
| `_defaults.image` | vLLM-Image, falls ein Modell kein eigenes setzt |
| `_defaults.util_pp1` / `util_multi` | `--gpu-memory-utilization` bei 1 bzw. mehreren Knoten |
| `_defaults.max_model_len`, `max_num_seqs` | Standard-Kontextlänge und Sequenzen |
| `_defaults.env` | Umgebungsvariablen für alle Container |
| `_workloads` | Lastprofile: `name`, `input_len`, `output_len`, `num_warmups`, `seed`, `num_prompts` je Concurrency |
| `_concurrency` | Concurrency-Stufen |

**Je Modell:**

| Schlüssel | Pflicht | Bedeutung |
|---|---|---|
| `id` | ja | Kurzname, eindeutig |
| `label` | ja | Anzeigename in Ausgaben und CSV |
| `repo` | ja | HuggingFace-Repository |
| `gib` | ja | Größe der Gewichte in GiB (wird nach dem Download durch den gemessenen Wert ersetzt) |
| `quant` | – | Quantisierung, nur zur Kennzeichnung |
| `min_nodes` | – | Mindestzahl DGX (Standard 1) |
| `nodes` | – | Knotenstufen, z. B. `[1, 2, 3]`; Stufen über der vorhandenen Knotenzahl entfallen automatisch |
| `enabled` | – | `false` = bei Auswahl `aktiv` nicht dabei |
| `extra_args` | – | zusätzliche `vllm serve`-Argumente als Liste, z. B. `["--trust-remote-code"]` |
| `download_exclude` | – | Dateimuster, die nicht geladen werden (z. B. `metal/*`) |
| `tool_parser` | – | Parsername für Tool-Calling (Qualitätsmessung und Probe). Ohne ihn entfällt die Tool-Suite. |
| `serve.image` | – | eigenes Image für dieses Modell |
| `serve.container_env` | – | zusätzliche Umgebungsvariablen |
| `serve.kv_cache_dtype`, `block_size`, `max_num_batched_tokens`, `extra_serve_args` | – | weitere Serve-Optionen |
| `serve.by_nodes."<n>"` | – | Abweichende `util`, `max_model_len`, `max_num_seqs` für eine Knotenstufe |

Beispiel für eine knappe Stufe (aus GLM-4.6): bei 2 Knoten mehr Speicher freigeben, kürzerer
Kontext, weniger Sequenzen:

```json
"serve": { "by_nodes": { "2": { "util": 0.9, "max_model_len": 5632, "max_num_seqs": 16 } } }
```

`max_model_len` muss mindestens `input_len + output_len` des größten Workloads sein (coding:
5120), sonst lehnt vLLM jede Anfrage ab.

## Häufige Probleme

| Meldung / Beobachtung | Ursache und Abhilfe |
|---|---|
| `docker ohne sudo nicht nutzbar` | Benutzer in die Gruppe `docker` aufnehmen, neu anmelden |
| `keine passwortlose SSH-Verbindung` | Im Assistenten Schlüssel einrichten lassen |
| Serverstart scheitert mit `KeyError: '...layers.N...'` | Ray-Rangvertauschung; das Skript startet Ray automatisch neu |
| `TIMEOUT beim Serverstart` | Wartezeit erhöhen; Serve-Log unter `raw/<id>/serve_*.log` prüfen |
| `out of memory` beim Start | In der models.json für diese Stufe `util` senken oder `max_num_seqs` verringern |
| `kein Zugriff auf ...` im Plan / Download mit 401 | Beim Programmstart Token angeben; auf der Modellseite Zugang beantragen und Freigabe abwarten |
| Token wird als ungültig gemeldet | Neuen Token unter huggingface.co/settings/tokens erzeugen; beim Start `2` wählen |
| Tool-Call-Probe `LEER` | Parsername prüfen (am `chat_template` des Checkpoints ablesen) |
| Probe-Generierung liefert Zeichensalat | Durchsatz dieser Stufe nicht als brauchbares Ergebnis werten |
| `Zu wenig Platz auf ...` | Alte Checkpoints im HuggingFace-Cache löschen |
| `externally-managed-environment` bei pip | Virtuelle Umgebung verwenden (siehe Voraussetzungen) |
| Qualität: Datensätze laden nicht | Head braucht Zugriff auf `huggingface.co`; Proxy prüfen |
| Qualität: viele `⚠` | Timeout erhöhen oder gleichzeitige Anfragen senken |
| Qualität: hohe `✂`-Rate | Max. Ausgabe-Tokens und Kontextlänge erhöhen |
| Hängengebliebene Container nach Abbruch | `python3 dgx_bench.py` → **Aufräumen** |

## Nicht enthalten

- **TensorRT-LLM-Vergleich:** NVIDIA liefert für den Spark nur ein Single-GPU-Image; im alten
  Lauf war er ein Nebenpfad. Gemessen wird ausschließlich mit vLLM.
- **Agentische Suiten** (SWE-bench, Terminal-Bench): brauchen je Aufgabe eine eigene Sandbox und
  bei diesen Decode-Raten Wochen.
- **Blog-Serie** (`serie.py`): setzt handgeschriebene Posts als HTML und ist kein Teil der
  Messung.
