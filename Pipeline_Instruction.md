# Meeting Pipeline ZF-Flow - Anleitung

## Übersicht

Die Pipeline verarbeitet Meeting-Transkripte und erstellt strukturierte Protokolle.

```
INPUT                    PIPELINE                           OUTPUT
─────                    ────────                           ──────
Transkript.md    ───►    8 Agenten    ───►    Protokoll.md + Qdrant
+ Teilnehmer                                  + JSON Extraktion
```

---

## Der Flow (8 Agenten)

```
┌─────────────────────────────────────────────────────────────────┐
│  1. PREPROCESS                                                  │
│     ► Regex-Korrektur mit Vocabulary (STT-Fehler fixen)         │
│     ► "smart meeting" → "Smart Meter Rollout"                   │
│     ► Blacklist schützt deutsche Alltagswörter                  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  2. AUDITOR                                                     │
│     ► Domain-Erkennung via Regex + LLM-Sampling                 │
│     ► 5 zufällige Chunks werden an LLM gesendet                 │
│     ► LLM ist Richter: Regex-Domains brauchen LLM-Bestätigung  │
│     ► Schwelle: Domain muss in >= 2/5 Chunks erkannt werden     │
│     ► Erkannte Domains steuern Vocabulary für CHRONICLER        │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  3. SLICER                                                      │
│     ► Teilt Transkript in Chunks (~1500 Tokens, 50 Overlap)     │
│     ► Jeder Chunk bekommt eine eindeutige ID                    │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  4. EMBEDDER                                                    │
│     ► Erstellt Embeddings für jeden Chunk (qwen3-embedding)     │
│     ► Speichert in Qdrant Vektor-DB für spätere Suche           │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  5. CHRONICLER  ★ Kernstück ★                                   │
│     ► Verarbeitet jeden Chunk mit LLM (gpt-oss:120b)            │
│     ► Erhält domain-spezifisches Vocabulary vom AUDITOR          │
│     ► Extrahiert: Entscheidungen, Action Items, Personen,       │
│       Zahlen, Risiken, Topics, externe Referenzen               │
│     ► ROLLING SUMMARY: Jeder Chunk fügt nur NEUES hinzu         │
│     ► Kontext-Klassifizierung: intern/extern, ist/soll          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  6. INSPECTOR                                                   │
│     ► Verifiziert Entscheidungen via RAG (Qdrant-Suche)         │
│     ► Prüft ob extrahierte Fakten im Original vorkommen         │
│     ► Filtert externe Anekdoten/Vergleiche heraus               │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  7. ARCHITECT                                                   │
│     ► Generiert Executive Summary aus Rolling Summary           │
│     ► Strukturiert Diskussionen nach Agenda-Punkten             │
│     ► Dedupliziert Entscheidungen, Actions, Personen            │
│     ► Erstellt Draft-Protokoll                                  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  8. POLISHER                                                    │
│     ► Überarbeitet Draft-Protokoll                              │
│     ► Verbessert leere Diskussionspunkte via RAG + LLM          │
│     ► Erstellt finales Markdown- und JSON-Protokoll             │
└─────────────────────────────────────────────────────────────────┘
```

---

## Domain-Erkennung (AUDITOR)

Der AUDITOR kombiniert zwei Methoden zur Domain-Erkennung:

```
1. REGEX: Scannt gesamtes Transkript nach Keywords → Kandidaten
2. LLM:   5 zufällige Chunks → LLM klassifiziert Domains
3. MERGE: LLM ist Richter

Regeln:
┌──────────────────────────────────────────────────────────────┐
│ LLM >= 2/5 Chunks         → Domain ist drin (starkes Signal)│
│ Regex + LLM >= 1 Chunk    → Domain ist drin (bestätigt)     │
│ Regex allein, LLM = 0     → Verworfen (False Positive)      │
└──────────────────────────────────────────────────────────────┘
```

Erkannte Domains steuern welches Fachvokabular der CHRONICLER erhält (max 30 Terms pro Prompt).

Verfügbare Domains (17): SGOP, KONZEPT, MARKETING, GRID, ORGANISATION, UI, IT, HARDWARE, SECURITY, ALLGEMEIN, METERING, ORT, CLOUD, WEB, INTERN, NLT, KABEL

---

## Verwendung

### Einfacher Aufruf
```powershell
python meeting_pipeline_zf_flow.py -f "Transcript/meeting.md" -s "Max Müller,Anna Schmidt"
```

### Parameter
| Parameter | Beschreibung |
|-----------|--------------|
| `-f`, `--file` | Pfad zum Transkript (erforderlich) |
| `-s`, `--speakers` | Komma-getrennte Teilnehmerliste (SPEAKER_00 = erster Name, etc.) |
| `-t`, `--title` | Meeting-Titel |
| `-d`, `--date` | Meeting-Datum (YYYY-MM-DD) |
| `-q`, `--quiet` | Weniger Output |
| `-v`, `--verbose` | Mehr Debug-Output |
| `--clear-db` | Qdrant Collection vor Start löschen |

### Beispiel mit allen Parametern
```powershell
python meeting_pipeline_zf_flow.py \
  -f "Transcript/strategiesitzung.md" \
  -s "Martin von Euw,Günter Vogt,David Meier" \
  -t "Q1 Strategiesitzung" \
  -d "2026-02-13"
```

---

## Output

Die Pipeline erstellt im Ordner `Transcript/output/`:

| Datei | Inhalt |
|-------|--------|
| `{id}_protocol_zf.md` | Fertiges Protokoll (Markdown) |
| `{id}_protocol_zf.json` | Strukturierte Daten (JSON) |
| `{id}_corrected.md` | Korrigiertes Transkript |
| `{id}_corrections_log.json` | Angewandte Korrekturen |
| `{id}_vocabulary.json` | Erkannte Domains + Korrekturen |
| `{id}_extractions.json` | Rohe Chunk-Extraktionen |

---

## Konfiguration (.env)

```env
# API
API_URL="https://blacky.knowledge-base.ch/api"
CF_ACCESS_CLIENT_ID="..."
CF_ACCESS_CLIENT_SECRET="..."

# Modelle
LLM_MODEL="gpt-oss:120b"        # Haupt-LLM (Auditor)
LLM_MODEL_SMALL="gpt-oss:120b"  # Für alle anderen Agenten
EMBEDDING_MODEL="qwen3-embedding"
LLM_CONTEXT="8192"              # Context Window
VECTOR_SIZE="4096"              # Embedding Dimension

# Qdrant
QDRANT_URL="http://localhost:6333"
QDRANT_COLLECTION="meeting_transcripts"
```

---

## Vocabulary (STT-Korrektur)

Die Pipeline korrigiert automatisch häufige Spracherkennungsfehler:

| Falsch erkannt | Korrigiert zu |
|----------------|---------------|
| "smart meeting" | Smart Meter Rollout |
| "d-s-o" | DSO |
| "emmy" | MV |
| "great congestion" | Grid Congestion |

Vocabulary-Dateien: `vocabulary_structured/*_stt_lookup.json` (17 Domains, ~1048 Terms)

### Vocabulary-Fluss
```
PREPROCESS: Regex-Korrektur (alle Terms, Blacklist-geschützt)
      ↓
AUDITOR: Erkennt relevante Domains (Regex + LLM-Sampling)
      ↓
CHRONICLER: Erhält domain-spezifisches Vocabulary im Prompt (max 30 Terms)
```

---

## Architektur-Prinzipien

### Rolling Summary
Statt alle Chunk-Summaries am Ende zusammenzukleben:
```
Chunk 1 → Summary_v1
Chunk 2 + Summary_v1 → LLM fügt NUR NEUES hinzu → Summary_v2
Chunk 3 + Summary_v2 → LLM fügt NUR NEUES hinzu → Summary_v3
...
→ Keine Wiederholungen, keine Redundanz
```

### RAG-Verifikation
Extrahierte Entscheidungen werden gegen den Originaltext in Qdrant geprüft.
Nur verifizierte Fakten kommen ins finale Protokoll.
Externe Anekdoten/Vergleiche werden automatisch gefiltert.

### Kontext-Klassifizierung
Der CHRONICLER unterscheidet bei Extraktionen:
- **Quelle**: intern vs. extern vs. Anekdote
- **Zeitbezug**: ist (aktuell) vs. soll (Ziel/Vision)
- **Preise/Kosten**: eigene vs. Markt/Wettbewerber

---

## Projektstruktur

```
Vocab_Bot/
├── meeting_pipeline_zf_flow.py   # Hauptpipeline (8 Agenten)
├── embedding_service.py          # Qdrant + Blacky API Client
├── vocabulary_structured/        # Domain-spezifische STT-Lookups (17 Domains)
│   ├── agent_config.json         # Domain-Keywords + Konfiguration
│   ├── *_stt_lookup.json         # STT-Fehler → Korrektur Mappings
│   └── *_vocabulary.json         # Vollständige Vokabulare
├── Transcript/                   # Input-Transkripte
│   └── output/                   # Generierte Protokolle
├── speaker_mapping.json          # Speaker-Mapping Referenz
├── docker-compose.yml            # Qdrant Infrastruktur
├── requirements.txt              # Python Dependencies
├── .env                          # API-Keys + Konfiguration
├── Pipeline_Instruction.md       # Diese Datei
└── backup/                       # Archivierte alte Dateien
```

---

## Voraussetzungen

- Python 3.10+
- Qdrant läuft auf `localhost:6333`
- Zugang zur Blacky API (Cloudflare Access)
- `requests`, `numpy` installiert

```powershell
pip install requests numpy python-dotenv
docker-compose up -d  # Qdrant starten
```
