#!/usr/bin/env python3
"""
Meeting Pipeline ZF-Flow - Multi-Agent Workflow mit Vocabulary Correction

Architektur basierend auf ZF-Flow (Zero-Fallback Flow):
- Stateful extraction mit iterativem Kontext
- 8K-Chunk Vocabulary Correction mit LLM
- RAG-basierte Verifikation

Agenten:
1. AuditorAgent - Terminologie-Korrektur (8K Chunks + Vocabulary)
2. SlicerAgent - Token-basiertes Chunking
3. EmbedderAgent - Qdrant-Speicherung
4. ChroniclerAgent - Iterative Extraktion mit State
5. InspectorAgent - QA/Verifikation via RAG
6. ArchitectAgent - Protokoll-Generierung

Autor: VIVAVIS Academy Bot
"""

import argparse
import json
import re
import os
import hashlib
import time
import random
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any, Tuple
import requests

# Lokale Imports
from embedding_service import BlackyEmbeddingService, QdrantEmbeddingClient

# Lade .env
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ============================================================================
# KONFIGURATION
# ============================================================================

API_URL = os.getenv("API_URL", "https://blacky.knowledge-base.ch/api")
CF_ACCESS_CLIENT_ID = os.getenv("CF_ACCESS_CLIENT_ID", "")
CF_ACCESS_CLIENT_SECRET = os.getenv("CF_ACCESS_CLIENT_SECRET", "")

# Modelle (aus .env) - gpt-oss:120b für ALLE Agenten
LLM_MODEL_LARGE = os.getenv("LLM_MODEL", "gpt-oss:120b")  # Für Auditor (große Context)
LLM_MODEL_SMALL = os.getenv("LLM_MODEL_SMALL", "gpt-oss:120b")  # Für alle anderen Agenten (auch gpt-oss!)
LLM_CONTEXT = int(os.getenv("LLM_CONTEXT", "8192"))

QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "meeting_transcripts")
VOCABULARY_DIR = Path(__file__).parent / "vocabulary_structured"

API_HEADERS = {
    "Content-Type": "application/json",
    "CF-Access-Client-Id": CF_ACCESS_CLIENT_ID,
    "CF-Access-Client-Secret": CF_ACCESS_CLIENT_SECRET
}

# Chunking Config
AUDITOR_CHUNK_SIZE = 2000  # ~2K Tokens für Vocabulary-Korrektur
SLICER_CHUNK_TOKENS = 1500  # Finale Chunk-Größe
SLICER_OVERLAP_TOKENS = 50  # Overlap zwischen Chunks
CHARS_PER_TOKEN = 3.5  # Approximation für Deutsch

# ============================================================================
# DATENSTRUKTUREN
# ============================================================================

@dataclass
class VocabularyContext:
    """Kontext für Vocabulary-Korrektur."""
    detected_domains: List[str] = field(default_factory=list)
    corrections: Dict[str, str] = field(default_factory=dict)
    unknown_terms: List[str] = field(default_factory=list)
    glossary: Dict[str, str] = field(default_factory=dict)

@dataclass
class ChunkState:
    """State für iterative Chronicler-Extraktion."""
    chunk_index: int
    previous_topics: List[str] = field(default_factory=list)
    open_threads: List[str] = field(default_factory=list)
    mentioned_persons: List[str] = field(default_factory=list)
    pending_actions: List[Dict] = field(default_factory=list)
    key_numbers: List[Dict] = field(default_factory=list)
    rolling_summary: str = ""  # Akkumulierte Summary - wächst iterativ!

@dataclass
class ExtractionResult:
    """Ergebnis einer Chunk-Extraktion."""
    chunk_id: str
    chunk_index: int
    topics: List[str] = field(default_factory=list)
    decisions: List[Dict] = field(default_factory=list)
    action_items: List[Dict] = field(default_factory=list)
    persons: List[Dict] = field(default_factory=list)
    numbers: List[Dict] = field(default_factory=list)
    risks: List[str] = field(default_factory=list)
    external_references: List[Dict] = field(default_factory=list)  # Externe Anekdoten/Vergleiche
    summary: str = ""
    text: str = ""
    verified: bool = False
    verification_notes: List[str] = field(default_factory=list)

@dataclass
class MeetingProtocol:
    """Finales Meeting-Protokoll."""
    meeting_id: str
    title: str
    date: str
    participants: List[str]
    executive_summary: str
    agenda: List[str]
    discussions: List[Dict]
    decisions: List[Dict]
    action_items: List[Dict]
    persons: List[Dict]
    numbers: List[Dict]
    risks: List[str]
    next_steps: List[str]
    metadata: Dict = field(default_factory=dict)

# ============================================================================
# LLM CLIENT
# ============================================================================

class LLMClient:
    """Client für LLM-Aufrufe mit Model-Auswahl."""

    def __init__(self, verbose: bool = True):
        self.api_url = f"{API_URL}/generate"
        self.verbose = verbose
        self.call_count = 0
        self.total_latency = 0

    def generate(self, prompt: str, model: str = None, timeout: int = 180,
                 num_ctx: int = None) -> str:
        """Generiert eine Antwort mit spezifischem Modell."""
        model = model or LLM_MODEL_SMALL
        self.call_count += 1
        start = time.time()

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False
        }

        # Explizite Context-Größe setzen (wichtig für Ollama!)
        if num_ctx:
            payload["options"] = {"num_ctx": num_ctx}

        try:
            response = requests.post(
                self.api_url,
                headers=API_HEADERS,
                json=payload,
                timeout=timeout
            )
            response.raise_for_status()
            latency = (time.time() - start) * 1000
            self.total_latency += latency

            if self.verbose:
                safe_model = model.encode('ascii', errors='replace').decode('ascii')
                print(f"        LLM #{self.call_count} ({safe_model}): {latency:.0f}ms")

            return response.json().get("response", "")
        except Exception as e:
            print(f"[ERROR] LLM: {e}")
            return ""

# ============================================================================
# VOCABULARY LOADER
# ============================================================================

class VocabularyLoader:
    """Lädt alle STT-Lookup-Dateien für Vocabulary-Korrektur."""

    def __init__(self, vocab_dir: Path = VOCABULARY_DIR):
        self.vocab_dir = vocab_dir
        self.lookups: Dict[str, Dict[str, str]] = {}
        self.all_terms: Dict[str, str] = {}  # Vereinigtes Lookup
        self.domain_keywords: Dict[str, List[str]] = {}
        self._load_all()

    def _load_all(self):
        """Lädt alle Vocabulary-Dateien."""
        # Agent config für Keywords
        config_path = self.vocab_dir / "agent_config.json"
        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
                for tool_name, tool_data in config.get("tools", {}).items():
                    self.domain_keywords[tool_name] = tool_data.get("keywords", [])

        # Alle STT-Lookup-Dateien laden
        for lookup_file in self.vocab_dir.glob("*_stt_lookup.json"):
            domain = lookup_file.stem.replace("_stt_lookup", "").upper()
            try:
                with open(lookup_file, 'r', encoding='utf-8') as f:
                    lookup = json.load(f)
                    self.lookups[domain] = lookup
                    # Vereinigen für schnelles Lookup
                    self.all_terms.update(lookup)
            except Exception as e:
                print(f"[WARN] Fehler beim Laden von {lookup_file}: {e}")

        print(f"[OK] Vocabulary geladen: {len(self.lookups)} Domains, {len(self.all_terms)} Terms")

    def detect_domains(self, text: str) -> List[str]:
        """Erkennt relevante Domains basierend auf Keywords."""
        text_lower = text.lower()
        detected = []

        for domain, keywords in self.domain_keywords.items():
            for keyword in keywords:
                if keyword.lower() in text_lower:
                    detected.append(domain)
                    break

        return detected

    def get_domain_lookups(self, domains: List[str]) -> Dict[str, str]:
        """Gibt vereinigtes Lookup für spezifische Domains zurück."""
        result = {}
        for domain in domains:
            if domain in self.lookups:
                result.update(self.lookups[domain])
        return result

    def get_vocabulary_prompt_section(self, domains: List[str]) -> str:
        """Erstellt Vocabulary-Abschnitt für LLM-Prompt."""
        terms = self.get_domain_lookups(domains)

        if not terms:
            # Fallback: Alle Terms
            terms = self.all_terms

        # Gruppiere nach Korrektur-Ziel
        corrections_by_target = {}
        for error, correct in terms.items():
            if correct not in corrections_by_target:
                corrections_by_target[correct] = []
            corrections_by_target[correct].append(error)

        lines = []
        for correct, errors in list(corrections_by_target.items())[:50]:  # Top 50
            errors_str = ", ".join(f'"{e}"' for e in errors[:3])
            lines.append(f"- {errors_str} -> \"{correct}\"")

        return "\n".join(lines)

# ============================================================================
# AGENT 1: AUDITOR AGENT
# ============================================================================

class AuditorAgent:
    """
    Terminologie-Spezialist für Vocabulary-Korrektur.
    Verwendet gpt-oss:120b für große Kontextfenster (8K pro Chunk).
    """

    def __init__(self, llm: LLMClient, vocab_loader: VocabularyLoader, verbose: bool = True):
        self.llm = llm
        self.vocab = vocab_loader
        self.verbose = verbose

    def process(self, transcript: str) -> Tuple[str, VocabularyContext]:
        """
        Domain-Erkennung via Regex + LLM-Sampling.
        1. Regex-basierte Keyword-Erkennung (schnell)
        2. 5 zufällige Chunks an LLM senden für tiefere Domain-Erkennung
        3. Ergebnisse vereinigen
        """
        print("\n[AUDITOR] Domain-Erkennung (Regex + LLM-Sampling)...")
        print(f"      Input: {len(transcript)} chars (~{len(transcript)//4} tokens)")

        # 1. Regex-basierte Domain-Erkennung (wie bisher)
        regex_domains = self.vocab.detect_domains(transcript)
        print(f"      Regex-Domains: {', '.join(regex_domains) if regex_domains else 'keine'}")

        # 2. LLM-basierte Domain-Erkennung mit 5 zufälligen Chunks
        llm_domains = self._detect_domains_via_llm(transcript)
        print(f"      LLM-Domains:   {', '.join(llm_domains) if llm_domains else 'keine'}")

        # 3. Vereinigen: LLM ist Richter, Regex liefert Kandidaten
        # - LLM-bestätigte Domains kommen immer rein (haben bereits 2/5 Schwelle bestanden)
        # - Regex-only Domains brauchen mindestens 1x LLM-Bestätigung (aus Rohdaten)
        llm_raw = self._last_llm_raw_domains  # Alle LLM-Treffer vor Schwelle
        confirmed_regex = [d for d in regex_domains if d in llm_raw]
        rejected_regex = [d for d in regex_domains if d not in llm_raw]
        all_domains = list(set(confirmed_regex + llm_domains))

        if rejected_regex:
            print(f"      Regex verworfen (kein LLM-Match): {', '.join(rejected_regex)}")

        print(f"      Finale Domains: {', '.join(all_domains) if all_domains else 'ALLGEMEIN'}")
        if all_domains:
            for d in all_domains:
                terms_count = len(self.vocab.get_domain_lookups([d]))
                source = []
                if d in confirmed_regex:
                    source.append("Regex")
                if d in llm_domains:
                    source.append("LLM")
                print(f"        • {d}: {terms_count} Fachbegriffe ({', '.join(source)})")

        context = VocabularyContext(
            detected_domains=all_domains,
            corrections={},
            unknown_terms=[],
            glossary={}
        )

        return transcript, context

    def _detect_domains_via_llm(self, transcript: str) -> List[str]:
        """
        Sendet 5 zufällige Chunks an das LLM zur Domain-Erkennung.
        Das LLM sieht die verfügbaren Domains und entscheidet welche passen.
        """
        # Chunks erstellen
        chunks = self._split_into_chunks(transcript)
        print(f"      LLM-Sampling: {len(chunks)} Chunks verfügbar")

        # 5 zufällige Chunks auswählen (oder weniger wenn nicht genug)
        sample_count = min(5, len(chunks))
        sampled_chunks = random.sample(chunks, sample_count)
        print(f"      LLM-Sampling: {sample_count} Chunks ausgewählt")

        # Verfügbare Domains als Liste für den Prompt
        available_domains = list(self.vocab.lookups.keys())
        domain_descriptions = []
        for tool_name, tool_data in self.vocab.domain_keywords.items():
            domain_upper = tool_name.upper() if tool_name != tool_name.upper() else tool_name
            if domain_upper in available_domains:
                domain_descriptions.append(f"- {domain_upper}: {', '.join(tool_data[:5])}")

        domain_list_str = "\n".join(domain_descriptions)

        # 5 LLM-Calls mit je einem Chunk
        detected = []
        for i, chunk in enumerate(sampled_chunks):
            # Kürze Chunk auf ~2000 chars für schnelle Verarbeitung
            chunk_text = chunk[:2000]

            prompt = f"""Analysiere diesen Meeting-Transkript-Ausschnitt und bestimme welche Fachdomains vorkommen.

VERFÜGBARE DOMAINS:
{domain_list_str}

TRANSKRIPT-AUSSCHNITT:
---
{chunk_text}
---

Welche Domains aus der Liste passen zu diesem Text?
Antworte NUR mit den Domain-Namen, komma-separiert. Wenn keine passt: "KEINE"

Domains:"""

            print(f"        [{i+1}/{sample_count}] LLM Domain-Check...", end=" ")
            response = self.llm.generate(prompt, model=LLM_MODEL_SMALL, timeout=60, num_ctx=4096)

            if response:
                # Parse Domains aus Antwort
                chunk_domains = self._parse_domain_response(response, available_domains)
                if chunk_domains:
                    detected.extend(chunk_domains)
                    print(f"-> {', '.join(chunk_domains)}")
                else:
                    print(f"-> keine erkannt")
            else:
                print(f"-> LLM-Fehler")

        # Deduplizieren und nach Häufigkeit filtern
        from collections import Counter
        domain_counts = Counter(detected)

        # Speichere alle LLM-Treffer (vor Schwelle) für Regex-Validierung
        self._last_llm_raw_domains = set(domain_counts.keys())

        # Schwelle: Domain muss in mindestens 2 von 5 Chunks erkannt werden
        # Bei weniger als 5 Chunks: mindestens 40% der Samples
        min_hits = max(2, int(sample_count * 0.4))
        result = [domain for domain, count in domain_counts.most_common() if count >= min_hits]

        if domain_counts:
            print(f"      LLM-Rohdaten: {dict(domain_counts)}")
            print(f"      Schwelle: >= {min_hits}/{sample_count} Chunks")
            dropped = [f"{d}({c})" for d, c in domain_counts.items() if c < min_hits]
            if dropped:
                print(f"      Verworfen (zu selten): {', '.join(dropped)}")

        return result

    def _parse_domain_response(self, response: str, available_domains: List[str]) -> List[str]:
        """Parst LLM-Antwort und extrahiert gültige Domain-Namen."""
        response_upper = response.upper().strip()

        if "KEINE" in response_upper:
            return []

        found = []
        for domain in available_domains:
            if domain.upper() in response_upper:
                found.append(domain)

        return found

    def _split_into_chunks(self, text: str) -> List[str]:
        """Teilt Text in ~8K-Token-Chunks auf."""
        chunk_size_chars = int(AUDITOR_CHUNK_SIZE * CHARS_PER_TOKEN)
        chunks = []

        if len(text) <= chunk_size_chars:
            return [text]

        # Teile an Sprecherwechseln oder Satzenden
        start = 0
        while start < len(text):
            end = min(start + chunk_size_chars, len(text))

            if end < len(text):
                # Finde bessere Trennstelle
                end = self._find_break_point(text, start, end)

            chunks.append(text[start:end])
            start = end

        return chunks

    def _find_break_point(self, text: str, start: int, target: int) -> int:
        """Findet gute Trennstelle (Sprecherwechsel oder Satzende)."""
        search_start = max(start, target - 500)
        search_end = min(len(text), target + 200)
        search_text = text[search_start:search_end]

        # Sprecherwechsel bevorzugen
        speaker_pattern = r'\n\s*(SPEAKER_\d+|Speaker_\d+|[A-Z][a-zA-ZäöüÄÖÜ]+):'
        matches = list(re.finditer(speaker_pattern, search_text))

        if matches:
            for m in matches:
                pos = search_start + m.start()
                if target - 300 <= pos <= target + 100:
                    return pos

        # Satzende
        for end_marker in ['. ', '.\n', '? ', '!\n']:
            idx = text.rfind(end_marker, target - 300, target + 100)
            if idx != -1:
                return idx + len(end_marker)

        return target

    def _correct_chunk(self, chunk: str, vocab_section: str,
                       chunk_index: int) -> Tuple[str, Dict[str, str], List[str]]:
        """Korrigiert einen Chunk mit LLM-Unterstützung."""

        prompt = f"""Du bist ein Terminologie-Experte für VIVAVIS/SGOP Meeting-Transkripte.

BEKANNTE STT-FEHLER UND KORREKTUREN:
{vocab_section}

TRANSKRIPT-AUSSCHNITT:
---
{chunk}
---

AUFGABE:
1. Finde ALLE falsch transkribierten Fachbegriffe
2. Korrigiere sie basierend auf den bekannten Fehlern ODER deinem Fachwissen
3. Achte besonders auf:
   - Produktnamen (SGOP, HIGH-LEIT, SmartDisplay, etc.)
   - Technische Begriffe (Kubernetes, Qdrant, etc.)
   - Firmennamen (VIVAVIS, Landis+Gyr, etc.)
   - Abkürzungen (DSO, TSO, MDM, etc.)

WICHTIG: Behalte die Struktur (Sprecher, Zeilen) EXAKT bei!

Gib das KORRIGIERTE Transkript zurück, gefolgt von:
---CORRECTIONS---
[Liste der Korrekturen als JSON: {{"original": "korrigiert", ...}}]
---UNKNOWN---
[Liste unbekannter Fachbegriffe die falsch sein könnten]

Korrigiertes Transkript:"""

        # Versuche mit großem Modell, Fallback auf kleineres
        response = self.llm.generate(
            prompt,
            model=LLM_MODEL_LARGE,
            timeout=300,
            num_ctx=4096  # Reduziert von 16384 - verhindert 524 Timeout
        )

        # Fallback auf kleineres Modell bei Fehler
        if not response:
            print(f"        [FALLBACK] Versuche mit {LLM_MODEL_SMALL}...")
            response = self.llm.generate(
                prompt,
                model=LLM_MODEL_SMALL,
                timeout=180,
                num_ctx=4096  # Reduziert von 8192
            )

        # Parse Antwort
        corrected_text = chunk  # Fallback
        corrections = {}
        unknown = []

        if response:
            parts = response.split("---CORRECTIONS---")
            if len(parts) >= 1:
                corrected_text = parts[0].strip()

            if len(parts) >= 2:
                remaining = parts[1]
                corr_parts = remaining.split("---UNKNOWN---")

                # Korrekturen parsen
                try:
                    json_match = re.search(r'\{[^}]+\}', corr_parts[0])
                    if json_match:
                        corrections = json.loads(json_match.group())
                except:
                    pass

                # Unbekannte Terms parsen
                if len(corr_parts) >= 2:
                    unknown_text = corr_parts[1].strip()
                    unknown = [t.strip() for t in unknown_text.split('\n') if t.strip() and t.strip() != '-']

        return corrected_text, corrections, unknown

    def _create_glossary(self, corrections: Dict[str, str]) -> Dict[str, str]:
        """Erstellt Glossar aus Korrekturen."""
        glossary = {}
        for original, corrected in corrections.items():
            if corrected not in glossary:
                glossary[corrected] = f"Korrigiert von: {original}"
        return glossary

# ============================================================================
# AGENT 2: SLICER AGENT
# ============================================================================

class SlicerAgent:
    """
    Token-Manager für optimales Chunking.
    Erstellt Chunks mit ~1500 Tokens und 50 Token Overlap.
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.chunk_size_chars = int(SLICER_CHUNK_TOKENS * CHARS_PER_TOKEN)
        self.overlap_chars = int(SLICER_OVERLAP_TOKENS * CHARS_PER_TOKEN)

    def process(self, transcript: str, meeting_id: str) -> List[Tuple[str, str, Tuple[int, int]]]:
        """
        Teilt Transkript in optimale Chunks.
        Rückgabe: [(chunk_text, chunk_id, (start, end)), ...]
        """
        print("\n[SLICER] Erstelle Token-basierte Chunks...")
        print(f"      Config: {self.chunk_size_chars} chars/chunk, {self.overlap_chars} overlap")

        chunks = []
        text_length = len(transcript)

        if text_length <= self.chunk_size_chars:
            chunk_id = f"{meeting_id}_chunk_000"
            print(f"      1 Chunk (gesamtes Transkript)")
            return [(transcript, chunk_id, (0, text_length))]

        start = 0
        chunk_index = 0

        while start < text_length:
            end = min(start + self.chunk_size_chars, text_length)

            # Finde semantische Trennstelle
            if end < text_length:
                end = self._find_semantic_break(transcript, start, end)

            chunk_text = transcript[start:end]
            chunk_id = f"{meeting_id}_chunk_{chunk_index:03d}"

            chunks.append((chunk_text, chunk_id, (start, end)))

            # DEBUG: Zeige Chunk-Info
            preview = chunk_text[:80].replace('\n', ' ')
            print(f"        [{chunk_id}] chars {start}-{end} | \"{preview}...\"")

            # Nächster Start mit Overlap
            start = end - self.overlap_chars
            chunk_index += 1

            # Vermeidung von Mini-Chunks am Ende
            if start >= text_length - 500:
                break

        print(f"      {len(chunks)} Chunks erstellt (~{SLICER_CHUNK_TOKENS} Tokens, {SLICER_OVERLAP_TOKENS} Overlap)")

        return chunks

    def _find_semantic_break(self, text: str, start: int, target: int) -> int:
        """Findet semantische Trennstelle."""
        search_start = max(start, target - 300)
        search_end = min(len(text), target + 150)

        # Sprecherwechsel
        pattern = r'\n\s*(SPEAKER_\d+|Speaker_\d+|[A-Z][a-zA-ZäöüÄÖÜ]+):'
        search_text = text[search_start:search_end]
        matches = list(re.finditer(pattern, search_text))

        if matches:
            for m in matches:
                pos = search_start + m.start()
                if target - 200 <= pos <= target + 100:
                    return pos

        # Satzende
        for end_marker in ['. ', '.\n', '? ', '!\n', '.\n\n']:
            idx = text.rfind(end_marker, target - 200, target + 100)
            if idx != -1:
                return idx + len(end_marker)

        return target

# ============================================================================
# AGENT 3: EMBEDDER AGENT
# ============================================================================

class EmbedderAgent:
    """
    Speichert Chunks in Qdrant für spätere RAG-Abfragen.
    """

    def __init__(self, qdrant: QdrantEmbeddingClient, verbose: bool = True):
        self.qdrant = qdrant
        self.verbose = verbose

    def process(self, chunks: List[Tuple[str, str, Tuple[int, int]]],
                meeting_id: str) -> None:
        """Speichert alle Chunks in Qdrant."""
        print("\n[EMBEDDER] Speichere Chunks in Qdrant...")
        print(f"      Meeting-ID: {meeting_id}")

        for i, (chunk_text, chunk_id, (start, end)) in enumerate(chunks):
            print(f"        [{i+1}/{len(chunks)}] {chunk_id} -> Qdrant...", end=" ")
            # Embedding-Text: Erste 500 Zeichen als Vorschau
            preview = chunk_text[:500].replace('\n', ' ')

            payload = {
                "chunk_id": chunk_id,
                "meeting_id": meeting_id,
                "char_start": start,
                "char_end": end,
                "text": chunk_text,
                "type": "meeting_chunk_raw"
            }

            try:
                self.qdrant.upsert(chunk_id, chunk_text, payload)
                print("OK")
            except Exception as e:
                print(f"FEHLER: {e}")

        print(f"      {len(chunks)} Chunks in Qdrant gespeichert")

# ============================================================================
# AGENT 4: CHRONICLER AGENT
# ============================================================================

class ChroniclerAgent:
    """
    Iterativer Extraktor mit State-Management.
    Verarbeitet Chunks sequentiell und übergibt Kontext.
    Nutzt domain-spezifisches Vocabulary für bessere Erkennung.
    """

    def __init__(self, llm: LLMClient, vocab_loader: VocabularyLoader, verbose: bool = True):
        self.llm = llm
        self.vocab = vocab_loader
        self.verbose = verbose

    def process(self, chunks: List[Tuple[str, str, Tuple[int, int]]],
                speaker_mapping: Dict[str, Dict] = None,
                detected_domains: List[str] = None) -> List[ExtractionResult]:
        """
        Extrahiert Informationen iterativ mit State.
        Jeder Chunk bekommt den Kontext der vorherigen Chunks.

        Args:
            chunks: Liste von (text, chunk_id, char_range)
            speaker_mapping: Mapping von SPEAKER_XX zu Namen/Rollen
            detected_domains: Erkannte Domains vom AUDITOR (für Vocabulary)
        """
        print("\n[CHRONICLER] Starte iterative Extraktion...")

        self.speaker_mapping = speaker_mapping or {}
        self.detected_domains = detected_domains or []

        # Vocabulary-Kontext für erkannte Domains aufbauen
        self.vocab_context = self._build_vocabulary_context()

        results = []
        state = ChunkState(chunk_index=0)

        for i, (chunk_text, chunk_id, char_range) in enumerate(chunks):
            print(f"\n      ┌─ Chunk {i+1}/{len(chunks)} ({chunk_id}) ─────────────────────")
            print(f"      │ Char-Range: {char_range[0]}-{char_range[1]} ({len(chunk_text)} chars)")
            print(f"      │ Preview: \"{chunk_text[:100].replace(chr(10), ' ')}...\"")

            # State-Kontext fuer Prompt
            state_context = self._build_state_context(state)
            print(f"      │ State-Context: {len(state_context)} chars")
            print(f"      │ Rolling-Summary bisher: {len(state.rolling_summary)} chars")

            # Extraktion mit Speaker-Mapping
            result = self._extract_from_chunk(chunk_text, chunk_id, i, state_context)
            results.append(result)

            # State aktualisieren
            state = self._update_state(state, result)

            print(f"      │ Extrahiert: {len(result.decisions)} Entsch., {len(result.action_items)} Actions, {len(result.persons)} Personen")
            if result.decisions:
                for d in result.decisions:
                    print(f"      │   -> ENTSCHEIDUNG: {d.get('decision', '')[:60]}...")
            if result.action_items:
                for a in result.action_items:
                    print(f"      │   -> ACTION: {a.get('person', '?')}: {a.get('task', '')[:50]}...")
            if result.summary:
                print(f"      │ Summary-Addition: \"{result.summary[:80]}...\"")
            print(f"      └───────────────────────────────────────────────────")

        print(f"      -> Total: {sum(len(r.decisions) for r in results)} Entscheidungen")

        # Speichere finale Rolling Summary für ARCHITECT
        self.final_rolling_summary = state.rolling_summary
        print(f"      -> Rolling Summary: {len(state.rolling_summary)} Zeichen")

        return results

    def _build_state_context(self, state: ChunkState) -> str:
        """Baut State-Kontext für LLM-Prompt."""
        if state.chunk_index == 0:
            return "Dies ist der ERSTE Chunk. Kein vorheriger Kontext.\nROLLING_SUMMARY: (noch leer - du startest die Summary)"

        context_parts = []

        # WICHTIG: Rolling Summary zuerst!
        if state.rolling_summary:
            context_parts.append(f"ROLLING_SUMMARY_BISHER:\n{state.rolling_summary}")
            context_parts.append("---")

        if state.previous_topics:
            context_parts.append(f"BISHERIGE THEMEN: {', '.join(state.previous_topics[-5:])}")

        if state.open_threads:
            context_parts.append(f"OFFENE PUNKTE: {', '.join(state.open_threads[-3:])}")

        if state.mentioned_persons:
            context_parts.append(f"ERWÄHNTE PERSONEN: {', '.join(state.mentioned_persons[-5:])}")

        if state.pending_actions:
            actions = [f"{a.get('person', '?')}: {a.get('task', '?')}" for a in state.pending_actions[-3:]]
            context_parts.append(f"OFFENE AUFGABEN: {'; '.join(actions)}")

        return "\n".join(context_parts) if context_parts else "Vorheriger Kontext minimal."

    def _build_vocabulary_context(self) -> str:
        """
        Baut domain-spezifisches Vocabulary für den CHRONICLER-Prompt.
        NUR die relevanten Terms basierend auf erkannten Domains.
        """
        if not self.detected_domains:
            return ""

        # Hole nur die Terms für erkannte Domains
        domain_terms = self.vocab.get_domain_lookups(self.detected_domains)

        if not domain_terms:
            return ""

        # Gruppiere nach korrigiertem Term (um Duplikate zu vermeiden)
        corrections = {}
        for wrong, correct in domain_terms.items():
            if correct not in corrections:
                corrections[correct] = []
            corrections[correct].append(wrong)

        # Baue übersichtliche Liste (max 30 Terms um Context nicht zu blowen)
        lines = [
            "=== FACHVOKABULAR (STT-Korrektur) ===",
            "Dies ist ein KI-generiertes Transkript. Es kann falsch transkribierte Woerter enthalten.",
            "Falls etwas wenig Sinn ergibt, nutze dieses domain-spezifische Vokabular:",
            ""
        ]

        count = 0
        for correct_term, wrong_variants in sorted(corrections.items()):
            if count >= 30:  # Limit um Context klein zu halten
                lines.append(f"... und {len(corrections) - 30} weitere Fachbegriffe")
                break
            # Zeige nur 2 Varianten pro Term
            variants = wrong_variants[:2]
            lines.append(f"  {correct_term} (falsch: {', '.join(variants)})")
            count += 1

        lines.append("")
        lines.append(f"Erkannte Domains: {', '.join(self.detected_domains)}")
        lines.append("=" * 40)

        return "\n".join(lines)

    def _build_speaker_context(self) -> str:
        """Baut Speaker-Mapping-Kontext fuer Prompt."""
        if not self.speaker_mapping:
            return "KEIN SPEAKER-MAPPING VORHANDEN - verwende SPEAKER_XX als Namen."

        lines = ["SPEAKER-MAPPING (verwende diese Namen!):"]
        for speaker_id, info in self.speaker_mapping.items():
            name = info.get("name", speaker_id)
            role = info.get("role", "unbekannt")
            lines.append(f"  - {speaker_id} = {name} ({role})")

        lines.append("")
        lines.append("WICHTIG: Ersetze SPEAKER_XX durch die echten Namen aus diesem Mapping!")
        return "\n".join(lines)

    def _extract_from_chunk(self, text: str, chunk_id: str,
                            chunk_index: int, state_context: str) -> ExtractionResult:
        """Extrahiert Informationen aus einem Chunk."""

        speaker_context = self._build_speaker_context()

        prompt = f"""Analysiere diesen Meeting-Transkript-Ausschnitt GRUENDLICH.

WICHTIG - SPRACHE: Antworte IMMER auf DEUTSCH! Das Transkript ist auf Deutsch,
das Protokoll muss auf Deutsch sein. KEINE englischen Texte!

{self.vocab_context}

{speaker_context}

KONTEXT AUS VORHERIGEN CHUNKS:
{state_context}

AKTUELLER TRANSKRIPT-AUSSCHNITT:
---
{text}
---

EXTRAHIERE alle relevanten Informationen. Sei PRAEZISE und VOLLSTAENDIG.
Nutze das Fachvokabular oben um falsch transkribierte Begriffe zu korrigieren!

=== ROLLING SUMMARY SYSTEM ===
Oben siehst du "ROLLING_SUMMARY_BISHER" - das ist die akkumulierte Zusammenfassung ALLER vorherigen Chunks.
Deine Aufgabe bei "summary_addition":
- Schreibe NUR die NEUEN Erkenntnisse aus DIESEM Chunk
- KEINE Wiederholung von Informationen die bereits in ROLLING_SUMMARY_BISHER stehen!
- 1-2 praegnante Saetze mit dem was NEU ist
- Falls dieser Chunk nur Wiederholungen enthaelt: "Keine neuen Informationen."

KRITISCHE REGELN:
1. SPEAKER_XX IMMER durch echte Namen aus dem Mapping ersetzen!
2. NUR Namen verwenden die:
   a) Im Speaker-Mapping stehen (sprechende Teilnehmer), ODER
   b) EXPLIZIT im Text genannt werden (erwaehnte Personen)
3. NIEMALS Namen erfinden oder raten!
4. Wenn unklar wer spricht: SPEAKER_XX beibehalten
5. Rollen NUR angeben wenn im Mapping oder Text genannt
6. ALLE Texte auf DEUTSCH schreiben!

EXTRAKTIONS-REGELN:
- ENTSCHEIDUNGEN: Explizite Beschluesse ("wir machen", "einverstanden", "okay")
- ACTION ITEMS: Konkrete Aufgaben mit Verantwortlichen
- PERSONEN: Nur explizit genannte Namen (keine erfundenen Titel!)
- ZAHLEN: Betraege, Prozente, Zeitraeume - MIT KORREKTEM KONTEXT
- RISIKEN: Konkrete Gefahren und Probleme

KONTEXT-KLASSIFIZIERUNG (KRITISCH!):
Bei Zielen, Zahlen und Aussagen IMMER unterscheiden:

1. QUELLE - Woher stammt die Information?
   - INTERN: Eigenes Unternehmen/Team ("wir haben", "bei uns")
   - EXTERN: Andere Firma, Anekdote, Beispiel ("X hat erzaehlt", "bei denen", "die haben")
   - Phrasen wie "X erzaehlte von..." oder "dort machen sie..." = EXTERNE ANEKDOTE!
   - NICHT als interne Entscheidung/Ziel extrahieren!

2. ZEITBEZUG - Ist es Realitaet oder Wunsch?
   - IST: Aktueller Zustand ("wir sind bei", "momentan haben wir")
   - SOLL: Ziel/Vision ("wir muessen kommen", "wir wollen", "das Ziel ist")
   - VERGLEICH: "dort sind wir noch nicht, aber dort muessen wir kommen" = IST ungleich SOLL!

3. PREISE/KOSTEN - Wessen Preis?
   - Bei Preisangaben immer klarstellen: Markt-/Wettbewerberpreis ODER eigener Preis?
   - "wenn ich die Preise anschaue" = vermutlich Markt/Wettbewerber

Im JSON bei numbers und decisions das Feld "context" entsprechend praezisieren!

JSON Format:
{{
    "topics": ["Thema 1", "Thema 2"],
    "decisions": [
        {{"decision": "Beschluss-Text", "evidence": "Woertlicher Beleg aus Text", "type": "explizit/implizit", "by": "Name des Entscheiders", "source": "intern/extern/anekdote"}}
    ],
    "action_items": [
        {{"person": "Echter Name", "task": "Konkrete Aufgabe", "deadline": "wann/offen", "context": "Hintergrund"}}
    ],
    "persons": [
        {{"name": "Echter Name", "role": "Rolle falls bekannt, sonst 'unbekannt'", "context": "Was ueber Person gesagt wurde", "present": true/false}}
    ],
    "numbers": [
        {{"value": "400'000 CHF", "context": "Was genau diese Zahl bedeutet", "speaker": "Wer hat es gesagt", "category": "ist/soll/vergleich", "source": "intern/extern/markt"}}
    ],
    "external_references": [
        {{"what": "Beschreibung der externen Aussage", "source_person": "Wer hat es erzaehlt", "context": "Anekdote/Beispiel/Vergleich"}}
    ],
    "risks": ["Konkretes Risiko mit Erklaerung"],
    "open_threads": ["Offene Diskussion die weitergefuehrt wird"],
    "summary_addition": "NUR NEUE Erkenntnisse aus diesem Chunk (keine Wiederholung!)"
}}

NUR valides JSON:"""

        # DEBUG: Zeige Prompt-Laenge
        print(f"      │ Prompt-Länge: {len(prompt)} chars (~{len(prompt)//4} tokens)")

        response = self.llm.generate(prompt, model=LLM_MODEL_SMALL, timeout=120)

        # DEBUG: Zeige Response-Laenge
        print(f"      │ LLM-Response: {len(response)} chars")

        result = ExtractionResult(
            chunk_id=chunk_id,
            chunk_index=chunk_index,
            text=text
        )

        try:
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                data = json.loads(json_match.group())
                result.topics = data.get("topics", [])
                result.decisions = data.get("decisions", [])
                result.action_items = data.get("action_items", [])
                result.persons = data.get("persons", [])
                result.numbers = data.get("numbers", [])
                result.risks = data.get("risks", [])
                result.external_references = data.get("external_references", [])
                # Rolling Summary: Lese summary_addition (nur NEUES aus diesem Chunk)
                result.summary = data.get("summary_addition", data.get("summary", ""))
        except (json.JSONDecodeError, AttributeError) as e:
            print(f"        [WARN] JSON parse: {e}")

        return result

    def _update_state(self, state: ChunkState, result: ExtractionResult) -> ChunkState:
        """Aktualisiert State nach Chunk-Verarbeitung."""
        new_state = ChunkState(chunk_index=state.chunk_index + 1)

        # Topics akkumulieren (max 10)
        new_state.previous_topics = (state.previous_topics + result.topics)[-10:]

        # Personen akkumulieren
        new_persons = [p.get("name", "") for p in result.persons if p.get("name")]
        new_state.mentioned_persons = list(set(state.mentioned_persons + new_persons))[-10:]

        # Offene Actions
        new_state.pending_actions = state.pending_actions + result.action_items

        # Zahlen
        new_state.key_numbers = state.key_numbers + result.numbers

        # ROLLING SUMMARY: Akkumuliere nur NEUE Informationen
        if result.summary and result.summary.strip() and "keine neuen" not in result.summary.lower():
            if state.rolling_summary:
                new_state.rolling_summary = f"{state.rolling_summary} {result.summary.strip()}"
            else:
                new_state.rolling_summary = result.summary.strip()
        else:
            new_state.rolling_summary = state.rolling_summary

        return new_state

# ============================================================================
# AGENT 5: INSPECTOR AGENT
# ============================================================================

class InspectorAgent:
    """
    QA-Agent für Verifikation via RAG.
    Prüft extrahierte Fakten gegen Original-Text in Qdrant.
    """

    def __init__(self, llm: LLMClient, qdrant: QdrantEmbeddingClient, verbose: bool = True):
        self.llm = llm
        self.qdrant = qdrant
        self.verbose = verbose

    def process(self, extractions: List[ExtractionResult],
                meeting_id: str) -> List[ExtractionResult]:
        """
        Verifiziert extrahierte Informationen gegen Qdrant.
        """
        print("\n[INSPECTOR] Starte Verifikation...")

        # Sammle alle Entscheidungen und Action Items
        all_decisions = []
        all_actions = []
        skipped_external = 0

        for ext in extractions:
            for d in ext.decisions:
                d["source_chunk"] = ext.chunk_id
                # Filter: Externe Entscheidungen/Anekdoten überspringen
                source = d.get("source", "").lower()
                if source in ["extern", "anekdote", "external"]:
                    skipped_external += 1
                    print(f"      [SKIP] Externe Anekdote: \"{d.get('decision', '')[:40]}...\"")
                    continue
                all_decisions.append(d)
            for a in ext.action_items:
                a["source_chunk"] = ext.chunk_id
                all_actions.append(a)

        print(f"      Zu prüfen: {len(all_decisions)} Entscheidungen, {len(all_actions)} Actions")
        if skipped_external > 0:
            print(f"      Übersprungen: {skipped_external} externe Anekdoten/Vergleiche")

        # Verifiziere Entscheidungen
        print(f"\n      ┌─ Verifiziere Entscheidungen ─────────────────────")
        verified_decisions = []
        for i, decision in enumerate(all_decisions):
            print(f"      │ [{i+1}/{len(all_decisions)}] \"{decision.get('decision', '')[:50]}...\"")
            verified, notes = self._verify_decision(decision, meeting_id)
            if verified:
                decision["verified"] = True
                decision["verification_notes"] = notes
                verified_decisions.append(decision)
                print(f"      │   -> ✓ VERIFIZIERT: {notes}")
            else:
                print(f"      │   -> ✗ NICHT VERIFIZIERT: {notes}")

        # Verifiziere Action Items
        print(f"      └───────────────────────────────────────────────────")
        print(f"\n      ┌─ Verifiziere Action Items ─────────────────────")
        verified_actions = []
        for i, action in enumerate(all_actions):
            print(f"      │ [{i+1}/{len(all_actions)}] {action.get('person', '?')}: \"{action.get('task', '')[:40]}...\"")
            verified, notes = self._verify_action(action, meeting_id)
            if verified:
                action["verified"] = True
                action["verification_notes"] = notes
                verified_actions.append(action)
                print(f"      │   -> ✓ VERIFIZIERT: {notes}")
            else:
                print(f"      │   -> ✗ NICHT VERIFIZIERT: {notes}")

        print(f"      └───────────────────────────────────────────────────")
        print(f"\n      ERGEBNIS: {len(verified_decisions)}/{len(all_decisions)} Entscheidungen verifiziert")
        print(f"      ERGEBNIS: {len(verified_actions)}/{len(all_actions)} Actions verifiziert")

        # Update Extractions mit Verifikations-Status
        for ext in extractions:
            ext.verified = True
            ext.decisions = [d for d in verified_decisions if d.get("source_chunk") == ext.chunk_id]
            ext.action_items = [a for a in verified_actions if a.get("source_chunk") == ext.chunk_id]

        return extractions

    def _verify_decision(self, decision: Dict, meeting_id: str) -> Tuple[bool, List[str]]:
        """Verifiziert eine Entscheidung gegen Qdrant."""
        query = decision.get("decision", "") + " " + decision.get("evidence", "")

        # Direkt in Qdrant filtern statt post-filter
        qdrant_filter = {
            "must": [
                {"key": "meeting_id", "match": {"value": meeting_id}}
            ]
        }
        results = self.qdrant.search(query, limit=3, filter_dict=qdrant_filter)

        # DEBUG: Zeige Qdrant-Ergebnisse
        print(f"      │      Query: \"{query[:60]}...\"")
        print(f"      │      Qdrant: {len(results)} Treffer", end="")
        if results:
            scores = [f"{r.get('score', 0):.3f}" for r in results]
            print(f" (Scores: {', '.join(scores)})")
        else:
            print("")

        if not results:
            return False, ["Keine relevanten Chunks gefunden"]

        # Prüfe ob Evidence im Text vorkommt
        evidence = decision.get("evidence", "").lower()
        notes = []

        for r in results:
            text = r.get("payload", {}).get("text", "").lower()
            score = r.get("score", 0)

            # qwen3-embedding gibt Scores im Bereich 0.25-0.55 aus!
            if evidence and evidence[:20] in text:
                notes.append(f"Evidence gefunden (Score: {score:.2f})")
                return True, notes
            elif score > 0.25:  # Angepasst für qwen3-embedding (vorher: 0.7)
                notes.append(f"Semantische Ähnlichkeit (Score: {score:.2f})")
                return True, notes

        return False, ["Evidence nicht gefunden"]

    def _verify_action(self, action: Dict, meeting_id: str) -> Tuple[bool, List[str]]:
        """Verifiziert ein Action Item gegen Qdrant."""
        person = action.get("person", "")
        task = action.get("task", "")
        query = f"{person} {task}"

        # Direkt in Qdrant filtern statt post-filter
        qdrant_filter = {
            "must": [
                {"key": "meeting_id", "match": {"value": meeting_id}}
            ]
        }
        results = self.qdrant.search(query, limit=3, filter_dict=qdrant_filter)

        # DEBUG: Zeige Qdrant-Ergebnisse
        print(f"      │      Query: \"{query[:60]}...\"")
        print(f"      │      Qdrant: {len(results)} Treffer", end="")
        if results:
            scores = [f"{r.get('score', 0):.3f}" for r in results]
            print(f" (Scores: {', '.join(scores)})")
        else:
            print("")

        if not results:
            return False, ["Keine relevanten Chunks gefunden"]

        # Prüfe ob Person und Aufgabe im Text vorkommen
        notes = []
        for r in results:
            text = r.get("payload", {}).get("text", "").lower()
            score = r.get("score", 0)

            # qwen3-embedding gibt Scores im Bereich 0.25-0.55 aus!
            if person.lower() in text and any(word in text for word in task.lower().split()[:3]):
                notes.append(f"Person und Aufgabe gefunden (Score: {score:.2f})")
                return True, notes
            elif score > 0.25:  # Angepasst für qwen3-embedding (vorher: 0.65)
                notes.append(f"Semantische Ähnlichkeit (Score: {score:.2f})")
                return True, notes

        return False, ["Person/Aufgabe nicht verifiziert"]

# ============================================================================
# AGENT 6: ARCHITECT AGENT
# ============================================================================

class ArchitectAgent:
    """
    Protokoll-Designer für finale Formatierung.
    """

    def __init__(self, llm: LLMClient, verbose: bool = True):
        self.llm = llm
        self.verbose = verbose

    def process(self, extractions: List[ExtractionResult],
                vocab_context: VocabularyContext,
                speaker_mapping: Dict[str, Dict],
                meeting_id: str, title: str, date: str,
                participants: List[str],
                rolling_summary: str = "") -> MeetingProtocol:
        """Erstellt finales Meeting-Protokoll mit Speaker-Mapping und Rolling Summary."""
        print("\n[ARCHITECT] Generiere Protokoll...")
        print(f"      Input: {len(extractions)} Chunk-Extraktionen")
        print(f"      Rolling Summary: {len(rolling_summary)} chars")

        self.speaker_mapping = speaker_mapping or {}

        # 1. Executive Summary (nutze Rolling Summary wenn vorhanden!)
        print("      -> Executive Summary (LLM-Call)...")
        executive_summary = self._generate_summary(extractions, rolling_summary)
        print(f"         Ergebnis: {len(executive_summary)} chars")

        # 2. Agenda aus Topics
        agenda = self._build_agenda(extractions)
        print(f"      -> {len(agenda)} Agenda-Punkte")

        # 3. Diskussionen strukturieren
        discussions = self._structure_discussions(extractions, agenda)

        # 4. Alle Entscheidungen sammeln
        all_decisions = []
        for ext in extractions:
            all_decisions.extend(ext.decisions)

        # Deduplizieren
        decisions = self._deduplicate_decisions(all_decisions)
        print(f"      -> {len(all_decisions)} raw -> {len(decisions)} unique Entscheidungen")
        for d in decisions:
            print(f"         • {d.get('decision', '')[:60]}...")

        # 5. Alle Action Items sammeln
        all_actions = []
        for ext in extractions:
            all_actions.extend(ext.action_items)

        actions = self._deduplicate_actions(all_actions)
        print(f"      -> {len(all_actions)} raw -> {len(actions)} unique Action Items")
        for a in actions:
            print(f"         • {a.get('person', '?')}: {a.get('task', '')[:50]}...")

        # 6. Personen
        all_persons = []
        for ext in extractions:
            all_persons.extend(ext.persons)
        persons = self._deduplicate_persons(all_persons)

        # 7. Zahlen
        all_numbers = []
        for ext in extractions:
            all_numbers.extend(ext.numbers)

        # 8. Risiken
        all_risks = []
        for ext in extractions:
            all_risks.extend(ext.risks)
        risks = list(set(all_risks))

        # 9. Nächste Schritte
        next_steps = [f"{a.get('person', 'N/A')}: {a.get('task', 'N/A')}" for a in actions[:7]]

        # 10. Metadata
        metadata = {
            "chunks_processed": len(extractions),
            "vocabulary_corrections": len(vocab_context.corrections),
            "detected_domains": vocab_context.detected_domains,
            "created_at": datetime.now().isoformat(),
            "pipeline": "ZF-Flow (Multi-Agent)"
        }

        return MeetingProtocol(
            meeting_id=meeting_id,
            title=title,
            date=date,
            participants=participants,
            executive_summary=executive_summary,
            agenda=agenda,
            discussions=discussions,
            decisions=decisions,
            action_items=actions,
            persons=persons,
            numbers=all_numbers,
            risks=risks,
            next_steps=next_steps,
            metadata=metadata
        )

    def _generate_summary(self, extractions: List[ExtractionResult],
                          rolling_summary: str = "") -> str:
        """
        Generiert Executive Summary.
        NUTZT ROLLING SUMMARY wenn vorhanden (iterativ aufgebaut, keine Duplikate!)
        """
        decisions = [d.get("decision", "") for ext in extractions for d in ext.decisions]
        risks = [r for ext in extractions for r in ext.risks]

        # Nutze Rolling Summary wenn vorhanden (bereits dedupliziert!)
        if rolling_summary and len(rolling_summary) > 100:
            summary_source = f"ROLLING SUMMARY (iterativ aufgebaut, ohne Wiederholungen):\n{rolling_summary}"
        else:
            # Fallback: Alte Methode
            summaries = [ext.summary for ext in extractions if ext.summary]
            summary_source = f"CHUNK-ZUSAMMENFASSUNGEN:\n{chr(10).join(summaries[:8])}"

        prompt = f"""Erstelle eine EXECUTIVE SUMMARY (4-6 Sätze) für dieses Meeting.

WICHTIG: Antworte AUSSCHLIESSLICH auf DEUTSCH! Kein Englisch!

{summary_source}

GETROFFENE ENTSCHEIDUNGEN:
{json.dumps(decisions[:6], ensure_ascii=False)}

IDENTIFIZIERTE RISIKEN:
{json.dumps(risks[:5], ensure_ascii=False)}

ANFORDERUNGEN:
- Fasse die WICHTIGSTEN Erkenntnisse zusammen
- Nenne konkrete Namen, Zahlen, Entscheidungen
- Schreibe prägnant und informativ
- Keine Floskeln, nur Substanz
- KEINE Wiederholungen - jeder Fakt nur EINMAL nennen!
- SPRACHE: NUR DEUTSCH! Keine englischen Sätze oder Begriffe!

Antworte NUR mit der deutschen Zusammenfassung:"""

        return self.llm.generate(prompt, model=LLM_MODEL_SMALL, timeout=90).strip()

    def _build_agenda(self, extractions: List[ExtractionResult]) -> List[str]:
        """Baut Agenda aus extrahierten Topics."""
        all_topics = []
        for ext in extractions:
            all_topics.extend(ext.topics)

        # Deduplizieren
        seen = set()
        agenda = []
        for topic in all_topics:
            topic_lower = topic.lower()
            if not any(t in topic_lower or topic_lower in t for t in seen):
                seen.add(topic_lower)
                agenda.append(f"{len(agenda)+1}. {topic}")

        return agenda[:12]

    def _structure_discussions(self, extractions: List[ExtractionResult],
                               agenda: List[str]) -> List[Dict]:
        """
        Strukturiert Diskussionen nach Agenda-Punkten.
        WICHTIG: Jede Summary wird nur EINMAL verwendet (keine Wiederholungen!)
        """
        discussions = []
        used_summaries = set()  # Track bereits verwendete Summaries

        # Stoppwörter die beim Matching ignoriert werden
        STOPWORDS = {"und", "oder", "der", "die", "das", "in", "zu", "auf", "mit", "von", "für", "bei", "vs", "vs.", "als"}

        for agenda_item in agenda:
            # Extrahiere signifikante Wörter aus Agenda-Item (ohne Nummer und Stoppwörter)
            agenda_clean = agenda_item.split(". ", 1)[-1].lower()  # Entferne "1. ", "2. " etc.
            # Entferne auch Sonderzeichen für besseres Matching
            agenda_clean = re.sub(r'[‑\-+/]', ' ', agenda_clean)
            agenda_words = {w for w in agenda_clean.split() if len(w) > 3 and w not in STOPWORDS}

            # Finde relevante Chunks - GELOCKERTS Matching
            relevant_summaries = []
            for ext in extractions:
                if ext.summary in used_summaries:
                    continue  # Bereits verwendet!

                # Prüfe ob Topics zum Agenda-Item passen
                for topic in ext.topics:
                    topic_clean = re.sub(r'[‑\-+/]', ' ', topic.lower())
                    topic_words = {w for w in topic_clean.split() if len(w) > 3 and w not in STOPWORDS}

                    # GELOCKERT: 1+ gemeinsame Wörter ODER Substring-Match
                    common_words = agenda_words & topic_words
                    is_substring = any(t in agenda_clean for t in topic_words if len(t) > 4)
                    reverse_substring = any(a in topic_clean for a in agenda_words if len(a) > 4)

                    if len(common_words) >= 1 or is_substring or reverse_substring:
                        if ext.summary and ext.summary.strip():
                            relevant_summaries.append(ext.summary)
                            used_summaries.add(ext.summary)
                        break

            # Fallback: Suche in allen Summaries nach Keyword-Match
            if not relevant_summaries:
                for ext in extractions:
                    if ext.summary in used_summaries or not ext.summary:
                        continue
                    summary_lower = ext.summary.lower()
                    # Prüfe ob Agenda-Keywords in Summary vorkommen
                    if any(w in summary_lower for w in agenda_words if len(w) > 4):
                        relevant_summaries.append(ext.summary)
                        used_summaries.add(ext.summary)
                        if len(relevant_summaries) >= 2:
                            break

            if relevant_summaries:
                discussion_points = relevant_summaries[:2]  # Max 2 pro Agenda-Punkt
            else:
                discussion_points = ["Zu diesem Punkt wurden keine spezifischen Details im Transkript gefunden."]

            discussions.append({
                "agenda_item": agenda_item,
                "discussion_points": discussion_points,
                "sources": [ext.chunk_id for ext in extractions if ext.summary in relevant_summaries]
            })

        return discussions

    def _deduplicate_decisions(self, decisions: List[Dict]) -> List[Dict]:
        """Entfernt Duplikate bei Entscheidungen."""
        seen = set()
        unique = []
        for d in decisions:
            key = d.get("decision", "")[:50].lower()
            if key and key not in seen:
                seen.add(key)
                unique.append(d)
        return unique

    def _deduplicate_actions(self, actions: List[Dict]) -> List[Dict]:
        """Entfernt Duplikate bei Action Items."""
        seen = set()
        unique = []
        for a in actions:
            key = f"{a.get('person', '')}:{a.get('task', '')[:30]}".lower()
            if key not in seen:
                seen.add(key)
                unique.append(a)
        return unique

    def _deduplicate_persons(self, persons: List[Dict]) -> List[Dict]:
        """Entfernt Duplikate bei Personen."""
        seen = {}
        for p in persons:
            name = p.get("name", "")
            if name and name not in seen:
                seen[name] = p
            elif name and name in seen:
                # Merge contexts
                existing = seen[name]
                existing["context"] = f"{existing.get('context', '')} | {p.get('context', '')}"
        return list(seen.values())

# ============================================================================
# AGENT 7: POLISHER AGENT
# ============================================================================

class PolisherAgent:
    """
    Final Polisher - Überarbeitet das Draft-Protokoll basierend auf
    den Original-Chunks und generiert das finale Protokoll.
    """

    def __init__(self, llm: LLMClient, qdrant: QdrantEmbeddingClient, verbose: bool = True):
        self.llm = llm
        self.qdrant = qdrant
        self.verbose = verbose

    def process(self, draft_protocol: MeetingProtocol,
                extractions: List[ExtractionResult],
                rolling_summary: str,
                meeting_id: str) -> MeetingProtocol:
        """
        Überarbeitet das Draft-Protokoll.
        Für jeden Diskussionspunkt mit "keine Details gefunden" wird
        via RAG nach relevantem Content gesucht.
        """
        print("\n[POLISHER] Überarbeite Draft-Protokoll...")
        print(f"      Input: {len(draft_protocol.discussions)} Diskussionspunkte")

        # Sammle alle Chunk-Texte
        all_chunks = [(ext.chunk_id, ext.text) for ext in extractions]
        print(f"      Chunks verfügbar: {len(all_chunks)}")

        # Überarbeite Diskussionen
        polished_discussions = []
        improvements_made = 0

        for i, disc in enumerate(draft_protocol.discussions):
            agenda_item = disc.get("agenda_item", "")
            points = disc.get("discussion_points", [])

            # Prüfe ob Verbesserung nötig
            needs_improvement = any(
                "keine spezifischen details" in p.lower() or
                "keine diskussion" in p.lower() or
                len(p) < 50
                for p in points
            )

            if needs_improvement:
                print(f"      [{i+1}] {agenda_item[:40]}... -> LLM-Verbesserung")
                improved_points = self._improve_discussion(agenda_item, all_chunks, rolling_summary, meeting_id)
                if improved_points:
                    points = improved_points
                    improvements_made += 1

            polished_discussions.append({
                "agenda_item": agenda_item,
                "discussion_points": points,
                "sources": disc.get("sources", [])
            })

        print(f"      -> {improvements_made} Punkte verbessert")

        # Erstelle polished Protocol
        polished = MeetingProtocol(
            meeting_id=draft_protocol.meeting_id,
            title=draft_protocol.title,
            date=draft_protocol.date,
            participants=draft_protocol.participants,
            executive_summary=draft_protocol.executive_summary,
            agenda=draft_protocol.agenda,
            discussions=polished_discussions,
            decisions=draft_protocol.decisions,
            action_items=draft_protocol.action_items,
            persons=draft_protocol.persons,
            numbers=draft_protocol.numbers,
            risks=draft_protocol.risks,
            next_steps=draft_protocol.next_steps,
            metadata=draft_protocol.metadata
        )

        return polished

    def _improve_discussion(self, agenda_item: str, chunks: List[Tuple[str, str]],
                           rolling_summary: str, meeting_id: str) -> List[str]:
        """
        Verbessert einen Diskussionspunkt via RAG + LLM.
        """
        # 1. RAG: Finde relevante Chunks via Qdrant
        qdrant_filter = {
            "must": [
                {"key": "meeting_id", "match": {"value": meeting_id}}
            ]
        }
        results = self.qdrant.search(agenda_item, limit=3, filter_dict=qdrant_filter)

        # Extrahiere relevanten Text
        relevant_texts = []
        for r in results:
            text = r.get("payload", {}).get("text", "")
            score = r.get("score", 0)
            if text and score > 0.2:
                # Kürze auf max 1500 chars
                relevant_texts.append(text[:1500])

        if not relevant_texts:
            # Fallback: Nutze Rolling Summary
            relevant_texts = [rolling_summary[:3000]] if rolling_summary else []

        if not relevant_texts:
            return None

        combined_context = "\n\n---\n\n".join(relevant_texts)

        # 2. LLM: Generiere Diskussionspunkte
        prompt = f"""Analysiere diesen Meeting-Ausschnitt und fasse zusammen, was zum Thema besprochen wurde.

THEMA/AGENDA-PUNKT: {agenda_item}

RELEVANTE MEETING-AUSSCHNITTE:
---
{combined_context}
---

AUFGABE:
1. Extrahiere ALLE Informationen die zu diesem Thema passen
2. Nenne konkrete Details: Namen, Zahlen, Entscheidungen, Probleme
3. Schreibe 1-3 prägnante Bullet-Points

REGELN:
- NUR auf DEUTSCH antworten!
- Wenn wirklich NICHTS zum Thema passt: "Keine relevanten Informationen gefunden."
- Keine Wiederholungen, keine Floskeln
- Bullet-Points mit "-" beginnen

Antworte:"""

        response = self.llm.generate(prompt, model=LLM_MODEL_SMALL, timeout=60)

        # Parse Response
        points = []
        for line in response.strip().split('\n'):
            line = line.strip()
            if line.startswith('-') or line.startswith('•'):
                point = line.lstrip('-•').strip()
                if point and len(point) > 15 and "keine relevanten" not in point.lower():
                    points.append(point)

        return points if points else None


# ============================================================================
# HAUPTPIPELINE
# ============================================================================

class MeetingPipelineZFFlow:
    """
    ZF-Flow Pipeline für Meeting-Transkripte.

    Workflow:
    1. PREPROCESS: Regex-Korrektur
    2. AUDITOR: Domain-Erkennung
    3. SLICER: Token-basiertes Chunking
    4. EMBEDDER: Qdrant-Speicherung
    5. CHRONICLER: Iterative Extraktion mit State
    6. INSPECTOR: RAG-Verifikation
    7. ARCHITECT: Draft-Protokoll
    8. POLISHER: Finales Protokoll
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose

        # LLM Client
        self.llm = LLMClient(verbose=verbose)

        # Vocabulary
        self.vocab_loader = VocabularyLoader()

        # Qdrant
        self.embedding_service = BlackyEmbeddingService()
        self.qdrant = QdrantEmbeddingClient(embedding_service=self.embedding_service)

        # Agents
        self.auditor = AuditorAgent(self.llm, self.vocab_loader, verbose)
        self.slicer = SlicerAgent(verbose)
        self.embedder = EmbedderAgent(self.qdrant, verbose)
        self.chronicler = ChroniclerAgent(self.llm, self.vocab_loader, verbose)  # Mit Vocabulary!
        self.inspector = InspectorAgent(self.llm, self.qdrant, verbose)
        self.architect = ArchitectAgent(self.llm, verbose)
        self.polisher = PolisherAgent(self.llm, self.qdrant, verbose)  # NEU: Final Polisher

    def process(self, transcript_path: str, title: str = "Meeting",
                date: str = None, participants: List[str] = None,
                speaker_mapping: Dict[str, Dict] = None) -> MeetingProtocol:
        """
        Verarbeitet ein Meeting-Transkript.

        Args:
            transcript_path: Pfad zur Transkript-Datei
            title: Meeting-Titel
            date: Meeting-Datum
            participants: Liste der Teilnehmer
            speaker_mapping: Mapping von SPEAKER_XX zu echten Namen/Rollen
                             Format: {"SPEAKER_00": {"name": "Max Mustermann", "role": "CEO"}, ...}
        """
        date = date or datetime.now().strftime("%Y-%m-%d")
        participants = participants or []
        speaker_mapping = speaker_mapping or {}
        meeting_id = hashlib.md5(f"{transcript_path}{date}{time.time()}".encode()).hexdigest()[:8]

        # Speaker-Mapping validieren und anzeigen
        if speaker_mapping:
            print("\n[SPEAKER-MAPPING]")
            for speaker_id, info in speaker_mapping.items():
                print(f"      {speaker_id} -> {info.get('name', '?')} ({info.get('role', '?')})")
        else:
            print("\n[WARN] Kein Speaker-Mapping! Verwende SPEAKER_XX als Namen.")

        self._print_header()

        # 1. Laden
        print("\n[LOAD] Lade Transkript...")
        with open(transcript_path, 'r', encoding='utf-8') as f:
            raw_transcript = f.read()
        print(f"      {len(raw_transcript):,} Zeichen (~{int(len(raw_transcript)/CHARS_PER_TOKEN):,} Tokens)")

        # 2. REGEX PREPROCESSOR: Bekannte STT-Fehler direkt korrigieren
        print("\n[PREPROCESS] Regex-basierte Korrektur...")
        preprocessed_transcript, regex_corrections = self._regex_preprocess(raw_transcript)
        print(f"      {len(regex_corrections)} Regex-Korrekturen")

        # 3. AUDITOR: Vocabulary Correction (LLM-basiert für unbekannte Fehler)
        corrected_transcript, vocab_context = self.auditor.process(preprocessed_transcript)

        # 3.1 Korrigiertes Transkript speichern
        self._save_corrected_transcript(corrected_transcript, transcript_path, meeting_id, regex_corrections)

        # 4. SLICER: Chunking
        chunks = self.slicer.process(corrected_transcript, meeting_id)

        # 5. EMBEDDER: Qdrant Storage
        self.embedder.process(chunks, meeting_id)

        # 6. CHRONICLER: Extraction (mit Speaker-Mapping + Vocabulary!)
        extractions = self.chronicler.process(
            chunks,
            speaker_mapping,
            detected_domains=vocab_context.detected_domains  # Übergebe erkannte Domains!
        )

        # Hole Rolling Summary vom CHRONICLER
        rolling_summary = getattr(self.chronicler, 'final_rolling_summary', '')

        # 7. INSPECTOR: Verification
        verified_extractions = self.inspector.process(extractions, meeting_id)

        # 8. ARCHITECT: Draft Protocol Generation (mit Rolling Summary!)
        draft_protocol = self.architect.process(
            verified_extractions, vocab_context, speaker_mapping,
            meeting_id, title, date, participants,
            rolling_summary=rolling_summary  # NEU: Übergebe akkumulierte Summary
        )

        # 9. POLISHER: Final Protocol (verbessert leere Diskussionspunkte)
        protocol = self.polisher.process(
            draft_protocol,
            verified_extractions,
            rolling_summary,
            meeting_id
        )

        # Speichern
        self._save_results(protocol, verified_extractions, vocab_context, transcript_path)

        # Statistiken
        self._print_stats(protocol)

        return protocol

    def _regex_preprocess(self, transcript: str) -> Tuple[str, Dict[str, str]]:
        """
        Regex-basierte Vorverarbeitung mit bekannten STT-Fehlern.
        Schnelle Korrektur ohne LLM-Aufruf.
        """
        # Blacklist: Haeufige deutsche Woerter die nicht korrigiert werden sollen
        # (z.B. "der" -> "DER" wuerde den Artikel aendern)
        BLACKLIST = {
            "der", "die", "das", "den", "dem", "des",  # Artikel
            "ein", "eine", "einer", "einem", "einen",  # Artikel
            "und", "oder", "aber", "wenn", "weil",     # Konjunktionen
            "ist", "sind", "war", "hat", "haben",      # Verben
            "ich", "du", "er", "sie", "es", "wir",     # Pronomen
            "von", "zu", "auf", "in", "an", "bei",     # Praepositionen
            "mit", "fuer", "nach", "aus", "vor",       # Praepositionen
            "kann", "muss", "soll", "will", "wird",    # Modalverben
            "ja", "nein", "nicht", "auch", "noch",     # Adverbien
            "so", "wie", "was", "wer", "wo",           # Fragewoerter
        }

        corrections = {}
        result = transcript

        # Alle STT-Lookups durchgehen
        for error, correct in self.vocab_loader.all_terms.items():
            # Skip wenn Error-Term in Blacklist (case-insensitive)
            if error.lower() in BLACKLIST:
                continue

            # Skip zu kurze Terms (< 3 Zeichen) - zu viele False Positives
            if len(error) < 3:
                continue

            # Nur exakte Wort-Matches (case-insensitive)
            pattern = r'\b' + re.escape(error) + r'\b'
            matches = list(re.finditer(pattern, result, re.IGNORECASE))

            if matches:
                # Korrektur anwenden (Case-preserving)
                result = re.sub(pattern, correct, result, flags=re.IGNORECASE)
                corrections[error] = correct
                print(f"        • \"{error}\" -> \"{correct}\" ({len(matches)}x)")

        return result, corrections

    def _save_corrected_transcript(self, transcript: str, original_path: str,
                                    meeting_id: str, regex_corrections: Dict[str, str]):
        """Speichert das korrigierte Transkript als separate Datei."""
        output_dir = Path(original_path).parent / "output"
        output_dir.mkdir(exist_ok=True)

        # Korrigiertes Transkript speichern
        corrected_path = output_dir / f"{meeting_id}_corrected.md"
        with open(corrected_path, 'w', encoding='utf-8') as f:
            f.write(f"# Korrigiertes Transkript\n\n")
            f.write(f"Original: {Path(original_path).name}\n")
            f.write(f"Korrekturen: {len(regex_corrections)}\n\n")
            f.write("---\n\n")
            f.write(transcript)

        # Korrekturen-Log speichern
        if regex_corrections:
            log_path = output_dir / f"{meeting_id}_corrections_log.json"
            with open(log_path, 'w', encoding='utf-8') as f:
                json.dump({
                    "meeting_id": meeting_id,
                    "original_file": str(original_path),
                    "correction_count": len(regex_corrections),
                    "corrections": regex_corrections
                }, f, ensure_ascii=False, indent=2)

        print(f"      Korrigiertes Transkript: {corrected_path}")

    def _print_header(self):
        print("\n" + "="*70)
        print("MEETING PIPELINE ZF-FLOW - Multi-Agent Workflow")
        print("="*70)
        print("Agenten: PREPROCESS -> AUDITOR -> SLICER -> EMBEDDER -> CHRONICLER")
        print("         -> INSPECTOR -> ARCHITECT -> POLISHER")
        print(f"Modelle: {LLM_MODEL_LARGE} (Auditor) | {LLM_MODEL_SMALL} (Andere)")
        print("="*70)

    def _print_stats(self, protocol: MeetingProtocol):
        print("\n" + "="*70)
        print("PIPELINE ABGESCHLOSSEN")
        print("="*70)
        print(f"LLM-Aufrufe: {self.llm.call_count}")
        print(f"Gesamtlatenz: {self.llm.total_latency/1000:.1f}s")
        print(f"Chunks: {protocol.metadata.get('chunks_processed', 0)}")
        print(f"Vokabular-Korrekturen: {protocol.metadata.get('vocabulary_corrections', 0)}")
        print(f"Entscheidungen: {len(protocol.decisions)}")
        print(f"Action Items: {len(protocol.action_items)}")
        print("="*70)

    def _save_results(self, protocol: MeetingProtocol,
                      extractions: List[ExtractionResult],
                      vocab_context: VocabularyContext,
                      transcript_path: str):
        """Speichert alle Ergebnisse."""
        output_dir = Path(transcript_path).parent / "output"
        output_dir.mkdir(exist_ok=True)

        mid = protocol.meeting_id

        # 1. Protokoll JSON
        with open(output_dir / f"{mid}_protocol_zf.json", 'w', encoding='utf-8') as f:
            json.dump(asdict(protocol), f, ensure_ascii=False, indent=2)

        # 2. Protokoll Markdown
        md_content = self._format_markdown(protocol)
        with open(output_dir / f"{mid}_protocol_zf.md", 'w', encoding='utf-8') as f:
            f.write(md_content)

        # 3. Vocabulary Context
        with open(output_dir / f"{mid}_vocabulary.json", 'w', encoding='utf-8') as f:
            json.dump(asdict(vocab_context), f, ensure_ascii=False, indent=2)

        # 4. Extractions
        extractions_data = [asdict(e) for e in extractions]
        with open(output_dir / f"{mid}_extractions.json", 'w', encoding='utf-8') as f:
            json.dump(extractions_data, f, ensure_ascii=False, indent=2)

        print(f"\nDateien gespeichert in: {output_dir}")

    def _format_markdown(self, p: MeetingProtocol) -> str:
        """Formatiert Protokoll als Markdown."""
        md = f"""# Meeting-Protokoll: {p.title}

| | |
|---|---|
| **Datum** | {p.date} |
| **Teilnehmer** | {', '.join(p.participants) or 'n/a'} |
| **Pipeline** | ZF-Flow (Multi-Agent) |
| **Domains** | {', '.join(p.metadata.get('detected_domains', [])) or 'ALLGEMEIN'} |

---

## Executive Summary

{p.executive_summary}

---

## Tagesordnung

"""
        for top in p.agenda:
            md += f"- {top}\n"

        md += "\n---\n\n## Diskussion\n\n"
        for disc in p.discussions:
            md += f"### {disc.get('agenda_item', 'N/A')}\n\n"
            for punkt in disc.get('discussion_points', []):
                md += f"- {punkt}\n"
            md += "\n"

        md += "---\n\n## Beschlüsse\n\n"
        if p.decisions:
            for d in p.decisions:
                verified = " [OK]" if d.get("verified") else ""
                md += f"- **{d.get('decision', 'N/A')}**{verified}\n"
                if d.get('evidence'):
                    md += f"  *Beleg: \"{d['evidence'][:60]}...\"*\n"
        else:
            md += "Keine formellen Beschlüsse dokumentiert.\n"

        md += "\n---\n\n## Action Items\n\n"
        md += "| Verantwortlich | Aufgabe | Deadline | Verifiziert |\n"
        md += "|---|---|---|---|\n"
        for item in p.action_items:
            verified = "[OK]" if item.get("verified") else "-"
            md += f"| {item.get('person', 'N/A')} | {item.get('task', 'N/A')} | {item.get('deadline', 'offen')} | {verified} |\n"

        md += "\n---\n\n## Personen-Übersicht\n\n"
        for person in p.persons[:10]:
            md += f"- **{person.get('name', 'N/A')}** ({person.get('role', 'N/A')}): {person.get('context', '')[:100]}\n"

        md += "\n---\n\n## Zahlen & Fakten\n\n"
        md += "| Wert | Kontext | Bedeutung |\n"
        md += "|---|---|---|\n"
        for num in p.numbers[:10]:
            md += f"| {num.get('value', 'N/A')} | {num.get('context', 'N/A')} | {num.get('meaning', '-')} |\n"

        if p.risks:
            md += "\n---\n\n## Risiken\n\n"
            for risk in p.risks[:5]:
                md += f"- [!] {risk}\n"

        md += "\n---\n\n## Nächste Schritte\n\n"
        for schritt in p.next_steps:
            md += f"- {schritt}\n"

        md += f"\n---\n\n*Erstellt: {p.metadata.get('created_at', '')}*\n"
        md += f"*Vokabular-Korrekturen: {p.metadata.get('vocabulary_corrections', 0)}*\n"

        return md

# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Meeting Pipeline ZF-Flow - Multi-Agent Workflow"
    )
    parser.add_argument('-f', '--file', type=str, required=True,
                        help='Pfad zur Transkript-Datei')
    parser.add_argument('-t', '--title', type=str, default="Meeting",
                        help='Meeting-Titel')
    parser.add_argument('-d', '--date', type=str,
                        default=datetime.now().strftime("%Y-%m-%d"),
                        help='Meeting-Datum')
    parser.add_argument('-s', '--speakers', type=str, default="",
                        help='Speaker-Namen in Reihenfolge (komma-separiert): "Name1,Name2,..."')
    parser.add_argument('-q', '--quiet', action='store_true',
                        help='Weniger Ausgabe')
    parser.add_argument('--clear-db', action='store_true',
                        help='Löscht Qdrant Collection vor Pipeline-Start')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='Mehr Debug-Output (Prompts, Responses, Scores)')

    args = parser.parse_args()

    # Collection löschen wenn gewünscht
    if args.clear_db:
        import requests
        qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        collection = os.getenv("QDRANT_COLLECTION", "meeting_transcripts")
        try:
            resp = requests.delete(f"{qdrant_url}/collections/{collection}")
            if resp.status_code in [200, 404]:
                print(f"[OK] Collection '{collection}' gelöscht (Status: {resp.status_code})")
            else:
                print(f"[WARN] Löschen fehlgeschlagen: {resp.status_code}")
        except Exception as e:
            print(f"[WARN] Konnte Qdrant nicht erreichen: {e}")

    # Speaker-Mapping aus Liste generieren
    # SPEAKER_00 = erster Name, SPEAKER_01 = zweiter Name, etc.
    speaker_mapping = {}
    participants = []
    if args.speakers:
        speaker_names = [s.strip() for s in args.speakers.split(',') if s.strip()]
        for i, name in enumerate(speaker_names):
            speaker_id = f"SPEAKER_{i:02d}"
            speaker_mapping[speaker_id] = {"name": name, "role": "Teilnehmer"}
            participants.append(name)

    pipeline = MeetingPipelineZFFlow(verbose=not args.quiet)
    protocol = pipeline.process(
        args.file,
        title=args.title,
        date=args.date,
        participants=participants,
        speaker_mapping=speaker_mapping
    )

    # Zeige Zusammenfassung
    def safe_print(text):
        try:
            print(text)
        except UnicodeEncodeError:
            print(text.encode('ascii', errors='replace').decode('ascii'))

    print("\n" + "="*70)
    print("EXECUTIVE SUMMARY")
    print("="*70)
    safe_print(protocol.executive_summary)

    print("\nBESCHLÜSSE:")
    for d in protocol.decisions[:5]:
        safe_print(f"  - {d.get('decision', 'N/A')}")

    print("\nACTION ITEMS:")
    for item in protocol.action_items[:5]:
        safe_print(f"  - {item.get('person', 'N/A')}: {item.get('task', 'N/A')}")


if __name__ == "__main__":
    main()
