# Prompt Tuning Lab

Eine kleine Streamlit-App für Prompt-Engineering-Workshops in der Enterprise-Architektur der Volkswagen Group. Teilnehmende optimieren ein System-Prompt, damit das Gemma 3 4B Modell (via OpenRouter) korrekt zählt, wie oft der Buchstabe `v` im Wort "Volkswagen" vorkommt, und das Ergebnis ausschließlich als JSON zurückgibt.

## Voraussetzungen

- Python 3.9+
- [Astral uv](https://docs.astral.sh/uv/) installiert (`pipx install uv` oder Homebrew `brew install uv`)
- Ein gültiger OpenRouter API Key

## Starten

```bash
export OPENROUTER_API_KEY="sk-..."
uvx streamlit run app.py
```

Optional können zusätzliche Header-Werte gesetzt werden:

```bash
export OPENROUTER_SITE_URL="https://mein-workshop.example"
export OPENROUTER_SITE_NAME="Prompt Tuning Lab"
```

Alternativ lassen sich die Secrets in `.streamlit/secrets.toml` hinterlegen:

```toml
[default]
OPENROUTER_API_KEY = "sk-..."
OPENROUTER_SITE_URL = "https://mein-workshop.example"
OPENROUTER_SITE_NAME = "Prompt Tuning Lab"
```

## Deploy

Für ein Zero-Install-Erlebnis kann die App auf Streamlit Community Cloud oder einer beliebigen Plattform mit Streamlit-Unterstützung laufen:

1. Repository pushen.
2. In Streamlit Cloud neue App anlegen, Repo/Branch auswählen.
3. Unter *Advanced settings* das Build-Kommando z. B. `uvx streamlit run app.py` hinterlegen.
4. Secrets im Dashboard setzen (`OPENROUTER_API_KEY`, ggf. weitere Header-Werte).

## Struktur

- `app.py` – Streamlit-App mit PEP 723 Inline-Requirements

## Anpassungen

- Die aktuelle Übung fragt: "Wie oft kommt der Buchstabe v im Wort Volkswagen vor?" Erwartetes JSON: `{"letter_count": 2}`.
- Eigene Übungen lassen sich in `app.py` über `SUPPORT_TICKET` und `EXPECTED_JSON` eintragen.
- Weitere Aufgaben können als Tabs oder Sektionen ergänzt werden.
