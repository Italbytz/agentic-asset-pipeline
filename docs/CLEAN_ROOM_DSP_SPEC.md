# Clean-Room DSP Specification (`agentic-asset-pipeline`)

> **Lizenz- & Clean-Room-Grenze:**  
> Dieses Dokument beschreibt ausschließlich **funktionale Anforderungen, mathematische Standardmodelle, Signalflüsse und Testkriterien** für künftige NumPy-DSP-Erweiterungen von `agentic-asset-pipeline` (MIT).  
> Es basiert auf allgemeiner DSP-Standardliteratur (u. a. Välimäki/Huovilainen *PolyBLEP*, Zavalishin *VA Filter Design*, Audio EQ Cookbook) und nutzt die Modul-Taxonomie von Surge XT nur als **konzeptionelle Feature-Checkliste**. **Es enthält keinen Quellcode, keine Portierungen und keine Konstantentabellen aus GPL-Projekten.**

---

## Priorisierte Feature-Auswahl

| Prio | Konzept | Ziel-Modul | Nutzen für `agentic-asset-pipeline` |
|---|---|---|---|
| **P1** | Bandbegrenzte Oszillatoren (PolyBLEP + Unison) | `dsp_mastering.py` | Beseitigt Aliasing bei hohen Leads/Arps (> 3 kHz); sauberere `supersaw`- und `pulse`-Leads |
| **P1** | Zeitvariantes State-Variable-Filter (ZDF-SVF) | `dsp_mastering.py` | Schnelle, resonante Cutoff-Sweeps pro Note/Envelope mit `tanh`-Sättigung |
| **P2** | Getrennte Amp-/Filter-ADSR + Tempo-LFO | `track_spec.py`, `dsp_mastering.py` | Lebendigere Bass-, Pad- und Lead-Verläufe statt statischer Notenhüllkurven |
| **P2** | Waveshaping / Saturation (mit 2×-Oversampling) | `dsp_mastering.py` | Analoge Wärme & Durchsetzungsfähigkeit ohne hartes Digital-Clipping |
| **P2** | Multi-Tap Stereo-Chorus & gedämpftes Delay | `dsp_mastering.py` | Breitere Pads/Organs/Strings und dunklere, räumlichere Dub-/Synthwave-Delays |
| **P3** | 2-OP/3-OP FM mit Modulator-Envelope | `dsp_mastering.py` | Ausdrucksstarke FM-Bässe, E-Pianos, Bells und Brass-Leads |

---

## 1. Bandbegrenzte Oszillatoren (PolyBLEP + Unison)

### Zweck
Ersetzt naive `phase % 1.0` Sägezahn- und Rechteckwellen bei hohen Frequenzen, bei denen Obertöne über der Nyquist-Grenze ($f_s / 2$) sonst hörbar zurückfalten (Aliasing).

### Mathematische Spezifikation
- **Phasenakkumulator:** Normalisierte Phase $\phi[n] \in [0, 1)$ mit Phaseninkrement $\Delta \phi = f_0 / f_s$.
- **PolyBLEP-Korrekturfunktion** für Übergangsbreite $d = \Delta \phi$:
  - Für $t < d$: $t_{\text{norm}} = t / d$, Korrektur $t_{\text{norm}} + t_{\text{norm}} - t_{\text{norm}}^2 - 1$ (bzw. $2 t_{\text{norm}} - t_{\text{norm}}^2 - 1$)
  - Für $t > 1 - d$: $t_{\text{norm}} = (t - 1) / d$, Korrektur $t_{\text{norm}}^2 + 2 t_{\text{norm}} + 1$
  - Sonst $0$.
- **Wellenformen:**
  - **Sawtooth:** $y[n] = (2\phi[n] - 1) - \text{polyblep}(\phi[n], \Delta \phi)$
  - **Pulse (PWM):** Rechteck $\pm 1$ mit Tastverhältnis $w \in [0.05, 0.95]$, plus $\text{polyblep}(\phi, \Delta\phi)$ an der steigenden Flanke und $-\text{polyblep}((\phi - w) \bmod 1, \Delta\phi)$ an der fallenden Flanke.
- **Unison-Layer:**
  - $N \in \{1, 3, 5, 7\}$ Stimmen, symmetrische Verstimmung in Cent $\delta_k \in [-\text{detune}, +\text{detune}]$, Multiplikator $2^{\delta_k / 1200}$.
  - Symmetrisches Stereo-Panning (Constant-Power $\cos/\sin$) über $[- \text{spread}, +\text{spread}]$.
  - Zufällige, aber über `rng` deterministische Startphasen zur Vermeidung von Kammfilter-Spitzen bei Note-On.

### Akzeptanzkriterien
- Deterministisch bei gleichem `seed`.
- Bei $f_0 = 4000\text{ Hz}$ ($f_s = 44100\text{ Hz}$) messbar geringere Energie an gefalteten Aliasing-Peaks gegenüber naivem Sawtooth.

---

## 2. Zeitvariantes State-Variable-Filter (ZDF-SVF)

### Zweck
Ergänzt `stft_filter()` (das blockbasiert im Frequenzbereich arbeitet) um ein schnelles, resonantes Zeitbereichsfilter für pro-Sample-Modulation durch Envelopes und LFOs.

### Mathematische Spezifikation
- **Topologie:** Zero-Delay-Feedback State-Variable-Filter (TPT / Trapezoidal Integration) nach Zavalishin:
  - Grenzfrequenz $f_c[n] \in [20\text{ Hz}, 0.45 f_s]$
  - Dämpfung $k = 1 / Q$ mit $Q \in [0.5, 12.0]$
  - Koeffizienten pro Sample (oder in kurzen Steuerblöcken z. B. 32 Samples mit linearer Interpolation):
    $$g = \tan(\pi f_c / f_s), \quad a_1 = \frac{1}{1 + g(g + k)}, \quad a_2 = g a_1, \quad a_3 = g a_2$$
  - Pro Sample:
    $$v_3 = x - ic_{2,\text{eq}}, \quad v_1 = a_1 ic_{1,\text{eq}} + a_2 v_3, \quad v_2 = ic_{2,\text{eq}} + a_2 ic_{1,\text{eq}} + a_3 v_3$$
    mit Zustand-Update $ic_{1,\text{eq}} = 2 v_1 - ic_{1,\text{eq}}$, $ic_{2,\text{eq}} = 2 v_2 - ic_{2,\text{eq}}$.
  - Ausgänge: `lp = v2`, `bp = v1`, `hp = x - k * v1 - v2`.
- **Optionale Nichtlinearität:** Sanftes `tanh(drive * v1)` im Bandpass-Feedback-Zweig begrenzt Selbstoszillation musikalisch.

### Akzeptanzkriterien
- Stabil (kein Blow-up / `NaN`) für beliebige $f_c \in [20\text{ Hz}, 0.45 f_s]$ und $Q \le 12$ auch bei schnellen Sweeps.
- Korrekte Dämpfung im Sperrbereich (~12 dB/Oktave bei 2-Pol-SVF, ~24 dB/Oktave bei Kaskadierung zweier Stufen).

---

## 3. Modulationsarchitektur (ADSR + Tempo-LFO)

### Zweck
Ermöglicht pro Instrument getrennte Lautstärke- und Klangfarben-Verläufe (z. B. perkussiver Filter-Pluck auf gehaltenem Pad-Ton).

### Spezifikation
- **ADSR-Generator:** Parameter `(attack_s, decay_s, sustain_level, release_s)` mit exponentieller oder stückweise linearer Kurve; liefert ein Array `[0, 1]` über Notenlänge + Release-Tail.
- **Tempo-synchronisierter LFO:**
  - Rate in Beats (`rate_beats`, z. B. `0.25`, `0.5`, `1.0`, `4.0`) bezogen auf `bpm`.
  - Wellenformen: `sine`, `triangle`, `saw`, `sample_and_hold` (deterministisch via `rng`).
- **Routing-Ziele in `track_spec.py`:**
  - `filter_env_amount` (Oktaven oder Hz-Multiplikator auf $f_c$)
  - `lfo_to_pitch_cents` (Vibrato)
  - `lfo_to_cutoff` (Filter-Wobble / Dub-Modulation)
  - `velocity_to_cutoff` (dynamisches Öffnen bei harten Anschlägen)

---

## 4. Dual-Stage Waveshaping & Oversampling

### Zweck
Verleiht Synth-Bässen, Leads und Drums Durchsetzungsfähigkeit und analoge Sättigung vor dem Summen-Limiter.

### Spezifikation
- **Kennlinien:**
  - `soft_tanh`: $\tanh(g \cdot x) / \tanh(g)$
  - `asym_tube`: leichte DC-freie Asymmetrie durch $x + \alpha x^2$ vor `tanh` + Highpass-DC-Blocker (z. B. 10 Hz).
- **2×-Oversampling:** Vor der Nichtlinearität 2×-Up-Sampling (Polyphase-/FFT-Resampling), nach der Nichtlinearität Tiefpass bei $0.45 f_s$ und 2×-Downsampling, um Oberton-Aliasing zu unterdrücken.

---

## 5. Stereo-Chorus & Gedämpftes Stereo-Delay

### Zweck
Ersetzt starre statische Stereo-Spuren durch organische Bewegung und räumliche Tiefe.

### Spezifikation
- **Stereo-Chorus (2–4 Voices):**
  - Basis-Delay $10\text{–}25\text{ ms}$, LFO-Modulationstiefe $1\text{–}5\text{ ms}$ bei $0.2\text{–}1.2\text{ Hz}$ mit gleichmäßig verteiltem LFO-Phasenversatz ($0, \pi/2, \pi, 3\pi/2$) über L/R.
  - Lineare oder kubische Interpolation für fraktionale Delay-Indizes.
- **Gedämpftes Stereo-/Ping-Pong-Delay:**
  - Erweiterung von `pingpong_delay()` um ein einfaches 1-Pol-Tiefpass- und Hochpassfilter im Feedback-Pfad (simuliert BBD-/Tape-Dämpfung, verhindert Höhen-Aufschaukeln im Hall).

---

## 6. Erweiterte 2-OP / 3-OP FM-Synthese

### Zweck
Erweitert `synth_fm_lead()` um zeitabhängige Modulator-Hüllkurven für charakteristische Anschlags-Transienten (E-Piano, Metallic Bass, Brass, Bell).

### Spezifikation
- Phasenmodulation: $y[n] = \sin(\phi_c[n] + I[n] \cdot \sin(\phi_m[n]))$
- Modulationsindex $I[n] = I_{\text{base}} + I_{\text{env}} \cdot \text{ADSR}_m[n]$ mit eigenem Frequenzverhältnis `ratio = f_m / f_c` (ganzzahlig für harmonische Klänge, nicht-ganzzahlig für Glocken/Percussion).
- Optionales Operator-Self-Feedback $\beta \in [0, 0.6]$ für sägezahnartige FM-Brass- und Bass-Spektren.
