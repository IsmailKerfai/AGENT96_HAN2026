"""Generate the Agent96 HAN 2026 academic report as PDF."""
import subprocess
import sys
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = REPORT_DIR / "outputs"
REPORT_HTML = OUTPUTS_DIR / "agent96_report.html"
REPORT_PDF = OUTPUTS_DIR / "agent96_report.pdf"

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Agent96: A Hybrid Deterministic-LLM Negotiation Agent for HAN 2026</title>
<style>
  @page {
    size: A4;
    margin: 2cm 2.2cm;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Times New Roman", Times, serif;
    font-size: 11pt;
    line-height: 1.45;
    color: #111;
    max-width: 18cm;
    margin: 0 auto;
    padding: 0 1cm;
  }
  h1 { font-size: 16pt; text-align: center; margin: 0.8cm 0 0.2cm; }
  .authors { text-align: center; font-size: 11pt; margin-bottom: 0.15cm; }
  .affiliation { text-align: center; font-size: 10pt; font-style: italic; margin-bottom: 0.5cm; color: #444; }
  h2 { font-size: 13pt; margin: 0.5cm 0 0.2cm; border-bottom: 0.5pt solid #888; padding-bottom: 2pt; }
  h3 { font-size: 11.5pt; margin: 0.35cm 0 0.15cm; }
  p { margin-bottom: 0.25cm; text-align: justify; }
  .abstract { margin: 0.3cm 1cm 0.5cm; font-size: 10.5pt; }
  .abstract strong { font-size: 11pt; }
  table { border-collapse: collapse; margin: 0.3cm auto; font-size: 10pt; }
  th, td { border: 0.5pt solid #555; padding: 3pt 8pt; text-align: center; }
  th { background: #e8e8e8; font-weight: bold; }
  .caption { font-size: 9.5pt; text-align: center; margin: 0.1cm 0 0.3cm; font-style: italic; }
  ol, ul { margin: 0.15cm 0 0.25cm 1cm; }
  li { margin-bottom: 0.1cm; }
  code { font-family: Consolas, "Courier New", monospace; font-size: 9.5pt; background: #f4f4f4; padding: 1pt 3pt; }
  .eq { text-align: center; margin: 0.2cm 0; font-style: italic; }
  .references { font-size: 9.5pt; }
  .references p { margin-bottom: 0.12cm; text-align: left; padding-left: 1.2cm; text-indent: -1.2cm; }
  .twocol { column-count: 2; column-gap: 0.6cm; }
  .pagebreak { page-break-before: always; }
</style>
</head>
<body>

<h1>Agent96: A Hybrid Deterministic-LLM Negotiation Agent<br>for the HAN 2026 Competition</h1>
<div class="authors">Team 406</div>
<div class="affiliation">Human-Agent Negotiation League &mdash; ANAC 2026</div>

<div class="abstract">
<strong>Abstract.</strong>
We present Agent96, a hybrid negotiation agent for the HAN 2026 Human-Agent Negotiation competition.
The agent combines a deterministic negotiation core&mdash;responsible for utility optimization, opponent modeling, validity checks, and acceptance safety&mdash;with a bounded LLM layer (Qwen 3 4B-Instruct) for candidate advising and natural-language communication.
The core design principle is <em>"code constrains and verifies; the LLM advises and communicates."</em>
This separation preserves utility-safe behavior while allowing the LLM to improve candidate selection and human-facing interaction quality inside narrow interfaces.
We implement phase-based Boulware concession with adaptive exponents, frequency-based opponent modeling, domain-aware scoring, preference concealment for modeling resistance, and dynamic phase boundaries tuned via a 1,305-run evaluation against stochastic human-proxy opponents.
Local evaluation shows Agent96 achieving 67&ndash;80% of maximum possible advantage across scenarios with 100% agreement rate against human-like opponents, and outperforming baseline BOA and template-based agents in local tournaments.
</div>

<h2>1. Introduction</h2>
<p>
The Human-Agent Negotiation (HAN) league challenges agents to negotiate with both automated opponents and human participants using the Alternating Offers Protocol (SAO). Agents exchange structured multi-issue offers and optional natural-language messages. Performance is scored as <em>Score = Advantage + Deception</em>, where Advantage measures utility above the reserved value and Deception measures resistance to opponent modeling [1].
</p>
<p>
Modern LLMs show promise in dialogue-based negotiation [2, 3], but small local models (4B parameters) are unreliable when asked to invent structured offers or perform unchecked utility arithmetic. Our approach addresses this by constraining the LLM to bounded roles: choosing among pre-scored valid candidates, generating reusable generic messages, and optionally interpreting social signals. The deterministic core remains responsible for validity, utility floors, and final acceptance safety.
</p>

<h2>2. Architecture</h2>
<p>
Agent96 implements the <code>SAONegotiator</code> interface from NegMAS [4]. The architecture consists of three layers:
</p>

<h3>2.1 Deterministic Negotiation Core</h3>
<p>
The core enumerates the discrete outcome space, ranks outcomes by utility, and uses a phase-based concession policy to select offers. Phase boundaries are dynamic based on the detected opponent type:
</p>
<table>
<tr><th>Phase</th><th>Default <em>t</em></th><th>vs. Stubborn/Hard</th><th>vs. Cooperative/Conceding</th></tr>
<tr><td>Early</td><td>&lt; 0.62</td><td>&lt; 0.62</td><td>&lt; 0.62</td></tr>
<tr><td>Mid</td><td>0.62&ndash;0.84</td><td>0.62&ndash;0.80</td><td>0.62&ndash;0.87</td></tr>
<tr><td>Closing</td><td>0.84&ndash;0.96</td><td>0.80&ndash;0.94</td><td>0.87&ndash;0.97</td></tr>
<tr><td>Panic</td><td>&ge; 0.96</td><td>&ge; 0.94</td><td>&ge; 0.97</td></tr>
</table>
<div class="caption">Table 1: Dynamic phase boundaries by opponent type.</div>

<p>
The target utility follows a modified Boulware curve [5]:
</p>
<div class="eq">u<sub>target</sub>(t) = u<sub>best</sub> &minus; t<sup>e(t)</sup> &middot; (u<sub>best</sub> &minus; u<sub>floor</sub>)</div>
<p>
where e(t) is an adaptive exponent that responds to opponent concession velocity. If the opponent's offers improve for us, e(t) increases (we stay firmer); if they worsen, e(t) decreases (we concede faster). The exponent is estimated from the last 8 opponent offers and clamped between 2.0 and 4.5, with lower caps in closing (2.4) and panic (1.7) phases.
</p>

<h3>2.2 Offer Scoring and Selection</h3>
<p>
Candidate offers above the target utility or floor are scored using a weighted combination:
</p>
<div class="eq">S(o) = w<sub>own</sub> &middot; &ucirc;(o) + w<sub>human</sub> &middot; H(o) + w<sub>fit</sub> &middot; F(o) + w<sub>dom</sub> &middot; D(o) + 0.04 &middot; V(o)</div>
<p>
where &ucirc;(o) is normalized own utility, H(o) estimates opponent acceptability from issue-value frequencies, F(o) measures similarity to recent opponent offers, D(o) is a domain-specific score, and V(o) is a variety bonus. Scoring weights shift across phases: early phases weight own utility at 92%, while panic phase weights opponent acceptability up to 56% against stubborn opponents [6].
</p>
<p>
Before t=0.85, the agent rotates among candidates within a 0.025-score band of the top candidate, adding strategic noise while preserving near-optimal utility [7].
</p>

<h3>2.3 Opponent Modeling</h3>
<p>
Agent96 builds two complementary opponent models:
</p>
<p>
<strong>Behavioral classification.</strong> After 4+ opponent offers, the agent classifies opponents into six types (stubborn, cooperative, conceding, random, hard competitor, unknown) based on offer uniqueness ratio, utility improvement trends, and variance patterns. This classification drives phase boundaries, concession exponents, floor margins, and scoring weights.
</p>
<p>
<strong>Utility estimation.</strong> The agent constructs a <code>MappingUtilityFunction</code> from observed opponent offer frequencies, using entropy-weighted issue importance and frequency-proximity value scoring. This model is exposed to the NegMAS scoring mechanism to earn opponent-modeling credit (Deception metric).
</p>

<h3>2.4 Preference Concealment</h3>
<p>
To resist opponent modeling, the agent employs several strategies: (1) utility-equivalent band rotation to avoid predictable offer sequences, (2) deterministic issue-order shuffling (refreshed every 12 steps) to avoid revealing preference rankings through concession patterns, and (3) multi-issue package changes rather than single-issue concessions. Our evaluation found that the original concealment bonus term (+0.03 in scoring) actually reduced human-facing performance by 4.0%, as it made offers appear inconsistent rather than strategic to human-like opponents. This term was disabled based on empirical evidence.
</p>

<h3>2.5 Bounded LLM Layer</h3>
<p>
The LLM (Qwen 3 4B-Instruct via Ollama) is accessed through Ollama at <code>127.0.0.1:11434</code> and is restricted to bounded, verifiable tasks:
</p>
<p>
<strong>Candidate advising.</strong> The deterministic core scores valid candidate offers, serializes the top options to JSON, and asks Qwen to choose an index. The agent verifies the returned index and utility floor before using it; the LLM cannot invent outcomes, accept unsafe offers, or change reservation logic.
</p>
<p>
<strong>Cached text generation.</strong> In the current interactive configuration, LLM text is enabled by default. The agent makes one generation call per <code>(intent, phase, social_style)</code> bucket to build a bank of concise, generic messages. Messages are filtered for safety, cached, and rotated over later turns. If generation fails or produces unsafe text, the agent caches deterministic fallback messages so it does not repeatedly call the LLM on every text turn.
</p>
<p>
<strong>Optional social signal reading.</strong> The LLM can periodically analyze opponent text to extract negotiation style (cooperative, anchoring, frustrated, etc.), tone, and priority hints. In latency-sensitive configurations this layer can be disabled while retaining bounded candidate advising and cached text.
</p>

<h2>3. Hyperparameter Tuning</h2>

<h3>3.1 Human-Proxy Opponents</h3>
<p>
Standard bot opponents (e.g., time-based, BOA) are too deterministic for meaningful hyperparameter differentiation&mdash;our initial 783-run grid search showed 20 of 29 configurations producing identical scores against bots. To address this, we developed five stochastic human-proxy opponents modeling behavioral archetypes from human negotiation research [8, 9]:
</p>
<ul>
<li><strong>Aggressive:</strong> High stubbornness (0.85), low reciprocity (0.25), extended anchoring (5 rounds)</li>
<li><strong>Cooperative:</strong> Low stubbornness (0.25), high reciprocity (0.85), quick engagement</li>
<li><strong>Balanced:</strong> Middle-ground parameters reflecting average human behavior</li>
<li><strong>Erratic:</strong> High noise (0.35), inconsistent reciprocity, unpredictable offers</li>
<li><strong>Hardliner:</strong> Near-maximum stubbornness (0.95), 8-round anchoring, minimal reciprocity</li>
</ul>
<p>
These opponents select offers stochastically from a probability distribution (not argmax), respond to opponent concessions via reciprocity parameters, exhibit deadline pressure, and include human-like anchoring phases.
</p>

<h3>3.2 Evaluation Results</h3>
<p>
A grid search of 29 configurations across 3 scenarios, 5 human-proxy opponents, and 3 seeds (1,305 total negotiations) yielded actionable results:
</p>
<table>
<tr><th>Configuration</th><th>Mean Score</th><th>&Delta; vs. Baseline</th><th>Key Change</th></tr>
<tr><td>later_closing</td><td>25.85</td><td><strong>+7.8%</strong></td><td>Mid phase until 0.87</td></tr>
<tr><td>earlier_closing</td><td>25.09</td><td>+4.7%</td><td>Mid phase until 0.80</td></tr>
<tr><td>no_concealment</td><td>24.92</td><td>+4.0%</td><td>Concealment bonus = 0</td></tr>
<tr><td>baseline</td><td>23.97</td><td>&mdash;</td><td>Original parameters</td></tr>
<tr><td>aggressive_floor_drop</td><td>20.42</td><td>&minus;14.8%</td><td>Low floor margins</td></tr>
</table>
<div class="caption">Table 2: Top and bottom configurations from the hyperparameter grid search.</div>

<p>
The key finding was that optimal phase boundaries differ by opponent type: <code>later_closing</code> wins against cooperative and aggressive opponents (exploit their movement or force them to concede), while <code>earlier_closing</code> wins against hardliners (they won't budge, so we must). This motivated the dynamic phase boundary design in Table 1.
</p>
<p>
Normalized performance shows the agent captures 67&ndash;80% of maximum possible advantage across all scenarios, with 100% agreement rate against human-proxy opponents.
</p>

<h2>4. Domain Awareness</h2>
<p>
The agent detects domain type from issue names: <em>trade</em> (Quantity/Price issues), <em>allocation</em> (Grocery/Island-style), or <em>generic</em> (fallback). Trade scoring emphasizes offer smoothness and similarity to recent opponent offers. Allocation scoring emphasizes opponent acceptability and preference hiding. A special panic-close compromise rule handles stubborn categorical opponents by searching for offers close to their repeated package while preserving positive utility.
</p>

<h2>5. Runtime Controls and Latency Management</h2>
<p>
The current high-score configuration enables bounded LLM candidate advising in <code>Agent96</code>. To keep this practical, calls are rate-limited by <code>reasoning_interval</code>, constrained to a small candidate set, and protected by short timeouts and deterministic fallback behavior. The Ollama endpoint uses <code>127.0.0.1</code> rather than <code>localhost</code> to avoid Windows IPv6 localhost delays observed during local testing.
</p>
<p>
Text generation is optimized separately. Instead of calling Qwen for every message, Agent96 builds cached message banks with a longer bounded timeout for the initial batch. A single call produces several short messages, and the agent rotates through safe accepted messages for nearby turns. This amortizes LLM latency, reduces repeated prompts, and avoids hallucinated package details because the messages are intentionally generic.
</p>

<h2>6. Results</h2>

<h3>6.1 Local Tournament Results</h3>
<table>
<tr><th>Agent</th><th>Score</th></tr>
<tr><td><strong>Agent96</strong></td><td><strong>0.683</strong></td></tr>
<tr><td>BOANeg</td><td>0.570</td></tr>
<tr><td>TemplateBasedAdapterNegotiator</td><td>0.570</td></tr>
</table>
<div class="caption">Table 3: Local all-scenario tournament scores.</div>

<h3>6.2 Deception Improvement</h3>
<p>
The addition of explicit opponent utility estimation via <code>MappingUtilityFunction</code> improved the Deception component from 0.00 to 1.00 in single-negotiation tests against SimpleNeg, nearly doubling the total score (0.72 &rarr; 1.34).
</p>

<h3>6.3 Human-Proxy Evaluation</h3>
<table>
<tr><th>Scenario</th><th>Utility Range</th><th>Norm. Advantage</th><th>Agreement Rate</th></tr>
<tr><td>Grocery</td><td>0&ndash;1</td><td>77.4%</td><td>100%</td></tr>
<tr><td>Island</td><td>0&ndash;100</td><td>67.3%</td><td>100%</td></tr>
<tr><td>Trade</td><td>0&ndash;1</td><td>79.7%</td><td>100%</td></tr>
</table>
<div class="caption">Table 4: Baseline normalized advantage by scenario against human-proxy opponents.</div>

<h2>7. Conclusion</h2>
<p>
Agent96 demonstrates that a hybrid deterministic-LLM architecture can be effective for human-agent negotiation. By bounding and verifying LLM outputs, the agent benefits from language-model guidance without surrendering utility safety. Key contributions include: (1) dynamic phase boundaries that adapt to detected opponent type, (2) empirical evidence that concealment bonuses can be counterproductive against humans, (3) a stochastic human-proxy evaluation framework that provides meaningful hyperparameter differentiation where bot-only evaluation fails, (4) bounded LLM candidate advising over pre-scored valid offers, and (5) cached safe message banks for low-latency human-facing communication.
</p>
<p>
Future work includes measuring cached message-bank quality in live human sessions and integrating continuous sentiment scoring from the LLM into deterministic strategy equations, enabling sentiment to serve as a leading indicator that modifies phase boundaries, floor margins, and scoring weights before sufficient offer history accumulates.
</p>

<h2>References</h2>
<div class="references">
<p>[1] Mell, Gratch, Baarslag, Aydo&#287;an, Jonker. "Results of the First Annual Human-Agent League of the Automated Negotiating Agents Competition." <em>AAMAS</em>, 2019.</p>
<p>[2] Bianchi et al. "How Well Can LLMs Negotiate? NegotiationArena Platform and Analysis." <em>ICML</em>, 2024.</p>
<p>[3] Kwon et al. "Are LLMs Effective Negotiators? Systematic Investigation of the Role of LLMs in Bilateral Negotiation." <em>arXiv:2402.13550</em>, 2024.</p>
<p>[4] Mohammad, Y. "NegMAS: A Platform for Automated Negotiation." https://github.com/yasserfarouk/negmas.</p>
<p>[5] Faratin, Sierra, Jennings. "Negotiation Decision Functions for Autonomous Agents." <em>Robotics and Autonomous Systems</em>, 24(3-4):159&ndash;182, 1998.</p>
<p>[6] Baarslag et al. "The Significance of Bidding, Accepting and Opponent Modeling in Automated Negotiation." <em>ECAI</em>, 2012.</p>
<p>[7] de Jonge, Sierra. "NB3: A Multilateral Negotiation Algorithm for Large, Non-linear Agreement Spaces." <em>ECAI</em>, 2015.</p>
<p>[8] Mell, Gratch, Aydo&#287;an, Baarslag, Jonker. "The Likeability-Success Tradeoff: Results of the 2nd Annual Human-Agent League." <em>AAMAS</em>, 2019.</p>
<p>[9] Chawla, Lucas. "PILOT: Winner of the Human-Agent Negotiation Challenge at IJCAI 2020." <em>arXiv:2009.06781</em>, 2020.</p>
<p>[10] He et al. "Decoupling Strategy and Generation in Negotiation Dialogues." <em>EMNLP</em>, 2018.</p>
<p>[11] Baarslag, Hendrikx, Hindriks, Jonker. "Learning About the Opponent in Automated Bilateral Negotiation: A Survey." <em>Autonomous Agents and Multi-Agent Systems</em>, 2016.</p>
</div>

</body>
</html>
"""

# Write HTML
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
SOURCE_HTML = REPORT_DIR / "docs" / "agent96_submission_report.html"
if SOURCE_HTML.exists():
    HTML = SOURCE_HTML.read_text(encoding="utf-8")
REPORT_HTML.write_text(HTML, encoding="utf-8")
print(f"HTML report written to: {REPORT_HTML}")

# Try multiple non-browser PDF generation methods
pdf_generated = False

# Method 1: Use the local ReportLab converter for this report HTML.
try:
    from html_to_pdf import html_to_pdf

    html_to_pdf(REPORT_HTML, REPORT_PDF)
    pdf_generated = True
    print(f"PDF generated via ReportLab: {REPORT_PDF}")
except Exception as e:
    print(f"ReportLab converter failed: {e}")

# Method 2: Try weasyprint
try:
    if not pdf_generated:
        from weasyprint import HTML as WHTML

        WHTML(string=HTML).write_pdf(str(REPORT_PDF))
        pdf_generated = True
        print(f"PDF generated via weasyprint: {REPORT_PDF}")
except (ImportError, Exception) as e:
    print(f"weasyprint not available: {e}")

# Method 3: Try pdfkit (wkhtmltopdf)
if not pdf_generated:
    try:
        import pdfkit
        pdfkit.from_string(HTML, str(REPORT_PDF), options={
            'page-size': 'A4',
            'margin-top': '20mm',
            'margin-bottom': '20mm',
            'margin-left': '22mm',
            'margin-right': '22mm',
            'encoding': 'UTF-8',
        })
        pdf_generated = True
        print(f"PDF generated via pdfkit: {REPORT_PDF}")
    except (ImportError, Exception) as e:
        print(f"pdfkit not available: {e}")

if not pdf_generated:
    print(f"\nCould not auto-generate PDF. The HTML report is at:\n  {REPORT_HTML}")
    print("Install reportlab or weasyprint to generate the PDF locally.")
