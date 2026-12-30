import Link from 'next/link'
import CodeBlock from '@/components/code-block'
import MobileToc from '@/components/mobile-toc'
import VersionBadge from '@/components/version-badge'

const tocLinks = [
  { href: '#overview', label: '1. Overview' },
  { href: '#architecture', label: '2. Architecture' },
  { href: '#tier3', label: '3. Tier 3: Extractor' },
  { href: '#tier2', label: '4. Tier 2: Category Encoder' },
  { href: '#tier1', label: '5. Tier 1: Cross-Encoder' },
  { href: '#scoring', label: '6. Scoring & Ranking' },
  { href: '#bias', label: '7. Review and limitations' },
  { href: '#references', label: '8. References' },
]

export default function MethodologyPage() {

  return (
    <div className="mx-auto flex w-full min-w-0 justify-center">
      {/* ─── Sidebar TOC ──────────────────────────────────────── */}
      <aside className="sticky top-[56px] hidden h-[calc(100vh-56px)] w-[250px] shrink-0 overflow-y-auto border-r border-[#111] p-6 lg:block">
        <nav aria-label="Methodology contents">
          <h2 className="mb-4 font-mono text-xs uppercase tracking-[0.15em]" style={{ color: '#666' }}>
            Contents
          </h2>
          <ul className="space-y-3">
            {tocLinks.map((link) => (
              <li key={link.href}>
                <Link href={link.href} className="font-mono text-[13px] text-[#111] hover:text-blue-600 hover:underline">
                  {link.label}
                </Link>
              </li>
            ))}
          </ul>
        </nav>

        {/* Metadata block */}
        <div className="mt-8 border-t border-[#111] pt-4">
          <dl className="space-y-2">
            <div className="flex justify-between">
              <dt className="font-mono text-[11px] uppercase tracking-[0.1em]" style={{ color: '#666' }}>
                Version
              </dt>
              <dd className="font-mono text-[11px] text-[#111]"><VersionBadge /></dd>
            </div>
            <div className="flex justify-between">
              <dt className="font-mono text-[11px] uppercase tracking-[0.1em]" style={{ color: '#666' }}>
                Status
              </dt>
              <dd className="font-mono text-[11px] text-[#111]">Internal Documentation</dd>
            </div>
            <div className="flex justify-between">
              <dt className="font-mono text-[11px] uppercase tracking-[0.1em]" style={{ color: '#666' }}>
                Date
              </dt>
              <dd className="font-mono text-[11px] text-[#111]">2026-12</dd>
            </div>
          </dl>
        </div>
      </aside>

      {/* ─── Main Content ───────────────────────────────────── */}

      <article aria-labelledby="methodology-heading" className="stagger-delay w-full min-w-0 max-w-[860px] px-4 py-10 sm:px-8 sm:py-12">
        {/* Header strip */}
        <header className="mb-10 animate-fade-in-up border-b border-[#111] pb-4">
          <span className="font-mono text-xs tracking-[0.15em]" style={{ color: '#666' }}>
            RESEARCH PAPER | TRIADRANK-2026
          </span>
          <h1
            id="methodology-heading"
            className="mt-2 font-heading text-3xl font-bold tracking-tight text-[#111] sm:text-4xl"
          >
            Methodology
          </h1>
        </header>

        {/* ─── Mobile TOC ─────────────────────────────── */}
        <MobileToc />

        {/* ── 1. Overview ───────────────────────────────────── */}
        <section id="overview" className="mb-12 animate-fade-in-up scroll-mt-20">
          <h2 className="mb-4 text-2xl font-semibold">1. Overview</h2>
          <p className="mb-4 leading-relaxed">
            TriadRank is a three-tier resume scoring and ranking system designed for transparent, explainable
            applicant tracking. Unlike monolithic black-box approaches, TriadRank decomposes the scoring problem
            into three independently inspectable stages, each using a specialized model architecture.
          </p>
          <p className="leading-relaxed">
            The system processes resumes through a cascading pipeline: coarse filtering via entity extraction and
            keyword overlap, category validation via a DistilBERT classifier, and deep semantic scoring via a
            BERT-based cross-encoder. Each tier produces intermediate results that are surfaced through the
            interactive visualization layer.
          </p>
        </section>

        {/* ── 2. Architecture ──────────────────────────────── */}
        <section id="architecture" className="mb-12 animate-fade-in-up scroll-mt-20">
          <h2 className="mb-4 text-2xl font-semibold">2. Architecture</h2>
          <p className="mb-4 leading-relaxed">
            The extractor orders candidates by content similarity. By default, up to 100 reach both
            learned models. The engine applies the requested result limit after final scoring, so asking
            for a shorter list preserves the order of the leading candidates.
          </p>
        <div className="mb-4 overflow-x-auto border border-[#111] bg-[#F0F0EE] p-4 font-mono text-sm">
            score<sub>final</sub> = 0.50 · content<sub>overlap</sub> + 0.30 · penalty<sub>category</sub> + 0.20 · score<sub>ce</sub>
          </div>
          <p className="mb-4 leading-relaxed">
            The default <code className="font-mono text-[13px]">weighted</code> blend combines three
            signals: a content-overlap term produced by Tier 3 (skill + keyword Jaccard against the job
            description), a category-mismatch penalty factor from Tier 2 (1.0 for an exact category match,
            a soft penalty for a related category, 0.5 for an unrelated one), and the deep cross-encoder
            regression score from Tier 1. Weights are configurable in <code className="font-mono text-[13px]">config.yaml</code>.
          </p>
          <p className="leading-relaxed">
            Content contributes up to 0.50, category compatibility up to 0.30 and the cross-encoder
            up to 0.20. A legacy <code className="font-mono text-[13px]">raw_score &middot; penalty</code>
            mode is retained for A/B comparison.
          </p>
        </section>

        {/* ── 3. Tier 3: Entity Extractor ──────────────────── */}
        <section id="tier3" className="mb-12 animate-fade-in-up scroll-mt-20">
          <h2 className="mb-4 text-2xl font-semibold">3. Tier 3: Entity Extractor</h2>
          <p className="mb-4 leading-relaxed">
            The first tier extracts structured entities from unstructured resume text using a purpose-built
            <strong> hybrid</strong> rather than a single NER model. Each entity type is handled by the component
            best suited to it &mdash; chosen by probing on real resumes, not by assumption:
          </p>

          <h3 className="mb-3 mt-8 text-xl font-semibold">Skills &mdash; SkillTrie (Aho-Corasick)</h3>
          <p className="mb-3 leading-relaxed">
            Skills are matched against a curated taxonomy of ~31,000 known skills and aliases loaded from
            <code className="font-mono text-[13px]"> data/skill_db.json</code> into an Aho-Corasick automaton
            (<code className="font-mono text-[13px]">pyahocorasick</code>). This gives flat O(n) multi-string
            matching over a 1,000-resume batch in a few seconds &mdash; flat scan, no rescans per keyword. Every
            trie match is gated by a <strong>word-boundary check</strong>, so an alias only fires as a standalone
            token, not as an unanchored substring (<code className="font-mono text-[13px]">wireLESS</code>,
            <code className="font-mono text-[13px]"> MONITORing</code>) &mdash; a guard that eliminates roughly a
            fifth of the substring false positives an ungated matcher produces.
          </p>

          <h3 className="mb-3 mt-8 text-xl font-semibold">Job Titles &mdash; GLiNER (zero-shot NER)</h3>
          <p className="mb-3 leading-relaxed">
            GLiNER looks for spans labeled <code>job title</code> or <code>position</code>.
            If the model fails to load (or is not installed in the production container), the extractor uses
            regular expressions. The live Azure deployment currently runs the <code className="font-mono text-[13px]">fallback_regex</code> path;
            the <code className="font-mono text-[13px]">/health</code> endpoint reports whichever path is active.
          </p>

          <h3 className="mb-3 mt-8 text-xl font-semibold">Education &mdash; Regex (intentionally not GLiNER)</h3>
          <p className="mb-3 leading-relaxed">
            Regular expressions extract degree mentions. Splitting sentences at periods followed by
            whitespace helps preserve abbreviations such as B.S. and Ph.D. The results show the
            extracted text. If no evidence is available, the degree stays unknown.
          </p>

          <h3 className="mb-3 mt-8 text-xl font-semibold">Content Overlap = Skill + Keyword (Jaccard)</h3>
          <p className="mb-3 leading-relaxed">
            A fast, interpretable overlap signal combines the matched-skill Jaccard with a token-level keyword
            Jaccard against the job description:
          </p>
          <div className="mb-4 border border-[#111] bg-[#F0F0EE] p-4 font-mono text-sm">
            J(A, B) = |A &#x2229; B| / |A &#x222A; B|
          </div>
          <CodeBlock
            code={`def keyword_overlap(resume: str, jd: str) -> float:
    tokens_r = set(tokenize(resume.lower()))
    tokens_j = set(tokenize(jd.lower()))
    if not tokens_r or not tokens_j:
        return 0.0
    return len(tokens_r & tokens_j) / len(tokens_r | tokens_j)`}
            filename="scoring.py (simplified)"
          />
          <p className="leading-relaxed">
            The default policy combines the two similarities using these weights.
          </p>
          <div className="mt-4 border border-[#111] bg-[#F0F0EE] p-4 font-mono text-sm">
            content<sub>overlap</sub> = 0.70 · skill<sub>overlap</sub> + 0.30 · keyword<sub>overlap</sub>
          </div>

          <h3 className="mb-3 mt-8 text-xl font-semibold">Ranker V2 Preprocessing &amp; Extraction (Default in v2.1.0)</h3>
          <p className="mb-3 leading-relaxed">
            In <code className="font-mono text-[13px]">v2.1.0</code>, the opt-in Phase 5 V2 mitigation layer
            (<code className="font-mono text-[13px]">scripts/phase5_quality/mitigation_v2.py</code>) is enabled by
            default via <code className="font-mono text-[13px]">config.yaml</code> and runs before Tier 2/1 scoring:
          </p>
          <ul className="list-disc space-y-1.5 pl-6 leading-relaxed">
            <li><strong>Formatting canonicalization &amp; identity-header stripping:</strong> Normalizes whitespace/bullets and strips labeled name and contact lines (email, phone, URLs, social links) before model inference.</li>
            <li><strong>Negation filtering:</strong> Drops a skill only when <em>every</em> occurrence in the resume is negated (e.g., &ldquo;no experience with Python&rdquo;, &ldquo;Docker: 0 years&rdquo;) and removes negated skill tokens from keyword overlap.</li>
            <li><strong>JD-guided extraction augmentation:</strong> Captures likely skill/tool terms missed by SkillTrie using general orthographic and syntactic rules only &mdash; mixed-case tokens (e.g., <code className="font-mono text-[13px]">FastAPI</code>), symbol-bearing tokens (<code className="font-mono text-[13px]">C++</code>, <code className="font-mono text-[13px]">CI/CD</code>, <code className="font-mono text-[13px]">.NET</code>), acronyms/codes (<code className="font-mono text-[13px]">SOC-2</code>), and requirement-list clauses &mdash; with span-based compound deduplication and no hardcoded benchmark dictionaries.</li>
          </ul>
        </section>

        {/* ── 4. Tier 2: Category Encoder ──────────────────── */}
        <section id="tier2" className="mb-12 animate-fade-in-up scroll-mt-20">
          <h2 className="mb-4 text-2xl font-semibold">4. Tier 2: Category Encoder</h2>
          <p className="mb-4 leading-relaxed">
            The second tier uses a DistilBERT-based classifier to predict the job category of each resume from 24
            predefined categories. The predicted and target categories determine the category factor.
          </p>
          <CodeBlock
            code={`class CategoryEncoder(nn.Module):
    def __init__(self, pretrained_model_name="distilbert-base-uncased",
                 num_classes=24, hidden_size=768, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(pretrained_model_name)
        encoder_output_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(encoder_output_size, hidden_size),            # 768 -> 768
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),                # 768 -> 384
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes)                 # 384 -> 24
        )
        self._init_weights()  # Xavier-uniform on each Linear

    def forward(self, input_ids, attention_mask, return_dict=True):
        output = self.encoder(input_ids, attention_mask=attention_mask)
        pooled = output.last_hidden_state[:, 0, :]   # [CLS]
        return { "logits": self.classifier(self.dropout(pooled)) }`}
            filename="category_encoder.py"
          />
          <p className="mt-4 leading-relaxed">
            The predicted category is compared with the job-description target to set the penalty factor that
            feeds the final blend. An exact match scores <code className="font-mono text-[13px]">1.0</code>.
            A mismatch to an <em>unrelated</em> category takes the floor penalty of
            <code className="font-mono text-[13px]"> 0.5</code>. A mismatch to a <em>related</em> category is
            softened by an explicit similarity table in <code className="font-mono text-[13px]">config.yaml</code>
            &mdash; for example <code className="font-mono text-[13px]">FINANCE&harr;ACCOUNTANT: 0.85</code>,
            <code className="font-mono text-[13px]"> INFORMATION-TECHNOLOGY&harr;ENGINEERING: 0.75</code> &mdash; so a
            near-miss is not flattened into the same band as a fully unrelated one.
          </p>
        </section>

        {/* ── 5. Tier 1: Cross-Encoder ─────────────────────── */}
        <section id="tier1" className="mb-12 animate-fade-in-up scroll-mt-20">
          <h2 className="mb-4 text-2xl font-semibold">5. Tier 1: Cross-Encoder</h2>
          <p className="mb-3 leading-relaxed">
            The final scoring tier uses a BERT-base cross-encoder that jointly encodes the resume-job description
            pair and produces both a regression score (0–1) and a three-class classification label
            (Good Fit / Potential Fit / Bad Fit).
          </p>
          <p className="mb-3 leading-relaxed">
            The cross-encoder takes the concatenated resume and job description text (separated by a [SEP] token),
            processes it through the full transformer stack, and feeds the [CLS] representation to dual prediction
            heads:
          </p>
          <ul className="mb-4 list-disc space-y-1 pl-6">
            <li>Regression head: 768 &rarr; 256 &rarr; 128 &rarr; 1 (raw logits, MSE loss; clamped to [0,1] at inference &mdash; no Sigmoid)</li>
            <li>Classification head: 768 &rarr; 128 &rarr; 64 &rarr; 3 (softmax over Good / Potential / Bad Fit)</li>
          </ul>
          <CodeBlock
            code={`class MultiHeadCrossEncoder(nn.Module):
    def __init__(self, pretrained_model_name="bert-base-uncased", num_classes=3,
                 hidden_size=768, dropout=0.1, regression_head_units=256,
                 classification_head_units=128, freeze_base=False):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(pretrained_model_name)
        if freeze_base:
            for p in self.encoder.parameters():
                p.requires_grad = False
        eos = self.encoder.config.hidden_size
        # Regression: raw logits with MSE (numerically stable); clamped at inference.
        self.regression_head = nn.Sequential(
            nn.Linear(eos, regression_head_units),                  # 768 -> 256
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(regression_head_units, regression_head_units // 2),  # 256 -> 128
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(regression_head_units // 2, 1)                # 128 -> 1
        )
        # Classification: 3-class Good / Potential / Bad Fit
        self.classification_head = nn.Sequential(
            nn.Linear(eos, classification_head_units),              # 768 -> 128
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(classification_head_units, classification_head_units // 2),  # 128 -> 64
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(classification_head_units // 2, num_classes)  # 64 -> 3
        )
        self._init_weights()

    def forward(self, input_ids, attention_mask):
        output = self.encoder(input_ids, attention_mask=attention_mask)
        cls = output.last_hidden_state[:, 0, :]
        return self.regression_head(cls).squeeze(-1), self.classification_head(cls)`}
            filename="cross_encoder.py"
          />
          <p className="mt-4 leading-relaxed">
            <strong>Training &amp; calibration.</strong> The cross-encoder weights (v1.0.1 checkpoint lineage; unchanged under Ranker V2) are trained on a strictly
            entity-disjoint split (<code className="font-mono text-[13px]">0</code> resume overlap,
            <code className="font-mono text-[13px]"> 0</code> JD overlap across train/val/test) with balanced
            cross-category hard negatives, <code className="font-mono text-[13px]">sqrt</code> inverse-frequency
            class weights applied identically under mixed precision, and drift-free thresholds
            (<code className="font-mono text-[13px]">&lt;0.52</code> Bad,
            <code className="font-mono text-[13px]"> 0.52&ndash;0.65</code> Potential,
            <code className="font-mono text-[13px]"> &ge;0.65</code> Good). On unseen Florex IT resumes it
            achieves positive discrimination across near and far mismatches (IT&nbsp;&times;&nbsp;IT
            <code className="font-mono text-[13px]"> 0.501</code> vs IT&nbsp;&times;&nbsp;PM
            <code className="font-mono text-[13px]"> 0.467</code>, <code className="font-mono text-[13px]">d=+0.53</code>;
            vs Chef <code className="font-mono text-[13px]">0.194</code>, <code className="font-mono text-[13px]">d=+5.52</code>).
          </p>
        </section>

        {/* ── 6. Scoring & Ranking ─────────────────────────── */}
        <section id="scoring" className="mb-12 animate-fade-in-up scroll-mt-20">
          <h2 className="mb-4 text-2xl font-semibold">6. Scoring &amp; Ranking</h2>
          <p className="mb-3 leading-relaxed">
            The default score combines content similarity, a category factor and the cross-encoder
            regression score. The classification head produces a separate fit label.
          </p>
        <div className="mb-4 space-y-2 overflow-x-auto border border-[#111] bg-[#F0F0EE] p-4 font-mono text-sm">
            <div>score<sub>final</sub> = 0.50 &middot; content<sub>overlap</sub> + 0.30 &middot; penalty<sub>category</sub> + 0.20 &middot; score<sub>ce</sub></div>
            <div className="pl-4 text-[12px] text-[#555]">content<sub>overlap</sub> = 0.70 &middot; skill<sub>overlap</sub> + 0.30 &middot; keyword<sub>overlap</sub></div>
          </div>
          <p className="mb-3 leading-relaxed">
            With the default weights, a category factor of 0.75 contributes 0.225 to the total.
            Experience and education appear as extracted details with no separate weight.
          </p>
          <h3 className="mb-2 mt-6 text-xl font-semibold">V2 Evidence Corroboration &amp; Rollback</h3>
          <p className="mb-3 leading-relaxed">
            To suppress keyword stuffing without crushing concise, qualified resumes, Ranker V2 applies a fixed
            <em>a priori</em> 3-tier evidence factor across matched JD skills (no tuning on benchmark data):
          </p>
          <ul className="mb-3 list-disc space-y-1 pl-6 leading-relaxed">
            <li><code className="font-mono text-[13px]">demonstrated</code> (<code className="font-mono text-[13px]">&times;1.00</code>): Appears in a narrative Experience/Projects line or action-bearing clause.</li>
            <li><code className="font-mono text-[13px]">structured_preserved</code> (<code className="font-mono text-[13px]">&times;0.75</code>): Listed in a structured Skills section without an explicit keyword dump when the resume has demonstrated overlap, no unrelated narrative experience, or role-title alignment.</li>
            <li><code className="font-mono text-[13px]">uncorroborated_dump</code> (<code className="font-mono text-[13px]">&times;0.25</code>): Appears only in explicit keyword dumps or uncorroborated comma-dense lists. Keyword overlap is also dampened only when neither demonstrated nor structured-preserved skills exist.</li>
          </ul>
          <p className="mb-3 leading-relaxed">
            API responses surface <code className="font-mono text-[13px]">ranking_version</code>,{' '}
            <code className="font-mono text-[13px]">evidence_tier</code>,{' '}
            <code className="font-mono text-[13px]">evidence_factor</code>,{' '}
            <code className="font-mono text-[13px]">keyword_dump_detected</code>,{' '}
            <code className="font-mono text-[13px]">negated_skills_filtered</code>, and{' '}
            <code className="font-mono text-[13px]">augmented_skills</code>. Set{' '}
            <code className="font-mono text-[13px]">TRIADRANK_RANKING_VERSION=v1</code> to roll back immediately to the original V1 behavior.
          </p>
          <h3 className="mb-2 mt-6 text-xl font-semibold">Experimental skill coverage</h3>
          <p className="mb-3 leading-relaxed">
            The optional <code>coverage</code> policy divides the number of matching job skills by the
            number of distinct skills found in the job description. Matching all five mentioned skills
            gives full skill coverage even if the résumé lists other skills. Keyword similarity still
            uses Jaccard. If the job has no detectable skills, keywords supply the whole content term.
          </p>
          <p className="leading-relaxed">
            Some job skills may be optional. Missing evidence leaves proficiency unknown.
            The ranking engine sorts by the unrounded score before returning the requested shortlist.
          </p>
        </section>

        {/* ── 7. Review and limitations ─────────────────────────────── */}
        <section id="bias" className="mb-12 animate-fade-in-up scroll-mt-20">
          <h2 className="mb-4 text-2xl font-semibold">7. Review and limitations</h2>
          <h3 className="mb-3 text-xl font-semibold">Synthetic V1 vs. V2 Benchmark</h3>
          <p className="mb-3 leading-relaxed">
            Measured on the synthetic quality benchmark (<code className="font-mono text-[13px]">docs/phase5/quality_v2_results.json</code>)
            using the same trained checkpoints with V1 baseline vs. V2 default enabled:
          </p>
          <div className="mb-5 overflow-x-auto border border-[#111] bg-white">
            <table className="w-full min-w-[460px] text-left font-mono text-[12px]">
              <thead>
                <tr className="border-b border-[#111] bg-[#F0F0EE] text-[10px] uppercase tracking-wider text-[#555]">
                  <th scope="col" className="px-4 py-2">Metric</th>
                  <th scope="col" className="px-3 py-2 text-right">V1</th>
                  <th scope="col" className="px-3 py-2 text-right">V2 Default</th>
                  <th scope="col" className="px-3 py-2 text-right">Delta</th>
                </tr>
              </thead>
              <tbody>
                {[
                  ['NDCG@5', '0.8909', '0.9733', '+0.0824'],
                  ['Recall@5', '76.7%', '93.3%', '+16.6%'],
                  ['Pairwise accuracy', '81.5%', '89.6%', '+8.1%'],
                  ['Irrelevant in top 5', '7 / 30', '1 / 30', '-6'],
                  ['Keyword-stuffed in top 5', '5', '0', '-5'],
                  ['Accounting NDCG@5', '0.9159', '1.0000', '+0.0841'],
                ].map(([metric, v1, v2, delta]) => (
                  <tr key={metric} className="border-b border-[#eee]">
                    <td className="px-4 py-2 font-semibold text-[#111]">{metric}</td>
                    <td className="px-3 py-2 text-right tabular-nums text-[#555]">{v1}</td>
                    <td className="px-3 py-2 text-right font-semibold tabular-nums text-[#0000FF]">{v2}</td>
                    <td className="px-3 py-2 text-right font-semibold tabular-nums text-[#007a00]">{delta}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mb-4 leading-relaxed">
            <strong>Known caveats.</strong> These ranking gains come from a synthetic benchmark and do not
            establish real-world hiring accuracy, fairness, or independent human adjudication. On the same
            benchmark, the cross-encoder&rsquo;s <em>Good Fit</em> classification F1 remains weak (<code className="font-mono text-[13px]">0.20</code>),
            so fit labels should be treated as coarse model signals rather than hiring suitability decisions.
          </p>
          <p className="mb-4 leading-relaxed">
            Résumé parsing can miss qualifications, and the category classifier can assign a related
            role to a different field. Review the original documents and job criteria alongside the score.
          </p>
          <p className="leading-relaxed">
            V2 strips labeled name/contact lines and inline emails/URLs/phones before inference, though
            unstructured names and other identifying cues can still remain. Transparent contributions help
            reviewers inspect rankings, not prove demographic parity. The public portfolio deployment runs
            without an API key so visitors can try it directly; rate limits, upload caps, concurrency
            admission, and security headers remain enforced, and <code className="font-mono text-[13px]">TRIADRANK_REQUIRE_AUTH=1</code> enables
            strict fail-closed Bearer auth for private deployments.
          </p>
        </section>

        {/* ── 8. References ──────────────────────────────────── */}
        <section id="references" className="mb-12 animate-fade-in-up scroll-mt-20">
          <h2 className="mb-4 text-2xl font-semibold">8. References</h2>
          <ul className="space-y-3">
            <li className="leading-relaxed">
              Devlin, J. et al. (2019). &ldquo;BERT: Pre-training of Deep Bidirectional Transformers for Language
              Understanding.&rdquo; <em>NAACL</em>.
            </li>
            <li className="leading-relaxed">
              Sanh, V. et al. (2019). &ldquo;DistilBERT, a distilled version of BERT: smaller, faster, cheaper and
              lighter.&rdquo; <em>NeurIPS Workshop</em>.
            </li>
            <li className="leading-relaxed">
              Honnibal, M. &amp; Montani, I. (2017). &ldquo;spaCy 2: Natural language understanding with Bloom
              embeddings&hellip;&rdquo; <em>EMNLP</em>.
            </li>
            <li className="leading-relaxed">
              Wolf, T. et al. (2020). &ldquo;Transformers: State-of-the-Art Natural Language Processing.&rdquo;
              <em>EMNLP</em>.
            </li>
            <li className="leading-relaxed">
              Zaratiana, T. et al. (2024). &ldquo;GLiNER: Open-Source Information Extraction with Language Models.&rdquo;
              <em>EMNLP Findings</em>. Zero-shot NER used for job-title extraction in Tier 3.
            </li>
            <li className="leading-relaxed">
              Aho, A. V. & Corasick, M. J. (1975). &ldquo;Efficient String Matching: An Aid to Bibliographic
              Search.&rdquo; <em>Communications of the ACM</em>, 18(6). The automaton backing the skill lookup in
              Tier 3.
            </li>
          </ul>
        </section>

      </article>
    </div>
  )
}
