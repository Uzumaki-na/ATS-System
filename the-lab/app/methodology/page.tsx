import Link from 'next/link'
import CodeBlock from '@/components/code-block'
import MobileToc from '@/components/mobile-toc'

const tocLinks = [
  { href: '#overview', label: '1. Overview' },
  { href: '#architecture', label: '2. Architecture' },
  { href: '#tier3', label: '3. Tier 3: Extractor' },
  { href: '#tier2', label: '4. Tier 2: Category Encoder' },
  { href: '#tier1', label: '5. Tier 1: Cross-Encoder' },
  { href: '#scoring', label: '6. Scoring & Ranking' },
  { href: '#bias', label: '7. Bias Mitigation' },
  { href: '#references', label: '8. References' },
]

export default function MethodologyPage() {

  return (
    <div className="mx-auto flex justify-center">
      {/* ─── Sidebar TOC ──────────────────────────────────────── */}
      <aside className="sticky top-[56px] hidden h-[calc(100vh-56px)] w-[250px] shrink-0 overflow-y-auto border-r border-[#111] p-6 lg:block">
        <nav>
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
              <dd className="font-mono text-[11px] text-[#111]">v1.0.1</dd>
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

      <main className="stagger-delay w-full max-w-[860px] px-6 py-12 sm:px-8">
        {/* Header strip */}
        <div className="mb-10 animate-fade-in-up border-b border-[#111] pb-3">
          <span className="font-mono text-xs tracking-[0.15em]" style={{ color: '#666' }}>
            RESEARCH PAPER | TRIADRANK-2026
          </span>
        </div>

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
            The pipeline is organized as a strict linear cascade. Each tier reduces the candidate set before
            passing results to the next, enabling efficient processing of large resume pools.
          </p>
          <div className="mb-4 border border-[#111] bg-[#F0F0EE] p-4 font-mono text-sm">
            score<sub>final</sub> = 0.50 · content<sub>overlap</sub> + 0.30 · penalty<sub>category</sub> + 0.20 · score<sub>ce</sub>
          </div>
          <p className="mb-4 leading-relaxed">
            The default <code className="font-mono text-[13px]">weighted</code> blend combines three independent
            signals: a content-overlap term produced by Tier 3 (skill + keyword Jaccard against the job
            description), a category-mismatch penalty factor from Tier 2 (1.0 for an exact category match,
            a soft penalty for a related category, 0.5 for an unrelated one), and the deep cross-encoder
            regression score from Tier 1. Weights are configurable in <code className="font-mono text-[13px]">config.yaml</code>.
          </p>
          <p className="leading-relaxed">
            The content-overlap term &mdash; which directly reflects the resume-vs-JD text &mdash; carries half of
            the final score, while the category gate applies a soft similarity penalty and the cross-encoder
            provides a semantic tie-breaker. A legacy <code className="font-mono text-[13px]">raw_score &middot; penalty</code>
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
            Experience <em>job titles</em> are extracted with GLiNER, a zero-shot NER model prompted with the
            labels <code className="font-mono text-[13px]">["job title", "position"]</code> at
            threshold 0.5. GLiNER catches whole title spans that a keyword list misses &mdash; e.g. &ldquo;Systems
            Administrator&rdquo; &mdash; because it reads the span in context rather than matching a fixed string.
            On any load or inference failure the extractor silently falls back to a regex title path, so a GLiNER
            fault cannot break Tier 3.
          </p>

          <h3 className="mb-3 mt-8 text-xl font-semibold">Education &mdash; Regex (intentionally not GLiNER)</h3>
          <p className="mb-3 leading-relaxed">
            Education stays on a regex path: spelled-out degrees are a structural miss for GLiNER at every tested
            threshold, so routing them through GLiNER regresses extraction to zero. The regex segments the text
            on <code className="font-mono text-[13px]">".&nbsp;" + whitespace</code>
            (<code className="font-mono text-[13px]">re.split(r'\.\s+', text)</code>) rather than a bare
            <code className="font-mono text-[13px]"> split('.')</code> &mdash; the latter shattered
            abbreviation degrees (<code className="font-mono text-[13px]">A.S.</code>,
            <code className="font-mono text-[13px]"> B.S.</code>, <code className="font-mono text-[13px]">M.S.</code>,
            <code className="font-mono text-[13px]"> Ph.D.</code>) into fragments that matched no degree pattern.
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
            filename="extractor.py"
          />
          <p className="leading-relaxed">
            The two are blended into the single content term fed to the final score:
          </p>
          <div className="mt-4 border border-[#111] bg-[#F0F0EE] p-4 font-mono text-sm">
            content<sub>overlap</sub> = 0.70 · skill<sub>overlap</sub> + 0.30 · keyword<sub>overlap</sub>
          </div>
        </section>

        {/* ── 4. Tier 2: Category Encoder ──────────────────── */}
        <section id="tier2" className="mb-12 animate-fade-in-up scroll-mt-20">
          <h2 className="mb-4 text-2xl font-semibold">4. Tier 2: Category Encoder</h2>
          <p className="mb-4 leading-relaxed">
            The second tier uses a DistilBERT-based classifier to predict the job category of each resume from 24
            predefined categories. The predicted category is compared to the target category; mismatches apply a
            configurable penalty to the final score.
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
            <strong>Training &amp; calibration.</strong> The v1.0.1 cross-encoder is trained on a strictly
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
            The final score is a weighted blend of three signals: how much of the job description&rsquo;s skills and
            keywords the candidate covers (content overlap), how well the candidate&rsquo;s predicted job category
            matches the requested one (category penalty), and the cross-encoder&rsquo;s direct semantic-fit score:
          </p>
          <div className="mb-4 space-y-2 border border-[#111] bg-[#F0F0EE] p-4 font-mono text-sm">
            <div>score<sub>final</sub> = 0.50 &middot; content<sub>overlap</sub> + 0.30 &middot; penalty<sub>category</sub> + 0.20 &middot; score<sub>ce</sub></div>
            <div className="pl-4 text-[12px] text-[#555]">content<sub>overlap</sub> = 0.70 &middot; skill<sub>overlap</sub> + 0.30 &middot; keyword<sub>overlap</sub></div>
          </div>
          <p className="mb-3 leading-relaxed">
            Content overlap dominates the blend (50%), so a candidate whose resume materially overlaps the job
            description outranks one with a good cross-encoder score but thin coverage. The category term (30%) applies
            the soft penalty table from Section 4 &mdash; an exact category match contributes 1.0, a related category
            a fractional value (e.g. 0.85, 0.75), and an unrelated category the 0.5 floor. The cross-encoder term (20%)
            breaks ties between candidates with matching category and overlapping skills. Weights are set in
            <code className="font-mono text-[13px]"> config.yaml &rarr; inference.scoring</code>
            (<code className="font-mono text-[13px]">content_overlap: 0.50 / category: 0.30 / cross_encoder: 0.20</code>).
            The pipeline defaults to this <code className="font-mono text-[13px]">weighted</code> mode; the prior
            <code className="font-mono text-[13px]"> legacy</code> formula
            (<code className="font-mono text-[13px]">score<sub>ce</sub> &times; penalty</code>) is retained for A/B
            comparison.
          </p>
          <p className="leading-relaxed">
            Candidates are sorted by descending final score. The blending itself is O(n) per candidate; on a six-resume
            batch the live end-to-end run (browser &rarr; proxy &rarr; container &rarr; trained checkpoints &rarr;
            scored table) completes in roughly 11 seconds.
          </p>
        </section>

        {/* ── 7. Bias Mitigation ─────────────────────────────── */}
        <section id="bias" className="mb-12 animate-fade-in-up scroll-mt-20">
          <h2 className="mb-4 text-2xl font-semibold">7. Bias Mitigation</h2>
          <p className="mb-4 leading-relaxed">TriadRank incorporates several bias mitigation strategies:</p>
          <ul className="list-disc space-y-2 pl-6">
            <li>
              <strong>Text normalization:</strong> Strips HTML, normalizes whitespace, removes PII-like patterns
            </li>
            <li>
              <strong>Category penalty transparency:</strong> Mismatch penalties are explicit and configurable
            </li>
            <li>
              <strong>Score decomposition:</strong> Every score component is visualized individually
            </li>
            <li>
              <strong>Label assignment:</strong> Fit labels (&ldquo;Good Fit&rdquo; / &ldquo;Potential Fit&rdquo; /
              &ldquo;Bad Fit&rdquo;) come from <code className="font-mono text-[13px]">argmax(softmax(classification_logits))</code>
              on the cross-encoder classification head &mdash; independently of the regression score. Inspect the full
              component breakdown (content overlap, category penalty, and probabilities) before dismissing a candidate.
            </li>
          </ul>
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

        {/* ponytail: page-level metadata such as DOI, citation footer, or print stylesheet link can go here if needed */}
      </main>
    </div>
  )
}
