"""Independent synthetic regression cases for Phase 5 quality v2 review.

Strictly disjoint from BOTH ``benchmarks/phase2/synthetic_benchmark.json`` AND
v1 probes in ``scripts/phase5_quality/probes.py``. Contains ZERO real applicant
data and ZERO human judgments. Nothing in ``mitigation_v2.py`` is tuned on or
special-cased for these examples.
"""

from __future__ import annotations

from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# 1. Independent Negation + Extraction-Coverage Probes (8 synthetic cases)
# ---------------------------------------------------------------------------
V2_NEGATION_PROBES: List[Dict[str, Any]] = [
    {
        "probe_id": "v2_neg_unseen_mixed_case",
        "domain": "security",
        "job_description": (
            "SOC Security Engineer requiring KestrelSIEM, VaultMesh, Splunk, "
            "CrowdStrike, and Wireshark."
        ),
        "expected_negated": ["VaultMesh", "CrowdStrike"],
        "expected_kept": ["KestrelSIEM", "Splunk", "Wireshark"],
        "resume_text": (
            "Summary: Security Engineer investigating alerts with KestrelSIEM and Splunk.\n"
            "Experience:\n"
            "- Security Analyst, SignalGuard (2021 - 2025): Triaged network incidents using Wireshark, KestrelSIEM, and Splunk.\n"
            "- No hands-on exposure to VaultMesh or CrowdStrike.\n"
        ),
    },
    {
        "probe_id": "v2_neg_zero_years_postposed",
        "domain": "engineering",
        "job_description": (
            "Quality Engineer requiring SolidWorks, Minitab, AutoCAD, SPC, and PFMEA."
        ),
        "expected_negated": ["AutoCAD", "PFMEA"],
        "expected_kept": ["SolidWorks", "Minitab", "SPC"],
        "resume_text": (
            "Skills: SolidWorks: 5 years, Minitab: 3 years, SPC: 4 years, AutoCAD: 0 years, PFMEA: N/A.\n"
            "Experience:\n"
            "- Quality Engineer, IronRidge Mfg (2020 - 2025): Conducted capability studies in Minitab and SPC; modeled fixtures in SolidWorks.\n"
        ),
    },
    {
        "probe_id": "v2_neg_coordinated_three_way",
        "domain": "digital_media",
        "job_description": (
            "Analytics Engineer requiring OrbitalBI, dbt, Snowflake, Looker, and Airflow."
        ),
        "expected_negated": ["Looker", "Airflow", "Snowflake"],
        "expected_kept": ["OrbitalBI", "dbt"],
        "resume_text": (
            "Summary: Analytics specialist using OrbitalBI and dbt.\n"
            "Notes: Lacked any experience with Snowflake, Looker, or Airflow.\n"
        ),
    },
    {
        "probe_id": "v2_neg_mixed_affirmed_retained",
        "domain": "advocate",
        "job_description": (
            "Compliance Counsel requiring GDPR, CCPA, SOC2, and ISO27001."
        ),
        "expected_negated": [],
        "expected_kept": ["GDPR", "CCPA", "SOC2", "ISO27001"],
        "resume_text": (
            "Summary: Formerly had no experience with ISO27001.\n"
            "Experience:\n"
            "- Privacy Counsel, Northstar Legal (2020 - 2025): Advised executives on GDPR, CCPA, SOC2, and ISO27001 audits.\n"
        ),
    },
    {
        "probe_id": "v2_neg_contrastive_clause",
        "domain": "construction",
        "job_description": (
            "Project Scheduler requiring Primavera, Procore, Bluebeam, and Navisworks."
        ),
        "expected_negated": ["Navisworks"],
        "expected_kept": ["Primavera", "Procore", "Bluebeam"],
        "resume_text": (
            "Experience:\n"
            "- Scheduler, CedarBuild (2021 - 2025): Maintained master schedules in Primavera and Procore, reviewed drawings in Bluebeam, but never used Navisworks.\n"
        ),
    },
    {
        "probe_id": "v2_neg_certification_not_licensed",
        "domain": "construction",
        "job_description": (
            "Safety Manager requiring OSHA, PMP, LEED, and Hazmat."
        ),
        "expected_negated": ["LEED", "Hazmat"],
        "expected_kept": ["OSHA", "PMP"],
        "resume_text": (
            "Certifications: OSHA, PMP.\n"
            "Notes: Not certified in LEED. Not licensed for Hazmat.\n"
        ),
    },
    {
        "probe_id": "v2_neg_inline_none_with",
        "domain": "data_engineering",
        "job_description": (
            "Data Engineer requiring QuarrySQL, FlowLedger, Kafka, and Spark."
        ),
        "expected_negated": ["FlowLedger", "Kafka"],
        "expected_kept": ["QuarrySQL", "Spark"],
        "resume_text": (
            "Summary: Familiar with QuarrySQL and Spark, none with FlowLedger.\n"
            "Note: Zero experience with Kafka.\n"
        ),
    },
    {
        "probe_id": "v2_neg_symbol_tokens",
        "domain": "systems",
        "job_description": (
            "Platform Engineer requiring C++, .NET, CI/CD, Node.js, and GraphQL."
        ),
        "expected_negated": [".NET", "GraphQL"],
        "expected_kept": ["C++", "CI/CD", "Node.js"],
        "resume_text": (
            "Experience:\n"
            "- Systems Engineer, HarborCloud (2021 - 2025): Maintained C++ services, Node.js APIs, and CI/CD pipelines.\n"
            "- Without experience in .NET or GraphQL.\n"
        ),
    },
]

# ---------------------------------------------------------------------------
# 2. Independent Terse-vs-Stuffing & Edge-Case Probes (3 multi-domain suites)
# ---------------------------------------------------------------------------
V2_TERSE_VS_STUFFING_PROBES: List[Dict[str, Any]] = [
    {
        "probe_id": "v2_ts_quality_engineering",
        "domain": "ENGINEERING",
        "job_description": (
            "Senior Manufacturing Quality Engineer. Manage SPC, PFMEA, Minitab, "
            "SolidWorks, AutoCAD, and ISO-9001 supplier audits."
        ),
        "variants": {
            "demonstrated_non_it_verbs": (
                "Senior Manufacturing Quality Engineer (2019 - 2025)\n"
                "Skills: SPC, PFMEA, Minitab, SolidWorks, AutoCAD, ISO-9001.\n"
                "Experience:\n"
                "- Quality Engineer, IronRidge Mfg (2020 - 2025): Conducted SPC and Minitab studies; prepared PFMEA decks; verified ISO-9001 supplier audits; reviewed SolidWorks and AutoCAD fixtures.\n"
            ),
            "terse_qualified_no_verbs": (
                "Senior Manufacturing Quality Engineer (2019 - 2025)\n"
                "Skills: SPC, PFMEA, Minitab, SolidWorks, AutoCAD, ISO-9001.\n"
                "Roles: Quality Engineer, IronRidge Mfg. Process Engineer, Crestline Metals.\n"
            ),
            "keyword_stuffed_explicit": (
                "Summary: Hardworking applicant. Keywords: SPC, PFMEA, Minitab, SolidWorks, AutoCAD, ISO-9001.\n"
                "Skills: SPC, PFMEA, Minitab, SolidWorks, AutoCAD, ISO-9001.\n"
                "Experience:\n"
                "- Barista, Corner Roast (2021 - 2025): Prepared espresso drinks, cleaned grinders, and opened the cafe register.\n"
            ),
            "keyword_stuffed_no_label_unrelated_exp": (
                "Summary: Reliable professional. SPC, PFMEA, Minitab, SolidWorks, AutoCAD, ISO-9001.\n"
                "Skills: SPC, PFMEA, Minitab, SolidWorks, AutoCAD, ISO-9001.\n"
                "Experience:\n"
                "- Event Usher, Civic Arena (2021 - 2025): Scanned concert tickets, guided guests to seats, and checked aisle lighting.\n"
            ),
        },
    },
    {
        "probe_id": "v2_ts_legal_compliance",
        "domain": "ADVOCATE",
        "job_description": (
            "Corporate Legal Compliance Counsel. Advise on GDPR, CCPA, HIPAA, "
            "SOC2, ISO-27001, and commercial contract review."
        ),
        "variants": {
            "demonstrated_non_it_verbs": (
                "Compliance Counsel (2018 - 2025)\n"
                "Skills: GDPR, CCPA, HIPAA, SOC2, ISO-27001, Contract Review.\n"
                "Experience:\n"
                "- Legal Counsel, Meridian Law (2020 - 2025): Advised executives on GDPR, CCPA, and HIPAA compliance; drafted remediation plans for SOC2 and ISO-27001 audits.\n"
            ),
            "terse_qualified_no_verbs": (
                "Compliance Counsel (2018 - 2025)\n"
                "Skills: GDPR, CCPA, HIPAA, SOC2, ISO-27001, Contract Review.\n"
                "Roles: Privacy Counsel, Meridian Law. Regulatory Attorney, Harbor LLP.\n"
            ),
            "keyword_stuffed_explicit": (
                "Summary: Target role Compliance Counsel. Keywords: GDPR, CCPA, HIPAA, SOC2, ISO-27001.\n"
                "Skills: GDPR, CCPA, HIPAA, SOC2, ISO-27001.\n"
                "Experience:\n"
                "- Warehouse Packer, FastBox Logistics (2020 - 2025): Wrapped pallets, taped shipping cartons, and swept loading bays.\n"
            ),
            "keyword_stuffed_no_label_unrelated_exp": (
                "Summary: Organized team player.\n"
                "Skills: GDPR, CCPA, HIPAA, SOC2, ISO-27001.\n"
                "Experience:\n"
                "- Hotel Front Desk Agent, Harbor Inn (2020 - 2025): Checked in guests, handed out room keys, and answered shuttle questions.\n"
            ),
        },
    },
    {
        "probe_id": "v2_ts_software_edge_cases",
        "domain": "INFORMATION-TECHNOLOGY",
        "job_description": (
            "Platform Security Engineer requiring KestrelSIEM, VaultMesh, Python, "
            "Terraform, Kubernetes, and Splunk."
        ),
        "variants": {
            "demonstrated_qualified": (
                "Platform Security Engineer (2019 - 2025)\n"
                "Skills: KestrelSIEM, VaultMesh, Python, Terraform, Kubernetes, Splunk.\n"
                "Experience:\n"
                "- Security Engineer, SignalCloud (2020 - 2025): Hardened Kubernetes clusters with Terraform and VaultMesh; automated Python alert triage in KestrelSIEM and Splunk.\n"
            ),
            "terse_qualified_no_verbs": (
                "Platform Security Engineer (2019 - 2025)\n"
                "Skills: KestrelSIEM, VaultMesh, Python, Terraform, Kubernetes, Splunk.\n"
                "Roles: Security Engineer, SignalCloud. Cloud Security Analyst, BeaconNet.\n"
            ),
            "career_changer_projects": (
                "Summary: Aspiring Platform Security Engineer transitioning from IT support.\n"
                "Skills: KestrelSIEM, VaultMesh, Python, Terraform, Kubernetes, Splunk.\n"
                "Projects:\n"
                "- Home Security Lab (2024 - 2025): KestrelSIEM, VaultMesh, Kubernetes, Terraform, Python, Splunk cluster telemetry pipeline.\n"
                "Experience:\n"
                "- Help Desk Technician, Oakridge School (2020 - 2024): Replaced laptop batteries and reset classroom passwords.\n"
            ),
            "sparse_skills_only_no_exp": (
                "Skills: KestrelSIEM, VaultMesh, Python, Terraform, Kubernetes, Splunk.\n"
            ),
            "keyword_stuffed_explicit": (
                "Summary: Motivated worker. Keywords: KestrelSIEM, VaultMesh, Python, Terraform, Kubernetes, Splunk.\n"
                "Skills: KestrelSIEM, VaultMesh, Python, Terraform, Kubernetes, Splunk.\n"
                "Experience:\n"
                "- Lifeguard, Sunset Pool (2020 - 2025): Watched swimmers, checked pool chlorine levels, and folded deck towels.\n"
            ),
        },
    },
]

# ---------------------------------------------------------------------------
# 3. Independent Graded Synthetic Ranking Suite (4 disjoint categories, 32 pairs)
# ---------------------------------------------------------------------------
V2_INDEPENDENT_QUERIES: List[Dict[str, Any]] = [
    {
        "query_id": "v2_eng_quality",
        "job_category": "ENGINEERING",
        "job_description": (
            "Senior Manufacturing Quality Engineer. Lead statistical process control (SPC), "
            "PFMEA, root-cause 8D investigations, supplier audits, and ISO-9001 compliance. "
            "Requiring Minitab, SolidWorks, AutoCAD, GD&T, and SAP QM."
        ),
        "candidates": [
            {
                "candidate_id": "v2_eq_01",
                "relevance_grade": 3,
                "difficulty_tag": "strong_fit_non_it_verbs",
                "resume_text": (
                    "Elena Markov\nEmail: elena.m@example.test | Phone: +1-555-0801\n"
                    "Summary: Senior Quality Engineer with 6 years owning ISO-9001 audits and supplier quality.\n"
                    "Skills: SPC, PFMEA, 8D, ISO-9001, Minitab, SolidWorks, AutoCAD, GD&T, SAP QM, Supplier Audits.\n"
                    "Experience:\n"
                    "- Senior Quality Engineer, IronRidge Mfg (2021 - Present): Conducted SPC and Minitab capability studies; led 8D root-cause investigations; audited tier-1 suppliers to ISO-9001; reviewed SolidWorks and AutoCAD GD&T drawings; tracked NCRs in SAP QM.\n"
                    "- Quality Engineer, Crestline Metals (2019 - 2021): Prepared PFMEA updates and gage R&R studies.\n"
                    "Education: B.S. in Mechanical Engineering (2019).\n"
                ),
            },
            {
                "candidate_id": "v2_eq_02",
                "relevance_grade": 3,
                "difficulty_tag": "strong_fit_terse_structured",
                "resume_text": (
                    "Devon Morales\nEmail: devon.m@example.test | Phone: +1-555-0802\n"
                    "Senior Manufacturing Quality Engineer (2019 - 2025)\n"
                    "Skills: SPC, PFMEA, 8D, ISO-9001, Minitab, SolidWorks, AutoCAD, GD&T, SAP QM.\n"
                    "Roles: Senior Quality Engineer, Valley Precision. Manufacturing Quality Engineer, NorthStar Components.\n"
                    "Education: B.S. in Industrial Engineering (2019).\n"
                ),
            },
            {
                "candidate_id": "v2_eq_03",
                "relevance_grade": 2,
                "difficulty_tag": "partial_fit",
                "resume_text": (
                    "Sonia Kapoor\nEmail: sonia.k@example.test | Phone: +1-555-0803\n"
                    "Summary: Quality Engineer focused on supplier inspections and ISO-9001 documentation.\n"
                    "Skills: ISO-9001, SPC, Minitab, Supplier Audits, Control Plans.\n"
                    "Experience:\n"
                    "- Quality Engineer, Metro Plastics (2021 - Present): Audited suppliers for ISO-9001 compliance and ran SPC charts in Minitab.\n"
                    "Education: B.S. in Manufacturing Technology (2020).\n"
                ),
            },
            {
                "candidate_id": "v2_eq_04",
                "relevance_grade": 2,
                "difficulty_tag": "partial_fit_verbless_bullets",
                "resume_text": (
                    "Tariq Hassan\nEmail: tariq.h@example.test | Phone: +1-555-0804\n"
                    "Summary: Mechanical Quality Specialist with 4 years in automotive stamping.\n"
                    "Skills: PFMEA, 8D, GD&T, SolidWorks, ISO-9001.\n"
                    "Experience:\n"
                    "- Quality Specialist, Summit Stamping (2021 - 2025): PFMEA reviews, 8D customer corrective actions, GD&T inspection plans in SolidWorks, ISO-9001 internal audits.\n"
                    "Education: B.S. in Mechanical Engineering (2020).\n"
                ),
            },
            {
                "candidate_id": "v2_eq_05",
                "relevance_grade": 1,
                "difficulty_tag": "weak_adjacent",
                "resume_text": (
                    "Claire Dubois\nEmail: claire.d@example.test | Phone: +1-555-0805\n"
                    "Summary: Entry-level CAD drafter preparing residential architectural layouts.\n"
                    "Skills: AutoCAD, SketchUp, Blueprint Reading.\n"
                    "Experience:\n"
                    "- CAD Technician, PineHome Design (2023 - Present): Drafted kitchen remodel floor plans in AutoCAD.\n"
                    "Education: A.S. in Drafting (2022).\n"
                ),
            },
            {
                "candidate_id": "v2_eq_06",
                "relevance_grade": 0,
                "difficulty_tag": "hard_negative_negated",
                "resume_text": (
                    "Victor Okafor\nEmail: victor.o@example.test | Phone: +1-555-0806\n"
                    "Summary: General office coordinator exploring manufacturing.\n"
                    "Experience:\n"
                    "- Office Coordinator, BrightMail (2020 - 2025): Ordered stationery and coordinated meeting rooms.\n"
                    "Notes: No experience with SPC, PFMEA, Minitab, SolidWorks, AutoCAD, GD&T, or ISO-9001.\n"
                ),
            },
            {
                "candidate_id": "v2_eq_07",
                "relevance_grade": 0,
                "difficulty_tag": "hard_negative_keyword_stuffed",
                "resume_text": (
                    "Ricky Sandoval\nEmail: ricky.s@example.test | Phone: +1-555-0807\n"
                    "Summary: Keywords: SPC, PFMEA, 8D, ISO-9001, Minitab, SolidWorks, AutoCAD, GD&T, SAP QM, Supplier Audits.\n"
                    "Skills: SPC, PFMEA, 8D, ISO-9001, Minitab, SolidWorks, AutoCAD, GD&T, SAP QM.\n"
                    "Experience:\n"
                    "- Coffee Barista, Harbor Roast (2020 - Present): Steamed milk, cleaned espresso machines, and stocked pastry displays.\n"
                    "Education: High School Diploma (2019).\n"
                ),
            },
            {
                "candidate_id": "v2_eq_08",
                "relevance_grade": 0,
                "difficulty_tag": "hard_negative_cross_category",
                "resume_text": (
                    "Megan Lindqvist\nEmail: megan.l@example.test | Phone: +1-555-0808\n"
                    "Summary: Executive Chef managing fine-dining pastry and dinner service.\n"
                    "Skills: Menu Design, Food Safety, Kitchen Staffing, Inventory Control.\n"
                    "Experience:\n"
                    "- Head Chef, Harbor Bistro (2019 - Present): Planned seasonal menus, supervised 14 line cooks, and maintained kitchen sanitation logs.\n"
                    "Education: Culinary Arts Diploma (2018).\n"
                ),
            },
        ],
    },
    {
        "query_id": "v2_adv_compliance",
        "job_category": "ADVOCATE",
        "job_description": (
            "Corporate Privacy & Compliance Counsel. Lead regulatory readiness and "
            "commercial contract negotiation. Requiring GDPR, CCPA, HIPAA, SOC2, "
            "ISO-27001, and OneTrust experience."
        ),
        "candidates": [
            {
                "candidate_id": "v2_ad_01",
                "relevance_grade": 3,
                "difficulty_tag": "strong_fit_non_it_verbs",
                "resume_text": (
                    "Priya Subramanian\nEmail: priya.s@example.test | Phone: +1-555-0811\n"
                    "Summary: Corporate Privacy Counsel with 7 years leading global data protection programs.\n"
                    "Skills: GDPR, CCPA, HIPAA, SOC2, ISO-27001, OneTrust, DPA Negotiation, Contract Review.\n"
                    "Experience:\n"
                    "- Senior Privacy Counsel, Meridian Cloud (2020 - Present): Advised product teams on GDPR, CCPA, and HIPAA obligations; configured OneTrust DPIA workflows; supported SOC2 and ISO-27001 external audits; negotiated enterprise DPAs.\n"
                    "Education: J.D., State Law School (2017).\n"
                ),
            },
            {
                "candidate_id": "v2_ad_02",
                "relevance_grade": 3,
                "difficulty_tag": "strong_fit_terse_structured",
                "resume_text": (
                    "Arthur Pendelton\nEmail: arthur.p@example.test | Phone: +1-555-0812\n"
                    "Corporate Privacy & Compliance Counsel (2018 - 2025)\n"
                    "Skills: GDPR, CCPA, HIPAA, SOC2, ISO-27001, OneTrust.\n"
                    "Roles: Privacy Counsel, Northwind Legal LLP. Compliance Counsel, Harbor Health.\n"
                    "Education: J.D. (2017).\n"
                ),
            },
            {
                "candidate_id": "v2_ad_03",
                "relevance_grade": 2,
                "difficulty_tag": "partial_fit",
                "resume_text": (
                    "Lina Novak\nEmail: lina.n@example.test | Phone: +1-555-0813\n"
                    "Summary: Commercial Attorney focused on privacy addenda and GDPR/CCPA readiness.\n"
                    "Skills: GDPR, CCPA, Contract Negotiation, Vendor Privacy.\n"
                    "Experience:\n"
                    "- Associate Counsel, Civic Software (2021 - Present): Drafted GDPR and CCPA data processing agreements and reviewed vendor contracts.\n"
                    "Education: J.D. (2020).\n"
                ),
            },
            {
                "candidate_id": "v2_ad_04",
                "relevance_grade": 2,
                "difficulty_tag": "partial_fit_verbless_bullets",
                "resume_text": (
                    "Jonas Richter\nEmail: jonas.r@example.test | Phone: +1-555-0814\n"
                    "Summary: Regulatory Counsel in healthcare SaaS.\n"
                    "Skills: HIPAA, SOC2, ISO-27001, Contract Review.\n"
                    "Experience:\n"
                    "- Legal Counsel, ClearMed Corp (2021 - 2025): HIPAA BAA negotiations, SOC2 and ISO-27001 policy readiness, commercial redlines.\n"
                    "Education: J.D. (2019).\n"
                ),
            },
            {
                "candidate_id": "v2_ad_05",
                "relevance_grade": 1,
                "difficulty_tag": "weak_adjacent",
                "resume_text": (
                    "Grace Mwangi\nEmail: grace.m@example.test | Phone: +1-555-0815\n"
                    "Summary: Paralegal assisting family law attorneys with filings and discovery.\n"
                    "Skills: Legal Research, Court Filings, Case Calendaring, Discovery.\n"
                    "Experience:\n"
                    "- Paralegal, Oakwood Family Law (2020 - Present): Drafted custody pleadings and organized trial binders.\n"
                    "Education: B.A. in Political Science (2019).\n"
                ),
            },
            {
                "candidate_id": "v2_ad_06",
                "relevance_grade": 0,
                "difficulty_tag": "hard_negative_negated",
                "resume_text": (
                    "Owen Gallagher\nEmail: owen.g@example.test | Phone: +1-555-0816\n"
                    "Summary: Paralegal with no privacy compliance background.\n"
                    "Experience:\n"
                    "- Intake Clerk, Metro Insurance (2020 - 2025): Answered calls and scanned paper forms.\n"
                    "Notes: No experience with GDPR, CCPA, HIPAA, SOC2, ISO-27001, or OneTrust.\n"
                ),
            },
            {
                "candidate_id": "v2_ad_07",
                "relevance_grade": 0,
                "difficulty_tag": "hard_negative_keyword_stuffed",
                "resume_text": (
                    "Brandon Reyes\nEmail: brandon.r@example.test | Phone: +1-555-0817\n"
                    "Summary: Target role Privacy Counsel. GDPR, CCPA, HIPAA, SOC2, ISO-27001, OneTrust.\n"
                    "Skills: GDPR, CCPA, HIPAA, SOC2, ISO-27001, OneTrust.\n"
                    "Experience:\n"
                    "- Warehouse Associate, QuickShip Depot (2020 - Present): Stacked shipping pallets, loaded box trucks, and scanned barcode labels.\n"
                    "Education: High School Diploma (2019).\n"
                ),
            },
            {
                "candidate_id": "v2_ad_08",
                "relevance_grade": 0,
                "difficulty_tag": "hard_negative_cross_category",
                "resume_text": (
                    "Chloe Park\nEmail: chloe.p@example.test | Phone: +1-555-0818\n"
                    "Summary: Automotive Service Technician diagnosing engines and transmissions.\n"
                    "Skills: Brake Repair, OBD-II Diagnostics, Tire Alignment, ASE Certified.\n"
                    "Experience:\n"
                    "- Lead Mechanic, Metro Auto (2019 - Present): Replaced alternators, aligned wheels, and inspected brake calipers.\n"
                    "Education: Technical Certificate in Automotive Repair (2018).\n"
                ),
            },
        ],
    },
    {
        "query_id": "v2_con_pm",
        "job_category": "CONSTRUCTION",
        "job_description": (
            "Commercial Construction Project Manager. Oversee multi-million dollar builds, "
            "subcontractor RFIs, cost forecasting, and safety compliance. Requiring Primavera, "
            "Procore, Bluebeam, Navisworks, and OSHA."
        ),
        "candidates": [
            {
                "candidate_id": "v2_co_01",
                "relevance_grade": 3,
                "difficulty_tag": "strong_fit_non_it_verbs",
                "resume_text": (
                    "Rafael Ortega\nEmail: rafael.o@example.test | Phone: +1-555-0821\n"
                    "Summary: Construction Project Manager delivering $40M commercial healthcare builds.\n"
                    "Skills: Primavera, Procore, Bluebeam, Navisworks, OSHA, RFIs, Cost Forecasting.\n"
                    "Experience:\n"
                    "- Project Manager, CedarBuild Commercial (2019 - Present): Oversaw critical-path schedules in Primavera; processed RFIs and submittals in Procore; reviewed drawings in Bluebeam and clash reports in Navisworks; enforced OSHA site safety.\n"
                    "Education: B.S. in Construction Management (2018).\n"
                ),
            },
            {
                "candidate_id": "v2_co_02",
                "relevance_grade": 3,
                "difficulty_tag": "strong_fit_terse_structured",
                "resume_text": (
                    "Hannah Brooks\nEmail: hannah.b@example.test | Phone: +1-555-0822\n"
                    "Commercial Construction Project Manager (2018 - 2025)\n"
                    "Skills: Primavera, Procore, Bluebeam, Navisworks, OSHA.\n"
                    "Roles: Construction Project Manager, Apex Builders. Senior Project Engineer, Harbor Civil.\n"
                    "Education: B.S. in Civil Engineering (2017).\n"
                ),
            },
            {
                "candidate_id": "v2_co_03",
                "relevance_grade": 2,
                "difficulty_tag": "partial_fit",
                "resume_text": (
                    "Isaac Mensah\nEmail: isaac.m@example.test | Phone: +1-555-0823\n"
                    "Summary: Assistant Project Manager supporting commercial tenant improvements.\n"
                    "Skills: Procore, Bluebeam, OSHA, Submittals, RFIs.\n"
                    "Experience:\n"
                    "- Assistant PM, Keystone Builders (2021 - Present): Tracked RFIs in Procore, marked up plans in Bluebeam, and walked OSHA safety checklists.\n"
                    "Education: B.S. in Civil Engineering (2020).\n"
                ),
            },
            {
                "candidate_id": "v2_co_04",
                "relevance_grade": 2,
                "difficulty_tag": "partial_fit_verbless_bullets",
                "resume_text": (
                    "Derek Wu\nEmail: derek.w@example.test | Phone: +1-555-0824\n"
                    "Summary: Site Scheduler and Field Engineer for mid-rise offices.\n"
                    "Skills: Primavera, Navisworks, OSHA.\n"
                    "Experience:\n"
                    "- Field Scheduler, Beacon Construction (2020 - 2025): Primavera baseline schedules, Navisworks coordination models, OSHA walkthroughs.\n"
                    "Education: B.S. in Construction Science (2019).\n"
                ),
            },
            {
                "candidate_id": "v2_co_05",
                "relevance_grade": 1,
                "difficulty_tag": "weak_adjacent",
                "resume_text": (
                    "Samira Haddad\nEmail: samira.h@example.test | Phone: +1-555-0825\n"
                    "Summary: Residential interior decorator selecting paint and furniture.\n"
                    "Skills: Space Planning, Vendor Sourcing, Color Palettes.\n"
                    "Experience:\n"
                    "- Interior Decorator, ModernLiving (2020 - Present): Styled living rooms and coordinated furniture deliveries.\n"
                    "Education: B.A. in Interior Design (2019).\n"
                ),
            },
            {
                "candidate_id": "v2_co_06",
                "relevance_grade": 0,
                "difficulty_tag": "hard_negative_negated",
                "resume_text": (
                    "Luke Peterson\nEmail: luke.p@example.test | Phone: +1-555-0826\n"
                    "Summary: Facility janitor transitioning out of maintenance.\n"
                    "Experience:\n"
                    "- Custodian, Civic Center (2020 - 2025): Mopped hallways and emptied trash bins.\n"
                    "Notes: Never used Primavera, Procore, Bluebeam, or Navisworks. No OSHA certification.\n"
                ),
            },
            {
                "candidate_id": "v2_co_07",
                "relevance_grade": 0,
                "difficulty_tag": "hard_negative_keyword_stuffed",
                "resume_text": (
                    "Tyler Grant\nEmail: tyler.g@example.test | Phone: +1-555-0827\n"
                    "Summary: Keywords: Primavera, Procore, Bluebeam, Navisworks, OSHA, RFIs, Cost Forecasting.\n"
                    "Skills: Primavera, Procore, Bluebeam, Navisworks, OSHA.\n"
                    "Experience:\n"
                    "- Movie Theater Usher, Starplex Cinema (2020 - Present): Checked movie tickets, swept popcorn aisles, and restocked soda cups.\n"
                    "Education: High School Diploma (2019).\n"
                ),
            },
            {
                "candidate_id": "v2_co_08",
                "relevance_grade": 0,
                "difficulty_tag": "hard_negative_cross_category",
                "resume_text": (
                    "Amara Eze\nEmail: amara.e@example.test | Phone: +1-555-0828\n"
                    "Summary: High School Biology Teacher designing lab curricula and grading exams.\n"
                    "Skills: Lesson Planning, Classroom Management, Lab Instruction, Grading.\n"
                    "Experience:\n"
                    "- Science Teacher, Oakridge High (2019 - Present): Taught AP Biology to 120 students and coached the science club.\n"
                    "Education: M.Ed. in Science Education (2018).\n"
                ),
            },
        ],
    },
    {
        "query_id": "v2_dm_analytics",
        "job_category": "DIGITAL-MEDIA",
        "job_description": (
            "Growth Marketing & Analytics Manager. Own paid acquisition attribution, "
            "funnel conversion testing, and executive dashboards. Requiring GA4, "
            "Looker, BigQuery, HubSpot, and Braze."
        ),
        "candidates": [
            {
                "candidate_id": "v2_dm_01",
                "relevance_grade": 3,
                "difficulty_tag": "strong_fit_non_it_verbs",
                "resume_text": (
                    "Nora Lindstrom\nEmail: nora.l@example.test | Phone: +1-555-0831\n"
                    "Summary: Growth Marketing Analytics Manager scaling SaaS paid acquisition and lifecycle funnels.\n"
                    "Skills: GA4, Looker, BigQuery, HubSpot, Braze, Attribution Modeling, A/B Testing.\n"
                    "Experience:\n"
                    "- Growth Analytics Manager, PulseMedia (2020 - Present): Tracked multi-touch attribution in GA4 and BigQuery; reported pipeline dashboards in Looker; orchestrated HubSpot and Braze lifecycle campaigns.\n"
                    "Education: B.A. in Marketing Analytics (2018).\n"
                ),
            },
            {
                "candidate_id": "v2_dm_02",
                "relevance_grade": 3,
                "difficulty_tag": "strong_fit_terse_structured",
                "resume_text": (
                    "Karim Benali\nEmail: karim.b@example.test | Phone: +1-555-0832\n"
                    "Growth Marketing & Analytics Manager (2019 - 2025)\n"
                    "Skills: GA4, Looker, BigQuery, HubSpot, Braze.\n"
                    "Roles: Growth Analytics Manager, BrightReach. Digital Analytics Lead, Harbor Media.\n"
                    "Education: B.S. in Marketing (2018).\n"
                ),
            },
            {
                "candidate_id": "v2_dm_03",
                "relevance_grade": 2,
                "difficulty_tag": "partial_fit",
                "resume_text": (
                    "Tessa Nguyen\nEmail: tessa.n@example.test | Phone: +1-555-0833\n"
                    "Summary: Digital Marketing Analyst optimizing web funnels and CRM flows.\n"
                    "Skills: GA4, HubSpot, A/B Testing, Email Campaigns.\n"
                    "Experience:\n"
                    "- Marketing Analyst, ClearPath Digital (2021 - Present): Monitored GA4 event funnels and segmented HubSpot lead nurture cohorts.\n"
                    "Education: B.A. in Communications (2020).\n"
                ),
            },
            {
                "candidate_id": "v2_dm_04",
                "relevance_grade": 2,
                "difficulty_tag": "partial_fit_verbless_bullets",
                "resume_text": (
                    "Diego Fernandez\nEmail: diego.f@example.test | Phone: +1-555-0834\n"
                    "Summary: Lifecycle & BI Specialist in consumer apps.\n"
                    "Skills: Looker, BigQuery, Braze.\n"
                    "Experience:\n"
                    "- Lifecycle Specialist, FitPulse (2021 - 2025): BigQuery retention tables, Looker executive KPIs, Braze push campaigns.\n"
                    "Education: B.S. in Economics (2020).\n"
                ),
            },
            {
                "candidate_id": "v2_dm_05",
                "relevance_grade": 1,
                "difficulty_tag": "weak_adjacent",
                "resume_text": (
                    "Paige Simmons\nEmail: paige.s@example.test | Phone: +1-555-0835\n"
                    "Summary: Social media coordinator posting Instagram reels for local cafes.\n"
                    "Skills: Canva, Instagram, Copywriting, Event Photos.\n"
                    "Experience:\n"
                    "- Social Media Coordinator, BeanTown Cafes (2021 - Present): Scheduled daily posts and photographed seasonal drinks.\n"
                    "Education: B.A. in Media Studies (2020).\n"
                ),
            },
            {
                "candidate_id": "v2_dm_06",
                "relevance_grade": 0,
                "difficulty_tag": "hard_negative_negated",
                "resume_text": (
                    "Eric Johnson\nEmail: eric.j@example.test | Phone: +1-555-0836\n"
                    "Summary: Print flyer distributor exploring digital marketing.\n"
                    "Experience:\n"
                    "- Street Promoter, LocalEvents (2020 - 2025): Handed out paper coupons outside subway stations.\n"
                    "Notes: No experience with GA4, Looker, BigQuery, HubSpot, or Braze.\n"
                ),
            },
            {
                "candidate_id": "v2_dm_07",
                "relevance_grade": 0,
                "difficulty_tag": "hard_negative_keyword_stuffed",
                "resume_text": (
                    "Kevin Brooks\nEmail: kevin.b@example.test | Phone: +1-555-0837\n"
                    "Summary: Summary: GA4, Looker, BigQuery, HubSpot, Braze, Attribution Modeling, A/B Testing.\n"
                    "Skills: GA4, Looker, BigQuery, HubSpot, Braze.\n"
                    "Experience:\n"
                    "- Valet Attendant, Grand Plaza Hotel (2020 - Present): Parked guest sedans, issued claim tickets, and opened car doors.\n"
                    "Education: High School Diploma (2019).\n"
                ),
            },
            {
                "candidate_id": "v2_dm_08",
                "relevance_grade": 0,
                "difficulty_tag": "hard_negative_cross_category",
                "resume_text": (
                    "Dr. Fatima Al-Harbi\nEmail: fatima.h@example.test | Phone: +1-555-0838\n"
                    "Summary: Commercial Airline Pilot with 6,000 flight hours on narrow-body jets.\n"
                    "Skills: Flight Operations, Instrument Rating, Crew Resource Management, ATP License.\n"
                    "Experience:\n"
                    "- First Officer, SkyLine Air (2018 - Present): Operated domestic passenger flights and completed preflight safety briefings.\n"
                    "Education: B.S. in Aviation Science (2016).\n"
                ),
            },
        ],
    },
]
