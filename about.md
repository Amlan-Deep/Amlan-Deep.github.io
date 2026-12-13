---
layout: default
title: About
permalink: /about/
---
<header class="page-header">
  <h1>About</h1>
  <p class="subtitle">AIOps Engineer · SRE &amp; platform reliability · AI &amp; ML research</p>
</header>

<div class="prose">
  <p>
    I’m <strong>{{ site.author.name }}</strong>, an <strong>AIOps Engineer</strong> in Gurgaon, India.
    I design and run reliability programmes for enterprise infrastructure—incidents, observability,
    and automation at scale—and use this site to document SRE work, AI projects, and research.
  </p>

  <h2>SRE &amp; AIOps</h2>
  <p>
    At <strong>McCain Foods</strong> (Jan 2025–present), I architected McCain’s <strong>AIOps programme</strong>
    end-to-end: BigPanda with Grafana, PRTG, Cisco DNA, New Relic, and Azure Monitor, a real-time ServiceNow
    CMDB enrichment pipeline, unified alert schema, and custom correlation—cutting alert noise by
    <strong>65.7%</strong>. I shipped <strong>incident automation (Auto Engagement)</strong> for after-hours
    P1/P2 routing via ServiceNow and Grafana IRM (self-service for infra teams), reducing mean time to
    acknowledge from ~10–12 minutes to <strong>under two minutes</strong> against defined SLAs.
  </p>
  <p>
    Other reliability work includes an <strong>auto-remediation</strong> pilot on Azure Functions (runbook
    orchestration, audit trail, escalation), <strong>Project Hermes</strong> for self-service observability and
    on-call onboarding (Terraform, Grafana Alloy, OpenTelemetry on AKS), and ongoing platform integrations
    for incident response.
  </p>
  <p>
    Before McCain, I interned as a <strong>Data Scientist at Cognitive Care</strong> and as an
    <strong>AI/ML developer at Vibenote</strong> (see AI &amp; research below).
  </p>

  <h2>AI systems &amp; research</h2>
  <p>
    I build <strong>generative AI, LLMs, and agentic systems</strong> for operations workflows:
    the <strong>McCain SRE Agent</strong> (LangGraph multi-agent orchestration, agentic RAG, MCP-style tools,
    natural-language dashboard and alert management—~<strong>49 engineer-hours saved per week</strong>),
    a <strong>KEDB</strong> semantic-search module over ITSM with knowledge-graph clustering (84% known-error
    match rate), agent ontology from Azure/Kubernetes/CSDM data (in development), and
    <strong>Grafana AI Observability</strong> with OpenTelemetry GenAI and LLM-as-a-judge evals.
  </p>
  <p>
    <strong>Research publications:</strong>
  </p>
  <ul>
    <li>
      <strong>Automated Recognition of Hand Gestures from Multichannel EMG Sensor Data Using Time-Frequency Domain Deep Learning for IoT Applications</strong> —
      <em>IEEE Sensors Letters</em> (2024). CNN-based gesture recognition on time–frequency spectrograms;
      92.73% / 80.33% accuracy on two public datasets; IoT web app deployment.
    </li>
    <li>
      <strong>An IoT-enabled Time-Frequency Domain Deep Representation Learning Method for Detection of ALS Using EMG Sensor Data</strong> —
      accepted at <em>IEEE INDICON 2026</em>. TFDDRL for ALS detection (96.85% accuracy).
    </li>
  </ul>

  <h2>Education</h2>
  <p>
    <strong>B.E. in Electronics and Communication</strong>, BITS Pilani (2021–2025).
    <strong>NTSE Scholar</strong> (National Talent Search Examination).
  </p>

  <h2>Technical focus</h2>
  <p>
    AIOps (BigPanda, Grafana IRM, ServiceNow ITSM/CMDB), SRE practices (SLAs, incident management, toil reduction),
    Azure/Kubernetes/Terraform, and agentic AI (LangGraph, RAG, MCP, evals). Languages and ML: Python, PyTorch,
    TensorFlow, and production APIs (OpenAI, Claude).
  </p>

  <h2>Contact &amp; links</h2>
  <ul>
    <li><a href="{{ '/assets/files/Amlan_Resume_Nov2026.pdf' | relative_url }}">Résumé (PDF)</a></li>
    {% if site.author.email != "" %}
      <li><a href="mailto:{{ site.author.email }}">Email</a></li>
    {% endif %}
    {% if site.author.linkedin %}
      <li><a href="{{ site.author.linkedin }}">LinkedIn</a></li>
    {% endif %}
    {% if site.author.github %}
      <li><a href="https://github.com/{{ site.author.github }}">GitHub</a></li>
    {% endif %}
    {% if site.author.scholar %}
      <li><a href="{{ site.author.scholar }}">Google Scholar</a></li>
    {% endif %}
    {% if site.author.orcid %}
      <li><a href="https://orcid.org/{{ site.author.orcid }}">ORCID</a></li>
    {% endif %}
  </ul>
</div>