---
layout: default
title: About
permalink: /about/
---
<header class="page-header">
  <h1>About</h1>
  <p class="subtitle">AI Engineer (SRE) · Generative &amp; agentic AI · AIOps · ML research</p>
</header>

<div class="prose">
  <p>
    I’m <strong>{{ site.author.name }}</strong>, an AI Engineer in Site Reliability Engineering
    based in Gurgaon, India. I build production generative AI, large language model (LLM),
    and agentic systems alongside AIOps and observability platforms for enterprise infrastructure.
    This site is where I share projects, research, and notes from that work.
  </p>

  <h2>What I do</h2>
  <p>
    At <strong>McCain Foods</strong> (Jan 2025–present), I work on SRE and AI for global infrastructure operations.
    Highlights include the <strong>McCain SRE Agent</strong>—a multi-agent assistant built with LangGraph, agentic RAG,
    and MCP-style tool integrations that saves on the order of <strong>49 engineer-hours per week</strong>—and an
    end-to-end <strong>AIOps programme</strong> (BigPanda, Grafana, ServiceNow, Azure, and more) that reduced alert noise
    by <strong>65.7%</strong> and cut mean time to acknowledge (MTTA) for critical incidents from roughly 10–12 minutes
    to under two minutes. I also lead work on semantic search over ITSM data (KEDB), agent ontology and knowledge graphs,
    Grafana AI observability with OpenTelemetry GenAI, auto-remediation on Azure Functions, and self-service reliability
    onboarding (Project Hermes).
  </p>
  <p>
    Before McCain, I interned as a <strong>Data Scientist at Cognitive Care</strong> (diabetic retinopathy detection with
    ResNet50) and as an <strong>AI/ML developer at Vibenote</strong> (CNN-based audio source separation and classification).
  </p>

  <h2>Education</h2>
  <p>
    <strong>B.E. in Electronics and Communication</strong>, BITS Pilani (2021–2025).
    NTSE Scholar (National Talent Search Examination, 2019).
  </p>

  <h2>Research</h2>
  <ul>
    <li>
      <strong>Automated Recognition of Hand Gestures from Multichannel EMG Sensor Data Using Time-Frequency Domain Deep Learning for IoT Applications</strong> —
      <em>IEEE Sensors Letters</em> (2024). CNN-based gesture recognition on time–frequency spectrograms (92.73% / 80.33% accuracy on two public datasets); deployed as a web app for IoT use cases.
    </li>
    <li>
      <strong>An IoT-enabled Time-Frequency Domain Deep Representation Learning Method for Detection of ALS Using EMG Sensor Data</strong> —
      accepted at <em>IEEE INDICON 2026</em>. Wavelet synchrosqueezing representation learning (TFDDRL) for ALS detection from EMG (96.85% accuracy).
    </li>
  </ul>

  <h2>Technical focus</h2>
  <p>
    Agentic AI (LangGraph, MCP, RAG, evals), LLM observability, AIOps and incident automation, Azure/Kubernetes,
    and classical ML (PyTorch, TensorFlow). Day-to-day stack spans Python, OpenAI and Claude APIs, Grafana, ServiceNow,
    BigPanda, Terraform, and more.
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