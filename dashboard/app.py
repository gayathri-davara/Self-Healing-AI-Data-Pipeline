import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Self-Healing AI Pipeline",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

RESULTS = Path("results")

COLORS = {
    "background": "#0B1120",
    "panel": "#131D2E",
    "blue": "#38BDF8",
    "green": "#22C55E",
    "amber": "#F59E0B",
    "red": "#EF4444",
    "grey": "#94A3B8",
    "text": "#E2E8F0"
}

st.markdown("""
<style>
.stApp { background-color: #0B1120; color: #E2E8F0; }
[data-testid="stSidebar"] { background-color: #111B2B; }
.block-container { padding-top: 2rem; max-width: 1500px; }
h1, h2, h3,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stHeader"] {
    color: #F8FAFC !important;
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
    color: #CBD5E1;
}
[data-testid="stMetric"] {
    background: #131D2E;
    border: 1px solid #26364D;
    padding: 18px;
    border-radius: 12px;
}
[data-testid="stMetricLabel"] { color: #94A3B8; }
[data-testid="stMetricValue"] { color: #F1F5F9; }
div[data-testid="stCaptionContainer"] { color: #94A3B8; }

[data-testid="stHeader"] {
    background-color: #0B1120 !important;
}
[data-testid="stToolbar"] {
    background-color: #0B1120 !important;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------
@st.cache_data
def load_csv(name):
    path = RESULTS / f"{name}.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_events():
    path = RESULTS / "adaptive_events.jsonl"
    if not path.exists():
        return []
    events = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return events


baseline = load_csv("baseline")
adaptive = load_csv("adaptive")
events = load_events()

if baseline.empty or adaptive.empty:
    st.error("Baseline or adaptive CSV is missing. Check the results folder.")
    st.stop()


# --------------------------------------------------
# CALCULATIONS
# --------------------------------------------------
def phase_metrics(df, phase):
    data = df.iloc[30:]
    data = data[data["phase"] == phase]

    if data.empty:
        return {"wait": 0, "speed": 0, "steps": 0}

    return {
        "wait": data["wait_ms"].sum() / data["step_ms"].sum() * 100,
        "speed": data["images_per_s"].median(),
        "steps": len(data)
    }


base_normal = phase_metrics(baseline, "normal")
base_stress = phase_metrics(baseline, "stress")
adapt_normal = phase_metrics(adaptive, "normal")
adapt_stress = phase_metrics(adaptive, "stress")

accuracy_baseline = 70.42
accuracy_adaptive = 68.84


# --------------------------------------------------
# CHART HELPERS
# --------------------------------------------------
def chart_layout(fig, title, y_title):
    fig.update_layout(
        title=title,
        height=360,
        paper_bgcolor=COLORS["panel"],
        plot_bgcolor=COLORS["panel"],
        font=dict(color=COLORS["text"]),
        margin=dict(l=35, r=25, t=55, b=35),
        xaxis_title="Training step",
        yaxis_title=y_title,
        legend=dict(orientation="h", y=1.12),
        hovermode="x unified"
    )
    fig.update_xaxes(gridcolor="#26364D")
    fig.update_yaxes(gridcolor="#26364D")
    return fig


def add_stress_band(fig, df):
    stress = df[df["phase"] == "stress"]
    if not stress.empty:
        fig.add_vrect(
            x0=stress["step"].min(),
            x1=stress["step"].max(),
            fillcolor=COLORS["amber"],
            opacity=0.10,
            line_width=0,
            annotation_text="CPU overload",
            annotation_position="top left"
        )


def line_chart(column, title, y_title):
    fig = go.Figure()

    for name, df, color in [
        ("Baseline", baseline, COLORS["grey"]),
        ("Adaptive", adaptive, COLORS["blue"])
    ]:
        fig.add_trace(go.Scatter(
            x=df["step"],
            y=df[column],
            mode="lines",
            name=name,
            line=dict(color=color, width=1.8)
        ))

    add_stress_band(fig, adaptive)
    return chart_layout(fig, title, y_title)


def provenance(label):
    st.caption(f"DATA STATUS · {label}")


# --------------------------------------------------
# PAGE 1: OVERVIEW
# --------------------------------------------------
def overview():
    st.title("⚡ Self-Healing AI Data Pipeline")
    st.caption("Performance monitoring · Bottleneck detection · Adaptive recovery")

    st.subheader("Experiment overview")
    st.write(
        "Comparison of a standard training pipeline and an adaptive pipeline "
        "under normal operation and simulated CPU overload."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baseline throughput", f"{base_normal['speed']:.0f} img/s")
    c2.metric("Overload throughput", f"{base_stress['speed']:.0f} img/s")
    c3.metric("Baseline wait share", f"{base_normal['wait']:.1f}%")
    c4.metric("Overload wait share", f"{base_stress['wait']:.1f}%")

    provenance("MEASURED · CSV")

    st.divider()
    st.subheader("Experiment verdict")

    st.markdown("""
    - The CPU overload increased data waiting.
    - The baseline pipeline experienced a throughput reduction.
    - The adaptive controller detected slowdowns and attempted recovery.
    - One of the two recorded overload episodes resulted in a kept adjustment.
    """)

    st.subheader("Recovery result")
    a, b, c = st.columns(3)
    a.metric("Overload episodes", "2")
    b.metric("Successful kept adjustments", "1")
    c.metric("Recovery steps", "40", help="Steps from detection to the kept adjustment in the successful episode.")

    provenance("DERIVED · ADAPTIVE EVENT LOG")

    st.info(
        "Accuracy: baseline 70.42%, adaptive 68.84%. "
        "These are single-run results, not repeated statistical comparisons."
    )


# --------------------------------------------------
# PAGE 2: ARCHITECTURE
# --------------------------------------------------
def architecture():
    st.title("Pipeline Architecture")
    st.caption("How data moves through the self-healing system")

    st.markdown("""
    <div style="background:#131D2E;padding:25px;border-radius:14px;
                border:1px solid #26364D;text-align:center">
      <div style="padding:15px;background:#1E3A5F;border-radius:8px">
        📁 <b>Imagenette Dataset</b>
      </div>
      <div style="font-size:25px;padding:8px">↓</div>
      <div style="padding:15px;background:#1E3A5F;border-radius:8px">
        ⚙️ <b>Data Feeder</b><br>Loading and augmentation
      </div>
      <div style="font-size:25px;padding:8px">↓</div>
      <div style="padding:15px;background:#1E3A5F;border-radius:8px">
        🖥️ <b>GPU Training</b><br>Model forward and backward pass
      </div>
      <div style="font-size:25px;padding:8px">↓</div>
      <div style="padding:15px;background:#334155;border-radius:8px">
        📊 <b>Monitor</b><br>Collect performance metrics
      </div>
      <div style="font-size:25px;padding:8px">↓</div>
      <div style="padding:15px;background:#334155;border-radius:8px">
        🔍 <b>Diagnose</b><br>Identify slowdown cause
      </div>
      <div style="font-size:25px;padding:8px">↓</div>
      <div style="padding:15px;background:#164E3B;border-radius:8px">
        🧠 <b>Controller</b><br>Try adjustment, evaluate, keep or rollback
      </div>
      <div style="font-size:25px;padding:8px">↓</div>
      <div style="padding:15px;background:#164E3B;border-radius:8px">
        🔁 <b>Recovery Memory</b><br>Record recovery decisions
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.warning(
        "ILLUSTRATIVE: This is a conceptual architecture diagram, "
        "not a live execution trace."
    )


# --------------------------------------------------
# PAGE 3: BOTTLENECK ANALYSIS
# --------------------------------------------------
def bottleneck():
    st.title("Bottleneck Analysis")
    st.caption("Normal operation compared with CPU overload")

    fig = go.Figure()
    categories = ["Normal", "CPU overload"]

    fig.add_trace(go.Bar(
        name="Baseline wait share",
        x=categories,
        y=[base_normal["wait"], base_stress["wait"]],
        marker_color=COLORS["grey"]
    ))
    fig.add_trace(go.Bar(
        name="Adaptive wait share",
        x=categories,
        y=[adapt_normal["wait"], adapt_stress["wait"]],
        marker_color=COLORS["blue"]
    ))
    fig.update_layout(
        barmode="group",
        title="Data wait share",
        yaxis_title="Wait share (%)",
        height=380,
        paper_bgcolor=COLORS["panel"],
        plot_bgcolor=COLORS["panel"],
        font=dict(color=COLORS["text"])
    )
    st.plotly_chart(fig, use_container_width=True)

    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        name="Baseline",
        x=categories,
        y=[base_normal["speed"], base_stress["speed"]],
        marker_color=COLORS["grey"]
    ))
    fig2.add_trace(go.Bar(
        name="Adaptive",
        x=categories,
        y=[adapt_normal["speed"], adapt_stress["speed"]],
        marker_color=COLORS["blue"]
    ))
    fig2.update_layout(
        barmode="group",
        title="Median throughput by phase",
        yaxis_title="Images per second",
        height=380,
        paper_bgcolor=COLORS["panel"],
        plot_bgcolor=COLORS["panel"],
        font=dict(color=COLORS["text"])
    )
    st.plotly_chart(fig2, use_container_width=True)

    provenance("DERIVED FROM MEASURED CSV")

    st.plotly_chart(
        line_chart("wait_ms", "Data waiting over training steps", "Wait (ms)"),
        use_container_width=True
    )


# --------------------------------------------------
# PAGE 4: RECOVERY TIMELINE
# --------------------------------------------------
def recovery():
    st.title("Recovery Timeline")
    st.caption("Recorded decisions made by the adaptive controller")

    if not events:
        st.warning("No adaptive event log found.")
        return

    event_types = sorted(set(e.get("kind", "unknown") for e in events))
    selected = st.multiselect(
        "Filter event types",
        event_types,
        default=event_types
    )

    filtered = [e for e in events if e.get("kind") in selected]

    event_colors = {
        "detect": COLORS["amber"],
        "try": COLORS["blue"],
        "keep": COLORS["green"],
        "rollback": COLORS["red"],
        "restore": COLORS["grey"],
        "give_up": COLORS["red"]
    }

    for e in filtered:
        kind = e.get("kind", "unknown")
        color = event_colors.get(kind, COLORS["grey"])
        st.markdown(
            f"<div style='background:#131D2E;border-left:4px solid {color};"
            f"padding:12px 16px;margin:8px 0;border-radius:6px'>"
            f"<b>Step {e.get('step', '?')} · {kind.upper()}</b><br>"
            f"{e.get('message', '')}</div>",
            unsafe_allow_html=True
        )

    st.subheader("Throughput during adaptive training")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=adaptive["step"],
        y=adaptive["images_per_s"],
        mode="lines",
        name="Adaptive throughput",
        line=dict(color=COLORS["blue"])
    ))

    for e in events:
        if e.get("kind") == "detect":
            fig.add_vline(
                x=e["step"],
                line_dash="dash",
                line_color=COLORS["amber"]
            )
        elif e.get("kind") == "keep":
            fig.add_vline(
                x=e["step"],
                line_dash="dash",
                line_color=COLORS["green"]
            )

    add_stress_band(fig, adaptive)
    st.plotly_chart(
        chart_layout(fig, "Adaptive throughput and recovery events", "Images/s"),
        use_container_width=True
    )

    st.subheader("Recorded event details")
    st.dataframe(pd.DataFrame(events), use_container_width=True, hide_index=True)

    st.info(
        "The successful kept adjustment occurred 40 training steps after detection. "
        "The recorded recovery time was approximately 444.4 seconds."
    )


# --------------------------------------------------
# PAGE 5: HARDWARE MONITORING
# --------------------------------------------------
def hardware():
    st.title("Hardware Monitoring")
    st.caption("Recorded CPU and GPU metrics")

    st.plotly_chart(
        line_chart("cpu_percent", "CPU utilisation", "CPU (%)"),
        use_container_width=True
    )
    st.plotly_chart(
        line_chart("gpu_util", "GPU utilisation", "GPU (%)"),
        use_container_width=True
    )

    st.subheader("Final recorded configuration")
    last = adaptive.iloc[-1]
    a, b, c = st.columns(3)
    a.metric("Workers", int(last["workers"]))
    b.metric("Augmentation", str(last["aug"]).upper())
    c.metric("GPU", "RTX 5060 Ti · 16 GB")

    provenance("CSV METRICS + CONFIGURATION")

    st.warning(
        "RAM usage and GPU memory usage were not recorded in the experiment CSV files. "
        "They cannot be compared from these results."
    )


# --------------------------------------------------
# PAGE 6: RESULTS COMPARISON
# --------------------------------------------------
def results():
    st.title("Results Comparison")
    st.caption("Baseline versus adaptive training")

    comparison = pd.DataFrame({
        "Metric": [
            "Normal throughput (images/s)",
            "Overload throughput (images/s)",
            "Normal wait share (%)",
            "Overload wait share (%)",
            "Validation accuracy (%)"
        ],
        "Baseline": [
            base_normal["speed"],
            base_stress["speed"],
            base_normal["wait"],
            base_stress["wait"],
            accuracy_baseline
        ],
        "Adaptive": [
            adapt_normal["speed"],
            adapt_stress["speed"],
            adapt_normal["wait"],
            adapt_stress["wait"],
            accuracy_adaptive
        ]
    })

    st.dataframe(
        comparison.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Validation accuracy")
    a, b = st.columns(2)
    a.metric("Baseline", f"{accuracy_baseline:.2f}%")
    b.metric("Adaptive", f"{accuracy_adaptive:.2f}%")

    st.caption(
        "Accuracy values are from the saved training summaries. "
        "Each configuration was run once; no statistical significance is established."
    )

    st.subheader("Throughput comparison")
    st.plotly_chart(
        line_chart(
            "images_per_s",
            "Images processed per second",
            "Images/s"
        ),
        use_container_width=True
    )

    st.info(
        "Hand-tuned comparison is pending. The incomplete default.csv is intentionally excluded."
    )


# --------------------------------------------------
# PAGE 7: WORKFLOW
# --------------------------------------------------
def workflow():
    st.title("Project Workflow")
    st.caption("How to reproduce the experiments")

    steps = [
        ("01", "Prepare dataset", "python prepare_data.py"),
        ("02", "Run baseline", "python train_baseline.py --workers 2 --name baseline"),
        ("03", "Run adaptive", "python train_adaptive.py --workers 2 --name adaptive"),
        ("04", "Inspect bottleneck", "python check_problem.py results/baseline.csv"),
        ("05", "Launch dashboard", "streamlit run dashboard/app.py")
    ]

    for number, heading, command in steps:
        with st.container(border=True):
            st.markdown(f"### {number} · {heading}")
            st.code(command, language="powershell")

    st.subheader("Important output files")
    st.write("""
    - `baseline.csv` — baseline performance measurements
    - `adaptive.csv` — adaptive performance measurements
    - `adaptive_events.jsonl` — controller decisions
    - `adaptive_memory.json` — recorded recovery decision memory
    - `baseline_summary.json` and `adaptive_summary.json` — training summaries
    """)


# --------------------------------------------------
# PAGE 8: SUMMARY
# --------------------------------------------------
def summary():
    st.title("Experiment Summary")

    st.subheader("What this project demonstrated")
    st.success(
        "The experiment reproduced a data-loading bottleneck under CPU overload."
    )

    st.markdown("""
    **Implemented**
    - Baseline training pipeline
    - Adaptive monitoring and diagnosis
    - Controller adjustment trials
    - Keep and rollback decisions
    - Recovery event logging

    **Observed**
    - Increased waiting during overload
    - Two recorded adaptive overload episodes
    - One successful kept adjustment
    - One episode where attempted adjustments were rolled back

    **Not demonstrated by the current measurements**
    - Consistent accuracy improvement
    - RAM or GPU-memory reduction
    - Repeated-run statistical significance
    - A completed hand-tuned comparison
    """)

    st.subheader("Next steps")
    st.markdown("""
    1. Complete a fair hand-tuned comparison.
    2. Repeat experiments with multiple random seeds.
    3. Add RAM and GPU-memory measurements.
    4. Capture dashboard screenshots.
    5. Document results and publish the project on GitHub.
    """)

    st.caption("Evidence: saved baseline/adaptive CSV files and adaptive event log.")


# --------------------------------------------------
# NAVIGATION
# --------------------------------------------------
pages = [
    st.Page(overview, title="Overview", icon="📊", default=True),
    st.Page(architecture, title="Architecture", icon="🏗️"),
    st.Page(bottleneck, title="Bottleneck Analysis", icon="🔍"),
    st.Page(recovery, title="Recovery Timeline", icon="🔄"),
    st.Page(hardware, title="Hardware Monitoring", icon="🖥️"),
    st.Page(results, title="Results Comparison", icon="📈"),
    st.Page(workflow, title="Workflow", icon="⚙️"),
    st.Page(summary, title="Summary", icon="📝")
]

st.sidebar.title("⚡ Pipeline Monitor")
st.sidebar.caption("Self-Healing AI Data Pipeline")
st.sidebar.divider()

navigation = st.navigation(pages)
navigation.run()
