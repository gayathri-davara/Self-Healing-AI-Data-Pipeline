"""Live view of a run.  From the project folder:  streamlit run dashboard/app.py"""
import glob
import json
import os

import pandas as pd
import streamlit as st

st.title("Self-healing data pipeline")
files = sorted(glob.glob("results/*.csv"), key=os.path.getmtime, reverse=True)
if not files:
    st.info("No runs yet. Start train_adaptive.py first.")
    st.stop()
path = st.selectbox("Run", files)


@st.fragment(run_every=2)
def show():
    df = pd.read_csv(path)
    if df.empty:
        return
    last = df.iloc[-1]
    a, b, c = st.columns(3)
    a.metric("Images / s", f"{df.images_per_s.tail(20).mean():.0f}")
    b.metric("Workers", int(last.workers))
    c.metric("Augmentation", str(last.aug).upper())
    for column, title in [("wait_ms", "Data wait (ms)"), ("images_per_s", "Images per second"),
                          ("cpu_percent", "CPU usage (%)")]:
        st.subheader(title)
        st.line_chart(df.set_index("step")[column])
    events = path.replace(".csv", "_events.jsonl")
    if os.path.exists(events):
        with open(events) as f:
            rows = [json.loads(line) for line in f if line.endswith("\n")]
        st.subheader("What the pipeline did")
        for e in reversed(rows):
            st.write(f"**Step {e['step']}**: {e['message']}")


show()
