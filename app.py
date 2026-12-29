"""A read-only inspector for the bundled synthetic holdout predictions."""
from pathlib import Path
import json
import streamlit as st
import pandas as pd

st.set_page_config(page_title="Campaign Response Lab", layout="wide")
root = Path(__file__).resolve().parent / 'results'
st.title('Campaign Response Lab')
st.caption('Synthetic campaigns  /  Seven-day responses  /  Holdout rounds 11 and 12')
if not (root/'summary.json').is_file():
    st.info('Run python pipeline.py to generate holdout data.')
    st.stop()
run = json.loads((root/'summary.json').read_text())
df = pd.read_csv(root/'holdout.csv')
m = run['metrics']
st.subheader("Model evaluation")
a, b, c, d = st.columns(4)
a.metric("Training events", f"{run['train_events']:,}")
b.metric("Holdout events", f"{len(df):,}")
c.metric("ROC AUC", f"{m['roc_auc']:.3f}")
d.metric("Top 20% lift", f"{m['top_quintile_lift']:.2f}×")
st.caption('Lift compares the response rate in the highest-scoring fifth with the full holdout. It does not measure incremental campaign impact.')
st.divider()
channel = st.selectbox('Explore holdout by channel', ['All channels']+sorted(df.channel.unique()))
subset = df if channel == 'All channels' else df[df.channel == channel]
a, b, c = st.columns(3)
a.metric('Selected events', f'{len(subset):,}')
b.metric('Observed rate', f'{subset.responded_7d.mean():.2%}')
c.metric('Predicted rate', f'{subset.probability.mean():.2%}')
st.subheader('Observed and predicted response by score group')
# Equal scores in the highest group follow file order, matching model.evaluate.
ascending = subset.probability.iloc[::-1].rank(method='first').reindex(subset.index)
tmp = subset.assign(quintile=pd.qcut(ascending, 5, labels=['1 · Low','2','3','4','5 · High']))
groups = tmp.groupby('quintile',observed=True)[['responded_7d','probability']].mean()
groups.columns = ['Observed (%)','Predicted (%)']
st.bar_chart(groups*100, stack=False, color=['#16766D','#6E8DBB'])
with st.expander('Data quality and experiment details'):
    st.write("Quarantined rows by reason")
    st.dataframe(pd.Series(run['rejects'], name="Rows"))
    st.write('MLflow run',run['run_id'])
    st.dataframe(pd.DataFrame(run['snapshots']))
    st.json(m)
st.download_button('Download selected predictions', subset.to_csv(index=False), 'predictions.csv', 'text/csv')
