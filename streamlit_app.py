import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

st.set_page_config(page_title="Diesel Air-Path Statistical Lab",page_icon="⚙️",layout="wide")
st.markdown("""
<style>
.stApp{background:#0b1422;color:#eef5fb}
[data-testid="stHeader"]{background:rgba(0,0,0,0)}
.hero{padding:1.5rem 0 1rem 0}
.kicker{color:#35c6d4;font-weight:800;letter-spacing:2px;font-size:.8rem}
h1,h2,h3{color:#f3f7fb}
div[data-testid="stMetric"]{background:#101e30;border:1px solid #263a52;padding:16px;border-radius:12px}
</style>
""",unsafe_allow_html=True)

st.markdown('<div class="hero"><div class="kicker">INTELLIGENT STATISTICAL MODELLING</div><h1>Diesel Air-Path Statistical Lab</h1><p>Explore how Variable Geometry Turbocharger (VGT) position relates to Manifold Absolute Pressure (MAP).</p></div>',unsafe_allow_html=True)
st.markdown("### Analysis workflow")
c1,c2,c3=st.columns(3)
c1.markdown("**01 · INPUT**\n\nLoad a CSV or Excel dataset.")
c2.markdown("**02 · ANALYSE**\n\nCompare linear and polynomial regression.")
c3.markdown("**03 · PREDICT**\n\nEstimate output values from a selected input.")

default_path=Path("data/Primary_VGT_MAP_Dataset_91_Observations.csv")
uploaded=st.file_uploader("Upload your own CSV or Excel dataset (optional)",type=["csv","xlsx","xls"])
try:
    if uploaded is not None:
        df=pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
        dataset_label=uploaded.name
    elif default_path.exists():
        df=pd.read_csv(default_path); dataset_label="Primary VGT–MAP dataset (91 observations)"
    else:
        df=None; dataset_label="No dataset"
except Exception as exc:
    st.error(f"Could not read dataset: {exc}"); st.stop()

if df is None:
    st.warning("Upload a dataset to begin.")
    st.stop()
numeric=df.select_dtypes(include="number").columns.tolist()
if len(numeric)<2:
    st.error("The dataset must contain at least two numeric columns."); st.stop()

st.caption(f"Dataset: {dataset_label} · {len(df)} rows")
with st.expander("Preview dataset"):
    st.dataframe(df.head(12),use_container_width=True)

left,right=st.columns(2)
with left:
    xcol=st.selectbox("Input variable (X)",numeric,index= numeric.index("VGT_Position_percent") if "VGT_Position_percent" in numeric else 0)
with right:
    default_y=numeric.index("MAP_kPa") if "MAP_kPa" in numeric else min(1,len(numeric)-1)
    ycol=st.selectbox("Output variable (Y)",numeric,index=default_y)

data=df[[xcol,ycol]].apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
if xcol==ycol:
    st.error("Choose two different variables."); st.stop()
if len(data)<5:
    st.error("At least five valid data pairs are required."); st.stop()

X=data[[xcol]].to_numpy(float); y=data[ycol].to_numpy(float)
models={}; rows=[]
for name,degree in [("Linear Regression",1),("Polynomial Order 2",2),("Polynomial Order 3",3)]:
    model=make_pipeline(PolynomialFeatures(degree=degree,include_bias=False),LinearRegression())
    model.fit(X,y); pred=model.predict(X); models[name]=model
    rows.append({"Model":name,"R²":r2_score(y,pred),"RMSE":float(np.sqrt(mean_squared_error(y,pred)))})
metrics=pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
best=metrics.iloc[0]
m1,m2,m3=st.columns(3)
m1.metric("Observations",f"{len(data)}")
m2.metric("Best in-sample model",str(best["Model"]))
m3.metric("Lowest in-sample RMSE",f'{best["RMSE"]:.4f}')
st.markdown("### Model comparison")
st.dataframe(metrics.style.format({"R²":"{:.5f}","RMSE":"{:.4f}"}),use_container_width=True,hide_index=True)

grid=np.linspace(X.min(),X.max(),300).reshape(-1,1)
fig,ax=plt.subplots(figsize=(10,5),facecolor="#0b1422")
ax.set_facecolor("#101e30")
ax.scatter(X[:,0],y,color="#f5f8fc",s=24,label="Observed data",zorder=3)
for (name,model),color in zip(models.items(),["#35c6d4","#f3a64a","#8b9dff"]):
    ax.plot(grid[:,0],model.predict(grid),color=color,lw=2.3,label=name)
ax.set_xlabel(xcol,color="white"); ax.set_ylabel(ycol,color="white")
ax.set_title("Observed data and fitted regression curves",color="white")
ax.tick_params(colors="#aabbd0"); ax.grid(alpha=.15); ax.legend(facecolor="#14253a",labelcolor="white")
fig.tight_layout()
st.pyplot(fig,use_container_width=True)
plt=None

st.markdown("### Prediction")
default_value=float(np.median(X))
input_value=st.number_input(f"Enter {xcol}",value=default_value)
predictions=pd.DataFrame([{"Model":name,f"Predicted {ycol}":float(model.predict(np.array([[input_value]]))[0])} for name,model in models.items()])
st.dataframe(predictions.style.format({f"Predicted {ycol}":"{:.4f}"}),use_container_width=True,hide_index=True)
st.info("Metrics are calculated on the same observations used to fit each model (in-sample). Independent validation is required to assess generalisation.")
st.caption("PBL: Intelligent Statistical Analysis of Diesel Engine Air Path")
