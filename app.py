import os
import gradio as gr
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

def read_data(file):
    if file is None: raise gr.Error("Upload a CSV or Excel dataset first.")
    path=file if isinstance(file,str) else file.name
    df=pd.read_csv(path) if path.lower().endswith(".csv") else pd.read_excel(path)
    if df.empty: raise gr.Error("The dataset is empty.")
    return df

def load_data(file):
    df=read_data(file); cols=df.select_dtypes(include="number").columns.tolist()
    if len(cols)<2: raise gr.Error("At least two numeric columns are required.")
    return df.head(10),gr.update(choices=cols,value=cols[0]),gr.update(choices=cols,value=cols[1]),f"Loaded {len(df)} observations."

def analyse(file,xcol,ycol,xval):
    df=read_data(file)
    if not xcol or not ycol or xcol==ycol: raise gr.Error("Choose two different numeric columns.")
    data=df[[xcol,ycol]].apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
    if len(data)<5: raise gr.Error("At least five valid data pairs are required.")
    X=data[[xcol]].to_numpy(float); y=data[ycol].to_numpy(float); models={}; rows=[]
    for name,degree in [("Linear Regression",1),("Polynomial Order 2",2),("Polynomial Order 3",3)]:
        model=make_pipeline(PolynomialFeatures(degree=degree,include_bias=False),LinearRegression())
        model.fit(X,y); pred=model.predict(X); models[name]=model
        rows.append({"Model":name,"R²":r2_score(y,pred),"RMSE":float(np.sqrt(mean_squared_error(y,pred)))})
    metrics=pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    grid=np.linspace(X.min(),X.max(),300).reshape(-1,1)
    fig,ax=plt.subplots(figsize=(9,5),facecolor="#0b1422"); ax.set_facecolor("#101e30")
    ax.scatter(X[:,0],y,color="#f5f8fc",s=22,label="Observed data")
    for (name,model),color in zip(models.items(),["#35c6d4","#f3a64a","#8b9dff"]):
        ax.plot(grid[:,0],model.predict(grid),color=color,lw=2.3,label=name)
    ax.set_xlabel(xcol,color="white"); ax.set_ylabel(ycol,color="white")
    ax.set_title("Observed data and fitted regression curves",color="white")
    ax.tick_params(colors="#aabbd0"); ax.grid(alpha=.15); ax.legend(facecolor="#14253a",labelcolor="white"); fig.tight_layout()
    try: value=float(xval)
    except (TypeError,ValueError):
        plt.close(fig); raise gr.Error("Enter a valid numeric prediction input.")
    predictions=pd.DataFrame([{"Model":name,f"Predicted {ycol}":float(model.predict(np.array([[value]]))[0])} for name,model in models.items()])
    summary=f"{len(data)} valid observations analysed. {metrics.iloc[0]['Model']} has the lowest in-sample RMSE. Independent validation is needed to assess generalisation."
    return metrics,fig,predictions,summary

css=".gradio-container{background:#0b1422!important;color:#eaf2f8!important;max-width:1200px!important}footer{display:none!important}.block,.form,.panel{background:#101e30!important;border:1px solid #263a52!important;border-radius:14px!important}button.primary{background:#1878b8!important;border:0!important}"
with gr.Blocks(title="Diesel Air-Path Statistical Lab",theme=gr.themes.Soft(primary_hue="cyan",neutral_hue="slate"),css=css) as demo:
    gr.Markdown("# Diesel Air-Path Statistical Lab\nExplore the relationship between VGT position and manifold absolute pressure (MAP).")
    with gr.Row():
        with gr.Column():
            upload=gr.File(label="Upload CSV or Excel dataset",file_types=[".csv",".xlsx",".xls"],type="filepath")
            load=gr.Button("Load dataset"); status=gr.Textbox(label="Dataset status",interactive=False)
            x=gr.Dropdown(label="Input variable (X)",choices=[]); y=gr.Dropdown(label="Output variable (Y)",choices=[])
            val=gr.Number(label="Input value for prediction",value=50); run=gr.Button("Run regression analysis",variant="primary")
        with gr.Column(): preview=gr.Dataframe(label="Dataset preview",interactive=False)
    metrics=gr.Dataframe(label="In-sample model comparison",interactive=False)
    plot=gr.Plot(label="Regression curves")
    predictions=gr.Dataframe(label="Predictions",interactive=False)
    summary=gr.Textbox(label="Analysis summary",interactive=False)
    load.click(load_data,[upload],[preview,x,y,status])
    run.click(analyse,[upload,x,y,val],[metrics,plot,predictions,summary])

app=FastAPI(title="Diesel Air-Path Statistical Lab")
app=gr.mount_gradio_app(app,demo,path="/lab")
@app.get("/",response_class=HTMLResponse)
def home():
    return """<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="theme-color" content="#0b1422"><title>Diesel Air-Path Statistical Lab</title><style>*{box-sizing:border-box}body{margin:0;background:#0b1422;color:#eef5fb;font-family:Inter,system-ui,Segoe UI,sans-serif}.wrap{max-width:1100px;margin:auto;padding:54px 24px}.tag{color:#35c6d4;font-size:12px;font-weight:800;letter-spacing:2px}h1{font-size:clamp(36px,6vw,64px);line-height:1.05;margin:18px 0}.lead{color:#a9bbce;font-size:18px;line-height:1.6;max-width:720px}.btn{display:inline-block;margin:22px 0;padding:14px 22px;border-radius:10px;background:linear-gradient(90deg,#1878b8,#25b8c8);color:white;text-decoration:none;font-weight:700}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:24px 0}.card{background:#101e30;border:1px solid #263a52;border-radius:15px;padding:20px}.card p{color:#a9bbce;line-height:1.5}iframe{width:100%;height:1200px;border:1px solid #263a52;border-radius:15px;background:#101e30}@media(max-width:700px){.grid{grid-template-columns:1fr}.wrap{padding:30px 16px}iframe{height:1500px}}</style></head><body><main class="wrap"><div class="tag">INTELLIGENT STATISTICAL MODELLING</div><h1>Understand the air path.<br><span style="color:#35c6d4">Model the pressure.</span></h1><p class="lead">An interactive engineering analytics workspace for exploring how Variable Geometry Turbocharger (VGT) position relates to Manifold Absolute Pressure (MAP).</p><a class="btn" href="#lab">Launch analysis ↓</a><section class="grid"><article class="card"><b>01 · INPUT</b><h3>Load your dataset</h3><p>Upload CSV or Excel data and select the variables.</p></article><article class="card"><b>02 · ANALYSE</b><h3>Compare regression</h3><p>Fit linear and polynomial models and compare R² and RMSE.</p></article><article class="card"><b>03 · PREDICT</b><h3>Estimate MAP</h3><p>Enter a VGT position and inspect model-based estimates.</p></article></section><h2 id="lab">Interactive regression workspace</h2><iframe src="/lab" title="Diesel Air-Path regression application"></iframe></main></body></html>"""

@app.get("/manifest.webmanifest")
def manifest():
    return {"name":"Diesel Air-Path Statistical Lab","short_name":"Diesel Air-Path","description":"Interactive regression analysis of diesel engine air-path data.","start_url":"/","display":"standalone","background_color":"#0b1422","theme_color":"#0b1422"}

@app.get("/service-worker.js")
def service_worker():
    return HTMLResponse("const CACHE='diesel-air-path-v1'; self.addEventListener('install',e=>e.waitUntil(caches.open(CACHE).then(c=>c.addAll(['/','/manifest.webmanifest'])))); self.addEventListener('fetch',e=>{if(e.request.method!=='GET')return;e.respondWith(fetch(e.request).catch(()=>caches.match(e.request)));});",media_type="application/javascript")

if __name__=="__main__":
    import uvicorn
    uvicorn.run(app,host="0.0.0.0",port=int(os.environ.get("PORT",10000)))
