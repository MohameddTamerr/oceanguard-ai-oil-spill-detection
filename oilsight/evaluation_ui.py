"""Streamlit views for fixed, provenance-checked official-test results."""
import io
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import streamlit as st
from oilsight.registry import ROOT, SPECS, BY_KEY
from oilsight.inference import CLASSES, COLORS, rendered
from oilsight import evaluation as ev

ORIGINAL=['U1','U2','D1','D2']
IMPROVED=['V2_A','V3','ENSEMBLE']


@st.cache_data(max_entries=2,show_spinner='Verifying test image/mask pairs and palette…')
def audited(signature):return ev.audit_test()


def get_audit():
    try:return audited(ev.dataset_signature())
    except (OSError,ValueError) as exc:
        st.error(f'Test dataset unavailable or invalid: {exc}');return None


def result(spec,audit,device):
    if not spec.available:return None
    try:return ev.saved_result(spec,audit,device)
    except (OSError,ValueError) as exc:st.error(f'{spec.label}: {exc}');return None


def display_metrics(res):
    m=res['metrics'];cols=st.columns(5)
    labels=[('Test images',str(res['images'])),('mIoU',f"{m['miou']:.2%}"),('Oil IoU',f"{m['iou'][1]:.2%}"),
            ('Oil Dice',f"{m['dice'][1]:.2%}"),('Pixel accuracy',f"{m['accuracy']:.2%}")]
    for col,(name,value) in zip(cols,labels):col.metric(name,value,border=True)
    st.caption(f"Measured inference total: {res['seconds']:.1f} s · {res['seconds']/res['images']:.2f} s/image · {res['ignored_pixels']} unknown RGB pixels excluded")


def plot_confusion(matrix):
    m=np.asarray(matrix);rows=m.sum(1,keepdims=True);norm=np.divide(m,rows,out=np.zeros_like(m,dtype=float),where=rows!=0)
    fig,ax=plt.subplots(figsize=(6,4.7),facecolor='#111d2e');ax.set_facecolor('#111d2e')
    image=ax.imshow(norm,cmap='Blues',vmin=0,vmax=1)
    names=['Sea','Oil','Look-alike','Ships','Land'];ax.set_xticks(range(5),names,rotation=30,ha='right',color='white');ax.set_yticks(range(5),names,color='white')
    ax.set(xlabel='Predicted class',ylabel='Ground truth');ax.xaxis.label.set_color('white');ax.yaxis.label.set_color('white')
    for y in range(5):
        for x in range(5):ax.text(x,y,f'{norm[y,x]:.0%}',ha='center',va='center',color='white' if norm[y,x]>.5 else '#17304a',fontsize=8)
    colorbar=fig.colorbar(image,ax=ax);colorbar.ax.tick_params(colors='white');fig.tight_layout();return fig


def evaluation_page(selected,device,opacity):
    st.title('Model Evaluation')
    st.caption('Official test split (previously evaluated) · fixed checkpoint and inference policy · no training or threshold tuning')
    audit=get_audit()
    if not audit:return
    st.info(f"Verified {audit['images']} image/mask pairs. {audit['unknown_pixels_ignored']} pixels with unknown mask colors are excluded; original files match the dataset manifest.")
    if not selected.available:
        if selected.path and selected.adapter=='ensemble':st.warning(f'Missing checkpoint or required configuration: {selected.path}, {ROOT / "results_fast/optimized_configuration.json"}, or {ROOT / "results_fast/plan.json"}.')
        elif selected.path:st.warning(f'Missing checkpoint: {selected.path}')
        else:st.warning('This architecture has no verified checkpoint path or inference adapter. Add both to the project registry before evaluation.')
        return
    st.markdown(f'**Selected model:** {selected.label}')
    st.caption(f'Inference: {selected.preprocessing}. All models are scored against native-resolution ground-truth pixels; predictions from resized models are restored with nearest-neighbor interpolation.')
    if st.button('Evaluate official test set',type='primary',key='evaluate_selected'):
        bar=st.progress(0,text='Preparing fixed inference-only evaluation…')
        try:
            ev.run_model(selected,audit,device,lambda i,n:bar.progress(i/n,text=f'Evaluated or reused {i}/{n} test images'))
            bar.empty();st.success('Evaluation complete. Predictions and per-scene metrics are saved for reuse.')
        except Exception as exc:bar.empty();st.error(f'Evaluation could not finish: {exc}')
    res=result(selected,audit,device)
    if not res:
        st.info('No complete results for this exact model, device and protocol yet. Use the evaluation button to create them.')
        return
    display_metrics(res)
    m=res['metrics'];columns=st.columns([1,1.1])
    with columns[0]:
        st.subheader('Per-class metrics')
        st.dataframe(pd.DataFrame({'Class':CLASSES,'IoU':m['iou'],'Dice / F1':m['dice']}),hide_index=True,width='stretch',alt='Per-class IoU and Dice')
        st.bar_chart(pd.DataFrame({'IoU':m['iou'],'Dice':m['dice']},index=CLASSES),stack=False,sort=False,y_label='Score',alt='Per-class IoU and Dice comparison')
    with columns[1]:
        st.subheader('Confusion matrix')
        fig=plot_confusion(m['confusion_matrix']);st.pyplot(fig,alt='Confusion matrix normalized by ground-truth class');plt.close(fig)
        st.caption('Rows are true labels; columns are predictions. Percentages are normalized per true class.')
    st.download_button('Download evaluation CSV',ev.export_csv([(selected.label,res)]),file_name='model_evaluation.csv',mime='text/csv')
    st.subheader('Visual evaluation')
    cases=ev.failures(res)
    choice=st.selectbox('Example selection',['Choose image','Oil confused with look-alike','Small ships missed','False-positive oil'])
    if choice=='Choose image':names=audit['files']
    else:
        column={'Oil confused with look-alike':'Oil/look-alike confusion','Small ships missed':'Small-ship pixels missed','False-positive oil':'False-positive oil pixels'}[choice]
        subset=cases[cases[column]>0].sort_values(column,ascending=False)
        names=subset['Image'].tolist()
        st.caption('Small-ship cases have at most 1,024 annotated ship pixels in the image; this is an image-level proxy, not a physical-vessel count.' if choice=='Small ships missed' else 'Images are ordered by actual error-pixel count.')
    if not names:st.info('No cases of this type were found in the saved predictions.');return
    name=st.selectbox('Official test image',names)
    try:
        image,truth=ev.test_case(name);ids=ev.prediction(selected,audit,device,name)
        target=np.full((*truth.shape,3),128,dtype=np.uint8);valid=truth<5;target[valid]=COLORS[truth[valid]]
        pred,overlay=rendered(image,ids,opacity)
        for col,title,picture in zip(st.columns(4),['SAR image','Ground truth','Predicted mask','Overlay'],[image,Image.fromarray(target),pred,overlay]):
            with col:
                st.markdown(f'**{title}**');st.image(picture,width='stretch',alt=f'{title} for {name}')
        st.caption('Gray ground-truth pixels represent unknown colors and are excluded from metrics.')
        st.dataframe(cases[cases['Image']==name],hide_index=True,width='stretch',alt='Error counts for selected test image')
    except (OSError,ValueError) as exc:st.error(str(exc))


def comparison_page(device,opacity):
    st.title('Official Test Comparisons')
    st.caption('Previously evaluated official test split. Fixed configurations; no model selection or threshold tuning on these results.')
    audit=get_audit()
    if not audit:return
    group=st.radio('Comparison',['Original Assignment Experiments','Improved Models'],horizontal=True)
    keys=ORIGINAL if group=='Original Assignment Experiments' else IMPROVED
    specs=[BY_KEY[k] for k in keys]
    if st.button('Evaluate missing results',key='evaluate_group'):
        for spec in specs:
            if not spec.available:st.warning(f'{spec.label}: {spec.status}');continue
            if result(spec,audit,device):continue
            bar=st.progress(0,text=f'{spec.label}: preparing…')
            try:ev.run_model(spec,audit,device,lambda i,n:bar.progress(i/n,text=f'{spec.label}: {i}/{n}'));bar.empty()
            except Exception as exc:bar.empty();st.error(f'{spec.label}: {exc}')
    records=[];saved=[]
    for spec in specs:
        r=result(spec,audit,device)
        if not r:records.append({'Model':spec.label,'Status':'Not evaluated'});continue
        m=r['metrics'];records.append({'Model':spec.label,'Status':'Complete','Images':r['images'],
            'mIoU':m['miou'],'Oil IoU':m['iou'][1],'Oil Dice':m['dice'][1],
            'Look-alike IoU':m['iou'][2],'Ship IoU':m['iou'][3],'Pixel accuracy':m['accuracy']})
        saved.append((spec.label,r))
    st.dataframe(pd.DataFrame(records),hide_index=True,width='stretch',alt='Official test comparison')
    st.caption('All scores use the same native-resolution test masks. Original models resize inputs to 256×256; improved models use their documented native tile policies. Their inference protocols differ.')
    if saved:
        st.download_button('Download comparison CSV',ev.export_csv(saved),file_name='official_test_comparison.csv',mime='text/csv')
        fig,ax=plt.subplots(figsize=(10,4),facecolor='#111d2e');ax.set_facecolor('#111d2e')
        labels=[s[0] for s in saved];x=np.arange(len(labels));width=.36
        ax.bar(x-width/2,[100*r['metrics']['miou'] for _,r in saved],width,label='mIoU',color='#2478f9')
        ax.bar(x+width/2,[100*r['metrics']['iou'][1] for _,r in saved],width,label='Oil IoU',color='#11c5b5')
        ax.set_xticks(x,labels,rotation=15,ha='right',color='white');ax.set_ylabel('IoU (%)',color='white');ax.tick_params(colors='white');ax.set_ylim(0,100);ax.legend();fig.tight_layout()
        st.pyplot(fig,alt='Official test mean IoU and oil IoU by model')
        stream=io.BytesIO();fig.savefig(stream,format='png',dpi=160,facecolor=fig.get_facecolor());plt.close(fig)
        st.download_button('Download comparison figure',stream.getvalue(),file_name='official_test_comparison.png',mime='image/png')
        st.subheader('Compare saved predictions')
        name=st.selectbox('Official test image for comparison',audit['files'],key='comparison_test_image')
        try:
            image,truth=ev.test_case(name)
            target=np.full((*truth.shape,3),128,dtype=np.uint8);valid=truth<5;target[valid]=COLORS[truth[valid]]
            left,right=st.columns(2)
            with left:st.image(image,caption='Original SAR image',width='stretch',alt=f'SAR image {name}')
            with right:st.image(Image.fromarray(target),caption='Ground truth (unknown colors shown in gray)',width='stretch',alt=f'Ground truth for {name}')
            by_label={s.label:s for s in specs}
            for start in range(0,len(saved),3):
                group=saved[start:start+3]
                for col,(label,_) in zip(st.columns(len(group)),group):
                    spec=by_label[label];ids=ev.prediction(spec,audit,device,name);_,overlay=rendered(image,ids,opacity)
                    with col:st.image(overlay,caption=label,width='stretch',alt=f'{label} prediction for {name}')
            st.caption('These overlays use saved predictions for the selected official test image. No new inference is run when switching examples.')
        except (OSError,ValueError) as exc:st.error(str(exc))


def training_page(selected):
    st.title('Training Analysis')
    st.markdown(f'**Selected model:** {selected.label}')
    try:data,error=ev.history(selected)
    except Exception as exc:st.error(f'Could not read training history: {exc}');return
    if error:st.info(error);return
    time_kind=('Train + validation phase time' if selected.key in ('U1','U2','D1','D2') else
               'Elapsed in recorded session (includes validation)' if selected.key in ('HE_FULL','XAVIER_FULL','FRESH_U1','FINETUNED_D2') else 'Training phase time')
    st.caption(f"Best checkpoint epoch: {data['best_epoch']} · Selection: {data['rule']} · {time_kind}: {round(data['seconds'],1) if data['seconds'] is not None else 'not recorded'} seconds")
    st.caption('Source: saved project training history.')
    frame=data['frame'].set_index('epoch')
    for columns,title in [(['train_loss','val_loss'],'Training and validation loss'),(['train_mIoU','val_mIoU'],'Training and validation mean IoU')]:
        existing=[c for c in columns if c in frame and frame[c].notna().any()]
        st.subheader(title)
        if existing:st.line_chart(frame[existing],alt=title)
        else:st.warning('The corresponding values are not present in the recorded history.')
    if all(k in frame for k in ['train_loss','val_loss','train_mIoU','val_mIoU']) and len(frame)>=2:
        best=frame['val_mIoU'].idxmax();last=frame.index[-1]
        tl0,tl1=frame['train_loss'].iloc[0],frame['train_loss'].iloc[-1]
        vlbest,vlend=frame['val_loss'].min(),frame['val_loss'].iloc[-1]
        gap=frame['train_mIoU'].iloc[-1]-frame['val_mIoU'].iloc[-1]
        st.markdown('**Curve interpretation**')
        st.write(f'Validation mIoU peaked at epoch {best}; the final epoch was {last}. The final training–validation mIoU gap was {gap:+.3f}.')
        if tl1<tl0 and vlend>vlbest and best!=last:
            st.write('Training loss fell while validation loss rose above its minimum and validation mIoU ended below its peak. This can indicate overfitting or unstable validation; it is not proof on its own.')
        elif best==last:
            st.write('The highest recorded validation mIoU occurred in the last epoch, so the history does not establish that performance had plateaued.')
        else:
            st.write('Inspect both curves around the selected epoch and the per-class results before deciding whether the run converged or overfit.')
    st.caption('V2/V3 training uses patches while validation uses native scenes, so metrics and loss views are not identical.')
    st.dataframe(frame.reset_index(),hide_index=True,width='stretch',alt='Recorded training history')
    if selected.key in ('HE_FULL','XAVIER_FULL'):
        method='he' if selected.key=='HE_FULL' else 'xavier'
        pilot=ROOT/f'results/initialization_study/unet_{method}_history.csv'
        with st.expander('Earlier initialization pilot'):
            if pilot.is_file():
                old=pd.read_csv(pilot).set_index('epoch')
                st.caption('Historical partial-batch pilot, not a full-data comparison. Training time was not recorded in this CSV.')
                st.line_chart(old[['train_loss','val_loss']],alt='Earlier initialization pilot loss')
                st.line_chart(old[['train_mIoU','val_mIoU']],alt='Earlier initialization pilot mean IoU')
                st.dataframe(old.reset_index(),hide_index=True,width='stretch',alt='Earlier pilot training history')
            else:st.warning(f'Missing pilot history: {pilot}')
