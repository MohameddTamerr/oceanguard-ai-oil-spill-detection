"""OilSight AI — local, checkpoint-backed Streamlit application."""
import hashlib
import base64
import sys
from pathlib import Path
import pandas as pd
import streamlit as st
import torch

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from oilsight.registry import FAMILIES, ARCHITECTURES, SPECS, BY_KEY, PUBLISHED, PAPER
from oilsight.inference import CLASSES, COLORS, Loaded, decode_image, decode_annotation, rendered, png_bytes, evaluate, signature
from oilsight.dashboard import render as render_dashboard
from oilsight.evaluation_ui import evaluation_page, comparison_page, training_page

st.set_page_config(page_title='OceanGuard AI — Oil Spill Detection',page_icon=':material/satellite_alt:',layout='wide',initial_sidebar_state='expanded')
st.html((ROOT/'oilsight/style.css').read_text(encoding='utf-8'))

def artwork(name):
    data=base64.b64encode((ROOT/'oilsight/assets'/name).read_bytes()).decode('ascii')
    return f'data:image/png;base64,{data}'

LOGO=f'<img class="logo-icon" src="{artwork("logo.png")}" alt="">'
SPACE=f'<img class="space-art" src="{artwork("space.png")}" alt="">'


def header():
    st.html(f'''<div class="site-header"><div class="header-text">{LOGO}<div><h1>Oil Spill Detection from Satellite Images</h1><p>Detect and segment oil spills in SAR satellite images using deep learning models</p></div></div>{SPACE}</div>''')


@st.cache_resource(max_entries=3, show_spinner=False)
def cached_model(key,device,checkpoint_signature):
    return Loaded(BY_KEY[key],device)


def explain_error(exc):
    if isinstance(exc,torch.cuda.OutOfMemoryError):
        return 'GPU memory is full. Close other GPU applications or switch the device to CPU, then try again.'
    return str(exc)


def load_and_predict(spec,image,device):
    checkpoint_signature=signature(spec)
    with st.spinner(f'Loading {spec.label} and running inference…',show_time=True):
        loaded=cached_model(spec.key,device,checkpoint_signature)
        ids,seconds=loaded.run(image)
    st.session_state.loaded_models.add((spec.key,device,checkpoint_signature))
    return {'ids':ids,'seconds':seconds,'key':spec.key,'signature':checkpoint_signature,'device':device}


def clear_removed_image():
    if st.session_state.get('sar_upload') is None:
        st.session_state.image=None;st.session_state.image_digest=None
        st.session_state.image_name='';st.session_state.results={}


def source_image():
    uploaded=st.file_uploader('Satellite image',type=['png','jpg','jpeg','tif','tiff'],
        help='8-bit grayscale or RGB imagery. Scientific 16-bit and floating-point TIFF files require a documented conversion first.',key='sar_upload',on_change=clear_removed_image)
    if uploaded is not None:
        data=uploaded.getvalue();digest=hashlib.sha256(data).hexdigest()
        if digest!=st.session_state.image_digest:
            try:image=decode_image(data)
            except ValueError as exc:
                st.session_state.image=None;st.session_state.image_digest=None
                st.error(str(exc));return None
            st.session_state.image=image;st.session_state.image_digest=digest
            st.session_state.results={};st.session_state.image_name=uploaded.name
            st.rerun()
    image=st.session_state.image
    return image


def result_valid(result,spec,device):
    return bool(result and result['key']==spec.key and result['signature']==signature(spec) and result['device']==device)


def legend():
    labels=[]
    for name,color in zip(CLASSES,COLORS):
        rgb=f'rgb({color[0]},{color[1]},{color[2]})'
        labels.append(f'<span style="display:inline-flex;align-items:center;gap:7px;margin:4px 18px 4px 0;font-size:13px;color:#cbdde5"><span style="width:11px;height:11px;border:1px solid #78909b;border-radius:3px;background:{rgb}"></span>{name}</span>')
    st.html('<div aria-label="Segmentation legend: '+', '.join(CLASSES)+'">'+''.join(labels)+'</div>')


def result_image(image,result,opacity,download_key):
    ids=result['ids'];mask,overlay=rendered(image,ids,opacity)
    cols=st.columns(3,gap='small')
    for col,title,picture in zip(cols,['Source imagery','Segmentation mask','Detection overlay'],[image,mask,overlay]):
        with col:
            with st.container(border=True):
                st.markdown(f'**{title}**')
                st.image(picture,width='stretch',alt=title)
    legend()
    a,b,c=st.columns([1,1,2],vertical_alignment='center')
    with a:st.download_button('Download class mask',png_bytes(mask),file_name=f'oilsight_{download_key}_mask.png',mime='image/png',width='stretch',key=f'mask_{download_key}')
    with b:st.download_button('Download overlay',png_bytes(overlay),file_name=f'oilsight_{download_key}_overlay.png',mime='image/png',width='stretch',key=f'overlay_{download_key}')
    with c:st.caption('Mask uses the project’s exact RGB class palette. Sea remains uncolored in the overlay.')


for key,default in {'image':None,'image_digest':None,'image_name':'','results':{},'loaded_models':set()}.items():
    if key not in st.session_state:st.session_state[key]=default

with st.sidebar:
    st.html(f'<div class="brand">{LOGO}<div class="brand-name">OceanGuard AI<span>Oil Spill Detection</span></div></div>')
    page=st.radio('Navigation',['Home','Model Evaluation','Compare models','Model insights','About','Dataset'],label_visibility='collapsed',key='nav',
        format_func=lambda x:{'Home':'⌂    Home','Model Evaluation':'▦    Model Evaluation','Compare models':'◫    Compare Models','Model insights':'ⓘ    Models Info','About':'ⓘ    About','Dataset':'▤    Dataset'}[x])
    st.html('<div class="side-rule"></div><div class="sidebar-label">♧ &nbsp; Model Selection</div>')
    family=st.selectbox('Model group',FAMILIES,index=2)
    variants=[s for s in SPECS if s.family==family]
    selected=st.selectbox('Checkpoint',variants,format_func=lambda s:s.label)
    loaded=any(item[0]==selected.key and item[2]==signature(selected) for item in st.session_state.loaded_models)
    if selected.available:st.html('<div class="side-status">● &nbsp; '+('Model used this session' if loaded else 'Checkpoint available')+'</div>')
    else:st.html('<div class="side-status unavailable-status">● &nbsp; Unavailable · checkpoint or adapter missing</div>')
    device_options=['cuda','cpu'] if torch.cuda.is_available() else ['cpu']
    with st.popover('Image & device settings',icon=':material/tune:',width='stretch',key='display_settings'):
        if not selected.available:st.caption('Add a compatible checkpoint and verified architecture adapter; see the project README.')
        device=st.selectbox('Inference device',device_options,format_func=lambda x:('GPU · '+torch.cuda.get_device_name(0)) if x=='cuda' else 'CPU')
        opacity=st.slider('Overlay opacity',0.0,1.0,0.55,0.05)
        if selected.adapter in ('ensemble','v3'):st.caption('Oil threshold: 0.30 · validated setting')
        st.markdown('**Visualization options**')
        show_mask=st.checkbox('Show Segmentation Mask',value=True)
        show_colors=st.checkbox('Show Class Colors',value=True)
        show_legend=st.checkbox('Show Legend',value=True)
    st.html(f'<div class="side-status device-status">{("GPU" if device=="cuda" else "CPU")} · Inference device</div>')
    run=st.button('Run Detection',type='primary',icon=':material/play_arrow:',disabled=st.session_state.image is None or not selected.available or page!='Home',width='stretch',key='run_detection')

if page=='Home':
    header()
    image=source_image()
    if run:
        st.session_state.results.pop(selected.key,None)
        try:st.session_state.results[selected.key]=load_and_predict(selected,image,device)
        except Exception as exc:st.error(explain_error(exc),icon=':material/error:')
    result=st.session_state.results.get(selected.key)
    if not result_valid(result,selected,device):result=None
    truth_key='home_truth_'+str(st.session_state.image_digest)
    truth=None;annotation=st.session_state.get(truth_key)
    if annotation is not None and image is not None:
        try:truth=decode_annotation(annotation.getvalue(),image.size)
        except ValueError as exc:st.error(str(exc),icon=':material/error:')
    st.html(render_dashboard(image,result,opacity,truth,show_mask,show_colors,show_legend))
    if result is not None:
        mask,overlay=rendered(image,result['ids'],opacity)
        a,b,c=st.columns([1,1,2])
        with a:st.download_button('Download mask',png_bytes(mask),file_name=f'oilsight_{selected.key}_mask.png',mime='image/png',width='stretch')
        with b:st.download_button('Download overlay',png_bytes(overlay),file_name=f'oilsight_{selected.key}_overlay.png',mime='image/png',width='stretch')
        with c:st.caption('Oil coverage and inference time appear above the prediction. The downloaded mask uses the exact project palette.')
    with st.expander('Ground truth annotation · optional for IoU'):
        st.file_uploader('Matching annotation',type=['png','tif','tiff'],key=truth_key,help='Same dimensions, IDs 0–4 or the project RGB palette.')

elif page=='Compare models':
    comparison_view=st.segmented_control('Comparison type',['Official test comparisons','Uploaded image'],default='Official test comparisons',label_visibility='collapsed')
    if comparison_view=='Official test comparisons':
        comparison_page(device,opacity)
    elif comparison_view=='Uploaded image':
        st.caption('SATELLITE INTELLIGENCE  /  MODEL COMPARISON')
        st.title('Compare model outputs')
        st.write('Run selected checkpoints on the same image. Add a matching annotation to calculate image-specific IoU.')
        image=source_image();available=[s for s in SPECS if s.available]
        choices=st.multiselect('Checkpoints to compare',available,default=[s for s in available if s.key in ('ENSEMBLE','U2')],format_func=lambda s:s.label)
        annotation=st.file_uploader('Ground truth annotation (optional)',type=['png','tif','tiff'],help='Same dimensions as image. Use class IDs 0–4 or the exact OceanGuard RGB palette.',key='truth_upload_'+str(st.session_state.image_digest))
        truth=None
        if annotation is not None and image is not None:
            try:truth=decode_annotation(annotation.getvalue(),image.size)
            except ValueError as exc:st.error(str(exc),icon=':material/error:')
        run=st.button('Run comparison',type='primary',icon=':material/compare_arrows:',disabled=image is None or not choices)
        if run:
            for spec in choices:
                st.session_state.results.pop(spec.key,None)
                try:st.session_state.results[spec.key]=load_and_predict(spec,image,device)
                except Exception as exc:st.error(f'{spec.label}: {explain_error(exc)}',icon=':material/error:')
        valid=[(spec,st.session_state.results.get(spec.key)) for spec in choices if result_valid(st.session_state.results.get(spec.key),spec,device)]
        if valid and image is not None:
            rows=[]
            for spec,result in valid:
                row={'Model':spec.label,'Oil coverage %':100*float((result['ids']==1).mean()),'Inference seconds':result['seconds']}
                if truth is not None:
                    values=evaluate(result['ids'],truth);row['Oil IoU %']=None if values['iou'][1] is None else 100*values['iou'][1];row['mIoU %']=100*values['miou']
                rows.append(row)
            st.dataframe(pd.DataFrame(rows).round(3),hide_index=True,width='stretch',alt='Model comparison for the uploaded image')
            if truth is None:st.caption('IoU and mIoU appear only after a valid matching ground-truth mask is supplied.')
            else:st.caption('IoU uses the supplied annotation. Classes absent from both prediction and annotation are excluded from mIoU.')
            for start in range(0,len(valid),2):
                columns=st.columns(2)
                for col,(spec,result) in zip(columns,valid[start:start+2]):
                    mask,overlay=rendered(image,result['ids'],opacity)
                    with col:
                        with st.container(border=True):
                            st.markdown(f'**{spec.label}**');st.caption(f"{result['seconds']:.2f} s · {spec.preprocessing}")
                            st.image(overlay,width='stretch',alt=f'Overlay from {spec.label}')
                            st.download_button('Download mask',png_bytes(mask),file_name=f'oilsight_{spec.key}_mask.png',mime='image/png',key=f'compare_{spec.key}')
            legend()
        elif image is None:st.info('Upload a scene to begin a comparison.',icon=':material/info:')

elif page=='Model Evaluation':
    view=st.segmented_control('Evaluation workspace',['Model Evaluation','Official comparisons','Training analysis'],default='Model Evaluation',label_visibility='collapsed')
    if view=='Model Evaluation':evaluation_page(selected,device,opacity)
    elif view=='Official comparisons':comparison_page(device,opacity)
    elif view=='Training analysis':training_page(selected)

elif page=='About':
    header()
    st.subheader('About Oil Spill Detection')
    st.write('OceanGuard AI uses trained semantic segmentation models to classify each pixel of a satellite SAR scene into sea, oil spill, look-alike, ship or land.')
    st.write('Outputs are model predictions, and oil coverage is an image-pixel percentage. Use a matching annotation to calculate image-specific IoU.')
    st.caption('Built on the OceanGuard AI project and its saved PyTorch checkpoints.')

elif page=='Dataset':
    header()
    st.subheader('Dataset and class mapping')
    st.write('The project uses five mutually exclusive segmentation classes. Mask colors below follow the original project palette.')
    legend()
    st.write('Input images are accepted as 8-bit grayscale or RGB PNG, JPEG and TIFF. Grayscale SAR values are replicated into three channels.')
    st.caption('16-bit, float, multiband and complex SAR images require a documented conversion before use.')

else:
    st.caption('SATELLITE INTELLIGENCE  /  MODEL INSIGHTS')
    st.title('Models & methodology')
    st.write('Architecture context, checkpoint availability, and published research results.')
    st.markdown('#### Available in this project')
    registry_rows=[{'Model group':s.family,'Checkpoint':s.label,'Status':s.status,'Preprocessing':s.preprocessing} for s in SPECS]
    st.dataframe(pd.DataFrame(registry_rows),hide_index=True,width='stretch',alt='Project model availability and preprocessing')
    st.markdown('#### Published benchmark · research paper')
    st.caption('Krestenitis et al. (2019), Table 4. Published test-set IoU percentages for the paper’s implementations and training settings. These are not predictions or measurements for your uploaded image; backbones and pipelines differ from this project.')
    paper_rows=[{'Architecture':name,'Published oil IoU %':v[0],'Published mIoU %':v[1]} for name,v in PUBLISHED.items()]
    st.dataframe(pd.DataFrame(paper_rows),hide_index=True,width='stretch',alt='Published paper benchmark for six architectures')
    st.link_button('Read the paper',PAPER,icon=':material/open_in_new:')
    st.markdown('#### Architecture notes')
    descriptions={
        'U-Net':'An encoder and decoder joined by skip connections. The local U-Net is implemented from scratch.',
        'LinkNet':'A lightweight encoder-decoder using additive residual skip connections.',
        'PSPNet':'Pyramid pooling brings multi-scale scene context into the segmentation head.',
        'DeepLabv2':'Atrous convolutions and atrous spatial pyramid pooling capture context at multiple receptive fields.',
        'DeepLabv2 Multi-scale':'DeepLabv2 combines predictions from multiple image scales.',
        'DeepLabv3+':'Adds a decoder to atrous spatial pyramid pooling. Local checkpoints use a ResNet34 encoder; the recommended ensemble combines the improved and oil-focused models.'}
    for name in ARCHITECTURES:
        with st.container(border=True):
            st.markdown(f'**{name}**');st.write(descriptions[name])
            matches=[s for s in SPECS if (s.label.startswith(name) or (name=='DeepLabv3+' and s.label.startswith('DeepLabV3+'))) and s.available]
            st.caption('Available variants: '+', '.join(s.label for s in matches) if matches else 'Unavailable: compatible implementation and trained checkpoint required.')
