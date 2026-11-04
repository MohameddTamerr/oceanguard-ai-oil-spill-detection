"""OceanGuard's React interface hosted as a Streamlit component."""
import base64
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'ml'))
import numpy as np
import streamlit as st
import torch
from PIL import Image
from oilsight.inference import Loaded, decode_image, png_bytes
from oilsight.registry import BY_KEY
from core import CLASSES, COLORS

st.set_page_config(page_title='OceanGuard AI', page_icon='🌊', layout='wide', initial_sidebar_state='collapsed')
st.html('<style>@import url("https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap"); [data-testid="stHeader"]{display:none} [data-testid="stMainBlockContainer"]{padding:0;max-width:none} .stApp{background:#06111d}</style>')

@st.cache_resource(max_entries=2)
def load_model(key):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return Loaded(BY_KEY[key], device)

def handle_request():
    request = st.session_state.ocean_component.get('request')
    if not request:
        return
    try:
        raw = base64.b64decode(request['image'].split(',', 1)[1], validate=True)
        if len(raw) > 15 * 1024 * 1024:
            raise ValueError('Image exceeds 15 MB')
        image = decode_image(raw)
        model = request['model']
        if model not in ('V3_OIL', 'U1', 'U2', 'D1', 'D2'):
            raise ValueError('Invalid model selection')
        ids, seconds = load_model('V3' if model == 'V3_OIL' else model).run(image)
        mask = Image.fromarray(COLORS[ids])
        counts = {name: int((ids == i).sum()) for i, name in enumerate(CLASSES)}
        st.session_state.response = {'experiment': model, 'width': image.width, 'height': image.height,
            'inference_ms': round(seconds * 1000, 1),
            'mask': 'data:image/png;base64,' + base64.b64encode(png_bytes(mask)).decode(),
            'counts': counts, 'percentages': {name: round(count / ids.size * 100, 2) for name, count in counts.items()}}
    except Exception as exc:
        st.session_state.response = {'error': str(exc)}

component = st.components.v2.component('oceanguard_ui', html='<div id="root"></div>',
    css=(ROOT / 'frontend/src/style.css').read_text(encoding='utf-8').replace(':root{', ':host{').replace("'Space Grotesk'", "'Space Grotesk',sans-serif"),
    js=(ROOT / 'oilsight/streamlit-component.js').read_text(encoding='utf-8'))
status = {'status': 'ok', 'models': {key: BY_KEY['V3' if key == 'V3_OIL' else key].available for key in ('V3_OIL','U1','U2','D1','D2')}}
component(key='ocean_component', data={'status': status, 'response': st.session_state.get('response')}, on_request_change=handle_request)
