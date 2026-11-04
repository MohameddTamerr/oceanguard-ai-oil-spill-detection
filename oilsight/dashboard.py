"""Reference-style dashboard rendering from actual image and prediction arrays."""
import base64
import html
import numpy as np
from PIL import Image
from oilsight.inference import CLASSES, COLORS, rendered, png_bytes, evaluate

ORDER = [1, 2, 3, 4, 0]
NAMES = ['Sea Surface', 'Oil Spill', 'Look-alike', 'Ship', 'Land']


def color(i):return '#%02x%02x%02x' % tuple(COLORS[i])


def uri(image):
    return 'data:image/png;base64,'+base64.b64encode(png_bytes(image)).decode('ascii')


def visual(image, alt):
    if image is None:return '<div class="image-empty">'+html.escape(alt)+'</div>'
    return f'<img class="scene-image" src="{uri(image)}" alt="{html.escape(alt)}">'


def legend():
    return ''.join(f'<div class="legend-line"><i style="background:{color(i)}"></i><span>{NAMES[i]}</span></div>' for i in ORDER)


def render(image, result, opacity, truth, show_mask=True, show_colors=True, show_legend=True):
    ids=result['ids'] if result is not None else None
    overlay=mask=None
    if ids is not None:
        mask,overlay=rendered(image,ids,opacity)
        if not show_colors:
            # Visualization only; the downloadable mask always uses the project palette.
            gray=np.asarray(image.convert('RGB')).copy();oil=ids==1
            gray[oil]=(gray[oil]*(1-opacity)+255*opacity).astype(np.uint8)
            overlay=Image.fromarray(gray)
            mask=Image.fromarray(np.where(ids==1,255,0).astype(np.uint8))
    if ids is None:
        distribution='<div class="empty-chart">Run detection to view class distribution</div>'
        metrics='<div class="metric-empty">Upload a ground-truth mask to calculate IoU.</div>'
        note='Awaiting prediction'
    else:
        counts=np.bincount(ids.ravel(),minlength=5);fractions=counts/counts.sum()
        start=0;segments=[]
        for i in ORDER:
            end=start+float(fractions[i])*100
            segments.append(f'{color(i)} {start:.6f}% {end:.6f}%');start=end
        pie='conic-gradient('+','.join(segments)+')'
        lines=''.join(f'<div class="distribution-line"><i style="background:{color(i)}"></i><span>{NAMES[i]}</span><b>{100*fractions[i]:.1f}%</b></div>' for i in ORDER)
        distribution=f'<div class="pie" role="img" aria-label="Predicted class distribution" style="background:{pie}"></div><div class="distribution-list">{lines}</div>'
        if truth is None:metrics='<div class="metric-empty">Upload a ground-truth mask to calculate IoU.</div>'
        else:
            scores=evaluate(ids,truth)['iou']
            metrics=''.join(f'<div class="metric-cell"><span>{NAMES[i]}</span><strong style="color:{color(i) if i else "#70a8ff"}">{scores[i]:.2f}</strong></div>' if scores[i] is not None else f'<div class="metric-cell"><span>{NAMES[i]}</span><strong>—</strong></div>' for i in ORDER)
        note=f'Oil coverage {100*fractions[1]:.2f}% &nbsp; · &nbsp; {result["seconds"]:.2f} s'
    overlay_html=visual(overlay,'Predicted segmentation overlay' if overlay is not None else 'Run detection to see the prediction')
    mask_html=visual(mask if show_mask else None,'Segmentation mask is hidden' if not show_mask else 'Predicted segmentation mask' if mask is not None else 'Run detection to see the mask')
    return f'''<div class="result-grid">
      <section class="panel input-panel"><div class="panel-heading"><span class="panel-icon">▧</span> Input Image (SAR)</div><div class="scene-wrap">{visual(image,'Uploaded satellite image' if image is not None else 'Upload a satellite image')}</div></section>
      <section class="panel prediction-panel"><div class="panel-heading"><span class="panel-icon">▣</span> Prediction Result <small>{note}</small></div><div class="prediction-wrap">{overlay_html}{'<div class="image-legend">'+legend()+'</div>' if show_legend and show_colors else ''}</div></section>
      <section class="panel mask-panel"><div class="panel-heading"><span class="panel-icon">◉</span> Segmentation Mask</div><div class="scene-wrap mask-wrap">{mask_html}</div></section>
      <div class="right-stack"><section class="panel distribution-panel"><div class="panel-heading"><span class="panel-icon">◷</span> Class Distribution</div><div class="distribution-body">{distribution}</div></section>
      <section class="panel metrics-panel"><div class="panel-heading"><span class="panel-icon">▥</span> Performance Metrics (IoU)</div><div class="metric-grid">{metrics}</div></section></div>
    </div>'''
