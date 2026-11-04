"""Connected-component retention diagnostic using train/validation only.

Components are connected annotated regions, not verified physical ship counts.
No new dependencies and no model inference are required.
"""
import json
from collections import deque
import numpy as np
from PIL import Image
from core import paired_files, mask_directory, rgb_to_ids
from v2_pipeline import ROOT, OUT


def components8(binary):
    h,w=binary.shape; remaining=set(map(int,np.flatnonzero(binary)))
    labels=np.zeros((h,w),np.int32); sizes=[]
    while remaining:
        root=remaining.pop(); index=len(sizes)+1; queue=deque([root]); area=0
        while queue:
            point=queue.popleft(); y,x=divmod(point,w); labels[y,x]=index; area+=1
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    yy,xx=y+dy,x+dx
                    neighbor=yy*w+xx
                    if 0<=yy<h and 0<=xx<w and neighbor in remaining:
                        remaining.remove(neighbor); queue.append(neighbor)
        sizes.append(area)
    return labels,np.asarray(sizes,np.int64)


def main():
    split=json.loads((ROOT/'runs/split.json').read_text()); by_name={i.name:m for i,m in paired_files(ROOT/'data/train/images',mask_directory(ROOT/'data/train'))}
    result={'connectivity':8,'interpretation':'Connected annotated ship regions, not verified physical ship counts; no test access.'}
    for part in ('train','val'):
        records=[]; sizes_all=[]; survivor_pixels=[]; letterbox_losses=0; losses=0; total=0
        for name in split[part]:
            with Image.open(by_name[name]) as im: target=rgb_to_ids(im)
            labels,sizes=components8(target==3)
            if not len(sizes): continue
            h,w=labels.shape
            small=np.asarray(Image.fromarray(labels).resize((256,256),Image.Resampling.NEAREST))
            counts=np.bincount(small.reshape(-1),minlength=len(sizes)+1)[1:]
            scale=min(256/w,256/h)
            aspect=np.asarray(Image.fromarray(labels).resize((round(w*scale),round(h*scale)),Image.Resampling.NEAREST))
            counts_aspect=np.bincount(aspect.reshape(-1),minlength=len(sizes)+1)[1:]
            lost=int((counts==0).sum()); lost_aspect=int((counts_aspect==0).sum())
            records.append({'name':name,'components':len(sizes),'lost_global256':lost,'lost_letterbox256':lost_aspect,
                            'native_areas':sizes.tolist(),'global256_areas':counts.tolist()})
            total+=len(sizes); losses+=lost; letterbox_losses+=lost_aspect; sizes_all.extend(sizes.tolist()); survivor_pixels.extend(counts[counts>0].tolist())
        result[part]={'components':total,'lost_global256':losses,'lost_letterbox256':letterbox_losses,
                      'native_area_quantiles':np.quantile(sizes_all,[0,.25,.5,.75,1]).tolist(),
                      'surviving_global_area_quantiles':np.quantile(survivor_pixels,[0,.25,.5,.75,1]).tolist(),
                      'records':records}
    destination=OUT/'audit/ship_components.json'; destination.write_text(json.dumps(result,indent=2))
    print({part:{k:v for k,v in result[part].items() if k!='records'} for part in ('train','val')})


if __name__=='__main__': main()
