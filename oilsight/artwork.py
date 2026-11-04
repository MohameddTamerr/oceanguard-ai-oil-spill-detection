"""Small decorative dashboard illustrations, generated with Pillow."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter
import math

ROOT=Path(__file__).resolve().parent
ASSETS=ROOT/'assets';ASSETS.mkdir(exist_ok=True)
S=3
im=Image.new('RGBA',(60*S,60*S));d=ImageDraw.Draw(im)
drop=[(30,2),(25,11),(19,19),(16,26),(16,31),(18,37),(23,41),(30,43),(37,41),(42,37),(44,31),(44,26),(41,19),(35,11)]
d.polygon([(x*S,y*S) for x,y in drop],fill='#2478f9')
for y in (45,53):
    pts=[(x*S,int((y+2.4*math.sin(x*math.pi/12))*S)) for x in range(3,58)]
    d.line(pts,fill='#2478f9',width=3*S,joint='curve')
im.resize((120,120),Image.Resampling.LANCZOS).save(ASSETS/'logo.png')

W,H=340,150
im=Image.new('RGBA',(W*S,H*S));pix=im.load();cx,cy,r=330,146,145
for y in range(H*S):
    for x in range(W*S):
        dx=x/S-cx;dy=y/S-cy;distance=math.sqrt(dx*dx+dy*dy)
        if distance<r:
            light=max(0,1-distance/r);edge=max(0,min(1,(r-distance)/3))
            pix[x,y]=(int(8+12*light),int(32+40*light),int(49+58*light),int(210*edge))
d=ImageDraw.Draw(im)
polys=[[(229,22),(245,29),(254,43),(250,54),(261,61),(253,72),(238,70),(229,82),(215,79),(208,62),(197,60),(201,46),(216,38)],[(275,48),(299,38),(317,44),(318,60),(304,68),(299,87),(286,93),(279,82),(281,70),(269,62)],[(323,91),(339,83),(340,115),(325,121),(313,109)]]
for poly in polys:d.polygon([(x*S,y*S) for x,y in poly],fill=(47,96,82,155))
sat=Image.new('RGBA',(120*S,55*S));sd=ImageDraw.Draw(sat)
sd.rectangle((2*S,13*S,42*S,42*S),fill='#245b91',outline='#92b7d8',width=S)
sd.rectangle((78*S,13*S,118*S,42*S),fill='#245b91',outline='#92b7d8',width=S)
for x in (15,28,91,104):sd.line((x*S,13*S,x*S,42*S),fill='#a4c3db',width=S)
for x in (2,78):sd.line((x*S,27*S,(x+40)*S,27*S),fill='#a4c3db',width=S)
sd.rounded_rectangle((45*S,10*S,75*S,45*S),radius=5*S,fill='#9ab5c9',outline='#d0e0ef',width=S)
sat=sat.rotate(40,resample=Image.Resampling.BICUBIC,expand=True)
im.alpha_composite(sat,(42*S,-4*S));im.resize((W,H),Image.Resampling.LANCZOS).save(ASSETS/'space.png')
