"""Plot one delivered session per class (unpaired, different donors). Optional dependency: Pillow 12.3.0."""
from pathlib import Path
import csv
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parent
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def font(n):
    try:return ImageFont.truetype('DejaVuSans.ttf',n)
    except OSError:return ImageFont.truetype('C:/Windows/Fonts/arial.ttf',n)

def main():
    im=Image.new('RGB',(1600,1550),'white');d=ImageDraw.Draw(im)
    d.text((65,25),'V2.3: one session per class across three exercises',font=font(32),fill='#182938')
    colors={'baseline':'#227a57','moderate':'#cb7a00','severe':'#ae3255'}
    data={};meta={}
    for cat,code in [('baseline','B'),('moderate','M'),('severe','S')]:
        data[cat]=rows(ROOT/f'{cat}_batch_001/profiles/V23{code}0001.csv')
        meta[cat]=[r for r in rows(ROOT/f'{cat}_batch_001/repetitions.csv') if r['session_id']==f'V23{code}0001']
    donors=' | '.join(f"{c}: V23{c[0].upper()}0001 donor {meta[c][0]['donor_person_id']}" for c in colors)
    d.text((65,72),'Left leg, first repetition of each exercise | '+donors,font=font(21),fill='#435363')
    for i,(cat,color) in enumerate(colors.items()):
        x=65+i*260;d.line((x,125,x+45,125),fill=color,width=5);d.text((x+55,110),cat.capitalize(),font=font(22),fill=color)
    for row,exercise in enumerate(['heel_slide','seated_knee_extension','sit_to_stand']):
        reps={c:next(r['rep_id'] for r in meta[c] if r['exercise']==exercise and r['side']=='L') for c in colors}
        curves={c:[r for r in data[c] if r['rep_id']==reps[c]] for c in colors}
        top=175+row*430
        d.text((65,top),exercise.replace('_',' ').title(),font=font(24),fill='#182938')
        durations=' | '.join(f"{c}: {float(v[-1]['t_rep_s']):.2f} s" for c,v in curves.items())
        if exercise=='sit_to_stand':durations+=' | Severity not modelled'
        d.text((65,top+33),durations,font=font(18),fill='#435363')
        for col,(field,label) in enumerate([('simulated_angle_deg','Simulated knee angle (degrees)'),('central_ohms','Central textile resistance (ohms)')]):
            x0=100+col*770;y0=top+105;w=635;h=235
            vals=[float(r[field]) for c in curves.values() for r in c];lo=min(vals);hi=max(vals);pad=max((hi-lo)*.1,1);lo-=pad;hi+=pad
            d.text((x0,y0-30),label,font=font(19),fill='#182938')
            for k in range(5):
                y=y0+h-k*h/4;val=lo+k*(hi-lo)/4
                d.line((x0,y,x0+w,y),fill='#dce2e5',width=1);d.text((x0-55,y-10),f'{val:.0f}',font=font(16),fill='#435363')
            for k in range(5):
                x=x0+k*w/4;d.text((x-13,y0+h+8),str(k*25),font=font(16),fill='#435363')
            d.line((x0,y0,x0,y0+h,x0+w,y0+h),fill='#435363',width=2)
            for c,rr in curves.items():
                end=float(rr[-1]['t_rep_s'])
                pts=[(x0+float(r['t_rep_s'])/end*w,y0+h-(float(r[field])-lo)/(hi-lo)*h) for r in rr]
                d.line(pts,fill=colors[c],width=3)
            d.text((x0+210,y0+h+32),'Repetition progress (%)',font=font(17),fill='#435363')
    d.text((65,1477),'Different donors per class; affected side may differ. Axes normalize duration. Engineering scenarios, not clinical grades.',font=font(19),fill='#435363')
    im.save(ROOT/'SCENARIO_PROFILE_REVIEW.png')

if __name__=='__main__':main()
