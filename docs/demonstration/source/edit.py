"""Compose recorded Panda3D frames, synchronized English cues and overlays."""
import argparse
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import textwrap
import wave
from PIL import Image, ImageDraw, ImageFont

p = argparse.ArgumentParser()
p.add_argument("work", type=Path)
p.add_argument("ffmpeg")
p.add_argument("--pdf-tools", type=Path)
args = p.parse_args()
if args.pdf_tools:
    import sys
    sys.path.insert(0, str(args.pdf_tools))
import fitz

work = args.work
out = work / "deliverable"
cues = json.loads(Path(__file__).with_name("cues.json").read_text(encoding="utf-8-sig"))
sections = [(0,10),(10,25),(25,60),(60,105),(105,135),(135,165),(165,180)]
fps = 10
scheduled = []
audio = None
for i,(start,line) in enumerate(cues):
    with wave.open(str(work / "voice" / f"{i:02}.wav")) as wav:
        params = wav.getparams()
        if audio is None:
            rate = params.framerate
            width = params.sampwidth * params.nchannels
            silence = bytes([128 if params.sampwidth == 1 else 0]) * width
            audio = bytearray(silence * rate * 180)
            audio_format = params[:3]
        assert params[:3] == audio_format
        data = wav.readframes(params.nframes)
    limit = min(cues[i+1][0] if i+1 < len(cues) else 180,
                next(end for begin,end in sections if begin <= start < end))
    if start + len(data) / (width * rate) > limit - .12:
        original = work / "voice" / f"{i:02}.wav"
        altered = work / "voice" / f"fit{i:02}.wav"
        speed = len(data) / (width * rate * (limit-start-.16))
        subprocess.run([args.ffmpeg,"-y","-loglevel","error","-i",str(original),
                        "-af",f"atempo={speed:.5f}","-ar",str(rate),"-ac",str(audio_format[0]),
                        "-c:a",{1:"pcm_u8",2:"pcm_s16le"}[audio_format[1]],str(altered)],check=True)
        with wave.open(str(altered)) as wav:
            data = wav.readframes(wav.getnframes())
    end = start + len(data) / (width * rate)
    assert end <= limit + .02, (start,end,limit)
    offset = round(start * rate) * width
    audio[offset:offset+len(data)] = data
    line = line.replace("D Q N","DQN").replace("Rule based","Rule-based").replace("worker relative","worker-relative")
    scheduled.append((start,end,line))
with wave.open(str(work / "narration.wav"),"wb") as wav:
    wav.setnchannels(audio_format[0]); wav.setsampwidth(audio_format[1]); wav.setframerate(rate)
    wav.writeframes(audio)
def stamp(seconds):
    msec = round(seconds*1000)
    return f"{msec//3600000:02}:{msec//60000%60:02}:{msec//1000%60:02},{msec%1000:03}"

(out/"Subtitles.srt").write_text("\n\n".join(f"{i}\n{stamp(a)} --> {stamp(b)}\n"+textwrap.fill(s,62)
    for i,(a,b,s) in enumerate(scheduled,1))+"\n",encoding="utf-8")
header = "AI Forklift | Demonstration narration\nWindows English narration with exact playback cue times.\n"
script = header + "\n" + "\n\n".join(f"{stamp(a)[3:].replace(chr(44), chr(46))}–{stamp(b)[3:].replace(chr(44), chr(46))}  {s}"
                                            for a,b,s in scheduled) + "\n"
(out/"Narration_Script.txt").write_text(script,encoding="utf-8")
doc = fitz.open()
for offset in range(0,len(scheduled),12):
    page = doc.new_page(width=595,height=842)
    page.insert_text((48,58),"AI Forklift",fontsize=28,fontname="hebo",color=(.05,.14,.23))
    page.insert_text((48,82),"DEMONSTRATION NARRATION  /  ENGLISH",fontsize=11,color=(.12,.37,.40))
    for i,(a,b,s) in enumerate(scheduled[offset:offset+12]):
        y = 113+i*55
        page.draw_line((48,y),(547,y),color=(.82,.87,.90))
        page.insert_text((48,y+19),f"{stamp(a)[3:].replace(chr(44), chr(46))}–{stamp(b)[3:].replace(chr(44), chr(46))}",fontsize=9,fontname="hebo")
        assert page.insert_textbox((164,y+7,547,y+54),s,fontsize=12) >= 0, s
    page.insert_text((48,802),f"{offset//12+1} / 2",fontsize=10)
doc.save(out/"Narration_Script.pdf")

background = "#0b1522"
panel = "#162638"
white = "#f3f8fc"
muted = "#a6bacd"
teal = "#65e9d1"
amber = "#ffd283"
red = "#ff9c95"
colors = (muted,amber,teal)
fonts = Path("C:/Windows/Fonts")
@lru_cache
def font(size,bold):
    return ImageFont.truetype(str(fonts/("segoeuib.ttf" if bold else "segoeui.ttf")),size)

@lru_cache(maxsize=48)
def picture(key,step,width,height):
    im = Image.open(work/"frames"/key/f"{step:03}.jpg").convert("RGB")
    im.thumbnail((width,height),Image.Resampling.LANCZOS)
    return im

traces = {d.name:json.loads((d/"trace.json").read_text()) for d in (work/"frames").iterdir()}
def shot(im,key,step,rect):
    x,y,w,h = rect
    pic = picture(key,step,w,h)
    px,py = x+(w-pic.width)//2,y+(h-pic.height)//2
    im.paste(pic,(px,py))
    return px,py,pic.width,pic.height

def step_at(key,elapsed,interval):
    return min(int(elapsed/interval+1e-7),len(traces[key])-1)

def render(frame):
    t = frame/fps
    im = Image.new("RGB",(1920,1080),background)
    d = ImageDraw.Draw(im)
    def tx(x,y,s,size=30,color=white,bold=False,anchor=None):
        d.text((x,y),s,font=font(size,bold),fill=color,anchor=anchor)
    def card(x,y,w,h,fill=panel):
        d.rounded_rectangle((x,y,x+w,y+h),radius=18,fill=fill)
    def separator(label,title,meta):
        tx(64,35,label,24,teal,True)
        tx(64,70,title,55,white,True)
        tx(1856,137,meta,24,muted,False,"ra")
        d.line((64,167,1856,167),fill="#33475f",width=2)
    def hud(x,y,width,key,step):
        row = traces[key][step]
        status = row["collision"].title()+" collision" if row["collision"] else row["status"]
        status_color = red if row["collision"] else (teal if status=="Delivered" else muted)
        card(x,y,width,124)
        tx(x+20,y+12,f"Step {step:03d}   ·   {row['action'] or 'Ready'}",28,white,True)
        tx(x+20,y+49,f"Reward {row['reward']:+.2f}   ·   Carrying {'yes' if row['carrying'] else 'no'}",24,muted)
        tx(x+20,y+82,status,25,status_color,True)

    if t < 10:
        key = "71001_2"
        shot(im,key,step_at(key,t,.16),(710,0,1210,960))
        card(50,252,864,452)
        tx(85,289,"UNIVERSITY REINFORCEMENT LEARNING PROJECT",24,teal,True)
        tx(82,336,"AI Forklift",106,white,True)
        tx(87,480,"Autonomous warehouse navigation",42)
        tx(87,538,"using deep reinforcement learning",40,muted)
        tx(87,623,"Gymnasium  ·  Stable-Baselines3  ·  Panda3D",25,teal)
    elif t < 25:
        key = "71001_2"
        n = step_at(key,t-10,.22)
        separator("THE MISSION","Pick up the pallet. Deliver it to the dock.",
                  "Illustrative A mission  /  seed 71001  /  0.45× speed")
        bounds = shot(im,key,n,(60,179,1290,755))
        points = traces[key][n]["screen_points"]
        shifts = {"Forklift":(-34,68),"Pallet":(-18,-68),"Shelf":(35,54),"Worker":(-55,-44),"Dock":(65,-38)}
        for label,(px,py) in points.items():
            if label == "Pallet" and (traces[key][n]["carrying"] or traces[key][n]["status"] == "Delivered"):
                continue
            x,y,w,h = bounds
            px,py=x+px*w,y+py*h
            sx,sy=shifts[label]
            xx,yy=px+sx,py+sy
            d.line((px,py,xx,yy),fill=teal,width=2)
            d.ellipse((px-4,py-4,px+4,py+4),fill=teal)
            card(xx-9,yy-14,len(label)*13+18,37)
            tx(xx,yy-13,label,24,white,True)
        hud(1370,250,485,key,n)
        tx(1390,442,"01  Observe",34,teal,True)
        tx(1390,505,"02  Choose an action",34,teal,True)
        tx(1390,568,"03  Receive a reward",34,teal,True)
    elif t < 105:
        a = t < 60
        start,seed,interval = (25,71001,.24) if a else (60,71005,.43)
        separator("SCENARIO A" if a else "SCENARIO B",
                  "Basic navigation" if a else "A different heading and pallet position",
                  f"Matched illustrative mission  /  seed {seed}  /  {'0.42' if a else '0.23'}× speed")
        for index,name in enumerate(("Random","Rule-based","DQN")):
            x = 64+index*608
            key = f"{seed}_{index}"
            n = step_at(key,t-start,interval)
            tx(x+6,189,name,37,colors[index],True)
            shot(im,key,n,(x,247,576,416))
            hud(x,680,576,key,n)
        card(64,836,1792,86)
        msg = ("Matched start, different controllers" if t<55.3 else "In this mission, Rule-based and DQN deliver.") if a else (
            "The shelf stops Rule-based after pickup." if 72<=t<96 else
            "Independent Scenario B  ·  Rule-based 0.00%  /  DQN 92.16%  ·  204 missions" if t>=96 else
            "All three controllers begin in the same state.")
        tx(93,858,msg,33,white,True)
    elif t < 165:
        fail = t >= 135
        start,key,interval = (135,"60001_2",.47) if fail else (105,"60009_2",.42)
        n = step_at(key,t-start,interval)
        separator("SCENARIO C  /  MOVING WORKER",
                  "DQN takes a risky approach" if fail else "DQN completes a safe crossing",
                  f"Illustrative development mission  /  seed {key[:5]}  /  {'0.21' if fail else '0.24'}× speed")
        shot(im,key,n,(64,185,1230,743))
        hud(1320,201,536,key,n)
        if fail:
            card(1320,349,536,245)
            if t < 159:
                tx(1344,370,"AT THE COLLISION DECISION",22,amber,True)
                tx(1344,412,"Forward predicted Q   32.690",29,white,True)
                tx(1344,464,"Terminal reward   −50.01",29,red)
                tx(1344,516,"Diagnostic TD error   −82.70",28,red)
            else:
                tx(1344,371,"INDEPENDENT SCENARIO C",22,amber,True)
                tx(1344,423,"Rule-based   75.88%",33,white,True)
                tx(1344,481,"DQN              57.29%",33,teal,True)
                tx(1344,538,"199 matched missions",24,muted)
            if 144 <= t < 160:
                card(1320,618,536,232)
                tx(1344,638,"TESTED IN DEVELOPMENT",22,teal,True)
                for y,s in enumerate(("Worker-relative observations","More Scenario C exposure","Approach-risk reward shaping","Official checkpoint retained")):
                    tx(1344,675+y*39,s,25,white,y==3)
        else:
            card(1320,369,536,137)
            tx(1344,392,"Worker patrol crosses",33,white,True)
            tx(1344,441,"the delivery route.",32,muted)
            if n >= 55:
                tx(1344,551,"Crossing completed",31,teal,True)
    else:
        separator("INDEPENDENT CONFIRMATION","DQN delivers more missions overall",
                  "600 matched missions per controller  /  seeds 71000–71599")
        for index,(name,value,num) in enumerate(zip(("Random","Rule-based","DQN"),(0,58,83.17),(0,348,499))):
            y = 246 + index*145
            tx(82,y+27,name,37,white,True)
            card(410,y,1140,104)
            if value:
                card(410,y,round(1140*value/100),104,colors[index])
            tx(1806,y+13,f"{value:.2f}%",47,colors[index],True,"ra")
            tx(1806,y+72,f"{num} / 600 deliveries",23,muted,False,"ra")
        tx(82,727,"+25.17 percentage points versus Rule-based",45,teal,True)
        tx(82,805,"Moving-worker avoidance remains the main weakness.",32,muted)
        tx(1806,882,"AI Forklift",34,teal,True,"ra")
    caption = next((s for a,b,s in scheduled if a<=t<b),None)
    if caption:
        lines = textwrap.wrap(caption,80)
        y = 973 if len(lines)==2 else 995
        card(183,y-9,1554,49*len(lines)+10,"#060b12")
        for i,line in enumerate(lines):
            tx(960,y+i*47,line,33,white,False,"ma")
    d.rectangle((0,1074,round(1920*(frame+1)/(180*fps)),1080),fill=teal)
    blob = BytesIO()
    im.save(blob,format="JPEG",quality=90,subsampling=0)
    return blob.getvalue()

command = [args.ffmpeg,"-y","-loglevel","warning","-f","image2pipe","-framerate",str(fps),
   "-vcodec","mjpeg","-i","pipe:0","-i",str(work/"narration.wav"),"-vf","fps=30",
   "-c:v","libx264","-preset","fast","-crf","18","-pix_fmt","yuv420p","-c:a","aac",
   "-b:a","160k","-t","180","-movflags","+faststart",str(out/"AI_Forklift_Demonstration.mp4")]
with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
    for frame in range(180*fps):
        proc.stdin.write(render(frame))
        if frame%300==0:
            print("Composed",frame/fps,"seconds",flush=True)
    proc.stdin.close()
    assert proc.wait() == 0
(work/"cues_measured.json").write_text(json.dumps(scheduled,indent=2),encoding="utf-8")

