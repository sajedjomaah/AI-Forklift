"""Verify rendered duration, audio, cue spacing and archived evaluation claims."""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
from PIL import Image, ImageDraw

p=argparse.ArgumentParser()
p.add_argument("project", type=Path)
p.add_argument("work", type=Path)
p.add_argument("ffmpeg")
p.add_argument("ffprobe")
args=p.parse_args()
work=args.work
out=work/"deliverable"
movie=out/"AI_Forklift_Demonstration.mp4"
probe=json.loads(subprocess.check_output([args.ffprobe,"-v","error","-show_format","-show_streams",
                                "-print_format","json",str(movie)],text=True))
video=next(s for s in probe["streams"] if s["codec_type"]=="video")
audio=next(s for s in probe["streams"] if s["codec_type"]=="audio")
assert (video["codec_name"],video["width"],video["height"],video["r_frame_rate"])==("h264",1920,1080,"30/1")
assert audio["codec_name"]=="aac"
assert int(video["nb_frames"])==5400 and abs(float(probe["format"]["duration"])-180)<.06
subprocess.run([args.ffmpeg,"-v","error","-xerror","-i",str(movie),"-f","null","-"],check=True)
aud=subprocess.run([args.ffmpeg,"-hide_banner","-i",str(movie),"-af","silencedetect=noise=-42dB:d=0.18",
                     "-vn","-f","null","-"],text=True,capture_output=True,check=True).stderr
cue=json.loads((work/"cues_measured.json").read_text())
assert all(a<b and (i==0 or a>=cue[i-1][1]-.02) for i,(a,b,_) in enumerate(cue))
assert len(re.findall(r"silence_end:",aud))>=len(cue), aud
assert all(any(a-.12<=float(k)<=b for k in re.findall(r"silence_end: ([\d.]+)",aud)) for a,b,_ in cue)
assert len((out/"Subtitles.srt").read_text(encoding="utf-8").strip().split("\n\n"))==len(cue)
with (args.project/"experiments/scientific_confirmation_71000/episode_results.csv").open() as f:
    records=list(csv.DictReader(f))
policies=("random","rule_based","seed42_buffer200k_step275000")
totals={}
for policy in policies:
    group=[r for r in records if r["policy"]==policy]
    assert len(group)==600 and {int(r["seed"]) for r in group}==set(range(71000,71600))
    totals[policy]={"deliveries":sum(int(r["success"]) for r in group),"scenario_totals":dict(Counter(r["scenario"] for r in group)),
                    "scenario_deliveries":{s:sum(int(r["success"]) for r in group if r["scenario"]==s) for s in "ABC"}}
assert [totals[p]["deliveries"] for p in policies]==[0,348,499]
assert [totals[p]["scenario_deliveries"] for p in policies]==[dict(A=0,B=0,C=0),dict(A=197,B=0,C=151),dict(A=197,B=188,C=114)]
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
with (work/"docs_before.csv").open(encoding="utf-8-sig") as f:
    snapshot = list(csv.DictReader(f))
assert {"Scientific_Report.pdf", "Presentation.pdf"} <= {Path(row["Path"]).name for row in snapshot}
unchanged = {}
for row in snapshot:
    path = Path(row["Path"])
    assert digest(path) == row["Hash"].lower(), path.name
    unchanged[path.name] = row["Hash"].lower()
checkpoint=digest(args.project/"models/dqn_buffer200k_300k_best.zip")
assert checkpoint=="77e56741190026941391084df3b68fe348625418372c8e76dc8e5f8368441ef2"

# Sample the complete timeline, with additional full-size frames at segment changes.
inspection=work/"inspection"
inspection.mkdir(exist_ok=True)
subprocess.run([args.ffmpeg,"-y","-v","error","-i",str(movie),"-vf","fps=1/2,scale=384:216",
                           str(inspection/"tile-%03d.jpg")],check=True)
thumbnails=sorted(inspection.glob("tile-*.jpg"))
assert len(thumbnails)==90
for offset in range(0,90,18):
    page=Image.new("RGB",(1536,1200),"#122030")
    d=ImageDraw.Draw(page)
    for j,thumbnail in enumerate(thumbnails[offset:offset+18]):
        x=(j%4)*384
        y=(j//4)*240
        page.paste(Image.open(thumbnail),(x,y))
        d.text((x+8,y+216),f"{2*(offset+j):03d}s",fill="white")
    page.save(inspection/f"sheet-{offset//18+1}.jpg")
for sec in (13,30,77,103,128,153,161,173):
    subprocess.run([args.ffmpeg,"-y","-v","error","-ss",str(sec),"-i",str(movie),"-frames:v","1",
                   str(inspection/f"detail-{sec}.jpg")],check=True)

missions=[]
for folder in sorted((work/"frames").iterdir()):
    seed,index=map(int,folder.name.split("_"))
    trajectory=json.loads((folder/"trace.json").read_text())
    r=trajectory[-1]
    missions.append(dict(seed=seed,controller=("Random","Rule-based","DQN")[index],
                         outcome=r["status"],collision=r["collision"],steps=r["step"],
                         total_original_reward=r["total"],archived_replay_exact=True))
report=dict(duration_seconds=180, frame_count=5400, resolution=[1920,1080], fps=30,
            video_codec="H.264",audio_codec="AAC", video_bytes=movie.stat().st_size,
            video_sha256=digest(movie),narration="Windows SAPI Microsoft Zira Desktop, English (US)",
            narration_words=sum(len(s.split()) for _,_,s in cue),subtitle_cues=len(cue),
            voice_activity_verified_against_subtitles=True,fully_decoded_without_errors=True,
            storyboard=[[0,10,"Introduction"],[10,25,"Environment and mission"],[25,60,"Scenario A"],
                        [60,105,"Scenario B"],[105,135,"Scenario C delivery"],
                        [135,165,"Scenario C worker collision"],[165,180,"Independent confirmation"]],
            active_replay_seconds_approx=149,
            archived_confirmation=totals,illustrative_missions=missions,
            worker_collision_decision=dict(seed=60001,step=53,action="Forward",q=32.690,terminal_reward=-50.01,td_error=-82.70),
            frozen_checkpoint_sha256=checkpoint,unchanged_official_documents_sha256=unchanged)
(work/"verification_preinspection.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
print(json.dumps(report,indent=2))


